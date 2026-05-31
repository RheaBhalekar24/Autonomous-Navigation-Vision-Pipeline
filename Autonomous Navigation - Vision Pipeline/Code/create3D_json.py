import os
import cv2
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as T
import json
import argparse
import sys
sys.path.append("./models/Depth-Anything-V2")

from depth_anything_v2.dpt import DepthAnythingV2
from depth_anything_v2.util.transform import Resize, NormalizeImage, PrepareForNet
import copy

# Camera intrinsics
K = np.array([
    [1594.65742442439, 0, 655.296105237930],
    [0, 1607.69417976648, 414.362712335490],
    [0, 0, 1]
])
fx = K[0, 0]
fy = K[1, 1]
cx = K[0, 2]
cy = K[1, 2]

# Camera extrinsics
camera_height = 1.5  # meters

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pt_model_path = "./models/depth_anything_v2_vitl.pth"  # Pretrained weight file

def extract_frame(video_path, frame_index):
    """Extract a specific frame from a video file"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if frame_index >= total_frames:
        cap.release()
        raise ValueError(f"Frame index {frame_index} is out of range. Video has {total_frames} frames.")
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        raise ValueError(f"Failed to read frame {frame_index} from video.")
    
    return frame

def load_anydepth_model(model_path, enc='vitl'):
    """Load ANyDepth model"""
    print("Loading ANyDepth model...")
    model = DepthAnythingV2(encoder=enc)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    print(f"Model loaded on {device}")
    return model

def normalize_depth_heuristic(depth_map):
    """
    Normalize depth based on reasonable assumptions about driving scenes
    using more realistic scale factors
    """
    # Get min/max depth values
    min_depth = np.min(depth_map[depth_map > 0])  # Exclude zeros
    max_depth = np.max(depth_map)
    
    print(f"Raw depth range: {min_depth} to {max_depth}")
    
    # Create a compression factor that will bring distant objects closer
    compression_factor = 0.1
    
    # Invert relationship - higher values = closer objects
    normalized_depth = (depth_map - min_depth) / (max_depth - min_depth)

    max_scene_distance = 100.0  # Max scene distance (meters)
    depth_meters = max_scene_distance * (1.0 - normalized_depth) * compression_factor
    
    print(f"Normalized depth range: {np.min(depth_meters)} to {np.max(depth_meters)} meters")
    
    return depth_meters

def calculate_object_3d_coords(objects, depth_map, frame_shape):
    """Calculate 3D coordinates for objects using depth map values"""
    objects_3d = []
    
    # Get depth map dimensions
    depth_h, depth_w = depth_map.shape
    frame_h, frame_w = frame_shape[:2]
    
    # Scale factors between original frame and depth map
    scale_x = depth_w / frame_w
    scale_y = depth_h / frame_h
    
    # Normalize depth map to get metric values
    depth_map_meters = normalize_depth_heuristic(depth_map)
    
    for obj in objects:
        # Extract object data
        # print("Processing 3D object: ", obj)
        obj_class = obj["class_name"]
        # print("Orientation:", obj["orientation"])
        # orient = obj.get("orientation", 0.0)
        
        # print("Calc Orinetation:", orient)
        # For traffic lights we might have state information
        state = None
        if "state" in obj:
            state = obj["state"]
            
        # For traffic lights, check if arrow information exists
        arrow = None
        if "arrow" in obj:
            arrow = obj["arrow"]
        
        # Extract bounding box
        flag=False
        if "bbox_2d" in obj:
            if(obj["bbox_2d"]!=None):
                bbox = obj["bbox_2d"]
                x1, y1, x2, y2 = bbox[:4]  # First 4 elements are the bounding box
            else:
                print("===NONE bounding box found for object")
                flag = True
        else:
            continue  # Skip if no bounding box

        # Calculate centroid
        if "centroid_2d" in obj:
            centroid_x, centroid_y = obj["centroid_2d"]
            print("===Using Centroid directly!!===")
        elif flag:
            print("===[EXP] NONE centroid found for object")
            continue
        else:
            print("===Using bbox for centroid!===")
            centroid_x = (x1 + x2) / 2
            centroid_y = (y1 + y2) / 2
        
        # Scale centroid to depth map coordinates
        depth_x = int(centroid_x * scale_x)
        depth_y = int(centroid_y * scale_y)
        
        # Ensure coordinates are within depth map bounds
        depth_x = max(0, min(depth_x, depth_w - 1))
        depth_y = max(0, min(depth_y, depth_h - 1))
        
        # Get depth value at centroid (in meters)
        depth_value = depth_map_meters[depth_y, depth_x]
        
        # Convert from image coordinates to 3D world coordinates
        X = (centroid_x - cx) * depth_value / fx
        Y = (centroid_y - cy) * depth_value / fy
        Z = depth_value
        Y = Y + camera_height
        
        # Create a 3D object entry with all information
        obj_3d = {
            'id': obj.get('id', f"{obj_class}_{len(objects_3d)}"),
            'class_name': obj_class,
            'coordinates_3d': [float(X), float(Y), float(Z)],
            'orientation': obj.get("orientation", 0.0),
            'motion': obj.get('motion', "unknown")
        }
        
        # Add lights information for vehicles
        if "lights" in obj:
            obj_3d['lights'] = obj["lights"]
        
        # Add state information for traffic lights
        if state:
            obj_3d['state'] = state
            
        # Add arrow information for traffic lights
        if arrow:
            obj_3d['arrow'] = arrow
            
        # Add value information for speed limit signs
        if 'value' in obj:
            obj_3d['value'] = obj['value']
            
        objects_3d.append(obj_3d)
    
    return objects_3d

def calculate_lane_3d_coords(lanes, frame_shape):
    """Calculate 3D coordinates for lane points with ground plane constraint"""
    lanes_3d = []
    frame_h, frame_w = frame_shape[:2]
    
    # Ground plane assumption: Y = 0 for all lane points
    ground_plane_y = 0.0
    
    # Standard lane width (typical highway lane is ~3.5-3.7 meters)
    target_lane_width = 3.6  # meters
    
    # Calculate lane positions for all lanes using middle points
    lane_midpoints_x = []
    lane_depths = []
    
    for lane in lanes:
        # Use middle point of lane for width calculation
        if "points" in lane and lane["points"]:
            middle_idx = len(lane["points"]) // 2
            x, y = lane["points"][middle_idx]
            
            # Calculate Z using ground plane method
            if y <= cy:
                Z = 80.0
            else:
                angle_factor = (y - cy) / (frame_h - cy)
                Z = camera_height / max(0.01, angle_factor)
                Z = min(Z, 80.0)
            
            # Calculate X without correction
            X = (x - cx) * Z / fx
            
            lane_midpoints_x.append(X)
            lane_depths.append(Z)
    
    # Sort lanes from left to right
    lane_positions = sorted(zip(lane_midpoints_x, lane_depths))
    
    # Only apply lane width correction if we have at least 2 lanes
    lane_width_correction = 1.0
    
    if len(lane_positions) >= 2:
        # Calculate width between adjacent lanes
        lane_widths = []
        for i in range(len(lane_positions)-1):
            # Use lanes at similar depths for more accurate width estimation
            if abs(lane_positions[i][1] - lane_positions[i+1][1]) < 10.0:  # Similar depth
                width = abs(lane_positions[i+1][0] - lane_positions[i][0])
                lane_widths.append(width)
        
        if lane_widths:
            avg_lane_width = sum(lane_widths) / len(lane_widths)
            print(f"Calculated average lane width: {avg_lane_width:.2f}m")
            
            # Apply correction if width is unrealistically small
            if 0.5 < avg_lane_width < 3.0:
                lane_width_correction = target_lane_width / avg_lane_width
                print(f"Applying width correction factor: {lane_width_correction:.2f}")
    
    print(f"Using lane width correction factor: {lane_width_correction:.2f}")
    
    # Calculate final 3D coordinates with correction
    for lane in lanes:
        lane_points_3d = []
        
        if "points" in lane and lane["points"]:
            for point in lane["points"]:
                # Get 2D point
                x, y = point[0], point[1]
                
                # Calculate Z using the ground plane constraint
                if y <= cy:  # At or above horizon line
                    Z = 80.0  # far distance in meters
                else:
                    # Below horizon, calculate Z based on camera height and angle
                    angle_factor = (y - cy) / (frame_h - cy)
                    Z = camera_height / max(0.01, angle_factor)
                    Z = min(Z, 80.0)
                
                # Calculate X with width correction
                X = (x - cx) * Z / fx * lane_width_correction
                
                # Y is constrained to ground plane
                Y = ground_plane_y
                
                lane_points_3d.append([float(X), float(Y), float(Z)])
            
            # Get lane type and color
            lane_type = lane.get("type", "solid-line")
            lane_color = lane.get("color", "white")
            
            # Add to 3D lanes list
            lanes_3d.append({
                "points": lane_points_3d,
                "type": lane_type,
                "color": lane_color,
                "coefficients": lane.get("coefficients", [])
            })
    
    return lanes_3d

def calculate_road_sign_3d_coords(road_signs, frame_shape):
    """Calculate 3D coordinates for road signs using ground plane constraint"""
    signs_3d = []
    frame_h, frame_w = frame_shape[:2]
    
    # Ground plane assumption: Y = 0 for road signs
    ground_plane_y = 0.0
    
    for sign in road_signs:
        # Extract center coordinates
        if "center" in sign:
            x, y = sign["center"]
            
            # Calculate Z using the ground plane constraint
            if y <= cy:  # At or above horizon line
                Z = 80.0  # far distance in meters
            else:
                # Below horizon, calculate Z based on camera height and angle
                angle_factor = (y - cy) / (frame_h - cy)
                Z = camera_height / max(0.01, angle_factor)
                Z = min(Z, 80.0)
            
            # Calculate X
            X = (x - cx) * Z / fx
            
            # Y is constrained to ground plane
            Y = ground_plane_y
            
            # Create 3D sign data
            sign_3d = {
                "center_2d": [float(x), float(y)],
                "coordinates_3d": [float(X), float(Y), float(Z)],
                "direction": sign.get("direction", "unknown"),
                "angle": sign.get("angle", 0.0)
            }
            
            signs_3d.append(sign_3d)
    
    return signs_3d
def add_osx_person(inter_json, osx_path, depth_maps_dict):
    final_json = copy.deepcopy(inter_json)
    if(osx_path!=None):
            # Process pedestrians from OSX data
            try:
                with open(osx_path, 'r') as f:
                    osx_data = json.load(f)
                for frame_data, osx_frame_data in zip(final_json['frames'], osx_data['frames']):
                    if 'objects' not in frame_data:
                        frame_data['objects'] = []
                    frame_id = frame_data['frame_id']
                    depth_map = depth_maps_dict[frame_id]['depth_map']
                    frame_shape = depth_maps_dict[frame_id]['frame_shape']
                    depth_h, depth_w = depth_map.shape
                    frame_h, frame_w = frame_shape[:2]
                    
                    # Scale factors between original frame and depth map
                    scale_x = depth_w / frame_w
                    scale_y = depth_h / frame_h
                    
                    # Normalize depth map to get metric values
                    depth_map_meters = normalize_depth_heuristic(depth_map)

                    for person in osx_frame_data['persons']:
                        person_id = "pedestrian_"+str(person.get('person_id', 0))
                        bbox = person.get('bbox')
                        x1, y1, x2, y2 = bbox[:4]
                        centroid_x = (x1 + x2) / 2
                        centroid_y = (y1 + y2) / 2
                        
                        # Scale centroid to depth map coordinates
                        depth_x = int(centroid_x * scale_x)
                        depth_y = int(centroid_y * scale_y)
                        
                        # Ensure coordinates are within depth map bounds
                        depth_x = max(0, min(depth_x, depth_w - 1))
                        depth_y = max(0, min(depth_y, depth_h - 1))
                        
                        # Get depth value at centroid (in meters)
                        depth_value = depth_map_meters[depth_y, depth_x]
                        
                        # Convert from image coordinates to 3D world coordinates
                        X = (centroid_x - cx) * depth_value / fx
                        Y = (centroid_y - cy) * depth_value / fy
                        Z = depth_value
                        
                        # Adjust Y for camera height
                        Y = Y + camera_height
                        frame_data['objects'].append({
                            'id': person_id,
                            'class_name': 'pedestrian',
                            'coordinates_3d': [float(X), float(Y), float(Z)],
                            'confidence': person.get('confidence', 99.0),
                            'obj_file': person.get('obj_file')
                        })
                        print("added pedestrian: ", person_id, "from frame: ", frame_id)
            except Exception as e:
                print(f"Error loading OSX pedestrian data: {str(e)}")
                
    return final_json
    
def process_unified_json(video_path, video_number, json_path, output_path, sep_lane=None, osx_person=None):
    """Process unified JSON data and calculate 3D coordinates for all elements"""
    # Load JSON data
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error loading JSON data: {str(e)}")
        return
    
    # Load separate lane data if provided
    sep_lane_data = None
    if sep_lane:
        try:
            with open(sep_lane, 'r') as f:
                sep_lane_data = json.load(f)
        except Exception as e:
            print(f"Error loading Sep lane JSON data: {str(e)}")
            return
    
    # Load depth model once
    model = load_anydepth_model(pt_model_path)
    
    # Image transform pipeline
    transform = T.Compose([
        Resize(
            width=518,
            height=518,
            resize_target=False,
            keep_aspect_ratio=True,
            ensure_multiple_of=14,
            resize_method='lower_bound',
            image_interpolation_method=cv2.INTER_CUBIC
        ),
        NormalizeImage(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        PrepareForNet()
    ])
    
    # Initialize result data structure
    result_data = {
        'scene_number': video_number,
        'frames': []
    }
    
    # Process each frame
    print(f"Processing {len(data['frames'])} frames from {video_path}")
    # Dictionary to store depth maps per frame ID
    depth_maps_dict = {}
    if sep_lane_data:
        # Process with separate lane data
        for frame_data, lane_frame_data in zip(data['frames'], sep_lane_data['frames']):
            frame_id = frame_data['frame_id']
            print(f"Processing frame {frame_id}...")
            
            # Extract frame - no need to subtract 1 as frame_id is 0-based
            try:
                frame = extract_frame(video_path, frame_id)
            except Exception as e:
                print(f"Error extracting frame {frame_id}: {str(e)}")
                continue
            
            frame_shape = frame.shape
            
            # Convert to RGB for depth model
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb_normalized = frame_rgb / 255.0
            
            # Process for depth
            tensor_input = transform({'image': frame_rgb_normalized})['image']
            tensor_input = torch.from_numpy(tensor_input).unsqueeze(0).to(device)
            
            # Run depth estimation
            with torch.no_grad():
                depth = model(tensor_input)
            
            # Extract depth map
            depth_np = depth.squeeze().cpu().numpy()
            # Store depth map in dictionary
            depth_maps_dict[frame_id] = {
                'depth_map': depth_np,
                'frame_shape': frame_shape
            }
            # Process objects
            objects_3d = []
            if 'objects' in frame_data and frame_data['objects']:
                print("Processing objects...")
                print(f"Number of objects: {len(frame_data['objects'])}")
                objects_3d = calculate_object_3d_coords(frame_data['objects'], depth_np, frame_shape)
                print(f"Processed {len(objects_3d)} objects in frame {frame_id}")
            
            # Process lanes from separate lane data
            lanes_3d = []
            if 'lanes' in lane_frame_data and lane_frame_data['lanes']:
                for i, lane in enumerate(lane_frame_data["lanes"]):
                    # Extract lane properties
                    points = [[item["x"], item["y"], item["z"]] for item in lane.get("world_points", [])]
                    lane_type = lane.get("type", "solid-line")
                    lane_color = "white"  # Default or from lane data if available
                    
                    lanes_3d.append({
                        "points": points,
                        "type": lane_type,
                        "color": lane_color,
                    })
                print(f"Processed {len(lanes_3d)} lanes in frame {frame_id}")
            
            # Process road signs
            signs_3d = []
            if 'road_signs' in frame_data and frame_data['road_signs']:
                signs_3d = calculate_road_sign_3d_coords(frame_data['road_signs'], frame_shape)
                print(f"Processed {len(signs_3d)} road signs in frame {frame_id}")
            
            # Store results for this frame
            frame_3d = {
                'frame_id': frame_id,
                'objects': objects_3d,
                'lanes': lanes_3d,
                'road_signs': signs_3d
            }
            
            result_data['frames'].append(frame_3d)
    else:
        # Process without separate lane data
        for frame_data in data['frames']:
            frame_id = frame_data['frame_id']
            print(f"Processing frame {frame_id}...")
            
            # Extract frame - no need to subtract 1 as frame_id is 0-based
            try:
                frame = extract_frame(video_path, frame_id)
            except Exception as e:
                print(f"Error extracting frame {frame_id}: {str(e)}")
                continue
            
            frame_shape = frame.shape
            
            # Convert to RGB for depth model
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb_normalized = frame_rgb / 255.0
            
            # Process for depth
            tensor_input = transform({'image': frame_rgb_normalized})['image']
            tensor_input = torch.from_numpy(tensor_input).unsqueeze(0).to(device)
            
            # Run depth estimation
            with torch.no_grad():
                depth = model(tensor_input)
            
            # Extract depth map
            depth_np = depth.squeeze().cpu().numpy()
            # Store depth map in dictionary
            depth_maps_dict[frame_id] = {
                'depth_map': depth_np,
                'frame_shape': frame_shape
            }
            # Process objects
            objects_3d = []
            if 'objects' in frame_data and frame_data['objects']:
                print("Processing objects...")
                print(f"Number of objects: {len(frame_data['objects'])}")
                objects_3d = calculate_object_3d_coords(frame_data['objects'], depth_np, frame_shape)
                print(f"Processed {len(objects_3d)} objects in frame {frame_id}")
            
            # Process lanes using frame shape (when no separate lane data)
            lanes_3d = []
            if 'lanes' in frame_data and frame_data['lanes']:
                lanes_3d = calculate_lane_3d_coords(frame_data['lanes'], frame_shape)
                print(f"Processed {len(lanes_3d)} lanes in frame {frame_id}")
            
            # Process road signs
            signs_3d = []
            if 'road_signs' in frame_data and frame_data['road_signs']:
                signs_3d = calculate_road_sign_3d_coords(frame_data['road_signs'], frame_shape)
                print(f"Processed {len(signs_3d)} road signs in frame {frame_id}")
            
            # Store results for this frame
            frame_3d = {
                'frame_id': frame_id,
                'objects': objects_3d,
                'lanes': lanes_3d,
                'road_signs': signs_3d
            }
            
            result_data['frames'].append(frame_3d)
    
    if osx_person!= None:
        print("Adding OSX pedestrians to the result data")
        result_data_final = add_osx_person(result_data, osx_person, depth_maps_dict)
    # Save all results to a single JSON file
    try:
        dir_path = os.path.dirname(output_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        
        json_file_name = os.path.join(output_path, f"3d_unified_s{video_number}.json")
        with open(json_file_name, 'w') as f:
            json.dump(result_data_final, f, indent=4)
        
        print(f"All 3D data saved to {json_file_name}")
    except Exception as e:
        print(f"Error saving results to {output_path}: {str(e)}")
        # If original save fails, try saving to a default location
        default_output = "default_3d_unified.json"
        try:
            with open(default_output, 'w') as f:
                json.dump(result_data_final, f, indent=4)
            print(f"Failed to save to {output_path}. Data saved to {default_output} instead")
        except Exception as e2:
            print(f"Failed to save results to both locations: {str(e2)}")
    
    return result_data_final

def main():
    parser = argparse.ArgumentParser(description="Process unified JSON data and calculate 3D coordinates")
    # parser.add_argument("video_path", type=str, help="Path to the video file")
    parser.add_argument("--scene_number", type=int, required=True, help="Scene number to process")
    parser.add_argument("--json_path", type=str, required=True, help="Path to the unified JSON file")
    parser.add_argument("--output_dir", type=str, default="output/", help="Directory to save the output JSON file")
    # parser.add_argument("--lanes", action="store_true", default=True, help="Use sep lanes for processing")
    
    args = parser.parse_args()
    use_sep_lanes = True #args.lanes
    use_osx_pedestrian = True #args.pedestrian

    scene_number = args.scene_number
    lanes_sep_path = None
    osx_ped_path = None
    video_path = "input/scene"+str(scene_number)+"_front.mp4"
    if(use_sep_lanes):
        lanes_sep_path = "jsons/3D_Lanes/world_lane_data_s"+str(scene_number)+".json"
        print("Using sep lanes for processing", lanes_sep_path)
    if(use_osx_pedestrian):
        osx_ped_path = "jsons/OSX/scene"+str(scene_number)+"/results.json"
        print("Using osx pedestrian for processing", osx_ped_path)
    try:
        # Process unified JSON and generate 3D data
        process_unified_json(
            # args.video_path,
            video_path,
            scene_number,
            args.json_path,
            args.output_dir,
            sep_lane=lanes_sep_path,
            osx_person = osx_ped_path
        )
        
        print("Processing complete!")
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()