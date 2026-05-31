import json
import os
import numpy as np
from collections import defaultdict
import argparse
import sys

VEHICLE_CLASS_LIST = ["car", "truck", "suv", "pickup"]
DETIC_CLASS_LIST = ["car", "truck", "suv", "pickup", "motorcycle", "bicycle", "dumpster", "trash_can", "cone", "stop_sign"]
def load_json_file(file_path):
    """Load JSON file and return the data."""
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"Error loading {file_path}: {str(e)}")
        return None

def extract_centroid_from_bbox(bbox):
    """Calculate centroid from bounding box [x1, y1, x2, y2]."""
    if isinstance(bbox, dict) and "top_left" in bbox and "bottom_right" in bbox:
        # New format from yolo3d.json
        x1, y1 = bbox["top_left"]
        x2, y2 = bbox["bottom_right"]
        return [(x1 + x2) / 2, (y1 + y2) / 2]
    elif len(bbox) >= 4:
        # Old format [x1, y1, x2, y2]
        x1, y1, x2, y2 = bbox[0:4]
        return [(x1 + x2) / 2, (y1 + y2) / 2]
    return None

def is_centroid_in_bbox(centroid, bbox):
    """Check if centroid [x, y] is inside bounding box."""
    if isinstance(bbox, dict) and "top_left" in bbox and "bottom_right" in bbox:
        # New format from yolo3d.json
        x, y = centroid
        x1, y1 = bbox["top_left"]
        x2, y2 = bbox["bottom_right"]
        return (x1 <= x <= x2) and (y1 <= y <= y2)
    elif len(bbox) >= 4:
        # Old format [x1, y1, x2, y2]
        x, y = centroid
        x1, y1, x2, y2 = bbox[0:4]
        return (x1 <= x <= x2) and (y1 <= y <= y2)
    return False

def convert_bbox_to_standard(bbox):
    """Convert various bbox formats to standard [x1, y1, x2, y2]."""
    if isinstance(bbox, dict) and "top_left" in bbox and "bottom_right" in bbox:
        # New format from yolo3d.json
        x1, y1 = bbox["top_left"]
        x2, y2 = bbox["bottom_right"]
        return [x1, y1, x2, y2]
    # Already in standard format
    return bbox

def centroid_distance(centroid1, centroid2):
    """Calculate Euclidean distance between two centroids."""
    return np.sqrt((centroid1[0] - centroid2[0])**2 + (centroid1[1] - centroid2[1])**2)

def get_frame_key(frame_id):
    """Convert frame ID to consistent string key."""
    return f"frame_{frame_id}"

def create_or_get_frame(unified_data, frame_id):
    """Get existing frame or create a new one if it doesn't exist."""
    # Search for existing frame with this ID
    for i, frame in enumerate(unified_data["frames"]):
        if frame["frame_id"] == frame_id:
            return i
    
    # Frame not found, create a new one
    frame_data = {
        "frame_id": frame_id,
        "objects": [],
        "lanes": [],
        "road_signs": []
    }
    
    unified_data["frames"].append(frame_data)
    return len(unified_data["frames"]) - 1

def create_unified_json(detic_path, yolo3d_path, car_motion_path, car_light_path, yolo2d_path, speed_lim_path, lane_data_path=None, road_signs_path=None):
    """
    Create unified JSON from multiple source files.
    
    Parameters:
        detic_path: Path to detic10.json with basic object detections
        yolo3d_path: Path to Yolo3d with orientations
        car_motion_path: Path to car motion JSON
        car_light_path: Path to Car light data JSON
        yolo2d_path: Path to yolo2d with traffic light colors
        speed_lim_path: Path to speed limit JSON with speed limit texts
        lane_data_path: Path to lane data JSON (Optional)
        road_signs_path: Path to road signs JSON (Optional)
    
    Returns:
        Unified JSON data structure
    """
    # Load all input files
    detic_data = load_json_file(detic_path)
    yolo3d_data = load_json_file(yolo3d_path)
    yolo2d_data = load_json_file(yolo2d_path)
    speed_lim_data = load_json_file(speed_lim_path)
    car_motion_data = load_json_file(car_motion_path)
    car_light_data = load_json_file(car_light_path)
    lane_data = load_json_file(lane_data_path) if lane_data_path else None
    road_signs_data = load_json_file(road_signs_path) if road_signs_path else None
    
    if not detic_data or not yolo3d_data or not yolo2d_data or not speed_lim_data or not car_motion_data:
        print("Error: One or more required input files failed to load.")
        return None
    
    # Prepare unified data structure
    unified_data = {"frames": []}
    
    # Process lane data if available
    print("Processing lane data...")
    if lane_data:
        for frame_entry in lane_data.get("frames", []):
            frame_id = frame_entry.get("frame_id")
            
            if frame_id is not None:
                frame_idx = create_or_get_frame(unified_data, frame_id)
                unified_data["frames"][frame_idx]["lanes"] = frame_entry.get("lanes", [])
    
    print(f"Done processing lane data. {len(unified_data['frames'])} frames processed.")
    # Add road signs if available
    print("Processing road signs data...")
    if road_signs_data:
        for frame_entry in road_signs_data.get("frames", []):
            # print("Frame entry: ", frame_entry)
            frame_id = frame_entry.get("frame_id")
            # print("Road Frame ID: ", frame_id)
            if frame_id is not None:
                frame_idx = create_or_get_frame(unified_data, frame_id)
                unified_data["frames"][frame_idx]["road_signs"] = frame_entry.get("road_signs", [])
    print(f"Done processing road sign data. {len(unified_data['frames'])} frames processed.")
    # Process objects from detic10.json
    print("Processing objects from detic10.json...")
    for frame_key, frame_objs in detic_data.items():
        try:
            # Extract frame ID from frame_key (assumes format "frame_X")
            frame_id = int(frame_key.split("_")[1])
            # print("Detic Frame ID: ", frame_id)

            frame_idx = create_or_get_frame(unified_data, frame_id)
            
            # Add objects from detic10.json
            for obj in frame_objs:
                obj_type = obj.get("object", "").split("_")[0] 
                obj_id = obj.get("object", "")
                
                # Only process vehicles from detic (traffic lights come from yolo2d)
                if obj_type.lower() in DETIC_CLASS_LIST: #VEHICLE_CLASS_LIST:
                    object_data = {
                        "id": obj_id,
                        "class_name": obj_type,
                        "centroid_2d": obj.get("location_image", [0, 0]),
                        "bbox_2d": None, 
                        "orientation": None,
                        "motion": "stationary", 
                        "lights": {  
                            "indicator": False,
                            "brake_light": False
                        }
                    }
                    
                    unified_data["frames"][frame_idx]["objects"].append(object_data)
        except (ValueError, IndexError) as e:
            print(f"Error processing frame {frame_key} from detic10.json: {str(e)}")
    print(f"Done processing detic10.json. {len(unified_data['frames'])} frames processed.")
    # Add orientation from Yolo3d (new format)
    print("Adding orientation")
    if "frames" in yolo3d_data:
        for frame_data in yolo3d_data["frames"]:
            try:
                frame_id = frame_data.get("frame_id")
                # print("YOLO3D Frame ID: ", frame_id)
                if frame_id is not None:
                    frame_idx = create_or_get_frame(unified_data, frame_id)
                    
                    # Process each car pose
                    for car_pose in frame_data.get("car_poses", []):
                        class_name = car_pose.get("class")
                        bbox = car_pose.get("bbox")
                        # Handle the "orient: " key (note the space)
                        orientation = None
                        for key in car_pose:
                            if "orient" in key:
                                orientation = car_pose[key]
                                break
                        
                        if class_name and bbox and orientation is not None:
                            centroid = extract_centroid_from_bbox(bbox)
                            std_bbox = convert_bbox_to_standard(bbox)
                            
                            # Try to match with existing vehicle by centroid
                            for vehicle_obj in unified_data["frames"][frame_idx]["objects"]:
                                if "centroid_2d" in vehicle_obj and vehicle_obj.get("class_name", "").lower() in VEHICLE_CLASS_LIST:
                                    detic_centroid = vehicle_obj["centroid_2d"]
                                    
                                    # Check if detic centroid falls within this bbox or is close
                                    if is_centroid_in_bbox(detic_centroid, bbox) or (centroid and centroid_distance(detic_centroid, centroid) < 50):
                                        # Match found, add orientation and bbox
                                        vehicle_obj["orientation"] = orientation
                                        vehicle_obj["bbox_2d"] = std_bbox
                                        break
            except Exception as e:
                print(f"Error processing Yolo3d frame {frame_id}: {str(e)}")
    
    print("Done adding orientation from Yolo3d. FOR: ", frame_id,"Frames")
    # Add motion data
    print("Adding motion data")
    for frame_key, motion_data in car_motion_data.items():
        try:
            # Extract frame ID from frame_key (assumes format "frame_X")
            frame_id = int(frame_key.split("_")[1])
            # print("Car Motion Frame ID: ", frame_id)
            frame_idx = create_or_get_frame(unified_data, frame_id)
            
            # Match vehicles by ID and add motion
            for car_id, motion in motion_data.items():
                for vehicle_obj in unified_data["frames"][frame_idx]["objects"]:
                    if vehicle_obj.get("id") == car_id:
                        vehicle_obj["motion"] = motion
                        break
        except (ValueError, IndexError) as e:
            print(f"Error processing frame {frame_key} from car_motion.json: {str(e)}")
    print("Done adding Motion Data. FOR: ", frame_id,"Frames")
    # Add car light data
    print("Adding car light data")
    for frame_data in car_light_data:
        try:
            # Extract frame ID (assumes format "frame_XXXXXX")
            frame_key = frame_data.get("frame_id", "")
            # print("Car Light Frame: ", frame_key, "ID:" , int(frame_key.split("_")[1].lstrip("0") or "0"))
            if frame_key.startswith("frame_"):
                # Handle padding zeros in frame id (e.g., "frame_000000")
                frame_id = int(frame_key.split("_")[1].lstrip("0") or "0")
                
                frame_idx = create_or_get_frame(unified_data, frame_id)
                
                # Match vehicles by vehicle_id and add light information
                for vehicle_info in frame_data.get("vehicles", []):
                    vehicle_id = vehicle_info.get("vehicle_id")
                    light_status = vehicle_info.get("light_status", {})
                    
                    if vehicle_id is not None:
                        # Create car_id from vehicle_id
                        car_id = f"car_{vehicle_id}"
                        
                        # Find matching vehicle in unified data
                        for vehicle_obj in unified_data["frames"][frame_idx]["objects"]:
                            if vehicle_obj.get("id") == car_id:
                                vehicle_obj["lights"] = light_status
                                break
        except Exception as e:
            print(f"Error processing car light data for frame {frame_key}: {str(e)}")
    print("Done adding Car light data. FOR: ", frame_id,"Frames")
    # Add traffic lights from yolo2d
    for frame_key, detections in yolo2d_data.items():
        try:
            # Extract frame ID from frame_key (assumes format "frame_X")
            frame_id = int(frame_key.split("_")[1]) -1
            frame_idx = create_or_get_frame(unified_data, frame_id)
            # print("Traffic Frame: ", frame_id)
            # Add traffic lights
            if "Traffic Light" in detections:
                for i, tl_data in enumerate(detections["Traffic Light"]):
                    # The last element is the state (color)
                    state = "green"
                    if len(tl_data) >= 5:
                        bbox = tl_data[:4]
                        state = tl_data[4]
                        if state.lower() == "unknown":
                            state = "green"
                        
                        # Default arrow to None if not present
                        arrow = None
                        if len(tl_data) >= 6:
                            arrow = tl_data[5]
                            print("added arrow in frame", frame_id)

                        traffic_light_obj = {
                            "id": f"traffic_light_{i}",
                            "class_name": "Traffic Light",
                            "bbox_2d": bbox,
                            "state": state,
                            "arrow": arrow
                        }
                        
                        unified_data["frames"][frame_idx]["objects"].append(traffic_light_obj)
        except (ValueError, IndexError) as e:
            print(f"Error processing frame {frame_key} from yolo2d.json: {str(e)}")
    
    # Add speed limit signs from speed_lim_data
    for entry in speed_lim_data:
        try:
            frame_id = entry.get("frame_index")
            # print("Speed limit Frame ID: ", frame_id)
            if frame_id is not None and "bounding_boxes" in entry:
                frame_idx = create_or_get_frame(unified_data, frame_id)
                
                # Process each speed limit sign
                for i, box_data in enumerate(entry["bounding_boxes"]):
                    if "text" in box_data and "bbox" in box_data:
                        text = box_data["text"]
                        # Convert bbox format [[x1,y1], [x2,y1], [x2,y2], [x1,y2]] to [x1,y1,x2,y2]
                        bbox_corners = box_data["bbox"]
                        bbox = [
                            bbox_corners[0][0],  # x1
                            bbox_corners[0][1],  # y1
                            bbox_corners[2][0],  # x2
                            bbox_corners[2][1]   # y2
                        ]
                        
                        # Calculate centroid
                        centroid = extract_centroid_from_bbox(bbox)
                        
                        speed_limit_obj = {
                            "id": f"speed_limit_{i}",
                            "class_name": "speed_limit",
                            "bbox_2d": bbox,
                            "centroid_2d": centroid,
                            "value": text
                        }
                        
                        unified_data["frames"][frame_idx]["objects"].append(speed_limit_obj)
        except Exception as e:
            print(f"Error processing speed limit entry: {str(e)}")
    
    # Sort frames by frame_id
    unified_data["frames"].sort(key=lambda x: x["frame_id"])
    
    return unified_data

def save_unified_json(unified_data, output_path):
    """Save unified JSON to file."""
    try:
        with open(output_path, 'w') as f:
            json.dump(unified_data, f, indent=2)
        print(f"Unified JSON saved to {output_path}")
        return True
    except Exception as e:
        print(f"Error saving unified JSON: {str(e)}")
        return False

def main():
    # Define paths to input files
    parser = argparse.ArgumentParser(description="Process single 2D json files to create a unified 2D JSON")
    parser.add_argument("--scene_number", type=int, required=True, help="Scene number to process")
    parser.add_argument("--output_dir", type=str, default="output/", help="Directory path to save the output JSON file")

    args = parser.parse_args()
    scene_number = args.scene_number
    str_scn = str(scene_number)
    output_dir = args.output_dir

    scene_name = "scene"+str_scn+"/"
    base_path = "jsons/"+scene_name

    detic_path = base_path+"detic"+str_scn+".json"
    yolo3d_path = base_path+"3d_car_pose_scene"+str_scn+"_front.json" #"yolo3d.json"
    yolo2d_path = base_path+ "yolo_scene"+str_scn+".json" #"yolo2d.json"
    speed_limit_path = base_path+"speed_limit_scene"+str_scn+".json"#"speed_limit.json"
    car_motion_path = base_path+"car_motion_directions_scene"+str_scn+".json"#"car_motion.json"
    car_light_path = base_path+"indicator_scene"+str_scn+".json" #"car_light.json"
    lane_signs_path = base_path+"lane_sign_scene"+str_scn+"_front.json"#"lane_signs.json"
    
    # Add optional lane data path
    lane_data_path = None
    lane_data_file = base_path+"lane_data.json"
    if os.path.exists(lane_data_file):
        lane_data_path = lane_data_file
    
    output_path = os.path.join(output_dir, "unified_2D_s"+str(scene_number)+".json")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create unified JSON
    unified_data = create_unified_json(
        detic_path,
        yolo3d_path,
        car_motion_path,
        car_light_path,
        yolo2d_path,
        speed_limit_path,
        lane_data_path,
        lane_signs_path
    )
    
    if unified_data:
        # Save to file
        save_unified_json(unified_data, output_path)

if __name__ == "__main__":
    main()