import os
import sys
import json
import argparse
import math

# Add the directory to Python's path so it can find our module
script_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(script_dir)
IMAGE = "./input/gem.jpeg" 

# Import BlenderVisualizer class
try:
    from blender_visualizer import BlenderVisualizer
    print("Successfully imported BlenderVisualizer")
except ImportError as e:
    print(f"Error importing BlenderVisualizer: {e}")
    print("Python path:", sys.path)
    sys.exit(1)

def load_unified_json(json_file):
    """Load unified data from JSON file"""
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
        print(f"Successfully loaded unified JSON from {json_file}")
        return data
    except Exception as e:
        print(f"Error loading JSON file: {str(e)}")
        return None

def map_class_to_visualizer_type(class_name):
    """
    Map the class name from detection to a type that BlenderVisualizer understands
    """
    class_map = {
        "Car": "car",
        "car": "car",
        "Truck": "truck",
        "truck": "truck",
        "Pickup": "pickup_truck",
        "pickup": "pickup_truck",
        "SUV": "suv",
        "suv": "suv",
        "Person": "pedestrian",
        "person": "pedestrian",
        "pedestrian": "pedestrian",
        "Pedestrian": "pedestrian",
        "Traffic Light": "traffic_light",
        "TrafficLight": "traffic_light",
        "traffic light": "traffic_light",
        "Traffic light": "traffic_light",
        "Stop Sign": "stop_sign",
        "stop sign": "stop_sign",
        "StopSign": "stop_sign",
        "Speed Limit": "speed_limit",
        "speed limit": "speed_limit",
        "speed_limit": "speed_limit",
        "Dumpster": "dumpster",
        "dumpster": "dumpster",
        "Dustbin": "dustbin",
        "dustbin": "dustbin",
        "Bicycle": "bicycle",
        "bicycle": "bicycle",
        "Motorcycle": "motorcycle",
        "motorcycle": "motorcycle",
        "Bike": "motorcycle",
        "Traffic Cone": "cone",
        "traffic cone": "cone",
        "TrafficCone": "cone",
        "Traffic Cone": "cone",
        "Cone": "cone",
        "cone": "cone"
    }
    
    # Try to find exact match
    if class_name.lower() in class_map:
        return class_map[class_name.lower()]
    
    # Try to find partial match
    for key, value in class_map.items():
        if key.lower() in class_name.lower() or class_name.lower() in key.lower():
            return value
    
    # Return original if no match found
    print(f"Warning: Class '{class_name}' not found in mapping, using as is")
    return class_name

def visualize_frame(visualizer, frame_data, frame_index, output_dir, gui_mode=False):
    """
    Visualize a single frame using the provided visualizer
    
    Args:
        visualizer (BlenderVisualizer): The initialized visualizer instance
        frame_data (dict): Data for the current frame
        frame_index (int): Frame index to visualize
        output_dir (str): Directory to save output renders
        gui_mode (bool): If True, keeps Blender GUI open for inspection
    """
    # Clear any existing scene
    visualizer.clear_scene()
    
    # Create road surface
    print("Creating road surface...")
    visualizer.create_road_surface(size=100)
    
    # Add main car at origin (representing our ego vehicle)
    print("Adding main car...")
    main_car = visualizer.add_main_car()
    
    # Process lanes
    if "lanes" in frame_data and frame_data["lanes"]:
        print(f"Processing {len(frame_data['lanes'])} lanes in frame {frame_index}...")
        
        for i, lane in enumerate(frame_data["lanes"]):
            # Extract lane properties
            points = lane.get("points", [])
            lane_type = lane.get("type", "solid-line")
            lane_color = lane.get("color", "white")
            
            print(f"Lane {i+1}: {lane_type} ({lane_color}) with {len(points)} points")
            
            # Create curve for this lane
            try:
                curve = visualizer.create_bezier_curve_from_points(points, name=f"Lane_{i}")
                
                # Create lane markings based on lane type
                if "solid" in lane_type.lower():
                    visualizer.create_lane_markings_by_curve_length(
                        curve, lane_width=0.15, lane_length=10, gap_length=0, num_lanes=15, color=lane_color
                    )
                else:  # dashed line
                    visualizer.create_lane_markings_by_curve_length(
                        curve, lane_width=0.15, lane_length=10, gap_length=2, num_lanes=8, color=lane_color
                    )
                
                print(f"Successfully added lane {i+1}")
            except Exception as e:
                print(f"Error creating lane {i+1}: {str(e)}")
    else:
        print("No lanes found in frame data")    
    
    # Process objects
    if "objects" in frame_data and frame_data["objects"]:
        print(f"Processing {len(frame_data['objects'])} objects in frame {frame_index}...")
        
        for i, obj in enumerate(frame_data["objects"]):
            try:
                # Get object properties
                class_name = obj.get("class_name", "unknown")
                print("Processing object", class_name)

                coords_3d = obj.get("coordinates_3d", [0, 0, 0])
                blender_coords = (coords_3d[2], -1.5*coords_3d[0], 0.0)
                bl_trf_coords = (coords_3d[2], -1.0*coords_3d[0], 1.5)
                
                # Special handling for pedestrians
                if "pedestrian" in class_name.lower():
                    obj_file_name = obj.get("obj_file")
                    obj_id = obj.get("id")
                    visualizer.add_pedestrian(obj_id, obj_file_name, location=blender_coords)
                    print(f"Added pedestrian {obj_id} with file {obj_file_name}")
                    continue

                # Process orientation
                yaw = obj.get("orientation", 0.0)
                if(yaw is None):
                    yaw = 0.0
                else:
                    yaw = yaw + math.radians(90)
                
                orientation = (0, 0, yaw)
                motion = obj.get("motion", "unknown")
                
                # Get state information for different object types
                traffic_light_state = None
                traffic_arrow_info = None
                brake_light_state = None
                indicator_state = None
                vehicle_motion_state = None
                speed_limit_state = None
                
                # For traffic lights, use the state property
                if "traffic" in class_name.lower() and "light" in class_name.lower():
                    traffic_light_state = obj.get("state", "green")  # Default to green if not specified
                    
                    # Check for arrow information
                    arrow = obj.get("arrow", None)
                    if arrow:
                        traffic_arrow_info = arrow
                
                # For vehicles, use motion and lights properties
                elif class_name.lower() in ["car", "truck", "suv", "pickup_truck", "sedan", "motorcycle", "bicycle"]:
                    # Default to stationary if motion not specified
                    if not motion or motion == "unknown":
                        vehicle_motion_state = "stationary"
                    else:
                        vehicle_motion_state = motion
                    
                    # Check for brake lights
                    if "lights" in obj and obj["lights"].get("brake_light", False):
                        brake_light_state = "braking"
                    
                    # Check for indicator
                    if "lights" in obj and obj["lights"].get("indicator", False):
                        indicator_state = "right"
                
                # For speed limit signs, use the value
                elif "speed_limit" in class_name.lower():
                    if "value" in obj:
                        speed_limit_state = obj["value"]
                
                # Map class name to visualizer type
                obj_type = map_class_to_visualizer_type(class_name)
                
                # Add object to scene based on its type
                if "traffic_light" in obj_type.lower():
                    visualizer.add_traffic_element(obj_type, bl_trf_coords, tl_state=traffic_light_state, arrow=traffic_arrow_info)
                elif obj_type.lower() in ["car", "truck", "suv", "pickup_truck", "sedan", "motorcycle", "bicycle"]:
                    visualizer.add_vehicle(obj_type, blender_coords, orientation, motion_state=vehicle_motion_state, brake_state=brake_light_state, indicator_state=indicator_state)
                elif "speed_limit" in obj_type.lower():
                    visualizer.add_object(obj_type, blender_coords, state=speed_limit_state)
                elif "stop_sign" in obj_type.lower():
                    visualizer.add_object(obj_type, blender_coords)
                else:
                    # Generic object handling
                    visualizer.add_object(obj_type, blender_coords, orientation)
                
                print(f"Successfully added {class_name}")
                print("="*20)
            except Exception as e:
                print(f"Error adding object: {str(e)}")
    else:
        print("No objects found in frame data")
    
    # Setup camera (third-person view for better visualization)
    print("Setting up camera...")
    visualizer.setup_environment_image(IMAGE)
    visualizer.setup_camera(mode="third_person", main_car=main_car)
    
    # Render the frame
    output_file = os.path.join(output_dir, f"frame_{frame_index}_render.png")
    
    if gui_mode:
        print("GUI mode enabled - inspect the scene in Blender")
    else:
        print(f"Rendering frame {frame_index} to {output_file}...")
        visualizer.render_frame(output_dir, f"frame_{frame_index}_render.png", quality="high")
    
    print(f"Finished frame {frame_index}")

def process_full_video(unified_json_file, skip_frame, output_dir, assets_path, osx_path=None, gui_mode=False):
    """
    Process all frames to create a video, with option to skip frames
    
    Args:
        unified_json_file (str): Path to the unified JSON file
        skip_frame (int): Number of frames to skip (e.g., 2 = process every second frame)
        output_dir (str): Directory to save output renders
        assets_path (str): Path to Blender assets
        osx_path (str): Path to OSX files for pedestrian models
        gui_mode (bool): If True, keeps Blender GUI open for inspection
    """
    # Load unified data
    print(f"Loading unified data from {unified_json_file}...")
    unified_data = load_unified_json(unified_json_file)
    if not unified_data:
        print("Failed to load unified JSON data. Exiting...")
        return
    
    # Get scene number from unified data
    scene_number = unified_data.get("scene_number", None)
    
    # Initialize the visualizer once
    print(f"Initializing Blender visualizer for scene {scene_number}...")
    try:
        visualizer = BlenderVisualizer(assets_path, osx_path=osx_path, scene_number=scene_number)
        print("BlenderVisualizer initialized successfully")
    except Exception as e:
        print(f"Error initializing BlenderVisualizer: {str(e)}")
        return
    
    # Create output directories
    frames_dir = os.path.join(output_dir, "frames"+str(scene_number))
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    

    print(f"Processing all frames with skip factor {skip_frame}...")
    
    # Process frames with skipping
    frame_count = 0
    for frame in unified_data.get("frames", []):
        frame_id = frame.get("frame_id", -1)
        # print(f"\n===== Processing frame {frame_id} (#{frame_count}) =====")
        if (skip_frame == 1) or (frame_id % skip_frame == 0):
            print(f"\n===== Processing frame {frame_id} =====")
            try:
                visualize_frame(
                    visualizer,
                    frame,
                    frame_id,
                    frames_dir,
                    gui_mode=gui_mode
                )
            except Exception as e:
                print(f"Error processing frame {frame_id}: {str(e)}")
                # Continue with next frame
    
    # Clean up resources
    if not gui_mode:
        visualizer.cleanup()
    
    print(f"All frames processed. Output saved to {frames_dir}")
    
    
def main():
    # Handle Blender's argument passing
    if '--' in sys.argv:
        args_to_parse = sys.argv[sys.argv.index('--')+1:]
    else:
        args_to_parse = sys.argv[1:]
    
    parser = argparse.ArgumentParser(description="Visualize scenes from unified JSON in Blender")
    parser.add_argument("unified_json_file", type=str, help="Path to unified JSON file")    
    parser.add_argument("--output_dir", type=str, default="./visualization_output", 
                        help="Directory to save rendered output")
    parser.add_argument("--assets_path", type=str, default="./P3Data/Assets", 
                        help="Path to Blender assets")
    parser.add_argument("--osx_path", type=str, default="./jsons/OSX", 
                        help="Path to OSX directory containing pedestrian models")
    parser.add_argument("--skip_frame", type=int, default=1, 
                        help="Number of frames to skip (1 = process all frames)")
    parser.add_argument("--gui", action="store_true", 
                        help="Keep Blender GUI open for inspection")
    
    try:
        args = parser.parse_args(args_to_parse)
    except Exception as e:
        print(f"Error parsing arguments: {str(e)}")
        return
    
    print("JSON PATH:", args.assets_path)
    print("OSX PATH:", args.osx_path)
    print("SKIP: ", args.skip_frame)
    # Process the video
    process_full_video(
        args.unified_json_file,
        args.skip_frame,
        args.output_dir,
        args.assets_path,
        osx_path=args.osx_path,
        gui_mode=args.gui
    )
    
    print("Visualization complete!")

if __name__ == "__main__":
    main()