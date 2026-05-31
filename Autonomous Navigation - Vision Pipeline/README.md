# Einstein Self-Driving Vehicle (ESV) Visualization System

This project provides a comprehensive visualization system for autonomous vehicle perception, inspired by Tesla's visualization dashboard. The system processes camera footage, detects objects, estimates depth, and renders a 3D scene in Blender.

## Overview

The ESV Visualization system processes camera footage from a self-driving vehicle and creates a 3D visualization that shows:

- Lane detection (solid, dashed, white, yellow)
- Vehicle detection with motion state (moving/stationary)
- Vehicle lights state (brake lights, indicators)
- Pedestrian detection with 3D models
- Traffic light detection with state (red/yellow/green) and direction arrows
- Road signs (stop signs, speed limits)
- Other objects (traffic cones, bicycles, etc.)

## Pipeline

The visualization pipeline consists of the following steps:

1. **Data Collection**: Process video frames from the vehicle's cameras
2. **Object Detection**: Detect objects, lanes, and traffic signs in the frames
3. **Data Assembly**: Combine detection outputs into a unified 2D JSON format
4. **3D Conversion**: Convert 2D data to 3D using depth estimation
5. **Blender Visualization**: Render the 3D scene in Blender


## Directory Structure

```
├── models/                  # Model directory
│   └── Depth-Anything-V2/   # Depth estimation model
├── P3Data/                  # Data directory
│   └── Assets/              # Blender assets (vehicles, traffic elements, etc.)
├── jsons/                   # JSON data files
│   ├── OSX/                 # Pedestrian models data
│   └── 3D_Lanes/            # Lane data
├── input/                   # Input videos
├── output/                  # Output visualizations
├── blender_visualizer.py    # Blender visualization class
├── assemble_2d_json.py      # Data assembly script
├── create3D_json.py         # 3D conversion script
├── multi_frame_visualizer.py # Multiple frame visualization
└── single_frame_visualizer.py # Single frame visualization
```

## Usage

### 1. Data Assembly

First, combine all detection outputs into a unified 2D JSON:

```bash
python assemble_2d_json.py --scene_number <scene_number> --output_dir output/
```

This will create a unified 2D JSON file at `output/unified_2D_s<scene_number>.json`.

### 2. 3D Conversion

Next, convert the 2D data to 3D using depth estimation:

```bash
python create3D_json.py --scene_number <scene_number> --json_path output/unified_2D_s<scene_number>.json --output_dir output/
```

This will create a 3D JSON file at `output/3d_unified_s<scene_number>.json`.

### 3. Visualization

#### Single Frame Visualization

To visualize a single frame:

```bash
blender -b -P single_frame_visualizer.py -- output/3d_unified_s<scene_number>.json <frame_index> --output_dir output/visualization/ --assets_path P3Data/Assets/ --osx_path jsons/OSX/
```

Add the `--gui` flag to keep the Blender GUI open for inspection.

#### Multiple Frame Visualization

To visualize multiple frames or create a video:

```bash
blender -b -P multi_frame_visualizer.py -- output/3d_unified_s<scene_number>.json --output_dir output/visualization/ --assets_path P3Data/Assets/ --osx_path jsons/OSX/ --skip_frame <skip_factor>
```

Use `--skip_frame` to process every Nth frame (e.g., `--skip_frame 5` to process every 5th frame).

## Visualization Features

The visualization includes several key features:

1. **Lane Visualization**: Detects and displays different types of lane markings
2. **Vehicle State**: Shows vehicle motion state (moving/stationary) with indicators
3. **Traffic Lights**: Displays traffic light states and directional arrows
4. **Pedestrians**: Shows pedestrians with 3D models
5. **Road Signs**: Displays road signs like stop signs and speed limits
6. **Third-Person View**: Provides a clear perspective of the scene

## Components

### assemble_2d_json.py

Combines multiple detection outputs including:
- Detic10 object detection
- YOLOv3 3D car pose estimation
- Traffic light state detection
- Speed limit sign detection
- Car motion and light state detection
- Lane detection

### create3D_json.py

Converts 2D detections to 3D space:
- Uses Depth Anything V2 for monocular depth estimation
- Calculates 3D world coordinates for all objects
- Processes lane points with ground plane constraints
- Handles pedestrian data from OSX files

### blender_visualizer.py

Core visualization class for Blender:
- Manages 3D assets and scene creation
- Handles object placement and orientation
- Creates realistic materials and lighting
- Renders the scene

### multi_frame_visualizer.py & single_frame_visualizer.py

Scripts for visualization:
- Process unified JSON data
- Create and manage Blender scenes
- Handle batch rendering for videos
- Provide options for inspection and debugging

## Notes

- The system requires proper calibration of the camera intrinsics to accurately place objects in 3D space.
- Depth estimation is handled by Depth Anything V2, a state-of-the-art monocular depth estimation model.
- Pedestrian models are sourced from OSX data files and properly positioned in the scene.
- The system can be extended to include additional object types and behaviors.

## Credits

This project uses:
- Depth Anything V2 for depth estimation
- Blender for 3D visualization
- Various object detection models for perception