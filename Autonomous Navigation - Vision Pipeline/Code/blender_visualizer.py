import bpy
import os
import sys
import numpy as np
import math
from mathutils import Matrix, Vector

class BlenderVisualizer:
    """
    A utility class for visualizing 3D scenes in Blender with focus on
    autonomous driving visualization.
    """
    
    def __init__(self, assets_path, osx_path = None, scene_number = None, config=None):
        """
        Initialize the BlenderVisualizer with asset paths and configurations.
        
        Args:
            assets_path (str): Path to the directory containing 3D assets
            config (dict, optional): Configuration parameters for the visualizer
        """
        # Set default configuration
        self.config = {
            "render_width": 1920,
            "render_height": 1080,
            "camera_height": 1.5,
            "camera_K": np.array([
                [1594.65742442439, 0.0, 655.296105237930],
                [0.0, 1607.69417976648, 414.362712335490],
                [0.0, 0.0, 1.0]
            ])
        }
        self.scene_number = scene_number
        print("OSX_PATH VIZ: ", osx_path, "Scene Number: ", scene_number)

        self.osx_path= os.path.join(osx_path, "scene"+str(scene_number)) if osx_path and scene_number else None
        print("Final OSX path: ", self.osx_path)
        # Update with custom config if provided
        if config:
            self.config.update(config)
        
        # Set asset paths
        self.assets_path = assets_path
        self.vehicles_path = os.path.join(assets_path, "Vehicles")
        self.traffic_assets_path = os.path.join(assets_path)  # Parent directory for other assets
        
        # Define camera positions
        self.first_person_camera_location = (0, 0, self.config["camera_height"]) 
        self.first_person_camera_rotation = (1.57, 0, 0)  # Looking forward (90 degrees in radians)
        
        self.third_person_camera_location = (-6.0, 0, 2.25)  # Behind and above
        self.third_person_camera_rotation = (math.radians(80), 0, math.radians(-90))  # Angled view
        
        # Objects that should be excluded when loading from blend files
        self.excluded_objects = ['Camera', 'Sun', 'Light', 'Cube']
        self.main_car_hieght = 2.0
        
        # Class to model mapping
        self.class_to_model = {
            # Vehicles
            "car": "car",
            "suv": "jeep_3_",
            "pickup_truck": "pickuptruck",
            "truck": "truck",
            "motorcycle": "b_wheel",
            "bicycle": "roadbike 2.0.1",
            
            # Traffic elements
            "traffic_light": "traffic_signal1",
            "green_traffic_light": "greenlightdisk",
            "red_traffic_light": "redlightdisk",
            "yellow_traffic_light": "yellowlightdisk",
            "stop_sign": "stopsign_geo",
            "speed_limit": "sign_25mph_sign_25mph",
            
            # Other objects
            "dumpster": "bin_mesh.072",
            "cone": "absperrhut",
            "pedestrian": "basemesh_man_simple"
        }
        
        # Add model parameters for scale and rotation
        # These values will be used when adding objects to the scene
        self.model_params = {
            # Vehicles - add values as you test them
            "car": {
                "scale": (0.014, 0.012, 0.021),
                "rotation_offset": (0, 0, math.radians(90)),
                "arrow_pos": (0,0,75.0),
                "arrow_size": 50.0,
                "arrow_thick": 2.0
            },
            "sedan": {
                "scale": (0.014, 0.012, 0.021),
                "rotation_offset": (0, 0, math.radians(180)),
                "arrow_pos": (0,0,75.0),
                "arrow_size": 50.0,
                "arrow_thick": 2.0
            },
            "suv": {
                "scale": (3.0, 3.5, 4.0),
                "rotation_offset": (0, 0, math.radians(-90)),
                "arrow_pos": (0,0,2.0),
                "arrow_size": 0.8,
                "arrow_thick": 0.1
            },
            "pickup_truck": {
                "scale": (1.912, 1.981, 0.569),
                "rotation_offset": (math.radians(90), 0, math.radians(180)),
                "arrow_pos": (0,2.0,0.0),
                "arrow_size": 1.8,
                "arrow_thick": 0.1
            },
            "truck": {
                "scale": (0.612, 0.681, 0.569),
                "rotation_offset": (math.radians(0), 0, math.radians(-90)),
                "arrow_pos": (0,0,3.0),
                "arrow_size": 1.8,
                "arrow_thick": 0.1
            },
            "motorcycle": {
                "scale": (0.01, 0.01, 0.01),
                "rotation_offset": (math.radians(90), 0, 0),
                "arrow_pos": (0,0,75.0),
                "arrow_size": 50.0,
                "arrow_thick": 2.0
            },
            "bicycle": {
                "scale": (0.01, 0.01, 0.01),
                "rotation_offset": (math.radians(90), 0, math.radians(-90)),
                "arrow_pos": (0,0,75.0),
                "arrow_size": 50.0,
                "arrow_thick": 2.0
            },
            
            # Traffic elements
            "traffic_light": {
                "scale": (0.056, 0.217, 0.163),
                "rotation_offset": (math.radians(90), 0, math.radians(180)),
                "arrow_pos": (0,0,75.0),
                "arrow_size": 0.5,
                "arrow_thick": 2.0
            },
            "stop_sign": {
                "scale": (0.983, 0.298, 0.270),
                "rotation_offset": (math.radians(90), 0, math.radians(180)),
                "arrow_pos": (0,0,75.0),
                "arrow_size": 50.0,
                "arrow_thick": 2.0
            },
            "speed_limit": {
                "scale": (0.983, 0.298, 0.270),
                "rotation_offset": (0, 0, math.radians(-90)),
                "arrow_pos": (0,0,75.0),
                "arrow_size": 50.0,
                "arrow_thick": 2.0
            },
            
            # Other objects
            "pedestrian": {
                "scale": (0.347, 0.412, 0.401),
                "rotation_offset": (math.radians(-90), 0, math.radians(-90)),
                "location_offset": (-12.0, 1.5, 0.35), #(-12.0, -1.5, 0.35), #(-17.7, 0.0, 0.35),
                "arrow_pos": (0,0,75.0),
                "arrow_size": 50.0,
                "arrow_thick": 2.0
            },
            "cone": {
                "scale": (0.01, 0.01, 0.01),
                "rotation_offset": (math.radians(90), 0, 0),
                "arrow_pos": (0,0,75.0),
                "arrow_size": 50.0,
                "arrow_thick": 2.0
            },
            "dumpster": {
                "scale": (0.01, 0.01, 0.01),
                "rotation_offset": (math.radians(90), 0, math.radians(-90)),
                "arrow_pos": (0,0,75.0),
                "arrow_size": 50.0,
                "arrow_thick": 2.0
            },
            
            # Default values for untested models
            "default": {
                "scale": (0.01, 0.01, 0.01),
                "rotation_offset": (0, 0, 0),
                "arrow_pos": (0,0,75.0),
                "arrow_size": 50.0,
                "arrow_thick": 2.0
            }
        }
        
        # Vehicle light positions based on vehicle type
        self.vehicle_light_offsets = {
            "car": {
                "brake": {
                    "brake_left": (-35, 110, 40),
                    "brake_right": (35, 110, 40)
                },
                "size": (10, 5, 5),
                "indicator": {
                    "right": (-35, 110, 35),
                    "left": (35, 110, 35)
                }
            },
            "sedan": {
                "brake": {
                    "brake_left": (-35, 110, 40),
                    "brake_right": (35, 110, 40)
                },
                "size": (10, 5, 5),
                "indicator": {
                    "right": (-35, 110, 35),
                    "left": (35, 110, 35)
                }
            },
            "suv": {
                "brake": {
                    "brake_left": (-0.62, -2.3, 1.1),
                    "brake_right": (0.62, -2.3, 1.1)
                },
                "size": (0.13, 0.2, 0.15),
                "indicator": {
                    "right": (0.62, -2.3, 0.9),
                    "left": (-0.62, -2.3, 0.9)
                }
            },
            "pickup_truck": {
                "brake": {
                    "brake_left": (4.6, 0.35, 1.4),
                    "brake_right": (4.6, 0.35, -1.4)
                },
                "size": (0.13, 0.2, 0.15),
                "indicator": {
                    "right": (4.6, 0.15, -1.4),
                    "left": (4.6, 0.15, 1.4)
                }
            },
            "truck": {
                "brake": {
                    "brake_left": (-0.65, -3.0, 0.7),
                    "brake_right": (0.65, -3.0, 0.7)
                },
                "size": (0.13, 0.2, 0.15),
                "indicator": {
                    "right": (0.8, -3.0, 0.7),
                    "left": (-0.8, -3.0, 0.7)
                }
            }
        }
        
        # Clear any existing scene
        self.clear_scene()
        
        # Setup initial scene elements
        self.setup_camera()
        self.setup_lighting()
        
        # Load available assets
        self.available_objects = self.load_assets()
        print("===========Loaded Objects:===================")
        # for i, obj in enumerate(self.available_objects):
        #     print(f"[{i}] Obj: {obj.name}")
        
        # print("=="*20)
    
    def clear_scene(self):
        """
        Clear all objects from the Blender scene.
        """
        bpy.ops.object.select_all(action='SELECT')
        bpy.ops.object.delete()
    
    def setup_environment_image(self, image_path, distance=20, height=10, width=40, curvature=0.2, brightness=1.0):
        """
        Set up a curved backdrop with an image to serve as background.
        Camera is assumed to be facing positive X direction.
        
        Parameters:
            image_path (str): Path to the background image
            distance (float): Distance behind the origin
            height (float): Height of the backdrop
            width (float): Width of the backdrop
            curvature (float): Controls how curved the backdrop is (0-1)
            brightness (float): Controls the image brightness/intensity (1.0 is normal)
        """
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Background image not found: {image_path}")
        
        # Create a curved plane for the backdrop
        bpy.ops.mesh.primitive_grid_add(
            x_subdivisions=32,
            y_subdivisions=16,
            size=1,
            # Position the backdrop in front of the camera facing positive X
            location=(distance, 0, 1.0)#height/2)
        )
        backdrop = bpy.context.object
        backdrop.name = "Background_Backdrop"
        
        # Scale the grid to desired dimensions
        # backdrop.scale = (1, width, height)
        backdrop.scale =(width, height,1)
        
        # Apply the scale
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        
        # Add curvature to the bottom part (bend into a curve)
        bpy.ops.object.modifier_add(type='SIMPLE_DEFORM')
        bend_mod = backdrop.modifiers["SimpleDeform"]
        bend_mod.deform_method = 'BEND'
        bend_mod.deform_axis = 'Y'  # Changed to Y axis for X-facing camera
        bend_mod.angle = curvature * 3.14159  # Convert to radians
        
        # Apply the modifier
        bpy.ops.object.modifier_apply(modifier=bend_mod.name)
        
        # Rotate to face the camera (for X-facing camera)
        backdrop.rotation_euler = (math.radians(90), 0, math.radians(90))
        
        # Create material with image texture
        mat = bpy.data.materials.new(name="Background_Material")
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        
        # Clear default nodes
        for node in nodes:
            nodes.remove(node)
        
        # Create texture node
        tex_node = nodes.new('ShaderNodeTexImage')
        try:
            tex_node.image = bpy.data.images.load(image_path)
            # Set image color space to ensure correct color representation
            tex_node.image.colorspace_settings.name = 'sRGB'
        except Exception as e:
            print(f"Error loading image: {str(e)}")
            raise
        
        # Create emission shader instead of principled BSDF for more vibrant colors
        emission_node = nodes.new('ShaderNodeEmission')
        emission_node.inputs['Strength'].default_value = brightness * 3.0  # Increase emission strength
        
        # Create output node
        output_node = nodes.new('ShaderNodeOutputMaterial')
        
        # Add a color correction node
        color_node = nodes.new('ShaderNodeBrightContrast')
        color_node.inputs['Bright'].default_value = 0.3 #0.2  # Slightly brighter
        color_node.inputs['Contrast'].default_value = 0.65  # More contrast
        
        # Add a saturation node (RGB Curves can control saturation)
        rgb_node = nodes.new('ShaderNodeRGBCurve')
        # Increase saturation by lifting the curves
        curve_mapping = rgb_node.mapping.curves[3]  # The combined RGB curve
        for point in curve_mapping.points:
            # Lift the middle values to increase saturation
            if 0.2 < point.location[0] < 0.8:
                point.location[1] *= 1.2
        
        # Position nodes
        tex_node.location = (-600, 0)
        color_node.location = (-400, 0)
        rgb_node.location = (-200, 0)
        emission_node.location = (0, 0)
        output_node.location = (200, 0)
        
        # Connect nodes in a chain for better image processing
        links.new(tex_node.outputs['Color'], color_node.inputs['Color'])
        links.new(color_node.outputs['Color'], rgb_node.inputs['Color'])
        links.new(rgb_node.outputs['Color'], emission_node.inputs['Color'])
        links.new(emission_node.outputs['Emission'], output_node.inputs['Surface'])
        
        # Assign material to backdrop
        backdrop.data.materials.append(mat)
        
        # Set material settings to make it more visible
        mat.blend_method = 'OPAQUE'  # Ensure no transparency
        
        # Make sure the backdrop is visible to the camera but doesn't affect other objects
        # backdrop.cycles_visibility.shadow = False  # Don't cast shadows
        # backdrop.cycles_visibility.diffuse = False  # Don't affect diffuse lighting
        # backdrop.cycles_visibility.glossy = False  # Don't appear in reflections
        backdrop.visible_camera = True
        backdrop.visible_diffuse = False
        backdrop.visible_glossy = False
        backdrop.visible_volume_scatter = False
        backdrop.visible_shadow = False
        
        # Set backdrop to not be affected by scene lighting
        mat.use_backface_culling = False  # Show from both sides
        
        return backdrop
    
    def setup_camera(self, mode="first_person", main_car=None):
        """
        Set up a camera in the scene with the specified mode and with proper intrinsic parameters.
        
        Args:
            mode (str): Camera mode ("first_person" or "third_person")
            main_car (bpy.types.Object, optional): The main car object to position camera relative to
            
        Returns:
            bpy.types.Object: The created camera object
        """
        # Get car position if provided
        car_location = (0, 0, 0)
        car_rotation = (0, 0, 0)
        if main_car:
            car_location = main_car.location
            car_rotation = main_car.rotation_euler
        
        # Create camera
        bpy.ops.object.camera_add(enter_editmode=False, align='VIEW', location=(0, 0, 0))
        self.camera = bpy.context.object
        
        if mode == "first_person":
            # First person view - position at car's driver position
            self.camera.name = "Camera_First_Person"
            
            # Position camera at driver's position
            self.camera.location = (
                car_location[0],  # Same X
                car_location[1],  # Same Y
                car_location[2] + self.config["camera_height"]  # Higher Z
            )
            
            # Orient camera to look forward
            self.camera.rotation_euler = self.first_person_camera_rotation
        else:  # third_person
            # Third person view - position behind and above the car
            self.camera.name = "Camera_Third_Person"
            thx = self.third_person_camera_location[0]
            thy = self.third_person_camera_location[1]
            thz = self.third_person_camera_location[2]
            
            # Position camera behind and above the car
            self.camera.location = (
                car_location[0] + thx,  # Same X
                car_location[1] + thy,  # Behind car
                car_location[2] + thz  # Above car
            )
            
            # Orient camera to look at the car
            self.camera.rotation_euler = self.third_person_camera_rotation
        
        # Set as active camera
        bpy.context.scene.camera = self.camera
        
        # Configure render settings
        bpy.context.scene.render.resolution_x = self.config["render_width"]
        bpy.context.scene.render.resolution_y = self.config["render_height"]
        
        # Now set up the intrinsic parameters
        camera_data = self.camera.data
        
        # Get intrinsic matrix from config
        K = self.config["camera_K"]
        fx = K[0, 0]
        fy = K[1, 1]
        cx = K[0, 2]
        cy = K[1, 2]
        
        # Calculate image dimensions from principal point
        width_px = int(cx * 2)  # Approximate width
        height_px = int(cy * 2)  # Approximate height
        
        # Update render resolution if needed
        if width_px > 0 and height_px > 0:
            bpy.context.scene.render.resolution_x = width_px
            bpy.context.scene.render.resolution_y = height_px
        
        # Set sensor fit
        camera_data.sensor_fit = 'HORIZONTAL'
        
        # Set sensor width (standard full frame is 36mm)
        sensor_width = 36.0
        camera_data.sensor_width = sensor_width
        
        # Calculate focal length in mm
        # fx = (focal_length_mm * width_px) / sensor_width_mm
        focal_length_mm = (fx * sensor_width) / width_px
        camera_data.lens = focal_length_mm
        
        # Set pixel aspect ratio
        pixel_aspect_x = 1.0
        pixel_aspect_y = fy / fx
        bpy.context.scene.render.pixel_aspect_x = pixel_aspect_x
        bpy.context.scene.render.pixel_aspect_y = pixel_aspect_y
        
        # Set shift parameters to adjust for principal point
        # These are normalized in range [-1, 1]
        camera_data.shift_x = (width_px/2 - cx) / width_px
        camera_data.shift_y = (cy - height_px/2) / width_px
        
        print(f"Camera configured with focal length: {camera_data.lens}mm")
        print(f"Resolution: {bpy.context.scene.render.resolution_x}x{bpy.context.scene.render.resolution_y}")
        print(f"Principal point: ({cx}, {cy})")
        print(f"Shift X: {camera_data.shift_x}, Shift Y: {camera_data.shift_y}")
        
        return self.camera
    
    def setup_lighting(self):
        """
        Set up lighting for the scene (sun light for outdoor scenes).
        
        Returns:
            bpy.types.Object: The created light object
        """
        bpy.ops.object.light_add(type='SUN', location=(0, 0, 10))
        self.light = bpy.context.object
        self.light.name = "Sun"
        self.light.data.energy = 20.0  # Adjust brightness
        self.light.data.use_shadow = True
        
        return self.light
    
    def load_assets(self):
        """
        Load all available 3D assets from the specified directories.
        
        Returns:
            list: List of loaded Blender objects
        """
        objects = []

        
        # Helper function to load objects from a blend file
        def load_from_blend(file_path):
            local_objects = []
            try:
                with bpy.data.libraries.load(file_path) as (data_from, data_to):
                    data_to.objects = [obj for obj in data_from.objects 
                                     if obj not in self.excluded_objects]
                local_objects.extend(data_to.objects)
                return local_objects
            except Exception as e:
                print(f"Error loading {file_path}: {str(e)}")
                return []
        
        # Load vehicle assets
        print("Loading vehicle assets...")
        if os.path.exists(self.vehicles_path):
            print("FOund vehicle path: ", self.vehicles_path)
            for filename in os.listdir(self.vehicles_path):
                # print("Going to Check Vehicle: ", filename)
                if filename.endswith(".blend") and (not filename.endswith(".blend1")) and (not os.path.isdir(os.path.join(self.vehicles_path, filename))):
                    print("Adding this file: ", filename)
                    vehicle_path = os.path.join(self.vehicles_path, filename)
                    objects.extend(load_from_blend(vehicle_path))
        
        # Load other assets directly from parent directory
        for filename in os.listdir(self.assets_path):
            # print("Going to Check Load: ", filename)
            if filename.endswith(".blend") and (not filename.endswith(".blend1")) and (not os.path.isdir(os.path.join(self.assets_path, filename))):
                print("Loading...: ", filename)
                asset_path = os.path.join(self.assets_path, filename)
                objects.extend(load_from_blend(asset_path))
        
        return objects
    
    def create_road_surface(self, size=100, texture=None):
        """
        Create a road surface plane in the scene.
        
        Args:
            size (float): Size of the road plane
            texture (str, optional): Path to a texture image
            
        Returns:
            bpy.types.Object: The created road surface object
        """
        bpy.ops.mesh.primitive_plane_add(size=size, enter_editmode=False, 
                                        align='WORLD', location=(0, 0, 0))
        road_surface = bpy.context.object
        road_surface.name = "Road_Surface"
        
        # Create and assign material to road surface
        road_material = bpy.data.materials.new(name="Road_Material")
        road_material.diffuse_color = (0,0,0,1) #(0.1, 0.1, 0.1, 1)  # Dark gray color
        road_surface.data.materials.append(road_material)
        
        # Apply texture if provided
        if texture and os.path.exists(texture):
            self._apply_texture_to_material(road_material, texture)
        
        return road_surface
    
    def _apply_texture_to_material(self, material, texture_path):
        """
        Apply a texture to a material.
        
        Args:
            material (bpy.types.Material): The material to apply texture to
            texture_path (str): Path to the texture image
        """
        material.use_nodes = True
        nodes = material.node_tree.nodes
        links = material.node_tree.links
        
        # Clear existing nodes
        for node in nodes:
            nodes.remove(node)
        
        # Create texture node
        tex_node = nodes.new('ShaderNodeTexImage')
        tex_node.image = bpy.data.images.load(texture_path)
        
        # Create shader node
        bsdf_node = nodes.new('ShaderNodeBsdfPrincipled')
        
        # Create output node
        output_node = nodes.new('ShaderNodeOutputMaterial')
        
        # Link nodes
        links.new(tex_node.outputs['Color'], bsdf_node.inputs['Base Color'])
        links.new(bsdf_node.outputs['BSDF'], output_node.inputs['Surface'])
    
    def create_bezier_curve_from_points(self, points, name="Bezier_Curve"):
        """
        Create a Bezier curve from a list of 3D points.
        
        Args:
            points (list): List of 3D points [(x, y, z), ...]
            name (str): Name for the curve object
            
        Returns:
            bpy.types.Object: The created curve object
        """
        curve_data = bpy.data.curves.new(name=name, type='CURVE')
        curve_data.dimensions = '3D'
        
        polyline = curve_data.splines.new('BEZIER')
        polyline.bezier_points.add(len(points) - 1)
        
        for i, (x, y, z) in enumerate(points):
            # Place points in Blender coordinate system
            # Note: y and z might need to be swapped depending on your coordinate system
            polyline.bezier_points[i].co = (z, -1.1*x, 0)  # Setting to ground level
            polyline.bezier_points[i].handle_left = (z, -1.1*x, 0)
            polyline.bezier_points[i].handle_right = (z, -1.1*x, 0)
        
        curve_object = bpy.data.objects.new(name=name, object_data=curve_data)
        bpy.context.collection.objects.link(curve_object)
        
        return curve_object
    
    def create_lane_markings(self, curve_object, lane_type="dashed", 
                           lane_width=0.15, lane_length=1, gap_length=1, color=(1, 1, 1, 1)):
        """
        Create lane markings along a curve.
        
        Args:
            curve_object (bpy.types.Object): Curve to follow
            lane_type (str): Type of lane marking ("solid" or "dashed")
            lane_width (float): Width of lane marking
            lane_length (float): Length of each lane segment
            gap_length (float): Gap between lane segments
            color (tuple): RGBA color for lane markings
            
        Returns:
            bpy.types.Object: The created lane marking object
        """
        # Create base cube for lane marking
        bpy.ops.mesh.primitive_cube_add(enter_editmode=False, align='WORLD', 
                                      location=(0, 0, 0), scale=(1, 1, 1))
        lane_marking = bpy.context.object
        lane_marking.name = f"Lane_Marking_{lane_type}"
        
        # Scale to appropriate dimensions
        lane_marking.scale[0] = lane_length
        lane_marking.scale[1] = lane_width
        lane_marking.scale[2] = 0.05
        
        # Create material for lane marking
        lane_material = bpy.data.materials.new(name=f"Lane_Material_{lane_type}")
        
        if "yellow" in lane_type.lower():
            lane_material.diffuse_color = (1, 0.8, 0, 1)  # Yellow
        else:
            lane_material.diffuse_color = color  # Usually white
            
        lane_marking.data.materials.append(lane_material)
        
        # Add array modifier for repeated segments
        array_mod = lane_marking.modifiers.new(name="Array", type='ARRAY')
        
        if "solid" in lane_type.lower():
            # For solid lines, make one long continuous line
            array_mod.fit_type = 'FIT_CURVE'
            array_mod.curve = curve_object
            array_mod.use_constant_offset = True
            array_mod.constant_offset_displace[0] = 0.01  # Minimal gap
        else:
            # For dashed lines, add appropriate spacing
            array_mod.fit_type = 'FIT_CURVE'
            array_mod.curve = curve_object
            array_mod.use_constant_offset = True
            array_mod.constant_offset_displace[0] = lane_length + gap_length
        
        # Add curve modifier to follow the lane curve
        curve_mod = lane_marking.modifiers.new(name="Curve", type='CURVE')
        curve_mod.object = curve_object
        curve_mod.deform_axis = 'POS_X'
        
        return lane_marking
    
    def create_lane_markings_by_curve_length(self, curve_object, lane_width=4, lane_length=10, gap_length=1, num_lanes=10, color="white"):
        """
        Create lane markings by curve length.
        
        Args:
            curve_object (bpy.types.Object): Curve to follow
            lane_width (float): Width of lane marking
            lane_length (float): Length of each lane segment
            gap_length (float): Gap between lane segments
            num_lanes (int): Number of lanes
            color (str): Color of lane markings
            
        Returns:
            bpy.types.Object: The created lane marking object
        """
        bpy.ops.mesh.primitive_cube_add(enter_editmode=False, align='WORLD', location=(0, 0, 0), scale=(1, 1, 1))
        bpy.context.object.scale[1] = 0.1 * lane_width
        bpy.context.object.scale[0] = 0.1* lane_length
        bpy.context.object.scale[2] = 0.05
        
        # Create yellow or white material
        color_material = bpy.data.materials.new(name=color+"_Lane_Material")
        if(color.lower() == "yellow"):
            color_material.diffuse_color = (1, 0.8, 0, 1)  # Yellow color (RGBA)
        else:
            color_material.diffuse_color = (1, 1, 1, 1) # White color (RGBA)
        
        # Assign material to lane marking
        bpy.context.object.data.materials.append(color_material)
        
        # Add modifier 
        bpy.ops.object.modifier_add(type='ARRAY')
        # Length of the lane markings array should be the length of the curve object
        bpy.context.object.modifiers["Array"].fit_type = 'FIT_CURVE'
        bpy.context.object.modifiers["Array"].curve = curve_object
        
        # Position lane markings along the curve object
        bpy.context.object.modifiers["Array"].use_constant_offset = True
        bpy.context.object.modifiers["Array"].constant_offset_displace[0] = gap_length
        bpy.ops.object.modifier_add(type='CURVE')
        bpy.context.object.modifiers["Curve"].object = curve_object
        
        # Currently deforming along Position X as it is the current fit 
        bpy.context.object.modifiers["Curve"].deform_axis = 'POS_X'
        
        return bpy.context.object
    
    def create_emission_material(self, name, color, strength=5.0):
        """
        Create an emission material for lights.
        
        Args:
            name (str): Name of the material
            color (tuple): RGBA color
            strength (float): Emission strength
            
        Returns:
            bpy.types.Material: The created material
        """
        material = bpy.data.materials.new(name=name)
        material.use_nodes = True
        nodes = material.node_tree.nodes
        links = material.node_tree.links
        
        # Clear existing nodes
        for node in nodes:
            nodes.remove(node)
        
        # Create emission node
        emission_node = nodes.new('ShaderNodeEmission')
        emission_node.inputs['Color'].default_value = color
        emission_node.inputs['Strength'].default_value = strength
        # Create output node
        output_node = nodes.new('ShaderNodeOutputMaterial')
        
        # Link nodes
        links.new(emission_node.outputs['Emission'], output_node.inputs['Surface'])
        
        return material
    
    def add_brake_light(self, parent_obj, position, size=(10, 5, 5), name="brake_light"):
        """
        Add a brake light to a vehicle.
        
        Args:
            parent_obj (bpy.types.Object): Parent vehicle object
            position (tuple): Local position for the light
            size (tuple): Size of the light
            name (str): Name of the light
            
        Returns:
            bpy.types.Object: The created light object
        """
        print(f"GOing to add brake light  at {position}, size: {size}, name: {parent_obj.name}")
        bpy.ops.mesh.primitive_cube_add(size=1, enter_editmode=False, align='WORLD', location=(0, 0, 0))
        light_obj = bpy.context.object
        light_obj.name = name
        light_obj.scale = size
        
        # Parent to the vehicle
        light_obj.parent = parent_obj
        
        # Set local position
        light_obj.location = position
        
        # Create emission material
        mat = self.create_emission_material(f"{name}_material", (1.0, 0.0, 0.0, 1.0), 10.0)  # Red
        light_obj.data.materials.append(mat)
        
        return light_obj
    
    def add_indicator_light(self, parent_obj, position, size=(10, 5, 5), name="indicator_light"):
        """
        Add an indicator light to a vehicle.
        
        Args:
            parent_obj (bpy.types.Object): Parent vehicle object
            position (tuple): Local position for the light
            size (tuple): Size of the light
            name (str): Name of the light
            
        Returns:
            bpy.types.Object: The created light object
        """
        bpy.ops.mesh.primitive_cube_add(size=1, enter_editmode=False, align='WORLD', location=(0, 0, 0))
        light_obj = bpy.context.object
        light_obj.name = name
        light_obj.scale = size
        
        # Parent to the vehicle
        light_obj.parent = parent_obj
        
        # Set local position
        light_obj.location = position
        
        # Create emission material
        mat = self.create_emission_material(f"{name}_material", (1.0, 0.6, 0.0, 1.0), 10.0)  # Orange
        light_obj.data.materials.append(mat)
        
        return light_obj
    
    
    def add_arrow_indicator(self, parent_obj, direction="up", color=(0.0, 1.0, 0.0, 1.0), scale=0.3, thickness=2.0,position=(0, 0, 0)):
        """
        Add an arrow indicator for traffic lights or vehicles.
        
        Args:
            parent_obj (bpy.types.Object): Parent object
            direction (str): Direction the arrow points (up, down, left, right, forward, backward)
            color (tuple): RGBA color of the arrow
            scale (float): Size of the arrow
            position (tuple): Local position for the arrow
            
        Returns:
            bpy.types.Object: The created arrow object
        """
        print(f"Adding arrow with Parent: {parent_obj.name}, Direction: {direction}, Position: {position}")
        # Create arrow mesh
        arrow_name = f"{parent_obj.name}_arrow"
        mesh = bpy.data.meshes.new(f"{arrow_name}_mesh")
        arrow = bpy.data.objects.new(arrow_name, mesh)
        bpy.context.collection.objects.link(arrow)
        
        # Parent to vehicle or traffic light
        arrow.parent = parent_obj
        arrow.location = position
        
        # Define arrow shape
        shaft_length = 0.3 * scale
        shaft_width = 0.05 * scale
        head_length = 0.2 * scale
        head_width = 0.15 * scale
        rotation=(0, 0, math.radians(180))
        # Define vertices and faces based on direction
        if direction == "up" or direction == "down":
            verts = [
                # Shaft rectangle
                (-shaft_width, -shaft_length, 0),
                (shaft_width, -shaft_length, 0),
                (shaft_width, 0, 0),
                (-shaft_width, 0, 0),
                
                # Arrowhead triangle
                (-head_width, 0, 0),
                (head_width, 0, 0),
                (0, head_length, 0),
            ]
            rotation=(0, math.radians(90), math.radians(180))
            if direction == "up":
                rotation=(0, math.radians(90), math.radians(0))
        elif direction == "right" or direction == "left":
            verts = [
                # Shaft rectangle
                (-shaft_width, 0, -shaft_length),
                (shaft_width, 0, -shaft_length),
                (shaft_width, 0, 0),
                (-shaft_width, 0, 0),
                
                # Arrowhead triangle
                (-head_width, 0, 0),
                (head_width, 0, 0),
                (0, 0, head_length),
            ]
            rotation=(0, 0, math.radians(90))
            if direction == "right":
                rotation=(0, math.radians(180),math.radians(90))
        elif direction == "forward" or direction == "backward":
            verts = [
                # Shaft rectangle
                (-shaft_width, -shaft_length, 0),
                (shaft_width, -shaft_length, 0),
                (shaft_width, 0, 0),
                (-shaft_width, 0, 0),
                
                # Arrowhead triangle
                (-head_width, 0, 0),
                (head_width, 0, 0),
                (0, head_length, 0),
            ]
            rotation=(0, 0, math.radians(180))
            if direction == "backward":
                rotation=(0, 0, math.radians(0))
        else:  # Default to up
            verts = [
                # Shaft rectangle
                (-shaft_width, 0, -shaft_length),
                (shaft_width, 0, -shaft_length),
                (shaft_width, 0, 0),
                (-shaft_width, 0, 0),
                
                # Arrowhead triangle
                (-head_width, 0, 0),
                (head_width, 0, 0),
                (0, 0, head_length),
            ]
        faces = [
            (0, 1, 2, 3),  # Shaft
            (4, 5, 6),     # Head
        ]
        
        # Create mesh from vertices and faces
        # print("Creating mesh from vertices and faces", verts, faces)
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        
        arrow.rotation_euler = rotation
        solidify = arrow.modifiers.new(name="Solidify", type='SOLIDIFY')
        solidify.thickness = thickness
        # Apply emission material
        mat = self.create_emission_material(f"{arrow_name}_material", color, 1.0)
        arrow.data.materials.append(mat)
        
        return arrow
    
    def create_colored_material(self, name, color, metallic=0.0, roughness=0.5):
        """
        Create a standard colored material.
        
        Args:
            name (str): Name of the material
            color (tuple): RGBA color
            metallic (float): Metallic value (0.0-1.0)
            roughness (float): Roughness value (0.0-1.0)
            
        Returns:
            bpy.types.Material: The created material
        """
        material = bpy.data.materials.new(name=name)
        material.use_nodes = True
        
        bsdf = material.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
        
        return material
    
    def __get_class_model_params(self, object_type):
        """
        Get model parameters for a specific object type.
        
        Args:
            object_type (str): Type of object
            
        Returns:
            dict: Model parameters
        """
        object_type_lower = object_type.lower()
        # print("1. Object Type Lower: ", object_type_lower)
        
        # Map to broader categories
        if object_type_lower in ["car", "sedan", "hatchback"]:
            broader_type = "car"
        elif object_type_lower in ["pickup", "pickup_truck"]:
            broader_type = "pickup_truck"
        elif object_type_lower in ["person", "pedestrian", "human"]:
            broader_type = "pedestrian"
        elif object_type_lower in ["traffic_light", "Traffic Light"]:
            broader_type = "traffic_light"
        elif object_type_lower in ["stop_sign", "stop sign"]:
            broader_type = "stop_sign"
        elif object_type_lower in ["speed_limit", "speed limit"]:
            broader_type = "speed_limit"
        elif object_type_lower in ["traffic_cone", "Traffic Cone", "Cone", "cone"]:
            broader_type = "cone"
        elif object_type_lower in ["dustbin", "dumpster"]:
            broader_type = "dumpster"
        else:
            broader_type = object_type_lower

        # print(f"Model Param for [{object_type_lower}] Broader Type=>  {broader_type}") 

        model_params = self.model_params.get(broader_type, self.model_params["default"])
        return model_params

    def __get_class_model_obj(self, object_type):
        object_type_lower = object_type.lower()
        matching_objects = []
        
        if(object_type_lower in self.class_to_model):
            broader_type = self.class_to_model[object_type_lower]
        else:
            if object_type_lower in ["sedan", "hatchback"]:
                broader_type = self.class_to_model["car"]
            elif object_type_lower in ["suv"]:
                broader_type = "jeep_3_"
            elif object_type_lower in ["pickuptruck"]:
                broader_type = self.class_to_model["pickup_truck"]
            elif object_type_lower in ["person", "pedestrian", "human"]:
                broader_type = self.class_to_model["pedestrian"]
            elif object_type_lower in ["traffic_light", "traffic light"]:
                broader_type = self.class_to_model["traffic_light"]
            elif object_type_lower in ["stop_sign", "stop sign"]:
                broader_type = self.class_to_model["stop_sign"]
            elif object_type_lower in ["speed_limit", "speed limit"]:
                broader_type = self.class_to_model["speed_limit"]
            elif object_type_lower in ["traffic_cone", "Traffic Cone", "Cone", "cone"]:
                broader_type = self.class_to_model["cone"]
            elif object_type_lower in ["dustbin", "dumpster"]:
                broader_type = self.class_to_model["dumpster"]
            else:
                return matching_objects

        # print(f"For Obj {object_type_lower} FOund Blender: {broader_type}")
        # print("####################")
        for obj in self.available_objects:
            obj_name = obj.name.lower()
            # print("Object Name: ", obj_name, "Broader Type: ", broader_type)
            if broader_type in obj_name:
                matching_objects.append(obj)
                break
        # print("####################")
        return matching_objects

    def add_object(self, object_type, location, orientation=(0, 0, 0), scale=None, state=None):
        """
        Add an object to the scene with proper scale and orientation.
        
        Args:
            object_type (str): Type of object to add
            location (tuple): 3D coordinates (x, y, z)
            orientation (tuple): Rotation in Euler angles (in radians)
            scale (tuple, optional): Custom scale to override defaults
            state (str, optional): State of the object (e.g., "braking", "moving")
            
        Returns:
            bpy.types.Object: The added object
        """
        # Find appropriate model for object type
        object_type_lower = object_type.lower()
        model_params = self.__get_class_model_params(object_type) #self.model_params.get(broader_type, self.model_params["default"])
        # print("3. Model Params: ", model_params)
        
        # Find matching object in available objects
        matching_objects = self.__get_class_model_obj(object_type) #[]
        
        # If still no match, use default object (cube)
        if not matching_objects:
            bpy.ops.mesh.primitive_cube_add(enter_editmode=False, align='WORLD', 
                                         location=location)
            new_obj = bpy.context.object
            new_obj.name = f"Unknown_{object_type}"
            new_obj.rotation_euler = orientation
            
            # Use default scale if no custom scale provided
            if scale:
                new_obj.scale = scale
            print("NOt Found any matching object, using default cube")
            return new_obj
        
        # Use the first matching object
        template_obj = matching_objects[0]
        
        # Create a copy of the object
        new_obj = template_obj.copy()
        new_obj.data = template_obj.data.copy()
        
        # Set position
        new_obj.location = location
        
        # Apply rotation (add model's rotation offset to the requested orientation)
        rotation_offset = model_params["rotation_offset"]
        new_obj.rotation_euler = (
            orientation[0] + rotation_offset[0],
            orientation[1] + rotation_offset[1],
            orientation[2] + rotation_offset[2]
        )
        
        # Apply scale (use provided scale or default model scale)
        if scale:
            new_obj.scale = scale
        
        # Link object to scene
        bpy.context.collection.objects.link(new_obj)
        
        # Handle speed limit signs
        if object_type_lower == "speed_limit" and hasattr(state, 'isdigit') and state.isdigit():
            print("Found Speed Limit Sign with value: ", state)
            self.add_speed_limit_text(new_obj, state)
        
        return new_obj
    
    def add_speed_limit_text(self, sign_obj, value):
        """
        Add text to a speed limit sign.
        
        Args:
            sign_obj (bpy.types.Object): The speed limit sign object
            value (str): The speed limit value
            
        Returns:
            bpy.types.Object: The created text object
        """
        # Add text object
        bpy.ops.object.text_add(location=(0, 0, 0))
        text_obj = bpy.context.object
        text_obj.data.body = value
        
        # Parent to sign
        text_obj.parent = sign_obj
        
        # Position on sign
        text_obj.location = (-0.16, -0.05, 1.46)  # Slightly in front of sign
        
        # Rotate to face forward
        text_obj.rotation_euler = (math.radians(90), 0, 0)
        
        # Scale appropriately
        text_obj.scale = (0.33, 0.33, 0.33)
        
        # Create yellow material for text
        mat = self.create_emission_material("SpeedLimitText", (0.0, 0.0, 0.0, 1.0), 2.0)
        text_obj.data.materials.append(mat)
        
        return text_obj
    
    def add_vehicle(self, vehicle_type, location, orientation=(0, 0, 0), 
                  scale=None, motion_state=None, brake_state=None, indicator_state=None):
        """
        Add a vehicle to the scene with appropriate state visualization.
        
        Args:
            vehicle_type (str): Type of vehicle
            location (tuple): 3D coordinates (x, y, z)
            orientation (tuple): Rotation in Euler angles
            scale (tuple, optional): Scale factors (x, y, z), uses model defaults if None
            state (str, optional): State of the vehicle (e.g., "braking", "moving")
            
        Returns:
            bpy.types.Object: The added vehicle object
        """
        base_type = vehicle_type.lower()
        # print("Base Vehicle Type: ", base_type)
        if(base_type=="pickup_truck"):
            location_f = (location[0], location[1], location[2]+0.4)
        elif(base_type=="bicycle"):
            location_f = (location[0], location[1]-0.37, location[2]+0.1)#(location[0], location[1]-0.49, location[2]+0.13)
        else:
            location_f = location

        vehicle_obj = self.add_object(vehicle_type, location_f, orientation, scale)
        # print("Vehicle added: ", vehicle_type)
        if motion_state !=None and motion_state != "stationary":
            print("Going to add Motion MOving indicator: ", motion_state)
            # Add a green arrow on top of the vehicle
            arrow_position = self.model_params.get(base_type, {}).get("arrow_pos", (0,0,75.0))
            arrow_size = self.model_params.get(base_type, {}).get("arrow_size", 0.3)
            arrow_thick = self.model_params.get(base_type, {}).get("arrow_thick", 2.0)
            print(f"GOing to add Arrow indicator at {arrow_position}, size: {arrow_size}, thickness: {arrow_thick}")
            # Direction based on vehicle's orientation
            if(base_type == "car"):
                dir = "forward"
            elif(base_type == "suv"):
                dir = "backward"
            elif(base_type == "truck"):
                dir = "backward"
            elif(base_type == "pickup_truck"):
                dir = "right"
            else:
                dir = "forward"

            print(f"Going to add {dir} Arrow indicator")
            self.add_arrow_indicator(
                vehicle_obj,
                direction=dir,  # Always point in vehicle's forward direction
                color=(0.0, 1.0, 0.0, 1.0),  # Green for moving
                scale=arrow_size,
                thickness=arrow_thick,
                position=arrow_position
                # rotation=rotation  # No rotation needed
            )
        elif motion_state == "stationary":
            # Add a red X or block to indicate stationary
            # arrow_position = (0, 0, 5.0)  # Position above vehicle
            arrow_position = self.model_params.get(base_type, {}).get("arrow_pos", (0,0,75.0))
            
            # Create a small red cube to indicate stationary
            if(base_type == "car"):
                cube_size = 10.0
            else:
                cube_size = 0.2
            bpy.ops.mesh.primitive_cube_add(size=cube_size, enter_editmode=False, align='WORLD', location=(0, 0, 0))
            stop_indicator = bpy.context.object
            stop_indicator.name = f"{vehicle_obj.name}_stop_indicator"
            stop_indicator.parent = vehicle_obj
            stop_indicator.location = arrow_position
            
            # Create red material
            mat = self.create_emission_material(f"{stop_indicator.name}_material", (1.0, 0.0, 0.0, 1.0), 5.0)
            stop_indicator.data.materials.append(mat)
        
        # Add lights based on vehicle type and state
        if base_type in self.vehicle_light_offsets:
            offsets = self.vehicle_light_offsets[base_type]
            
            # Add brake lights if braking
            if brake_state == "braking" and "brake" in offsets:
                brake_offsets = offsets["brake"]
                size = offsets["size"]
                vehicle_dimensions = (1.0, 1.0, 1.0)  # Default dimensions
                
                for brake_name, rel_pos in brake_offsets.items():
                    # Scale position based on vehicle dimensions
                    pos = (
                        rel_pos[0],
                        rel_pos[1],
                        rel_pos[2],
                    )
                    self.add_brake_light(vehicle_obj, pos,size=size, name=f"{vehicle_obj.name}_{brake_name}")
            
            # Add indicator light (right side only)
            if "indicator" in offsets and indicator_state == "right":
                ind_offset = offsets["indicator"]["right"]
                size = offsets["size"]
                # Scale position based on vehicle dimensions
                pos = (
                    ind_offset[0] ,
                    ind_offset[1] ,
                    ind_offset[2] ,
                )
                self.add_indicator_light(vehicle_obj, pos,size=size, name=f"{vehicle_obj.name}_right_indicator")
            if "indicator" in offsets and indicator_state == "left":
                ind_offset = offsets["indicator"]["left"]
                size = offsets["size"]
                # Scale position based on vehicle dimensions
                pos = (
                    ind_offset[0], 
                    ind_offset[1], 
                    ind_offset[2],
                )
                self.add_indicator_light(vehicle_obj, pos, size=size,name=f"{vehicle_obj.name}_left_indicator")
        
        return vehicle_obj
    def add_pedestrian(self, id, obj_file=None, location=(0,0,0)):
        """
        Add a pedestrian to the scene using an OBJ file.
        
        Args:
            id (str): Identifier for the pedestrian object
            obj_file (str): Path to the OBJ file relative to osx_path
            
        Returns:
            bpy.types.Object: The added pedestrian object
        """
        if not obj_file or self.osx_path is None:
            print("OSX path or obj_file is missing.. NOT ADDING PEDESTRIAN")
            return None
        
        # Construct full path to OBJ file
        full_obj_path = os.path.join(self.osx_path, obj_file)
        print(f"Loading --<{id}>-- OBJ from: {full_obj_path}")
        
        if not os.path.exists(full_obj_path):
            print(f"Error: OBJ file does not exist at {full_obj_path}")
            return None
        
        print("OBJ FILE FOUND: ", full_obj_path)
        # Import OBJ file
        try:
            # bpy.ops.import_scene.obj(filepath=full_obj_path)
            bpy.ops.wm.obj_import(filepath=full_obj_path)
            
            # Find the imported objects
            imported = [o for o in bpy.context.selected_objects if o.type == 'MESH']
            
            if not imported:
                print(f"Error: No mesh objects imported from {full_obj_path}")
                return None
            
            # get model parameters
            model_params = self.__get_class_model_params("pedestrian")
            location_offset = model_params["location_offset"]
            final_location = (
                location[0] + location_offset[0],
                location[1] + location_offset[1],
                location[2] + location_offset[2]
            )
            rotation_offset = model_params["rotation_offset"]
            scale = model_params["scale"]
            # Get the main imported object
            pedestrian_obj = imported[0]
            
            # Set name
            pedestrian_obj.name = id
            
            # Set location
            pedestrian_obj.location = location_offset #final_location
            pedestrian_obj.rotation_euler = rotation_offset
            pedestrian_obj.scale = scale
            
            print(f"Successfully added pedestrian {pedestrian_obj.name} at {location}")
            return pedestrian_obj
            
        except Exception as e:
            print(f"Error importing pedestrian OBJ file: {str(e)}")
            return None
    
    def add_traffic_element(self, element_type, location, orientation=(0, 0, 0), scale=None, tl_state=None, arrow=None):
        """
        Add a traffic element (light, sign) to the scene with colored light disks.
        
        Args:
            element_type (str): Type of traffic element
            location (tuple): 3D coordinates (x, y, z)
            orientation (tuple): Rotation in Euler angles
            scale (tuple, optional): Scale factors (x, y, z)
            state (str, optional): State of the traffic light (red, yellow, green)
            
        Returns:
            bpy.types.Object: The created traffic element
        """
        # Step 1: Find and copy the traffic light base
        # if "light" in element_type.lower():
        traffic_light = None
        for obj in self.available_objects:
            if "traffic_signal" in obj.name.lower():
                traffic_light = obj.copy()
                if obj.data:
                    traffic_light.data = obj.data.copy()
                break
        
        if not traffic_light:
            print("No traffic light found")
            return None
        
        # Set transform properties
        model_param_name = "traffic_light"
        model_params = self.model_params.get(model_param_name, self.model_params["default"])
        traffic_light.location = location
        rotation_offset = model_params["rotation_offset"]
        traffic_light.rotation_euler = (
            orientation[0] + rotation_offset[0],
            orientation[1] + rotation_offset[1],
            orientation[2] + rotation_offset[2]
        )
        if scale:
            traffic_light.scale = scale
        else:
            # Get model parameters
            traffic_light.scale = model_params["scale"]  
        
        # Link to scene
        bpy.context.collection.objects.link(traffic_light)
        
        # Step 2: Find the disk objects for the lights
        red_disk = None
        yellow_disk = None
        green_disk = None
        
        for obj in self.available_objects:
            obj_name = obj.name.lower()
            if "redlightdisk" in obj_name:
                # Make a copy
                red_disk = obj.copy()
                if obj.data:
                    red_disk.data = obj.data.copy()
                    
                # Set its parent to the traffic light
                red_disk.parent = traffic_light
                
                # Position it at the top of the traffic light
                red_disk.location = (0.45, 2.8, -0.15)
                
                # Link to scene
                bpy.context.collection.objects.link(red_disk)
                
            elif "yellowlightdisk" in obj_name:
                # Make a copy
                yellow_disk = obj.copy()
                if obj.data:
                    yellow_disk.data = yellow_disk.data.copy()
                    
                # Set its parent to the traffic light
                yellow_disk.parent = traffic_light
                
                # Position it in the middle of the traffic light
                yellow_disk.location = (0.45, 1.7, -0.15)
                
                # Link to scene
                bpy.context.collection.objects.link(yellow_disk)
                
            elif "greenlightdisk" in obj_name:
                # Make a copy
                green_disk = obj.copy()
                if obj.data:
                    green_disk.data = green_disk.data.copy()
                    
                # Set its parent to the traffic light
                green_disk.parent = traffic_light
                
                # Position it at the bottom of the traffic light
                green_disk.location = (0.45, 0.6, -0.15)
                
                # Link to scene
                bpy.context.collection.objects.link(green_disk)
        
        # Set traffic light state materials
        def create_simple_material(obj, color, is_active):
            # Create new material
            mat_name = f"{obj.name}_material"
            material = bpy.data.materials.new(name=mat_name)
            
            # Make the inactive lights invisible
            if not is_active:
                # For inactive lights, make them black and non-emissive
                material.diffuse_color = (0.0, 0.0, 0.0, 1.0)
                material.roughness = 1.0
                material.metallic = 0.0
            else:
                # For active light, use the color and make it emissive
                material.diffuse_color = color
                material.use_nodes = True
                nodes = material.node_tree.nodes
                links = material.node_tree.links
                nodes.clear()
                
                # Create a simple emission shader
                emission = nodes.new('ShaderNodeEmission')
                emission.inputs['Color'].default_value = color
                emission.inputs['Strength'].default_value =0.5  #15.0
                
                output = nodes.new('ShaderNodeOutputMaterial')
                links.new(emission.outputs['Emission'], output.inputs['Surface'])
            
            # Assign material to object
            if obj.data.materials:
                obj.data.materials[0] = material
            else:
                obj.data.materials.append(material)
        
        # Set default state to green if not specified
        if tl_state==None:
            tl_state = "green"
        
        # Set all lights to inactive
        red_color = (1.0, 0.0, 0.0, 1.0)
        yellow_color = (1.0, 1.0, 0.0, 1.0)
        green_color = (0.0, 1.0, 0.0, 1.0)
        
        # Set all lights to inactive state (invisible)
        create_simple_material(red_disk, red_color, False)
        create_simple_material(yellow_disk, yellow_color, False)
        create_simple_material(green_disk, green_color, False)

        if tl_state.lower() == "red":
            create_simple_material(red_disk, red_color, True)
            print("Activated red light")
        elif tl_state.lower() == "yellow":
            create_simple_material(yellow_disk, yellow_color, True)
            print("Activated yellow light")
        elif tl_state.lower() == "green":
            create_simple_material(green_disk, green_color, True)
            print("Activated green light")
        
        # Check if the traffic light has an arrow
        has_arrow = False
        arrow_direction = "up"  # Default direction
        if arrow!=None:
            has_arrow = True
            arrow_direction = arrow.lower()
        # Add arrow if specified
        if has_arrow:
            if tl_state.lower() == "green":
                arrow_color = green_color
            elif tl_state.lower() == "yellow":
                arrow_color = yellow_color
            elif tl_state.lower() == "red":
                arrow_color = red_color
            else:
                arrow_color = green_color  # Default
            
            # Add arrow in front of traffic light
            arrow_position = (0, 4.4, -0.1)  # Positioned in front
            self.add_arrow_indicator(traffic_light, arrow_direction, arrow_color, 3.0, 0.05, arrow_position)
        
        return traffic_light
        
        # else:
        #     # For non-traffic light objects (e.g., stop signs)
        #     return self.add_object(element_type, location, orientation, scale, state)
    
    def render_frame(self, output_path, frame_name, quality="medium"):
        """
        Render the current scene to an image file.
        
        Args:
            output_path (str): Directory to save the rendered image
            frame_name (str): Filename for the rendered image
            quality (str): Render quality setting ("low", "medium", "high")
            
        Returns:
            str: Path to the rendered image
        """
        # Create output directory if it doesn't exist
        os.makedirs(output_path, exist_ok=True)
        
        # Set render path
        output_file = os.path.join(output_path, frame_name)
        bpy.context.scene.render.filepath = output_file
        
        # Configure render settings based on quality
        if quality == "low":
            bpy.context.scene.render.resolution_percentage = 50
            bpy.context.scene.eevee.taa_render_samples = 16
        elif quality == "high":
            bpy.context.scene.render.resolution_percentage = 100
            bpy.context.scene.eevee.taa_render_samples = 64
        else:  # medium
            bpy.context.scene.render.resolution_percentage = 100
            bpy.context.scene.eevee.taa_render_samples = 32
        
        # Render the scene
        bpy.ops.render.render(write_still=True)
        
        return output_file

    def cleanup(self):
        """
        Clean up resources and prepare for exit.
        """
        # Clear all objects
        self.clear_scene()
        
        # Purge unused data
        bpy.ops.outliner.orphans_purge(do_recursive=True)
        
        print("Scene cleanup complete.")
    
    def add_main_car(self, car_type="car", location=(0, 0, 0), orientation=(0, 0, 0), scale=None):
        """
        Add the main car (our vehicle) to the scene.
        
        Args:
            car_type (str): Type of car to use for the main vehicle
            location (tuple): 3D coordinates (x, y, z)
            orientation (tuple): Rotation in Euler angles
            scale (tuple, optional): Scale factors (x, y, z), uses model defaults if None
            
        Returns:
            bpy.types.Object: The added car object
        """
        print("Adding main car to scene...")
        
        # Get model parameters for this car type
        model_params = self.model_params.get(car_type.lower(), self.model_params.get("car", self.model_params["default"]))
        print("Main Car Model params: ", model_params)
        
        # Find matching car object
        matching_objects = []
        for obj in self.available_objects:
            obj_name = obj.name.lower()
            if car_type.lower() in obj_name or "car" in obj_name:
                matching_objects.append(obj)
        
        if not matching_objects:
            print("No suitable car model found for main car, using placeholder")
            bpy.ops.mesh.primitive_cube_add(location=location)
            main_car = bpy.context.object
            main_car.name = "Main_Car"
                
            main_car.rotation_euler = orientation
            return main_car
        
        # Use the first matching object
        template_obj = matching_objects[0]
        
        # Create a copy of the object
        main_car = template_obj.copy()
        main_car.data = template_obj.data.copy()
        main_car.name = "Main_Car"
        
        # Set position
        main_car.location = location
        
        # Apply rotation (consider rotation offset for correct orientation)
        rotation_offset = model_params["rotation_offset"]
        main_car.rotation_euler = (
            orientation[0] + rotation_offset[0],
            orientation[1] + rotation_offset[1],
            orientation[2] + rotation_offset[2]
        )
        print("Main car rotation: ", main_car.rotation_euler)
        bpy.ops.object.light_add(type='SUN')
        sun = bpy.context.object
        sun.name = "Newton_Sun"
        sun.location = (0, 0, 10)
        sun.data.energy = 15.0
        sun.data.angle = math.radians(1.0)
        bpy.context.scene.eevee.use_gtao = True
        # Add a special material to differentiate the main car
        # Create a blue material for our car
        main_car_material = bpy.data.materials.new(name="Main_Car_Material")
        main_car_material.diffuse_color = (0.2, 0.4, 0.8, 1.0)  # Blue color
        
        # Link to scene
        bpy.context.collection.objects.link(main_car)
        print(f"Main car added at {location}")
        
        return main_car