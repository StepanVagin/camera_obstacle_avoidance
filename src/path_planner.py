"""
Path planning algorithms for camera movement in 3D scenes.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from point_cloud import PointCloud


class PathPlanner:
    """Generates camera paths for scene exploration with obstacle avoidance."""
    
    def __init__(self, config: Dict, point_cloud: Optional[PointCloud] = None):
        self.config = config
        self.path_config = config['path_planning']
        self.camera_config = config['camera']
        self.point_cloud = point_cloud
        self.min_safe_distance = self.camera_config.get('min_safe_distance', 0.5)
        self.density_threshold = self.camera_config.get('density_threshold', 10.0)
        self.walkthrough_start_height = self.camera_config.get('walkthrough_start_height', 15.0)
        self.start_position = self.camera_config.get('start_position', {})
    
    def generate_panorama_path(
        self, 
        scene_center: Dict[str, float],
        scene_size: Dict[str, float],
        camera_radius: float,
        duration: float,
        fps: int
    ) -> List[Dict]:
        """
        Generate a panoramic camera path around the scene.
        
        Args:
            scene_center: Center point of the scene {x, y, z}
            scene_size: Size of the scene {x, y, z}
            camera_radius: Radius for camera orbit
            duration: Duration in seconds
            fps: Frames per second
        
        Returns:
            List of camera states with position, target, and progress
        """
        path_type = self.path_config['panorama_type']
        total_frames = int(duration * fps)
        
        if path_type == "circular_orbit":
            return self._circular_orbit_path(
                scene_center, scene_size, camera_radius, total_frames
            )
        elif path_type == "figure_eight":
            return self._figure_eight_path(
                scene_center, scene_size, camera_radius, total_frames
            )
        elif path_type == "spiral":
            return self._spiral_path(
                scene_center, scene_size, camera_radius, total_frames
            )
        elif path_type == "walkthrough" or path_type == "forward_exploration":
            return self._walkthrough_path(
                scene_center, scene_size, camera_radius, total_frames
            )
        elif path_type == "forward":
            return self._forward_path(
                scene_center, scene_size, camera_radius, total_frames
            )
        else:
            raise ValueError(f"Unknown path type: {path_type}")
    
    def _adjust_position_for_safety(self, position: np.ndarray, direction: np.ndarray) -> np.ndarray:
        """
        Adjust position to maintain safe distance from point cloud and avoid solid objects.
        
        Args:
            position: Current position [x, y, z]
            direction: Direction vector (normalized) [x, y, z]
        
        Returns:
            Adjusted safe position
        """
        if self.point_cloud is None:
            return position
        
        # First check if we're in a solid object (high density)
        # Only check if we have enough points to make this meaningful
        if self.point_cloud and len(self.point_cloud.points) > 100:
            try:
                if self.point_cloud.is_position_in_solid(position, self.density_threshold):
                    # We're in a solid object - find safe position nearby
                    safe_position = self.point_cloud.find_safe_position(
                        position, 
                        search_radius=2.0, 
                        density_threshold=self.density_threshold
                    )
                    # If we couldn't find a safe position, just push away from nearest point instead
                    if np.allclose(safe_position, position):
                        # Fall through to distance-based adjustment
                        pass
                    else:
                        return safe_position
            except Exception as e:
                # If density check fails, fall back to distance-based adjustment
                print(f"Warning: Density check failed: {e}, using distance-based adjustment")
        
        # Check current distance to nearest point
        distance = self.point_cloud.get_nearest_distance(position)
        
        if distance >= self.min_safe_distance:
            return position  # Already safe
        
        # Too close - push away from nearest point
        nearest_idx = self.point_cloud.kdtree.query(position)[1]
        nearest_point = self.point_cloud.points[nearest_idx]
        
        # Vector from nearest point to desired position
        away_vector = position - nearest_point
        away_distance = np.linalg.norm(away_vector)
        
        if away_distance < 1e-6:
            # If exactly on a point, use direction vector
            away_vector = direction
        
        # Normalize and scale to safe distance
        if away_distance > 0:
            away_vector = away_vector / away_distance
        else:
            away_vector = direction
        
        safe_position = nearest_point + away_vector * self.min_safe_distance
        
        # Verify the new position is not in a solid object (only if we have enough points)
        if self.point_cloud and len(self.point_cloud.points) > 100:
            try:
                if self.point_cloud.is_position_in_solid(safe_position, self.density_threshold):
                    # Try to find a better position
                    better_position = self.point_cloud.find_safe_position(
                        safe_position,
                        search_radius=1.0,
                        density_threshold=self.density_threshold
                    )
                    # Only use if it's actually different
                    if not np.allclose(better_position, safe_position):
                        safe_position = better_position
            except Exception:
                # If check fails, just use the distance-adjusted position
                pass
        
        return safe_position
    
    def _circular_orbit_path(
        self,
        center: Dict[str, float],
        size: Dict[str, float],
        radius: float,
        num_frames: int
    ) -> List[Dict]:
        """Generate a circular orbit path that explores walls, floor, and ceiling."""
        cx, cy, cz = center['x'], center['y'], center['z']
        
        # Apply orbit radius multiplier
        orbit_multiplier = self.camera_config.get('orbit_radius_multiplier', 1.0)
        effective_radius = radius * orbit_multiplier
        
        # Scene dimensions
        half_width = size['x'] / 2
        half_height = size['y'] / 2
        half_depth = size['z'] / 2
        
        path = []
        for i in range(num_frames):
            progress = i / (num_frames - 1) if num_frames > 1 else 0
            
            # Divide exploration into sections: floor, walls, ceiling
            section = int(progress * 4)  # 0=floor, 1-2=walls, 3=ceiling
            section_progress = (progress * 4) % 1.0
            
            if section == 0:
                # Explore floor: move around at floor level, look down
                angle = section_progress * 2 * np.pi
                x = cx + np.cos(angle) * effective_radius * 0.8
                y = cy - half_height * 0.7  # Near floor
                z = cz + np.sin(angle) * effective_radius * 0.8
                # Look at floor
                target = {'x': cx + np.cos(angle) * half_width * 0.5, 
                         'y': cy - half_height * 0.9, 
                         'z': cz + np.sin(angle) * half_depth * 0.5}
            elif section == 1:
                # Explore walls: move around at mid-height, look at walls
                angle = section_progress * 2 * np.pi
                x = cx + np.cos(angle) * effective_radius * 0.6
                y = cy  # Mid height
                z = cz + np.sin(angle) * effective_radius * 0.6
                # Look at the wall we're near
                wall_dist = 0.8
                target = {'x': cx + np.cos(angle) * half_width * wall_dist,
                         'y': cy,
                         'z': cz + np.sin(angle) * half_depth * wall_dist}
            elif section == 2:
                # Explore walls from different angle
                angle = section_progress * 2 * np.pi + np.pi / 4  # Offset angle
                x = cx + np.cos(angle) * effective_radius * 0.7
                y = cy + half_height * 0.3  # Upper mid height
                z = cz + np.sin(angle) * effective_radius * 0.7
                # Look at opposite wall
                target = {'x': cx - np.cos(angle) * half_width * 0.7,
                         'y': cy + half_height * 0.2,
                         'z': cz - np.sin(angle) * half_depth * 0.7}
            else:  # section == 3
                # Explore ceiling: move around at ceiling level, look up
                angle = section_progress * 2 * np.pi
                x = cx + np.cos(angle) * effective_radius * 0.8
                y = cy + half_height * 0.7  # Near ceiling
                z = cz + np.sin(angle) * effective_radius * 0.8
                # Look at ceiling
                target = {'x': cx + np.cos(angle) * half_width * 0.5,
                         'y': cy + half_height * 0.9,
                         'z': cz + np.sin(angle) * half_depth * 0.5}
            
            # Adjust position for safety if point cloud is available
            position = np.array([x, y, z])
            if self.point_cloud is not None:
                # Direction from center to position
                direction = position - np.array([cx, cy, cz])
                direction_norm = np.linalg.norm(direction)
                if direction_norm > 0:
                    direction = direction / direction_norm
                else:
                    direction = np.array([1, 0, 0])
                
                safe_position = self._adjust_position_for_safety(position, direction)
                x, y, z = safe_position[0], safe_position[1], safe_position[2]
            
            path.append({
                'progress': progress,
                'position': {'x': float(x), 'y': float(y), 'z': float(z)},
                'target': target
            })
        
        return path
    
    def _figure_eight_path(
        self,
        center: Dict[str, float],
        size: Dict[str, float],
        radius: float,
        num_frames: int
    ) -> List[Dict]:
        """Generate a figure-eight path that explores different areas."""
        cx, cy, cz = center['x'], center['y'], center['z']
        
        # Apply orbit radius multiplier
        orbit_multiplier = self.camera_config.get('orbit_radius_multiplier', 1.0)
        effective_radius = radius * orbit_multiplier
        
        half_width = size['x'] / 2
        half_height = size['y'] / 2
        half_depth = size['z'] / 2
        
        path = []
        for i in range(num_frames):
            progress = i / (num_frames - 1) if num_frames > 1 else 0
            t = progress * 2 * np.pi
            
            # Figure-eight pattern with vertical variation
            x = cx + np.sin(t) * effective_radius
            y = cy + np.sin(t * 2) * half_height * 0.6  # Move between floor and ceiling
            z = cz + np.sin(2 * t) * effective_radius * 0.5
            
            # Look at walls/floor/ceiling based on position
            # When low, look at floor and lower walls; when high, look at ceiling and upper walls
            if y < cy - half_height * 0.3:
                # Low position: look at floor
                target = {
                    'x': cx + np.cos(t) * half_width * 0.5,
                    'y': cy - half_height * 0.8,
                    'z': cz + np.sin(t) * half_depth * 0.5
                }
            elif y > cy + half_height * 0.3:
                # High position: look at ceiling
                target = {
                    'x': cx + np.cos(t) * half_width * 0.5,
                    'y': cy + half_height * 0.8,
                    'z': cz + np.sin(t) * half_depth * 0.5
                }
            else:
                # Middle: look at walls
                wall_angle = t + np.pi / 2
                target = {
                    'x': cx + np.cos(wall_angle) * half_width * 0.7,
                    'y': y,
                    'z': cz + np.sin(wall_angle) * half_depth * 0.7
                }
            
            # Adjust position for safety if point cloud is available
            position = np.array([x, y, z])
            if self.point_cloud is not None:
                # Direction from center to position
                direction = position - np.array([cx, cy, cz])
                direction_norm = np.linalg.norm(direction)
                if direction_norm > 0:
                    direction = direction / direction_norm
                else:
                    direction = np.array([1, 0, 0])
                
                safe_position = self._adjust_position_for_safety(position, direction)
                x, y, z = safe_position[0], safe_position[1], safe_position[2]
            
            path.append({
                'progress': progress,
                'position': {'x': float(x), 'y': float(y), 'z': float(z)},
                'target': target
            })
        
        return path
    
    def _spiral_path(
        self,
        center: Dict[str, float],
        size: Dict[str, float],
        radius: float,
        num_frames: int
    ) -> List[Dict]:
        """Generate a spiral path that explores the scene vertically and horizontally."""
        cx, cy, cz = center['x'], center['y'], center['z']
        
        # Apply orbit radius multiplier
        orbit_multiplier = self.camera_config.get('orbit_radius_multiplier', 1.0)
        base_radius = radius * orbit_multiplier
        
        half_width = size['x'] / 2
        half_height = size['y'] / 2
        half_depth = size['z'] / 2
        
        path = []
        for i in range(num_frames):
            progress = i / (num_frames - 1) if num_frames > 1 else 0
            angle = progress * 4 * np.pi  # Two full rotations
            
            # Spiral: radius varies, height increases from floor to ceiling
            current_radius = base_radius * (0.7 + 0.3 * np.sin(progress * np.pi))  # Vary radius
            height_progress = progress  # 0 = floor, 1 = ceiling
            y = cy - half_height * 0.8 + height_progress * half_height * 1.6
            
            x = cx + np.cos(angle) * current_radius
            z = cz + np.sin(angle) * current_radius
            
            # Look at different parts based on height and angle
            # Lower: look at floor and walls, Higher: look at ceiling and walls
            if height_progress < 0.3:
                # Looking at floor and lower walls
                target_angle = angle + np.pi * 0.3
                target = {
                    'x': cx + np.cos(target_angle) * half_width * 0.6,
                    'y': cy - half_height * 0.7,
                    'z': cz + np.sin(target_angle) * half_depth * 0.6
                }
            elif height_progress > 0.7:
                # Looking at ceiling and upper walls
                target_angle = angle - np.pi * 0.3
                target = {
                    'x': cx + np.cos(target_angle) * half_width * 0.6,
                    'y': cy + half_height * 0.7,
                    'z': cz + np.sin(target_angle) * half_depth * 0.6
                }
            else:
                # Middle: look at walls
                target_angle = angle + np.pi / 2
                target = {
                    'x': cx + np.cos(target_angle) * half_width * 0.8,
                    'y': cy + (height_progress - 0.5) * half_height * 0.5,
                    'z': cz + np.sin(target_angle) * half_depth * 0.8
                }
            
            # Adjust position for safety if point cloud is available
            position = np.array([x, y, z])
            if self.point_cloud is not None:
                # Direction from center to position
                direction = position - np.array([cx, cy, cz])
                direction_norm = np.linalg.norm(direction)
                if direction_norm > 0:
                    direction = direction / direction_norm
                else:
                    direction = np.array([1, 0, 0])
                
                safe_position = self._adjust_position_for_safety(position, direction)
                x, y, z = safe_position[0], safe_position[1], safe_position[2]
            
            path.append({
                'progress': progress,
                'position': {'x': float(x), 'y': float(y), 'z': float(z)},
                'target': target
            })
        
        return path
    
    def _walkthrough_path(
        self,
        center: Dict[str, float],
        size: Dict[str, float],
        radius: float,
        num_frames: int
    ) -> List[Dict]:
        """Generate a walkthrough path - camera moves forward through the scene like a person walking."""
        cx, cy, cz = center['x'], center['y'], center['z']
        
        # Scene dimensions
        half_width = size['x'] / 2
        half_height = size['y'] / 2
        half_depth = size['z'] / 2
        
        # Start position - use config if specified, otherwise relative to scene center
        start_pos_config = self.start_position
        if start_pos_config.get('x') is not None:
            start_x = start_pos_config['x']
        else:
            start_x = cx  # Start at scene center X
        
        if start_pos_config.get('y') is not None:
            start_y = start_pos_config['y']
        else:
            start_y = cy + self.walkthrough_start_height  # Start elevated relative to center
        
        if start_pos_config.get('z') is not None:
            start_z = start_pos_config['z']
        else:
            start_z = cz - half_depth * 0.6  # Start behind center, move forward
        
        # Move forward along Z-axis (standard forward direction)
        forward_axis = 'z'
        # Move from start position forward through the scene
        end_z = cz + half_depth * 0.6  # Move forward through scene
        end_x = cx
        
        path = []
        for i in range(num_frames):
            progress = i / (num_frames - 1) if num_frames > 1 else 0
            
            # Move forward linearly along Z axis
            z = start_z + (end_z - start_z) * progress
            x = start_x
            
            # Slight vertical movement (like walking - camera bobbing)
            # Start at ground level, slight bobbing as we walk
            y = start_y + np.sin(progress * np.pi * 4) * 0.2  # Gentle bobbing (0.2 units)
            
            # Slight side-to-side movement (like natural walking sway)
            side_offset = np.sin(progress * np.pi * 6) * 0.3  # Small side movement
            x += side_offset
            
            # Look direction changes as we move - explore left, right, up, down
            look_progress = progress * 8  # Multiple look cycles
            look_cycle = int(look_progress) % 4
            look_cycle_progress = look_progress % 1.0
            
            # Look ahead distance (how far forward to look)
            look_ahead_dist = min(5.0, half_depth * 0.5)  # Look ahead, but not too far
            
            if look_cycle == 0:
                # Look forward and slightly right
                target_x = x + min(half_width * 0.2, 2.0)
                target_y = y + 1.0  # Look slightly up
                target_z = z + look_ahead_dist
            elif look_cycle == 1:
                # Look up at ceiling
                target_x = x
                target_y = y + min(half_height * 0.5, 5.0)
                target_z = z + look_ahead_dist * 0.5
            elif look_cycle == 2:
                # Look forward and slightly left
                target_x = x - min(half_width * 0.2, 2.0)
                target_y = y + 1.0  # Look slightly up
                target_z = z + look_ahead_dist
            else:  # look_cycle == 3
                # Look down at floor
                target_x = x
                target_y = y - 1.0
                target_z = z + look_ahead_dist * 0.3
            
            # Smooth transition between look directions
            if look_cycle_progress < 0.3:
                # Transitioning in
                alpha = look_cycle_progress / 0.3
            elif look_cycle_progress > 0.7:
                # Transitioning out
                alpha = (1.0 - look_cycle_progress) / 0.3
            else:
                alpha = 1.0
            
            # Interpolate target for smooth transitions
            if look_cycle > 0:
                # Get previous target
                prev_cycle = (look_cycle - 1) % 4
                if prev_cycle == 0:
                    prev_target_x = x + half_width * 0.2
                    prev_target_y = y + 1.0
                    prev_target_z = z + look_ahead_dist
                elif prev_cycle == 1:
                    prev_target_x = x
                    prev_target_y = y + half_height * 0.5
                    prev_target_z = z + look_ahead_dist * 0.5
                elif prev_cycle == 2:
                    prev_target_x = x - half_width * 0.2
                    prev_target_y = y + 1.0
                    prev_target_z = z + look_ahead_dist
                else:
                    prev_target_x = x
                    prev_target_y = y - 0.5
                    prev_target_z = z + look_ahead_dist * 0.3
                
                # Interpolate
                target_x = prev_target_x * (1 - alpha) + target_x * alpha
                target_y = prev_target_y * (1 - alpha) + target_y * alpha
                target_z = prev_target_z * (1 - alpha) + target_z * alpha
            
            target = {'x': float(target_x), 'y': float(target_y), 'z': float(target_z)}
            
            # Adjust position for safety if point cloud is available
            position = np.array([x, y, z])
            if self.point_cloud is not None:
                # Direction is forward along Z-axis
                direction = np.array([0, 0, 1])
                
                safe_position = self._adjust_position_for_safety(position, direction)
                x, y, z = safe_position[0], safe_position[1], safe_position[2]
            
            path.append({
                'progress': progress,
                'position': {'x': float(x), 'y': float(y), 'z': float(z)},
                'target': target
            })
        
        return path
    
    def _forward_path(
        self,
        center: Dict[str, float],
        size: Dict[str, float],
        radius: float,
        num_frames: int
    ) -> List[Dict]:
        """Generate a simple forward path - camera moves straight forward through the scene along Z axis (same as walkthrough)."""
        cx, cy, cz = center['x'], center['y'], center['z']
        
        # Scene dimensions
        half_width = size['x'] / 2
        half_height = size['y'] / 2
        half_depth = size['z'] / 2
        
        # Start position - use config if specified, otherwise relative to scene center
        start_pos_config = self.start_position
        if start_pos_config.get('x') is not None:
            start_x = start_pos_config['x']
        else:
            start_x = cx  # Start at scene center X
        
        if start_pos_config.get('y') is not None:
            start_y = start_pos_config['y']
        else:
            # Start much higher for forward path - position well above the scene
            # Use scene height to position near the top of the scene, plus extra margin
            start_y = cy + half_height * 0.8  # Start at 80% of scene height above center (near ceiling level)
            # If that's not high enough, add extra margin based on walkthrough height
            if self.walkthrough_start_height > 0:
                start_y = max(start_y, cy + self.walkthrough_start_height * 10.0)  # At least 10x walkthrough height
        
        if start_pos_config.get('z') is not None:
            start_z = start_pos_config['z']
        else:
            # Start behind center, move forward along Z-axis (same as walkthrough)
            start_z = cz - half_depth * 0.8  # Start behind center
        
        # Move forward along Z-axis (same as walkthrough - from negative Z to positive Z)
        end_z = cz + half_depth * 0.8  # Move forward through scene
        end_x = start_x  # Keep X constant
        end_y = start_y  # Keep Y constant
        
        # Look ahead distance (how far forward to look along Z axis)
        look_ahead_dist = min(5.0, half_depth * 0.5)  # Look ahead along Z axis
        
        path = []
        for i in range(num_frames):
            progress = i / (num_frames - 1) if num_frames > 1 else 0
            
            # Move forward linearly along Z axis (from negative to positive Z)
            z = start_z + (end_z - start_z) * progress
            x = start_x  # Keep X constant
            y = start_y  # Keep Y constant
            
            # Look forward along Z axis (in the positive Z direction, same as walkthrough)
            target_x = x  # Look straight ahead
            target_y = y  # Look at same height (horizontal view, not down)
            target_z = z + look_ahead_dist  # Look ahead in positive Z direction
            
            target = {'x': float(target_x), 'y': float(target_y), 'z': float(target_z)}
            
            # For forward path, disable obstacle avoidance entirely to prevent teleporting
            # Camera starts high up and moves smoothly forward - no need for safety adjustments
            # This ensures smooth, predictable camera movement without jumps
            
            path.append({
                'progress': progress,
                'position': {'x': float(x), 'y': float(y), 'z': float(z)},
                'target': target
            })
        
        return path
    
    def generate_object_tour_path(
        self,
        scene_center: Dict[str, float],
        objects: List[Dict],
        duration: float,
        fps: int
    ) -> List[Dict]:
        """
        Generate a camera path that tours around detected objects.
        
        Args:
            scene_center: Center point of the scene
            objects: List of objects with positions {id, position: {x, y, z}, ...}
            duration: Duration in seconds
            fps: Frames per second
        
        Returns:
            List of camera states
        """
        if not objects:
            # Fallback to panorama if no objects
            return self.generate_panorama_path(
                scene_center, {'x': 10, 'y': 10, 'z': 10}, 5.0, duration, fps
            )
        
        total_frames = int(duration * fps)
        frames_per_object = total_frames // len(objects) if objects else total_frames
        
        path = []
        for obj_idx, obj in enumerate(objects):
            obj_pos = obj['position']
            start_frame = obj_idx * frames_per_object
            end_frame = (obj_idx + 1) * frames_per_object if obj_idx < len(objects) - 1 else total_frames
            
            # Orbit around this object
            for i in range(start_frame, end_frame):
                progress = (i - start_frame) / max(1, end_frame - start_frame - 1)
                angle = progress * 2 * np.pi
                
                # Small orbit around object
                orbit_radius = 2.0
                x = obj_pos['x'] + np.cos(angle) * orbit_radius
                y = obj_pos['y'] + 1.0
                z = obj_pos['z'] + np.sin(angle) * orbit_radius
                
                path.append({
                    'progress': i / total_frames,
                    'position': {'x': float(x), 'y': float(y), 'z': float(z)},
                    'target': obj_pos
                })
        
        return path

