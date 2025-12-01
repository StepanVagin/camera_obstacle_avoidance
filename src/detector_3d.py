"""
3D object detection module for point cloud data.
Uses clustering and density analysis to detect 3D objects directly from point clouds.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.spatial import KDTree
try:
    from sklearn.cluster import DBSCAN
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠️  scikit-learn not available. 3D clustering will be disabled.")


class Detector3D:
    """Projects 2D YOLO detections to 3D space using point cloud data."""
    
    def __init__(self, point_cloud, camera_config: Dict):
        """
        Initialize 3D detector.
        
        Args:
            point_cloud: PointCloud instance with 3D points
            camera_config: Camera configuration with FOV, near, far, etc.
        """
        self.point_cloud = point_cloud
        self.camera_config = camera_config
        self.fov = camera_config.get('fov', 60)
        self.near = camera_config.get('near', 0.1)
        self.far = camera_config.get('far', 1000)
        
        # Store 3D detections across frames
        self.detections_3d = []
    
    def project_2d_to_3d(
        self,
        bbox_2d: np.ndarray,  # [x1, y1, x2, y2] in pixels
        camera_position: np.ndarray,  # [x, y, z] in 3D
        camera_target: np.ndarray,  # [x, y, z] look-at point
        image_width: int,
        image_height: int
    ) -> Optional[Dict]:
        """
        Project 2D bounding box to 3D space using point cloud.
        
        Args:
            bbox_2d: 2D bounding box [x1, y1, x2, y2] in pixels
            camera_position: Camera position in 3D
            camera_target: Camera look-at point in 3D
            image_width: Image width in pixels
            image_height: Image height in pixels
        
        Returns:
            Dict with 3D bounding box info or None if projection fails
        """
        if self.point_cloud is None or len(self.point_cloud.points) == 0:
            return None
        
        # Calculate camera forward direction
        forward = camera_target - camera_position
        forward_norm = np.linalg.norm(forward)
        if forward_norm < 1e-6:
            return None
        forward = forward / forward_norm
        
        # Calculate camera right and up vectors
        # Use world up vector (0, 1, 0) as reference
        world_up = np.array([0, 1, 0])
        right = np.cross(forward, world_up)
        right_norm = np.linalg.norm(right)
        if right_norm < 1e-6:
            # Camera is looking straight up/down, use different reference
            right = np.array([1, 0, 0])
        else:
            right = right / right_norm
        
        up = np.cross(right, forward)
        up = up / np.linalg.norm(up)
        
        # Convert FOV to radians
        fov_rad = np.radians(self.fov)
        aspect_ratio = image_width / image_height
        
        # Calculate frustum planes for the bounding box
        x1, y1, x2, y2 = bbox_2d
        
        # Normalize pixel coordinates to [-1, 1]
        nx1 = (x1 / image_width) * 2 - 1
        ny1 = 1 - (y1 / image_height) * 2  # Flip Y axis
        nx2 = (x2 / image_width) * 2 - 1
        ny2 = 1 - (y2 / image_height) * 2
        
        # Calculate frustum corners at near and far planes
        # Use the center of the bounding box for depth estimation
        center_x = (nx1 + nx2) / 2
        center_y = (ny1 + ny2) / 2
        
        # Estimate depth by finding points in the frustum
        # Create a frustum cone and find points within it
        frustum_points = self._get_points_in_frustum(
            camera_position, forward, right, up,
            nx1, ny1, nx2, ny2, fov_rad, aspect_ratio
        )
        
        if len(frustum_points) == 0:
            return None
        
        # Calculate 3D bounding box from points
        bbox_3d = self._calculate_3d_bbox(frustum_points)
        
        # Calculate center position
        center_3d = np.mean(frustum_points, axis=0)
        
        # Estimate object size
        size_3d = bbox_3d['max'] - bbox_3d['min']
        
        return {
            'center': center_3d,
            'bbox_3d': bbox_3d,
            'size': size_3d,
            'point_count': len(frustum_points),
            'confidence_3d': min(1.0, len(frustum_points) / 100.0)  # More points = higher confidence
        }
    
    def _get_points_in_frustum(
        self,
        camera_pos: np.ndarray,
        forward: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        nx1: float, ny1: float, nx2: float, ny2: float,
        fov_rad: float,
        aspect_ratio: float
    ) -> np.ndarray:
        """Get points within the frustum defined by the 2D bounding box."""
        if self.point_cloud.kdtree is None:
            return np.array([])
        
        # Calculate frustum bounds at different depths
        # Sample points at multiple depths
        depths = np.linspace(self.near, min(self.far, 50.0), 10)  # Sample up to 50 units
        
        frustum_points = []
        
        for depth in depths:
            # Calculate frustum width and height at this depth
            frustum_height = 2 * depth * np.tan(fov_rad / 2)
            frustum_width = frustum_height * aspect_ratio
            
            # Calculate frustum corners in camera space
            # Center of frustum
            center_offset = forward * depth
            
            # Calculate bounding box corners in camera space
            # Normalized coordinates to world space
            left_offset = right * (nx1 * frustum_width / 2)
            right_offset = right * (nx2 * frustum_width / 2)
            bottom_offset = up * (ny1 * frustum_height / 2)
            top_offset = up * (ny2 * frustum_height / 2)
            
            # Frustum corners in world space
            corners = [
                camera_pos + center_offset + left_offset + bottom_offset,
                camera_pos + center_offset + right_offset + bottom_offset,
                camera_pos + center_offset + left_offset + top_offset,
                camera_pos + center_offset + right_offset + top_offset,
            ]
            
            # Find points within this frustum slice
            # Use a bounding box around the frustum
            min_corner = np.min(corners, axis=0)
            max_corner = np.max(corners, axis=0)
            
            # Expand slightly to include nearby points
            margin = 0.5
            min_corner -= margin
            max_corner += margin
            
            # Query points in this region
            indices = self.point_cloud.kdtree.query_ball_point(
                (min_corner + max_corner) / 2,
                np.linalg.norm(max_corner - min_corner) / 2
            )
            
            # Filter points that are actually in the bounding box
            for idx in indices:
                point = self.point_cloud.points[idx]
                if np.all(point >= min_corner) and np.all(point <= max_corner):
                    frustum_points.append(point)
        
        return np.array(frustum_points) if frustum_points else np.array([])
    
    def _calculate_3d_bbox(self, points: np.ndarray) -> Dict[str, np.ndarray]:
        """Calculate 3D bounding box from points."""
        if len(points) == 0:
            return {'min': np.array([0, 0, 0]), 'max': np.array([0, 0, 0])}
        
        return {
            'min': np.min(points, axis=0),
            'max': np.max(points, axis=0)
        }
    
    def detect_3d_objects_from_2d(
        self,
        detections_2d: List[Dict],  # List of {bbox: [x1,y1,x2,y2], class, confidence}
        camera_position: Dict[str, float],
        camera_target: Dict[str, float],
        image_width: int,
        image_height: int
    ) -> List[Dict]:
        """
        Convert 2D YOLO detections to 3D object detections.
        
        Args:
            detections_2d: List of 2D detections with bbox, class, confidence
            camera_position: Camera position {x, y, z}
            camera_target: Camera target {x, y, z}
            image_width: Image width
            image_height: Image height
        
        Returns:
            List of 3D detections with 3D position, size, and class
        """
        if self.point_cloud is None:
            return []
        
        cam_pos = np.array([camera_position['x'], camera_position['y'], camera_position['z']])
        cam_target = np.array([camera_target['x'], camera_target['y'], camera_target['z']])
        
        detections_3d = []
        
        for det_2d in detections_2d:
            bbox_2d = np.array(det_2d['bbox'])  # [x1, y1, x2, y2]
            
            # Project to 3D
            projection = self.project_2d_to_3d(
                bbox_2d, cam_pos, cam_target, image_width, image_height
            )
            
            if projection is not None:
                detections_3d.append({
                    'class': det_2d['class'],
                    'confidence_2d': det_2d['confidence'],
                    'confidence_3d': projection['confidence_3d'],
                    'position_3d': {
                        'x': float(projection['center'][0]),
                        'y': float(projection['center'][1]),
                        'z': float(projection['center'][2])
                    },
                    'size_3d': {
                        'x': float(projection['size'][0]),
                        'y': float(projection['size'][1]),
                        'z': float(projection['size'][2])
                    },
                    'bbox_3d': {
                        'min': {
                            'x': float(projection['bbox_3d']['min'][0]),
                            'y': float(projection['bbox_3d']['min'][1]),
                            'z': float(projection['bbox_3d']['min'][2])
                        },
                        'max': {
                            'x': float(projection['bbox_3d']['max'][0]),
                            'y': float(projection['bbox_3d']['max'][1]),
                            'z': float(projection['bbox_3d']['max'][2])
                        }
                    },
                    'point_count': projection['point_count']
                })
        
        return detections_3d
    
    def detect_3d_objects_direct(
        self,
        camera_position: Dict[str, float],
        camera_target: Dict[str, float],
        view_radius: float = 20.0,
        min_points: int = 50,
        eps: float = 0.8,
        min_samples: int = 15,
        max_object_size: Optional[float] = None,
        max_horizontal_size: Optional[float] = None,
        debug: bool = False
    ) -> List[Dict]:
        """
        Detect 3D objects directly from point cloud using clustering (YOLO3D-style).
        Detects objects in the camera's view frustum.
        
        Args:
            camera_position: Camera position {x, y, z}
            camera_target: Camera target {x, y, z}
            view_radius: Radius around camera to detect objects
            min_points: Minimum points to consider an object
            eps: DBSCAN eps parameter (distance threshold for clustering)
            min_samples: DBSCAN min_samples parameter
            debug: Print debug information
        
        Returns:
            List of detected 3D objects with positions and sizes
        """
        if self.point_cloud is None:
            if debug:
                print(f"  [3D Direct] No point cloud available")
            return []
        
        if len(self.point_cloud.points) < min_points:
            if debug:
                print(f"  [3D Direct] Not enough points in cloud: {len(self.point_cloud.points)} < {min_points}")
            return []
        
        if not SKLEARN_AVAILABLE:
            if debug:
                print(f"  [3D Direct] scikit-learn not available")
            return []
        
        cam_pos = np.array([camera_position['x'], camera_position['y'], camera_position['z']])
        cam_target = np.array([camera_target['x'], camera_target['y'], camera_target['z']])
        
        # Get points within view radius of camera
        if self.point_cloud.kdtree is None:
            if debug:
                print(f"  [3D Direct] KDTree not initialized")
            return []
        
        # Find points near camera
        nearby_indices = self.point_cloud.kdtree.query_ball_point(cam_pos, view_radius)
        if isinstance(nearby_indices, list):
            nearby_indices = np.array(nearby_indices)
        
        if debug:
            print(f"  [3D Direct] Camera at {cam_pos}, found {len(nearby_indices)} points within radius {view_radius}")
        
        if len(nearby_indices) < min_points:
            if debug:
                print(f"  [3D Direct] Not enough nearby points: {len(nearby_indices)} < {min_points}")
            return []
        
        nearby_points = self.point_cloud.points[nearby_indices]
        
        # Filter points that are in front of camera (in view direction)
        # Use 180 degree hemisphere (all points in front of camera) to detect objects in wide field
        forward = cam_target - cam_pos
        forward_norm = np.linalg.norm(forward)
        if forward_norm > 1e-6:
            forward = forward / forward_norm
            # Only keep points in front of camera (180 degree hemisphere - all points with positive dot product)
            to_points = nearby_points - cam_pos
            # Normalize to_points for angle calculation
            to_points_norm = np.linalg.norm(to_points, axis=1, keepdims=True)
            to_points_norm[to_points_norm == 0] = 1  # Avoid division by zero
            to_points_normalized = to_points / to_points_norm
            dot_products = np.dot(to_points_normalized, forward)
            # cos(90 degrees) = 0, so allow all points in front (180 degree hemisphere)
            front_points_mask = dot_products > 0  # 180 degree hemisphere - all points in front
            nearby_points = nearby_points[front_points_mask]
            nearby_indices = nearby_indices[front_points_mask]
        
        if debug:
            print(f"  [3D Direct] After front-filtering: {len(nearby_points)} points")
        
        if len(nearby_points) < min_points:
            if debug:
                print(f"  [3D Direct] Not enough front points: {len(nearby_points)} < {min_points}")
            return []
        
        # Use DBSCAN clustering to find objects
        try:
            clustering = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
            labels = clustering.fit_predict(nearby_points)
        except Exception as e:
            if debug:
                print(f"⚠️  [3D Direct] Clustering failed: {e}")
            return []
        
        objects_3d = []
        unique_labels = set(labels)
        unique_labels.discard(-1)  # Remove noise label
        
        if debug:
            print(f"  [3D Direct] Found {len(unique_labels)} clusters (eps={eps}, min_samples={min_samples})")
        
        for label in unique_labels:
            cluster_mask = labels == label
            cluster_points = nearby_points[cluster_mask]
            
            if len(cluster_points) >= min_points:
                bbox_3d = self._calculate_3d_bbox(cluster_points)
                center = np.mean(cluster_points, axis=0)
                size = bbox_3d['max'] - bbox_3d['min']
                
                # Filter 1: Objects too far below camera (likely floor)
                height_diff = center[1] - cam_pos[1]  # Y difference
                max_below_camera = 2.0  # Filter objects more than 2 units below camera (more restrictive)
                if height_diff < -max_below_camera:
                    if debug:
                        print(f"  [3D Direct] Filtered out object at {center} (too far below camera: {height_diff:.2f})")
                    continue
                
                # Filter 2: Very flat objects (likely floor - Y dimension much smaller than X/Z)
                # Floor would have size_y << size_x and size_y << size_z
                if size[1] > 0:
                    flatness_x = size[0] / size[1]  # How much wider than tall
                    flatness_z = size[2] / size[1]  # How much deeper than tall
                    # If object is more than 10x wider/deeper than tall, it's likely floor
                    if flatness_x > 10.0 or flatness_z > 10.0:
                        if debug:
                            print(f"  [3D Direct] Filtered out object at {center} (too flat - likely floor: size={size}, flatness_x={flatness_x:.2f}, flatness_z={flatness_z:.2f})")
                        continue
                
                # Filter 3: Objects at very low absolute Y (likely floor)
                # If camera is high up and object is near scene bottom, it's likely floor
                if cam_pos[1] > 5.0 and center[1] < -3.0:  # Camera high, object low
                    if debug:
                        print(f"  [3D Direct] Filtered out object at {center} (too low absolute Y: {center[1]:.2f})")
                    continue
                
                # Filter 4: Extremely large objects (likely walls, big structures, or large point clouds)
                # Filter out objects where any dimension is larger than a threshold
                if max_object_size is None:
                    max_object_size = view_radius * 0.4  # Default: 40% of view radius
                max_dimension = max(size[0], size[1], size[2])  # Largest dimension
                if max_dimension > max_object_size:
                    if debug:
                        print(f"  [3D Direct] Filtered out object at {center} (too large: max_dim={max_dimension:.2f}, threshold={max_object_size:.2f}, size={size})")
                    continue
                
                # Filter 5: Very large objects in X or Z (likely walls or large structures)
                # Filter if X or Z dimension is very large (walls extend horizontally)
                if max_horizontal_size is None:
                    max_horizontal_size = view_radius * 0.3  # Default: 30% of view radius
                if size[0] > max_horizontal_size or size[2] > max_horizontal_size:
                    if debug:
                        print(f"  [3D Direct] Filtered out object at {center} (too large horizontally: size_x={size[0]:.2f}, size_z={size[2]:.2f}, threshold={max_horizontal_size:.2f})")
                    continue
                
                # Estimate object type based on size and shape
                object_type = self._classify_object_3d(size, len(cluster_points))
                
                objects_3d.append({
                    'class': object_type,
                    'confidence_3d': min(1.0, len(cluster_points) / 200.0),
                    'position_3d': {
                        'x': float(center[0]),
                        'y': float(center[1]),
                        'z': float(center[2])
                    },
                    'size_3d': {
                        'x': float(size[0]),
                        'y': float(size[1]),
                        'z': float(size[2])
                    },
                    'bbox_3d': {
                        'min': {
                            'x': float(bbox_3d['min'][0]),
                            'y': float(bbox_3d['min'][1]),
                            'z': float(bbox_3d['min'][2])
                        },
                        'max': {
                            'x': float(bbox_3d['max'][0]),
                            'y': float(bbox_3d['max'][1]),
                            'z': float(bbox_3d['max'][2])
                        }
                    },
                    'point_count': len(cluster_points)
                })
        
        if debug and len(objects_3d) == 0:
            print(f"  [3D Direct] No objects found (clusters: {len(unique_labels)}, min_points filter: {min_points})")
        
        return objects_3d
    
    def project_3d_to_2d(
        self,
        bbox_3d: Dict[str, Dict[str, float]],  # {min: {x,y,z}, max: {x,y,z}}
        camera_position: Dict[str, float],
        camera_target: Dict[str, float],
        image_width: int,
        image_height: int
    ) -> Optional[np.ndarray]:
        """
        Project a 3D bounding box to 2D screen coordinates.
        
        Args:
            bbox_3d: 3D bounding box with min/max corners
            camera_position: Camera position {x, y, z}
            camera_target: Camera target {x, y, z}
            image_width: Image width in pixels
            image_height: Image height in pixels
        
        Returns:
            2D bounding box [x1, y1, x2, y2] or None if projection fails
        """
        cam_pos = np.array([camera_position['x'], camera_position['y'], camera_position['z']])
        cam_target = np.array([camera_target['x'], camera_target['y'], camera_target['z']])
        
        # Calculate camera forward direction
        forward = cam_target - cam_pos
        forward_norm = np.linalg.norm(forward)
        if forward_norm < 1e-6:
            return None
        forward = forward / forward_norm
        
        # Calculate camera right and up vectors
        world_up = np.array([0, 1, 0])
        right = np.cross(forward, world_up)
        right_norm = np.linalg.norm(right)
        if right_norm < 1e-6:
            right = np.array([1, 0, 0])
        else:
            right = right / right_norm
        
        up = np.cross(right, forward)
        up = up / np.linalg.norm(up)
        
        # Get 3D bbox corners
        min_corner = np.array([
            bbox_3d['min']['x'],
            bbox_3d['min']['y'],
            bbox_3d['min']['z']
        ])
        max_corner = np.array([
            bbox_3d['max']['x'],
            bbox_3d['max']['y'],
            bbox_3d['max']['z']
        ])
        
        # Generate all 8 corners of the 3D bounding box
        corners_3d = np.array([
            [min_corner[0], min_corner[1], min_corner[2]],
            [max_corner[0], min_corner[1], min_corner[2]],
            [min_corner[0], max_corner[1], min_corner[2]],
            [max_corner[0], max_corner[1], min_corner[2]],
            [min_corner[0], min_corner[1], max_corner[2]],
            [max_corner[0], min_corner[1], max_corner[2]],
            [min_corner[0], max_corner[1], max_corner[2]],
            [max_corner[0], max_corner[1], max_corner[2]],
        ])
        
        # Project each corner to 2D
        fov_rad = np.radians(self.fov)
        aspect_ratio = image_width / image_height
        
        # Calculate projection matrix parameters
        tan_fov = np.tan(fov_rad / 2)
        
        projected_points = []
        for corner in corners_3d:
            # Vector from camera to corner
            to_corner = corner - cam_pos
            
            # Check if point is in front of camera
            depth = np.dot(to_corner, forward)
            if depth < self.near or depth > self.far:
                continue  # Skip points outside near/far planes
            
            # Project to camera space
            # Right component
            right_component = np.dot(to_corner, right)
            # Up component
            up_component = np.dot(to_corner, up)
            
            # Project to normalized device coordinates [-1, 1]
            ndc_x = (right_component / (depth * tan_fov * aspect_ratio))
            ndc_y = (up_component / (depth * tan_fov))
            
            # Convert to pixel coordinates
            pixel_x = (ndc_x + 1) * 0.5 * image_width
            pixel_y = (1 - ndc_y) * 0.5 * image_height  # Flip Y axis
            
            projected_points.append([pixel_x, pixel_y])
        
        if len(projected_points) == 0:
            return None
        
        # Find bounding box of all projected points
        projected_points = np.array(projected_points)
        x1 = np.min(projected_points[:, 0])
        y1 = np.min(projected_points[:, 1])
        x2 = np.max(projected_points[:, 0])
        y2 = np.max(projected_points[:, 1])
        
        # Clamp to image bounds
        x1 = max(0, min(image_width - 1, x1))
        y1 = max(0, min(image_height - 1, y1))
        x2 = max(0, min(image_width - 1, x2))
        y2 = max(0, min(image_height - 1, y2))
        
        return np.array([x1, y1, x2, y2])
    
    def _classify_object_3d(self, size: np.ndarray, point_count: int) -> str:
        """
        Classify 3D object based on size and point density.
        
        Args:
            size: 3D size [x, y, z]
            point_count: Number of points in cluster
        
        Returns:
            Object class name
        """
        # Simple heuristics based on size ratios
        max_dim = np.max(size)
        min_dim = np.min(size)
        aspect_ratio = max_dim / (min_dim + 1e-6)
        
        # Classify based on dimensions
        if size[1] > size[0] * 1.5 and size[1] > size[2] * 1.5:
            # Tall object
            if max_dim > 2.0:
                return 'column' if aspect_ratio > 3 else 'furniture'
            else:
                return 'chair' if max_dim < 1.5 else 'table'
        elif size[0] > size[1] * 1.5 or size[2] > size[1] * 1.5:
            # Wide/flat object
            if max_dim > 2.0:
                return 'table' if size[1] < 1.0 else 'cabinet'
            else:
                return 'bench' if size[1] < 0.5 else 'table'
        else:
            # Roughly cubic
            if max_dim > 1.5:
                return 'cabinet' if point_count > 100 else 'furniture'
            else:
                return 'object' if point_count > 50 else 'small_object'

