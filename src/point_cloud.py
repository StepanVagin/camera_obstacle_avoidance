"""
Point cloud extraction and obstacle detection from Gaussian Splatting PLY files.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from scipy.spatial import KDTree


class PointCloud:
    """Manages point cloud data from Gaussian Splatting PLY files."""
    
    def __init__(self, points: np.ndarray):
        """
        Initialize point cloud with points.
        
        Args:
            points: Nx3 numpy array of point positions [x, y, z]
        """
        self.points = points
        self.kdtree = None
        self.density_grid = None
        self.density_resolution = 0.5  # Grid resolution for density calculation
        if len(points) > 0:
            self.kdtree = KDTree(points)
            self._compute_density_grid()
    
    @classmethod
    def from_ply(cls, ply_path: Path, max_points: Optional[int] = None) -> 'PointCloud':
        """
        Load point cloud from PLY file.
        
        Args:
            ply_path: Path to PLY file
            max_points: Optional limit on number of points to load (for performance)
        
        Returns:
            PointCloud instance
        """
        points = cls._parse_ply(ply_path, max_points)
        return cls(points)
    
    @staticmethod
    def _parse_ply(ply_path: Path, max_points: Optional[int] = None) -> np.ndarray:
        """
        Parse PLY file and extract point positions.
        
        PLY format for Gaussian Splatting typically has:
        - Header with vertex count
        - Binary or ASCII data with x, y, z positions (and other attributes)
        """
        points = []
        
        with open(ply_path, 'rb') as f:
            # Read header
            header_lines = []
            while True:
                line = f.readline()
                header_lines.append(line)
                if b'end_header' in line:
                    break
            
            header_text = b''.join(header_lines).decode('utf-8', errors='ignore')
            
            # Check if binary or ASCII
            is_binary = 'binary' in header_text.lower()
            
            # Find vertex count
            vertex_count = 0
            for line in header_lines:
                line_str = line.decode('utf-8', errors='ignore').strip()
                if line_str.startswith('element vertex'):
                    vertex_count = int(line_str.split()[-1])
                    break
            
            # Limit points if specified
            original_vertex_count = vertex_count
            if max_points and vertex_count > max_points:
                # Sample points uniformly
                sample_indices = np.linspace(0, vertex_count - 1, max_points, dtype=int)
                sample_indices = np.unique(sample_indices.astype(int))
            else:
                sample_indices = None
            
            if is_binary:
                # Binary PLY - read binary data
                # For Gaussian Splatting, positions are typically first 12 bytes (3 floats)
                # But we need to account for other attributes
                points = PointCloud._parse_binary_ply(f, original_vertex_count, sample_indices)
            else:
                # ASCII PLY - read text data
                points = PointCloud._parse_ascii_ply(f, original_vertex_count, sample_indices)
        
        return np.array(points, dtype=np.float32)
    
    @staticmethod
    def _parse_binary_ply(f, vertex_count: int, sample_indices: Optional[np.ndarray]) -> List[Tuple[float, float, float]]:
        """Parse binary PLY format."""
        points = []
        
        # For Gaussian Splatting PLY files, the format is typically:
        # x, y, z (3 floats = 12 bytes)
        # nx, ny, nz (3 floats = 12 bytes) 
        # f_dc_0, f_dc_1, f_dc_2 (3 floats = 12 bytes)
        # f_rest_0-44 (45 floats = 180 bytes)
        # opacity (1 float = 4 bytes)
        # scale_0, scale_1, scale_2 (3 floats = 12 bytes)
        # rot_0, rot_1, rot_2, rot_3 (4 floats = 16 bytes)
        # Total: ~248 bytes per vertex
        
        # But we only need x, y, z, so we'll read 12 bytes and skip the rest
        # We need to determine vertex size from header or use a standard size
        vertex_size = 248  # Standard Gaussian Splatting vertex size
        
        sample_set = set(sample_indices) if sample_indices is not None else None
        
        for i in range(vertex_count):
            # Read first 12 bytes (x, y, z)
            data = f.read(12)
            if len(data) < 12:
                break
            
            x, y, z = np.frombuffer(data, dtype=np.float32, count=3)
            
            if sample_set is None or i in sample_set:
                points.append((float(x), float(y), float(z)))
            
            # Skip remaining vertex data
            remaining_bytes = vertex_size - 12
            if remaining_bytes > 0:
                f.read(remaining_bytes)
        
        return points
    
    @staticmethod
    def _parse_ascii_ply(f, vertex_count: int, sample_indices: Optional[np.ndarray]) -> List[Tuple[float, float, float]]:
        """Parse ASCII PLY format."""
        points = []
        
        for i, line in enumerate(f):
            if i >= vertex_count:
                break
            
            line_str = line.decode('utf-8', errors='ignore').strip()
            if not line_str:
                continue
            
            parts = line_str.split()
            if len(parts) >= 3:
                try:
                    x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                    if sample_indices is None or i in sample_indices:
                        points.append((x, y, z))
                except ValueError:
                    continue
        
        return points
    
    def find_nearest_points(self, position: np.ndarray, radius: float) -> np.ndarray:
        """
        Find all points within radius of given position.
        
        Args:
            position: 3D position [x, y, z]
            radius: Search radius
        
        Returns:
            Array of point indices within radius
        """
        if self.kdtree is None:
            return np.array([], dtype=int)
        
        indices = self.kdtree.query_ball_point(position, radius)
        return np.array(indices)
    
    def get_nearest_distance(self, position: np.ndarray) -> float:
        """
        Get distance to nearest point.
        
        Args:
            position: 3D position [x, y, z]
        
        Returns:
            Distance to nearest point
        """
        if self.kdtree is None or len(self.points) == 0:
            return float('inf')
        
        distance, _ = self.kdtree.query(position)
        return float(distance)
    
    def is_position_safe(self, position: np.ndarray, min_distance: float) -> bool:
        """
        Check if position is safe (not too close to any point).
        
        Args:
            position: 3D position [x, y, z]
            min_distance: Minimum safe distance
        
        Returns:
            True if position is safe
        """
        return self.get_nearest_distance(position) >= min_distance
    
    def get_bounds(self) -> Dict[str, Dict[str, float]]:
        """
        Get bounding box of point cloud.
        
        Returns:
            Dict with 'min' and 'max' containing {'x', 'y', 'z'}
        """
        if len(self.points) == 0:
            return {
                'min': {'x': 0, 'y': 0, 'z': 0},
                'max': {'x': 0, 'y': 0, 'z': 0}
            }
        
        min_vals = self.points.min(axis=0)
        max_vals = self.points.max(axis=0)
        
        return {
            'min': {'x': float(min_vals[0]), 'y': float(min_vals[1]), 'z': float(min_vals[2])},
            'max': {'x': float(max_vals[0]), 'y': float(max_vals[1]), 'z': float(max_vals[2])}
        }
    
    def get_center(self) -> Dict[str, float]:
        """Get center point of point cloud."""
        if len(self.points) == 0:
            return {'x': 0, 'y': 0, 'z': 0}
        
        center = self.points.mean(axis=0)
        return {'x': float(center[0]), 'y': float(center[1]), 'z': float(center[2])}
    
    def get_size(self) -> Dict[str, float]:
        """Get size of point cloud bounding box."""
        bounds = self.get_bounds()
        return {
            'x': bounds['max']['x'] - bounds['min']['x'],
            'y': bounds['max']['y'] - bounds['min']['y'],
            'z': bounds['max']['z'] - bounds['min']['z']
        }
    
    def _compute_density_grid(self):
        """Compute density grid for detecting solid objects."""
        if len(self.points) == 0:
            return
        
        bounds = self.get_bounds()
        min_x, min_y, min_z = bounds['min']['x'], bounds['min']['y'], bounds['min']['z']
        max_x, max_y, max_z = bounds['max']['x'], bounds['max']['y'], bounds['max']['z']
        
        # Create grid
        x_size = int((max_x - min_x) / self.density_resolution) + 1
        y_size = int((max_y - min_y) / self.density_resolution) + 1
        z_size = int((max_z - min_z) / self.density_resolution) + 1
        
        # Count points in each grid cell
        density_grid = np.zeros((x_size, y_size, z_size), dtype=np.int32)
        
        for point in self.points:
            x_idx = int((point[0] - min_x) / self.density_resolution)
            y_idx = int((point[1] - min_y) / self.density_resolution)
            z_idx = int((point[2] - min_z) / self.density_resolution)
            
            # Clamp to valid indices
            x_idx = max(0, min(x_size - 1, x_idx))
            y_idx = max(0, min(y_size - 1, y_idx))
            z_idx = max(0, min(z_size - 1, z_idx))
            
            density_grid[x_idx, y_idx, z_idx] += 1
        
        self.density_grid = density_grid
        self.density_bounds = bounds
        self.density_grid_size = (x_size, y_size, z_size)
    
    def get_density_at_position(self, position: np.ndarray, radius: float = 0.5) -> float:
        """
        Get point density at a given position.
        
        Args:
            position: 3D position [x, y, z]
            radius: Radius to check for points
        
        Returns:
            Density (number of points per unit volume)
        """
        if self.kdtree is None or len(self.points) == 0:
            return 0.0
        
        # Find points within radius
        indices = self.kdtree.query_ball_point(position, radius)
        point_count = len(indices)
        
        # Calculate density (points per unit volume)
        volume = (4.0 / 3.0) * np.pi * (radius ** 3)
        density = point_count / volume if volume > 0 else 0.0
        
        return density
    
    def is_position_in_solid(self, position: np.ndarray, density_threshold: float = 10.0) -> bool:
        """
        Check if position is in a solid object (high density region).
        
        Args:
            position: 3D position [x, y, z]
            density_threshold: Minimum density to consider solid (points per unit volume)
        
        Returns:
            True if position is in a solid object
        """
        density = self.get_density_at_position(position, radius=0.5)
        return density >= density_threshold
    
    def find_safe_position(self, desired_position: np.ndarray, search_radius: float = 2.0, 
                          density_threshold: float = 10.0) -> np.ndarray:
        """
        Find a safe position near desired position that avoids solid objects.
        
        Args:
            desired_position: Desired 3D position [x, y, z]
            search_radius: Radius to search for safe position
            density_threshold: Density threshold for solid objects
        
        Returns:
            Safe position (may be adjusted from desired position)
        """
        if len(self.points) == 0:
            return desired_position
        
        # Check if desired position is safe
        if not self.is_position_in_solid(desired_position, density_threshold):
            # Also check minimum distance
            min_safe_distance = 0.5  # Minimum safe distance
            if self.get_nearest_distance(desired_position) >= min_safe_distance:
                return desired_position
        
        # Search for safe position in nearby area
        # Try positions in a sphere around desired position
        num_samples = 20
        best_position = desired_position
        best_score = float('inf')
        
        for i in range(num_samples):
            # Sample random direction
            angle1 = np.random.uniform(0, 2 * np.pi)
            angle2 = np.random.uniform(0, np.pi)
            distance = np.random.uniform(0, search_radius)
            
            offset = np.array([
                distance * np.sin(angle2) * np.cos(angle1),
                distance * np.sin(angle2) * np.sin(angle1),
                distance * np.cos(angle2)
            ])
            
            candidate = desired_position + offset
            
            # Check if this position is safe
            if not self.is_position_in_solid(candidate, density_threshold):
                dist_to_nearest = self.get_nearest_distance(candidate)
                min_safe_distance = 0.5  # Minimum safe distance
                if dist_to_nearest >= min_safe_distance:
                    # Score: prefer positions closer to desired and further from obstacles
                    score = np.linalg.norm(candidate - desired_position) - dist_to_nearest
                    if score < best_score:
                        best_score = score
                        best_position = candidate
        
        return best_position

