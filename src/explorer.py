"""
Scene exploration agent that analyzes the Gaussian Splatting scene
and determines optimal camera paths.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np


class SceneExplorer:
    """Explores and analyzes the scene to determine exploration strategy."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.scene_config = config['scene']
        self.output_config = config['output']
        
        # Setup paths
        self.base_dir = Path(self.output_config['base_dir'])
        self.scene_dir = self.base_dir / self.scene_config['scene_name']
        self.scene_dir.mkdir(parents=True, exist_ok=True)
    
    async def explore_scene(self, scene_data: Dict) -> Dict:
        """
        Analyze the scene and return exploration metadata.
        
        Args:
            scene_data: Scene metadata from renderer {center, size, radius}
        
        Returns:
            Exploration results with recommended camera settings
        """
        center = scene_data['center']
        size = scene_data['size']
        radius = scene_data['radius']
        
        # Calculate scene characteristics
        max_dim = max(size['x'], size['y'], size['z'])
        min_dim = min(size['x'], size['y'], size['z'])
        aspect_ratio = max_dim / min_dim if min_dim > 0 else 1.0
        
        # Determine if scene is more horizontal or vertical
        is_horizontal = size['x'] > size['y'] and size['z'] > size['y']
        is_vertical = size['y'] > size['x'] and size['y'] > size['z']
        
        # Recommend camera settings
        exploration_results = {
            'scene_center': center,
            'scene_size': size,
            'recommended_radius': radius,
            'max_dimension': max_dim,
            'aspect_ratio': aspect_ratio,
            'orientation': 'horizontal' if is_horizontal else ('vertical' if is_vertical else 'balanced'),
            'recommended_path_type': 'circular_orbit' if is_horizontal else 'spiral',
            'key_points': self._identify_key_points(center, size)
        }
        
        # Save exploration results
        results_path = self.scene_dir / "exploration_results.json"
        with open(results_path, 'w') as f:
            json.dump(exploration_results, f, indent=2)
        
        return exploration_results
    
    def _identify_key_points(self, center: Dict, size: Dict) -> List[Dict]:
        """Identify key points of interest in the scene."""
        cx, cy, cz = center['x'], center['y'], center['z']
        sx, sy, sz = size['x'], size['y'], size['z']
        
        # Generate key points at corners and center
        key_points = [
            {'name': 'center', 'position': {'x': cx, 'y': cy, 'z': cz}},
            {'name': 'top_front_right', 'position': {
                'x': cx + sx/2, 'y': cy + sy/2, 'z': cz + sz/2
            }},
            {'name': 'top_back_left', 'position': {
                'x': cx - sx/2, 'y': cy + sy/2, 'z': cz - sz/2
            }},
            {'name': 'bottom_center', 'position': {
                'x': cx, 'y': cy - sy/2, 'z': cz
            }}
        ]
        
        return key_points





