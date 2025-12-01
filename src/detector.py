"""
Object detection module for identifying objects in Gaussian Splatting scenes.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np


class ObjectDetector:
    """Detects and identifies objects in the scene."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.detection_config = config.get('detection', {})
        self.scene_config = config['scene']
        self.output_config = config['output']
        
        # Setup paths
        self.base_dir = Path(self.output_config['base_dir'])
        self.scene_dir = self.base_dir / self.scene_config['scene_name']
        self.scene_dir.mkdir(parents=True, exist_ok=True)
    
    def detect_objects(self, scene_data: Dict) -> List[Dict]:
        """
        Detect objects in the scene.
        
        Args:
            scene_data: Scene metadata {center, size, radius}
        
        Returns:
            List of detected objects with positions and metadata
        """
        if not self.detection_config.get('enabled', False):
            return []
        
        method = self.detection_config.get('method', 'manual')
        
        if method == 'manual':
            return self._manual_detection(scene_data)
        elif method == 'automatic':
            return self._automatic_detection(scene_data)
        else:
            raise ValueError(f"Unknown detection method: {method}")
    
    def _manual_detection(self, scene_data: Dict) -> List[Dict]:
        """
        Manual object detection - returns predefined or user-specified objects.
        For now, returns example objects based on scene structure.
        """
        center = scene_data['center']
        size = scene_data['size']
        
        # Example: detect objects at key positions
        # In a real implementation, this could load from a file or use heuristics
        objects = [
            {
                'id': 'object_1',
                'name': 'Main Structure',
                'position': {
                    'x': center['x'],
                    'y': center['y'],
                    'z': center['z']
                },
                'confidence': 0.9,
                'type': 'structure'
            },
            {
                'id': 'object_2',
                'name': 'Side Feature',
                'position': {
                    'x': center['x'] + size['x'] * 0.3,
                    'y': center['y'],
                    'z': center['z']
                },
                'confidence': 0.7,
                'type': 'feature'
            }
        ]
        
        return objects
    
    def _automatic_detection(self, scene_data: Dict) -> List[Dict]:
        """
        Automatic object detection using scene analysis.
        This is a placeholder - in a real implementation, this would analyze
        the Gaussian Splatting data to identify clusters or features.
        """
        # Placeholder implementation
        # In practice, this would analyze the .ply file to find clusters
        # of Gaussian splats that represent distinct objects
        
        center = scene_data['center']
        size = scene_data['size']
        
        # Simple heuristic: divide scene into regions and detect objects
        objects = []
        num_regions = 4
        
        for i in range(num_regions):
            angle = (i / num_regions) * 2 * np.pi
            radius = min(size['x'], size['z']) * 0.3
            
            objects.append({
                'id': f'auto_object_{i+1}',
                'name': f'Region {i+1}',
                'position': {
                    'x': center['x'] + np.cos(angle) * radius,
                    'y': center['y'],
                    'z': center['z'] + np.sin(angle) * radius
                },
                'confidence': 0.6,
                'type': 'region'
            })
        
        return objects
    
    def save_detected_objects(self, objects: List[Dict]):
        """Save detected objects to JSON file."""
        output_path = self.scene_dir / "detected_objects.json"
        with open(output_path, 'w') as f:
            json.dump(objects, f, indent=2)
        print(f"Saved {len(objects)} detected objects to {output_path}")
    
    def select_objects_for_tour(self, objects: List[Dict], max_objects: int = 5) -> List[Dict]:
        """
        Select the most interesting objects for the object tour video.
        
        Args:
            objects: List of all detected objects
            max_objects: Maximum number of objects to include
        
        Returns:
            Selected objects for the tour
        """
        if not objects:
            return []
        
        # Sort by confidence and select top objects
        sorted_objects = sorted(objects, key=lambda x: x.get('confidence', 0), reverse=True)
        selected = sorted_objects[:max_objects]
        
        # Save selected objects
        output_path = self.scene_dir / "selected_objects.json"
        with open(output_path, 'w') as f:
            json.dump(selected, f, indent=2)
        print(f"Selected {len(selected)} objects for tour")
        
        return selected





