"""
Main pipeline for camera obstacle avoidance and scene exploration.
"""

import asyncio
import yaml
import sys
from pathlib import Path
from typing import Dict

from renderer import Renderer
from explorer import SceneExplorer
from detector import ObjectDetector
from path_planner import PathPlanner
from point_cloud import PointCloud


class CameraObstacleAvoidancePipeline:
    """Main pipeline for generating scene exploration videos."""
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """Initialize the pipeline with configuration."""
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(self.config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load point cloud for obstacle avoidance and 3D detection
        ply_path = Path(self.config['scene']['ply_file'])
        if not ply_path.is_absolute():
            ply_path = Path(__file__).parent.parent / ply_path
        
        point_cloud = None
        if ply_path.exists():
            try:
                print(f"Loading point cloud from {ply_path.name}...")
                # Limit to reasonable number of points for performance (sample if needed)
                max_points = 100000  # Adjust based on performance needs
                point_cloud = PointCloud.from_ply(ply_path, max_points=max_points)
                print(f"Loaded {len(point_cloud.points)} points from PLY file")
            except Exception as e:
                print(f"Warning: Could not load point cloud: {e}")
                print("Continuing without obstacle avoidance...")
        
        # Initialize modules (pass point cloud to renderer for 3D detection)
        self.renderer = Renderer(self.config, point_cloud=point_cloud)
        self.explorer = SceneExplorer(self.config)
        self.detector = ObjectDetector(self.config)
        self.path_planner = PathPlanner(self.config, point_cloud=point_cloud)
        
        # Output directory
        self.output_dir = Path(self.config['output']['base_dir']) / self.config['scene']['scene_name']
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    async def run(self):
        """Run the complete pipeline."""
        print("=" * 60)
        print("Camera Obstacle Avoidance Pipeline")
        print("=" * 60)
        
        # Step 1: Load scene and get metadata
        print("\n[1/5] Loading scene...")
        scene_data = await self._load_scene()
        
        # Step 2: Explore scene
        print("\n[2/5] Exploring scene...")
        exploration_results = await self.explorer.explore_scene(scene_data)
        print(f"Scene orientation: {exploration_results['orientation']}")
        print(f"Recommended path: {exploration_results['recommended_path_type']}")
        
        # Step 3: Detect objects (optional)
        # Check if we're using 3D direct detection mode - if so, skip manual detection entirely
        # (3D detections will be shown as boxes during panorama tour instead)
        detection_config = self.config.get('detection', {})
        detection_mode_3d = detection_config.get('detection_mode_3d', 'projection')
        yolo_3d_enabled = detection_config.get('yolo_3d_enabled', False)
        
        # Only generate object tour if NOT using 3D direct detection mode
        # (3D direct mode shows boxes during panorama, no need for separate tour)
        skip_object_tour = (yolo_3d_enabled and detection_mode_3d == 'direct')
        
        if skip_object_tour:
            print("\n[3/5] Skipping manual object detection (using 3D direct detection - boxes shown during panorama)")
            detected_objects = []
            selected_objects = []
        else:
            print("\n[3/5] Detecting objects...")
            detected_objects = self.detector.detect_objects(scene_data)
            if detected_objects:
                self.detector.save_detected_objects(detected_objects)
                selected_objects = self.detector.select_objects_for_tour(detected_objects)
            else:
                selected_objects = []
                print("Object detection disabled or no objects found")
        
        # Step 4: Generate panorama tour (required)
        print("\n[4/5] Generating panorama tour...")
        panorama_path = self.path_planner.generate_panorama_path(
            scene_data['center'],
            scene_data['size'],
            scene_data['radius'],
            self.config['rendering']['panorama_duration'],
            self.config['rendering']['fps']
        )
        
        panorama_video_path = self.output_dir / "panorama_tour.mp4"
        await self.renderer.render_frames(
            panorama_path,
            panorama_video_path,
            progress_callback=self._progress_callback
        )
        print(f"✓ Panorama tour saved to: {panorama_video_path}")
        
        # Step 5: Generate object tour (optional - 15% bonus)
        # Skip if using 3D direct detection mode (boxes shown during panorama instead)
        if selected_objects and not skip_object_tour:
            print("\n[5/5] Generating object tour...")
            object_tour_path = self.path_planner.generate_object_tour_path(
                scene_data['center'],
                selected_objects,
                self.config['rendering']['object_tour_duration'],
                self.config['rendering']['fps']
            )
            
            object_tour_video_path = self.output_dir / "object_tour.mp4"
            await self.renderer.render_frames(
                object_tour_path,
                object_tour_video_path,
                progress_callback=self._progress_callback
            )
            print(f"✓ Object tour saved to: {object_tour_video_path}")
        else:
            if skip_object_tour:
                print("\n[5/5] Skipping object tour (3D direct detection mode - boxes shown during panorama)")
            else:
                print("\n[5/5] Skipping object tour (no objects detected)")
        
        print("\n" + "=" * 60)
        print("Pipeline completed successfully!")
        print("=" * 60)
        print(f"\nOutput directory: {self.output_dir}")
        print(f"  - panorama_tour.mp4 (Required)")
        if selected_objects:
            print(f"  - object_tour.mp4 (Optional - 15% Bonus)")
            print(f"  - detected_objects.json (Optional - 15% Bonus)")
            print(f"  - selected_objects.json (Optional - 15% Bonus)")
    
    async def _load_scene(self) -> Dict:
        """Load the scene and return metadata."""
        # We need to create a temporary renderer to get scene data
        ply_path = Path(self.config['scene']['ply_file'])
        if not ply_path.is_absolute():
            ply_path = Path(__file__).parent.parent / ply_path
        
        if not ply_path.exists():
            raise FileNotFoundError(f"PLY file not found: {ply_path}")
        
        # Use renderer to load scene and get metadata
        from playwright.async_api import async_playwright
        
        html_path = await self.renderer._create_renderer_html(ply_path)
        
        async with async_playwright() as p:
            # Try Chromium first, fallback to Firefox if it crashes
            import platform
            is_mac_m1 = platform.system() == 'Darwin' and platform.machine() == 'arm64'
            
            browser_args = [
                '--no-sandbox',
                '--disable-setuid-sandbox',
                '--disable-dev-shm-usage',
            ]
            
            if is_mac_m1:
                # Enable Metal GPU acceleration on Mac M1
                print("🍎 Detected Mac M1 - Enabling Metal GPU acceleration")
                browser_args.extend([
                    '--enable-gpu',
                    '--use-gl=angle',
                    '--enable-accelerated-2d-canvas',
                ])
            else:
                browser_args.extend([
                    '--disable-accelerated-2d-canvas',
                    '--disable-gpu'
                ])
            
            browser = None
            try:
                browser = await p.chromium.launch(
                    headless=True,
                    args=browser_args,
                    timeout=600000
                )
            except Exception as e:
                print(f"Chromium launch failed: {e}")
                print("Trying Firefox as fallback...")
                try:
                    browser = await p.firefox.launch(
                        headless=True,
                        timeout=60000
                    )
                except Exception as e2:
                    print(f"Firefox launch also failed: {e2}")
                    raise RuntimeError("Failed to launch browser. Try: playwright install chromium")
            
            if browser is None:
                raise RuntimeError("Failed to launch browser")
            
            try:
                page = await browser.new_page()
                await page.set_viewport_size({
                    "width": self.config['rendering']['width'],
                    "height": self.config['rendering']['height']
                })
                
                # Set up console logging
                console_messages = self.renderer._setup_console_logging(page)
                print("=" * 60)
                print("Browser Console Logs (real-time):")
                print("=" * 60)
                
                # Use HTTP server (renderer should have started it)
                html_filename = html_path.name
                html_url = f"http://localhost:8000/{html_filename}"
                print(f"Loading {html_url}...")
                await page.goto(html_url, wait_until="domcontentloaded", timeout=30000)
                
                scene_data = await self.renderer._wait_for_scene_load(page, console_messages)
                return scene_data
                
            finally:
                await browser.close()
    
    def _progress_callback(self, current: int, total: int):
        """Progress callback for rendering."""
        if current % 30 == 0 or current == total:
            percentage = (current / total) * 100
            print(f"  Progress: {current}/{total} frames ({percentage:.1f}%)")


async def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Camera Obstacle Avoidance Pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    try:
        pipeline = CameraObstacleAvoidancePipeline(args.config)
        await pipeline.run()
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())

