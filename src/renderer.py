"""
Video rendering module for Gaussian Splatting scenes.
Uses Playwright to control a headless browser with THREE.js and Spark.js.
"""

import os
import json
import time
import asyncio
import platform
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from playwright.async_api import async_playwright, Page, Browser
import imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import http.server
import socketserver
import threading
from urllib.parse import urlparse
from tqdm import tqdm
import cv2


class SimpleHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Custom HTTP handler that serves files from multiple directories."""
    
    def __init__(self, *args, base_paths=None, **kwargs):
        self.base_paths = base_paths or []
        super().__init__(*args, **kwargs)
    
    def translate_path(self, path):
        """Translate URL path to file system path."""
        # Remove query string
        requested_path = urlparse(path).path.lstrip('/')
        
        # Ignore harmless browser/DevTools requests
        ignored_paths = [
            'favicon.ico',
            '.well-known/appspecific/com.chrome.devtools.json',
            'worker-',
            '.map',  # Source map files
        ]
        
        # Check if this is an ignored path
        should_ignore = False
        for ignored in ignored_paths:
            if ignored in requested_path:
                should_ignore = True
                break
        
        if should_ignore:
            # Return a dummy path that will result in 404 but we won't log it
            return str(Path('/dev/null'))
        
        # Try each base path
        for base_path in self.base_paths:
            base_path_obj = Path(base_path)
            full_path = base_path_obj / requested_path
            
            # Also try if it's a direct filename match
            if full_path.exists() and full_path.is_file():
                return str(full_path.absolute())
            
            # Try as filename in the directory
            filename_path = base_path_obj / requested_path.split('/')[-1]
            if filename_path.exists() and filename_path.is_file():
                return str(filename_path.absolute())
        
        # Fallback: try default behavior but only log non-favicon/non-ignored requests
        if not should_ignore:
            print(f"⚠️  HTTP Server: Could not find '{requested_path}' in base paths: {[str(p) for p in self.base_paths]}")
        return super().translate_path(path)
    
    def end_headers(self):
        # Add CORS headers
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, OPTIONS, HEAD')
        self.send_header('Access-Control-Allow-Headers', '*')
        # Important: Keep connection alive for large file transfers
        self.send_header('Connection', 'keep-alive')
        # Add content type for PLY files
        if self.path.endswith('.ply'):
            self.send_header('Content-Type', 'application/octet-stream')
        super().end_headers()
    
    def do_GET(self):
        """Override GET to add better error handling."""
        try:
            super().do_GET()
        except BrokenPipeError:
            # Client closed connection - this is normal for large files, ignore
            pass
        except Exception as e:
            print(f"Error serving file {self.path}: {e}")
            if not self.wfile.closed:
                try:
                    self.send_error(500, str(e))
                except:
                    pass
    
    def copyfile(self, source, outputfile):
        """Override to handle large files better."""
        # Use shutil.copyfileobj with larger buffer for better performance
        import shutil
        try:
            # Try to copy in large chunks
            shutil.copyfileobj(source, outputfile, length=16*1024*1024)  # 16MB chunks
        except Exception as e:
            # Fallback to default if there's an issue
            print(f"Warning: Large file copy failed, using default: {e}")
            super().copyfile(source, outputfile)
    
    def log_message(self, format, *args):
        """Override to show what files are being requested."""
        # Only log errors (4xx, 5xx) to reduce noise, but ignore harmless requests
        status_code = args[1] if len(args) > 1 else None
        request_path = args[0] if args else ''
        if status_code and status_code.startswith(('4', '5')):
            # Don't log harmless browser/DevTools requests
            ignored_patterns = [
                'favicon.ico',
                '.well-known',
                'worker-',
                '.map',
                'devtools',
            ]
            should_log = True
            for pattern in ignored_patterns:
                if pattern in request_path:
                    should_log = False
                    break
            if should_log:
                print(f"HTTP {status_code}: {request_path}")


class LocalHTTPServer:
    """Simple local HTTP server for serving files."""
    
    def __init__(self, port=8000, base_paths=None):
        self.port = port
        self.base_paths = base_paths or []
        self.server = None
        self.thread = None
    
    def start(self):
        """Start the HTTP server in a background thread."""
        handler = lambda *args, **kwargs: SimpleHTTPRequestHandler(
            *args, base_paths=self.base_paths, **kwargs
        )
        
        # Use ThreadingTCPServer for better handling of concurrent requests
        self.server = socketserver.ThreadingTCPServer(("", self.port), handler)
        self.server.allow_reuse_address = True
        # Increase timeout for large file transfers
        self.server.timeout = 300  # 5 minutes
        
        def serve():
            self.server.serve_forever()
        
        self.thread = threading.Thread(target=serve, daemon=True)
        self.thread.start()
        
        # Wait a bit for server to start
        time.sleep(0.5)
        return f"http://localhost:{self.port}"
    
    def stop(self):
        """Stop the HTTP server."""
        if self.server:
            self.server.shutdown()
            self.server.server_close()


class DetectionTracker:
    """Tracks detections across frames to stabilize class predictions."""
    
    def __init__(self, iou_threshold: float = 0.3, history_length: int = 5):
        self.iou_threshold = iou_threshold
        self.history_length = history_length
        self.tracks = {}  # track_id -> {'box': [x1,y1,x2,y2], 'class_history': [(class, conf, frame_idx)], 'last_frame': int}
        self.next_track_id = 0
        self.frame_idx = 0
    
    def _calculate_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """Calculate Intersection over Union (IoU) between two boxes."""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        # Calculate intersection
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        
        # Calculate union
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def update(self, detections: list) -> list:
        """
        Update tracker with new detections and return stabilized detections.
        
        Args:
            detections: List of (box, class_id, confidence) tuples
                       where box is [x1, y1, x2, y2]
        
        Returns:
            List of stabilized detections: (box, stable_class_id, confidence, track_id)
        """
        self.frame_idx += 1
        
        # Remove old tracks (not seen for too long)
        tracks_to_remove = []
        for track_id, track in self.tracks.items():
            if self.frame_idx - track['last_frame'] > self.history_length * 2:
                tracks_to_remove.append(track_id)
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
        
        # Match detections to existing tracks
        matched_tracks = set()
        matched_detections = set()
        stabilized_detections = []
        
        # Try to match each detection to an existing track
        for det_idx, (box, class_id, conf) in enumerate(detections):
            best_iou = 0.0
            best_track_id = None
            
            for track_id, track in self.tracks.items():
                if track_id in matched_tracks:
                    continue
                
                iou = self._calculate_iou(box, track['box'])
                if iou > best_iou and iou >= self.iou_threshold:
                    best_iou = iou
                    best_track_id = track_id
            
            if best_track_id is not None:
                # Match found - update track
                track = self.tracks[best_track_id]
                track['box'] = box  # Update position
                track['class_history'].append((class_id, conf, self.frame_idx))
                # Keep only recent history
                if len(track['class_history']) > self.history_length:
                    track['class_history'].pop(0)
                track['last_frame'] = self.frame_idx
                matched_tracks.add(best_track_id)
                matched_detections.add(det_idx)
                
                # Determine stable class using majority voting with confidence weighting
                class_votes = {}
                for hist_class, hist_conf, _ in track['class_history']:
                    if hist_class not in class_votes:
                        class_votes[hist_class] = 0
                    # Weight by confidence
                    class_votes[hist_class] += hist_conf
                
                # Get class with highest weighted votes
                stable_class = max(class_votes.items(), key=lambda x: x[1])[0]
                # Use average confidence for this class
                class_confs = [hist_conf for hist_class, hist_conf, _ in track['class_history'] 
                              if hist_class == stable_class]
                avg_conf = sum(class_confs) / len(class_confs) if class_confs else conf
                
                stabilized_detections.append((box, stable_class, avg_conf, best_track_id))
            else:
                # No match - create new track
                track_id = self.next_track_id
                self.next_track_id += 1
                self.tracks[track_id] = {
                    'box': box,
                    'class_history': [(class_id, conf, self.frame_idx)],
                    'last_frame': self.frame_idx
                }
                stabilized_detections.append((box, class_id, conf, track_id))
        
        # Keep unmatched tracks for a few frames (in case detection missed temporarily)
        for track_id, track in self.tracks.items():
            if track_id not in matched_tracks:
                # Use last known class from history
                if track['class_history']:
                    stable_class = max(
                        {c: sum(conf for c2, conf, _ in track['class_history'] if c2 == c) 
                         for c, _, _ in track['class_history']}.items(),
                        key=lambda x: x[1]
                    )[0]
                    class_confs = [conf for c, conf, _ in track['class_history'] if c == stable_class]
                    avg_conf = sum(class_confs) / len(class_confs) if class_confs else 0.5
                    stabilized_detections.append((track['box'], stable_class, avg_conf, track_id))
        
        return stabilized_detections


class Renderer:
    """Handles rendering of Gaussian Splatting scenes to video."""
    
    def __init__(self, config: Dict, point_cloud=None):
        self.config = config
        self.render_config = config['rendering']
        self.camera_config = config['camera']
        self.output_config = config['output']
        self.scene_config = config['scene']
        
        self.width = self.render_config['width']
        self.height = self.render_config['height']
        self.fps = self.render_config['fps']
        
        # Setup paths
        self.base_dir = Path(self.output_config['base_dir'])
        self.scene_dir = self.base_dir / self.scene_config['scene_name']
        self.scene_dir.mkdir(parents=True, exist_ok=True)
        
        # HTML template path
        self.html_template_path = Path(__file__).parent.parent / "renderer_template.html"
        
        # HTTP server for serving files
        self.http_server = None
        
        # Initialize detection tracker for stable class predictions
        detection_config = config.get('detection', {})
        self.detection_tracker = DetectionTracker(
            iou_threshold=detection_config.get('tracker_iou_threshold', 0.3),
            history_length=detection_config.get('tracker_history_length', 5)
        )
        
        # Initialize 3D detector if enabled
        self.detector_3d = None
        self._detections_3d_all = []  # Store all 3D detections
        if detection_config.get('enabled', False) and detection_config.get('yolo_3d_enabled', False):
            try:
                from .detector_3d import Detector3D
                if point_cloud is not None:
                    self.detector_3d = Detector3D(point_cloud, self.camera_config)
                    print("✓ 3D detection initialized with point cloud")
                else:
                    print("⚠️  3D detection enabled but no point cloud available")
            except ImportError:
                try:
                    # Fallback to absolute import
                    from detector_3d import Detector3D
                    if point_cloud is not None:
                        self.detector_3d = Detector3D(point_cloud, self.camera_config)
                        print("✓ 3D detection initialized with point cloud")
                    else:
                        print("⚠️  3D detection enabled but no point cloud available")
                except ImportError as e:
                    print(f"⚠️  Failed to import 3D detector: {e}")
            except Exception as e:
                print(f"⚠️  Failed to initialize 3D detector: {e}")
        
        # Initialize YOLO model if detection is enabled
        self.yolo_model = None
        if detection_config.get('enabled', False) and detection_config.get('yolo_enabled', True):
            try:
                from ultralytics import YOLO
                model_name = detection_config.get('yolo_model', 'yolov8n.pt')
                print(f"Loading YOLO model: {model_name}")
                self.yolo_model = YOLO(model_name)
                print("✓ YOLO model loaded successfully")
            except ImportError:
                print("⚠️  ultralytics not installed. Install with: pip install ultralytics")
            except Exception as e:
                print(f"⚠️  Failed to load YOLO model: {e}")
                print("   Continuing without YOLO detection...")
        
    async def _create_renderer_html(self, ply_path: Path) -> Path:
        """Create the renderer HTML file with the correct PLY path."""
        # Verify PLY file exists
        if not ply_path.exists():
            raise FileNotFoundError(f"PLY file not found: {ply_path}")
        
        file_size_mb = ply_path.stat().st_size / 1024 / 1024
        print(f"PLY file: {ply_path.name} ({file_size_mb:.1f} MB)")
        
        # Copy PLY file to scene directory for simpler serving
        scene_ply_path = self.scene_dir / ply_path.name
        if not scene_ply_path.exists() or scene_ply_path.stat().st_size != ply_path.stat().st_size:
            print(f"Copying PLY file to scene directory...")
            import shutil
            shutil.copy2(ply_path, scene_ply_path)
            print(f"PLY file copied to: {scene_ply_path}")
        
        # Read template
        if not self.html_template_path.exists():
            raise FileNotFoundError(f"HTML template not found: {self.html_template_path}")
        
        with open(self.html_template_path, 'r') as f:
            html_content = f.read()
        
        # Start HTTP server if not already running (serve only from scene directory)
        if not self.http_server:
            # Serve only from scene directory where both HTML and PLY are now located
            base_paths = [self.scene_dir]
            
            print(f"HTTP server base path: {self.scene_dir}")
            self.http_server = LocalHTTPServer(port=8000, base_paths=base_paths)
            base_url = self.http_server.start()
            print(f"Started local HTTP server on {base_url}")
        
        # Use simple relative path - file is in same directory as HTML
        ply_filename = ply_path.name
        ply_url = f"/{ply_filename}"  # Simple path from scene directory
        print(f"PLY file URL: {ply_url} (served from: {scene_ply_path})")
        
        html_content = html_content.replace('{{PLY_PATH}}', ply_url)
        html_content = html_content.replace('{{WIDTH}}', str(self.width))
        html_content = html_content.replace('{{HEIGHT}}', str(self.height))
        html_content = html_content.replace('{{FOV}}', str(self.camera_config['fov']))
        
        # Write to scene directory
        html_path = self.scene_dir / "renderer.html"
        with open(html_path, 'w') as f:
            f.write(html_content)
        
        return html_path
    
    def _setup_console_logging(self, page: Page) -> list:
        """Set up comprehensive console logging for debugging."""
        console_messages = []
        
        def handle_console(msg):
            # Filter out GPU/WebGL warnings FIRST (harmless when using software rendering)
            text_lower = msg.text.lower()
            if any(term in text_lower for term in ['gpu stall', 'webgl', 'gl driver', 'readpixels', 'close_path', 'gl_close_path']):
                # Don't print or log these warnings, they're expected with software rendering
                return
            
            timestamp = time.strftime("%H:%M:%S")
            # Include location if available
            location = ""
            if msg.location:
                location = f" ({msg.location.get('url', '')}:{msg.location.get('lineNumber', '')})"
            log_entry = f"[{timestamp}] {msg.type.upper()}: {msg.text}{location}"
            console_messages.append(log_entry)
            
            # Print to console in real-time
            if msg.type == 'error':
                print(f"❌ {log_entry}")
            elif msg.type == 'warning':
                print(f"⚠️  {log_entry}")
            elif msg.type == 'log' or msg.type == 'info':
                print(f"ℹ️  {log_entry}")
            else:
                print(f"   {log_entry}")
        
        def handle_page_error(error):
            timestamp = time.strftime("%H:%M:%S")
            log_entry = f"[{timestamp}] PAGE_ERROR: {error}"
            console_messages.append(log_entry)
            print(f"🔴 {log_entry}")
        
        def handle_request_failed(request):
            timestamp = time.strftime("%H:%M:%S")
            url = request.url
            failure = request.failure
            log_entry = f"[{timestamp}] REQUEST_FAILED: {url} - {failure}"
            console_messages.append(log_entry)
            print(f"🔴 {log_entry}")
        
        page.on("console", handle_console)
        page.on("pageerror", handle_page_error)
        page.on("requestfailed", handle_request_failed)
        
        return console_messages
    
    async def _wait_for_scene_load(self, page: Page, console_messages: list = None, timeout: int = 900000) -> Dict:
        """Wait for the scene to load and return scene metadata."""
        if console_messages is None:
            console_messages = []
        
        try:
            # Wait for page to be fully loaded and libraries to be available
            print("Waiting for page and libraries to load...")
            await page.wait_for_load_state("networkidle", timeout=60000)
            
            # Check if libraries loaded
            libraries_loaded = await page.evaluate("""() => {
                return typeof THREE !== 'undefined' && typeof SplatMesh !== 'undefined';
            }""")
            
            if not libraries_loaded:
                print("Warning: Libraries may not have loaded. Checking console...")
                await page.wait_for_timeout(5000)  # Give it more time
            
            timeout_minutes = timeout / 1000 / 60
            print(f"Loading PLY file (timeout: {timeout_minutes:.1f} minutes)...")
            
            # Progress indicator
            progress_interval = None
            try:
                progress_interval = await page.evaluate("""() => {
                    let progressCount = 0;
                    return setInterval(() => {
                        progressCount++;
                        if (progressCount % 10 === 0) {
                            console.log(`Still loading... (${progressCount * 2}s elapsed)`);
                        }
                    }, 2000);
                }""")
            except:
                pass
            
            scene_data = await page.evaluate("""async () => {
                return new Promise((resolve, reject) => {
                    const timeout = setTimeout(() => {
                        reject(new Error('Scene loading timeout. Check browser console for errors.'));
                    }, """ + str(timeout) + """);

                    window.addEventListener('scene-loaded', () => {
                        clearTimeout(timeout);
                        if (window.progressInterval) clearInterval(window.progressInterval);
                        resolve({
                            center: {
                                x: window.sceneCenter.x,
                                y: window.sceneCenter.y,
                                z: window.sceneCenter.z
                            },
                            size: {
                                x: window.sceneSize.x,
                                y: window.sceneSize.y,
                                z: window.sceneSize.z
                            },
                            radius: window.cameraRadius
                        });
                    }, { once: true });

                    window.addEventListener('scene-error', (e) => {
                        clearTimeout(timeout);
                        if (window.progressInterval) clearInterval(window.progressInterval);
                        reject(e.detail || new Error('Scene loading error'));
                    }, { once: true });

                    if (window.sceneReady) {
                        clearTimeout(timeout);
                        if (window.progressInterval) clearInterval(window.progressInterval);
                        resolve({
                            center: {
                                x: window.sceneCenter.x,
                                y: window.sceneCenter.y,
                                z: window.sceneCenter.z
                            },
                            size: {
                                x: window.sceneSize.x,
                                y: window.sceneSize.y,
                                z: window.sceneSize.z
                            },
                            radius: window.cameraRadius
                        });
                    }
                });
            }""")
            
            if progress_interval:
                await page.evaluate("""(interval) => {
                    if (interval) clearInterval(interval);
                }""", progress_interval)
            
            # Save console log even on success
            if console_messages:
                log_file = self.scene_dir / "browser_console.log"
                try:
                    with open(log_file, 'w') as f:
                        f.write("\n".join(console_messages))
                    print(f"\nConsole log saved to: {log_file}")
                except:
                    pass
            
            return scene_data
        except Exception as e:
            # Print all console messages for debugging
            print("\n" + "=" * 60)
            print("Full Browser Console Log:")
            print("=" * 60)
            if console_messages:
                for msg in console_messages:
                    print(f"  {msg}")
            else:
                print("  (No console messages captured)")
            print("=" * 60)
            
            # Save console log to file for later inspection
            log_file = self.scene_dir / "browser_console.log"
            try:
                with open(log_file, 'w') as f:
                    f.write("\n".join(console_messages))
                print(f"\nConsole log saved to: {log_file}")
            except:
                pass
            
            # Check for specific errors
            error_info = str(e)
            if "timeout" in error_info.lower():
                raise RuntimeError(
                    f"Scene loading timed out after {timeout/1000:.0f}s. "
                    f"Check browser console messages above for details. "
                    f"If SuperSplat loads it quickly, there may be an issue with Spark.js CDN or file path."
                )
            raise RuntimeError(f"Failed to load scene: {e}")
    
    def _draw_detections_on_image(self, img: np.ndarray, results, confidence_threshold: float) -> np.ndarray:
        """
        Draw bounding boxes from YOLO results on an image with improved visibility.
        
        Args:
            img: Input image (BGR format)
            results: YOLO detection results
            confidence_threshold: Confidence threshold for filtering detections
        
        Returns:
            Annotated image with bounding boxes
        """
        annotated_img = img.copy()
        
        # Color palette for different object classes (BGR format)
        # Use distinct colors for better visibility
        colors = [
            (0, 255, 0),    # Green - default
            (255, 0, 0),    # Blue
            (0, 0, 255),    # Red
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
            (128, 0, 128),  # Purple
            (255, 165, 0),  # Orange
        ]
        
        # Font settings for better readability
        font_scale = 0.8  # Larger font
        font_thickness = 2  # Thicker text
        box_thickness = 3  # Thicker boxes
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get box coordinates and confidence
                conf = float(box.conf[0])
                if conf < confidence_threshold:
                    continue
                
                # Get class name
                cls = int(box.cls[0])
                class_name = self.yolo_model.names[cls]
                
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Choose color based on class (cycle through colors)
                color = colors[cls % len(colors)]
                
                # Draw bounding box with thicker lines
                cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, box_thickness)
                
                # Create label - show class name prominently, confidence as secondary info
                label = f"{class_name.upper()}"  # Uppercase for visibility
                conf_label = f"{conf:.1%}"  # Show as percentage
                
                # Get text size for main label
                (label_width, label_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
                )
                
                # Get text size for confidence label
                (conf_width, conf_height), _ = cv2.getTextSize(
                    conf_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7, font_thickness - 1
                )
                
                # Calculate label position (above box, ensure it's visible)
                label_y = max(y1 - 5, label_height + 5)
                
                # Draw label background with padding for better visibility
                padding = 5
                bg_x1 = x1 - padding
                bg_y1 = label_y - label_height - padding
                bg_x2 = x1 + max(label_width, conf_width) + padding * 2
                bg_y2 = label_y + padding
                
                # Ensure background doesn't go off screen
                bg_x1 = max(0, bg_x1)
                bg_y1 = max(0, bg_y1)
                bg_x2 = min(annotated_img.shape[1], bg_x2)
                bg_y2 = min(annotated_img.shape[0], bg_y2)
                
                # Draw semi-transparent background for better contrast
                overlay = annotated_img.copy()
                cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
                cv2.addWeighted(overlay, 0.7, annotated_img, 0.3, 0, annotated_img)
                
                # Draw solid border around label background
                cv2.rectangle(annotated_img, (bg_x1, bg_y1), (bg_x2, bg_y2), color, 2)
                
                # Draw main label text (white for contrast)
                cv2.putText(
                    annotated_img,
                    label,
                    (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),  # White text
                    font_thickness,
                    cv2.LINE_AA  # Anti-aliased text
                )
                
                # Draw confidence below main label (smaller, lighter)
                cv2.putText(
                    annotated_img,
                    conf_label,
                    (x1, label_y + conf_height + 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale * 0.7,
                    (200, 200, 200),  # Light gray
                    font_thickness - 1,
                    cv2.LINE_AA
                )
        
        return annotated_img
    
    def _draw_stabilized_detections(self, img: np.ndarray, stabilized_detections: list, confidence_threshold: float) -> np.ndarray:
        """
        Draw stabilized detections with consistent class labels.
        
        Args:
            img: Input image (BGR format)
            stabilized_detections: List of (box, stable_cls, stable_conf, track_id) tuples
            confidence_threshold: Confidence threshold for filtering
        
        Returns:
            Annotated image with bounding boxes
        """
        annotated_img = img.copy()
        
        # Color palette for different object classes (BGR format)
        colors = [
            (0, 255, 0),    # Green - default
            (255, 0, 0),    # Blue
            (0, 0, 255),    # Red
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
            (128, 0, 128),  # Purple
            (255, 165, 0),  # Orange
        ]
        
        font_scale = 0.8
        font_thickness = 2
        box_thickness = 3
        
        for box, stable_cls, stable_conf, track_id in stabilized_detections:
            if stable_conf < confidence_threshold:
                continue
            
            # Get class name (handle case when YOLO is disabled)
            if self.yolo_model is not None:
                class_name = self.yolo_model.names[stable_cls]
            else:
                class_name = f"class_{stable_cls}"
            
            x1, y1, x2, y2 = box
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            color = colors[stable_cls % len(colors)]
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, box_thickness)
            
            label = f"{class_name.upper()}"
            conf_label = f"{stable_conf:.1%}"
            
            (label_width, label_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
            )
            
            (conf_width, conf_height), _ = cv2.getTextSize(
                conf_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7, font_thickness - 1
            )
            
            label_y = max(y1 - 5, label_height + 5)
            padding = 5
            bg_x1 = max(0, x1 - padding)
            bg_y1 = max(0, label_y - label_height - padding)
            bg_x2 = min(annotated_img.shape[1], x1 + max(label_width, conf_width) + padding * 2)
            bg_y2 = min(annotated_img.shape[0], label_y + padding)
            
            overlay = annotated_img.copy()
            cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
            cv2.addWeighted(overlay, 0.7, annotated_img, 0.3, 0, annotated_img)
            
            cv2.rectangle(annotated_img, (bg_x1, bg_y1), (bg_x2, bg_y2), color, 2)
            
            cv2.putText(
                annotated_img,
                label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                font_thickness,
                cv2.LINE_AA
            )
            
            cv2.putText(
                annotated_img,
                conf_label,
                (x1, label_y + conf_height + 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale * 0.7,
                (200, 200, 200),
                font_thickness - 1,
                cv2.LINE_AA
            )
        
        return annotated_img
    
    def _draw_3d_detections(self, img: np.ndarray, detections_3d: list, camera_state: Dict) -> np.ndarray:
        """
        Draw 3D detections by projecting them to 2D screen coordinates.
        
        Args:
            img: Input image (BGR format)
            detections_3d: List of 3D detection dictionaries
            camera_state: Camera state with position and target
        
        Returns:
            Annotated image with bounding boxes
        """
        if self.detector_3d is None or len(detections_3d) == 0:
            return img
        
        annotated_img = img.copy()
        
        # Color palette for different object classes (BGR format)
        colors = [
            (0, 255, 0),    # Green - default
            (255, 0, 0),    # Blue
            (0, 0, 255),    # Red
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
            (128, 0, 128),  # Purple
            (255, 165, 0),  # Orange
        ]
        
        font_scale = 0.8
        font_thickness = 2
        box_thickness = 3
        
        boxes_drawn = 0
        boxes_skipped_projection = 0
        boxes_skipped_invalid = 0
        
        for i, det_3d in enumerate(detections_3d):
            # Project 3D bbox to 2D
            bbox_2d = self.detector_3d.project_3d_to_2d(
                det_3d['bbox_3d'],
                camera_state['position'],
                camera_state['target'],
                self.width,
                self.height
            )
            
            if bbox_2d is None:
                boxes_skipped_projection += 1
                continue
            
            x1, y1, x2, y2 = bbox_2d.astype(int)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(self.width - 1, x2), min(self.height - 1, y2)
            
            # Skip if bbox is too small or invalid
            if x2 <= x1 or y2 <= y1:
                boxes_skipped_invalid += 1
                continue
            
            boxes_drawn += 1
            
            class_name = det_3d.get('class', 'object')
            confidence = det_3d.get('confidence_3d', 0.5)
            
            # Choose color based on class name hash
            color_idx = hash(class_name) % len(colors)
            color = colors[color_idx]
            
            # Draw bounding box
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, box_thickness)
            
            # Create label
            label = f"{class_name.upper()}"
            conf_label = f"{confidence:.1%}"
            
            (label_width, label_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
            )
            
            (conf_width, conf_height), _ = cv2.getTextSize(
                conf_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7, font_thickness - 1
            )
            
            label_y = max(y1 - 5, label_height + 5)
            padding = 5
            bg_x1 = max(0, x1 - padding)
            bg_y1 = max(0, label_y - label_height - padding)
            bg_x2 = min(annotated_img.shape[1], x1 + max(label_width, conf_width) + padding * 2)
            bg_y2 = min(annotated_img.shape[0], label_y + padding)
            
            # Draw semi-transparent background
            overlay = annotated_img.copy()
            cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
            cv2.addWeighted(overlay, 0.7, annotated_img, 0.3, 0, annotated_img)
            
            # Draw border
            cv2.rectangle(annotated_img, (bg_x1, bg_y1), (bg_x2, bg_y2), color, 2)
            
            # Draw text
            cv2.putText(
                annotated_img,
                label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                font_thickness,
                cv2.LINE_AA
            )
            
            cv2.putText(
                annotated_img,
                conf_label,
                (x1, label_y + conf_height + 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale * 0.7,
                (200, 200, 200),
                font_thickness - 1,
                cv2.LINE_AA
            )
        
        # Debug output
        if len(detections_3d) > 0:
            print(f"  [3D Drawing] {len(detections_3d)} detections: {boxes_drawn} drawn, {boxes_skipped_projection} skipped (projection failed), {boxes_skipped_invalid} skipped (invalid bbox)")
        
        return annotated_img
    
    def _detect_and_draw_objects(self, frame_path: Path, camera_state: Optional[Dict] = None) -> Optional[Any]:
        """
        Run YOLO object detection on a frame and draw bounding boxes.
        Optionally performs 3D projection if 3D detection is enabled.
        
        Args:
            frame_path: Path to the frame image file
            camera_state: Optional camera state with position and target for 3D projection
        
        Returns:
            YOLO detection results (or None if detection failed)
        """
        # Read the image (already rotated 180 degrees from screenshot)
        img = cv2.imread(str(frame_path))
        if img is None:
            return None
        
        # Initialize variables
        results = None
        stabilized_detections = []
        detections_3d = []
        
        # Get detection config
        detection_config = self.config.get('detection', {})
        confidence_threshold = detection_config.get('confidence_threshold', 0.15)
        
        try:
            # Run 2D YOLO detection if enabled
            if self.yolo_model is not None:
                # Image is already rotated 180 degrees, so use it directly for detection
                iou_threshold = detection_config.get('iou_threshold', 0.45)  # NMS IoU threshold
                imgsz = detection_config.get('imgsz', 1280)  # Larger image size for better detection
                
                # Enhance image for better detection
                # Apply stronger contrast enhancement and sharpening
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                
                # Stronger CLAHE for better contrast
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                l = clahe.apply(l)
                
                # Apply slight sharpening to enhance edges (subtle)
                kernel = np.array([[-0.1, -0.1, -0.1],
                                  [-0.1,  1.9, -0.1],
                                  [-0.1, -0.1, -0.1]])
                l = cv2.filter2D(l, -1, kernel)
                
                enhanced_img = cv2.merge([l, a, b])
                enhanced_img = cv2.cvtColor(enhanced_img, cv2.COLOR_LAB2BGR)
                
                # Additional brightness/contrast adjustment
                alpha = 1.1  # Contrast control (1.0-3.0)
                beta = 10    # Brightness control (0-100)
                enhanced_img = cv2.convertScaleAbs(enhanced_img, alpha=alpha, beta=beta)
                
                # Run YOLO detection with optimized parameters for better detection
                results = self.yolo_model(
                    enhanced_img,
                    conf=confidence_threshold,  # Confidence threshold
                    iou=iou_threshold,  # NMS IoU threshold (lower = keep more overlapping boxes)
                    imgsz=imgsz,  # Larger image size for better small object detection
                    verbose=False,
                    agnostic_nms=False,  # Class-agnostic NMS
                    max_det=500,  # Increased max detections for more objects
                    half=False,  # Use full precision
                    augment=False,  # Disable augmentation for consistent results
                    retina_masks=False  # Faster processing
                )
                
                # Print detection summary for debugging (only on detection frames)
                total_detections = sum(len(result.boxes) for result in results)
                if total_detections > 0:
                    detected_classes = {}
                    for result in results:
                        for box in result.boxes:
                            try:
                                cls = int(box.cls[0])
                                class_name = self.yolo_model.names[cls]
                                conf = float(box.conf[0])
                                # Store max confidence for each class
                                if class_name not in detected_classes or conf > detected_classes[class_name]:
                                    detected_classes[class_name] = conf
                            except (IndexError, AttributeError, KeyError) as e:
                                # Skip boxes with invalid structure
                                continue
                    
                    # Show top detections sorted by confidence
                    sorted_classes = sorted(detected_classes.items(), key=lambda x: x[1], reverse=True)
                    top_classes = [f"{name} ({conf:.0%})" for name, conf in sorted_classes[:10]]
                    if len(sorted_classes) > 10:
                        top_classes.append(f"... and {len(sorted_classes) - 10} more")
                    print(f"  Frame {frame_path.name}: {total_detections} detections - {', '.join(top_classes)}")
                
                # Extract detections for tracking
                detections = []
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        try:
                            conf = float(box.conf[0])
                            if conf < confidence_threshold:
                                continue
                            cls = int(box.cls[0])
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            detections.append((np.array([x1, y1, x2, y2]), cls, conf))
                        except (IndexError, AttributeError, KeyError) as e:
                            # Skip boxes with invalid structure
                            continue
                
                # Use tracker to stabilize detections across frames
                stabilized_detections = self.detection_tracker.update(detections)
            
            # Perform 3D detection if enabled and camera state is available
            # This runs regardless of whether YOLO is enabled (for direct mode)
            if self.detector_3d is not None and camera_state is not None:
                try:
                    detection_config = self.config.get('detection', {})
                    detection_mode_3d = detection_config.get('detection_mode_3d', 'projection')  # 'projection' or 'direct'
                    yolo_enabled = detection_config.get('yolo_enabled', True)
                    
                    # If YOLO is disabled, force direct mode
                    if not yolo_enabled:
                        detection_mode_3d = 'direct'
                    
                    if detection_mode_3d == 'direct':
                        # Direct 3D detection from point cloud (YOLO3D-style)
                        detections_3d = self.detector_3d.detect_3d_objects_direct(
                            camera_state['position'],
                            camera_state['target'],
                            view_radius=detection_config.get('view_radius_3d', 20.0),
                            min_points=detection_config.get('min_points_3d', 50),
                            eps=detection_config.get('cluster_eps_3d', 0.8),
                            min_samples=detection_config.get('min_samples_3d', 15),
                            max_object_size=detection_config.get('max_object_size_3d', None),
                            max_horizontal_size=detection_config.get('max_horizontal_size_3d', None),
                            debug=True  # Enable debug output
                        )
                        
                        if detections_3d:
                            classes = [d['class'] for d in detections_3d]
                            print(f"  Frame {frame_path.name}: {len(detections_3d)} 3D objects detected - {', '.join(set(classes))}")
                        else:
                            print(f"  Frame {frame_path.name}: No 3D objects detected")
                    else:
                        # Project 2D detections to 3D (requires YOLO to be enabled)
                        if self.yolo_model is None:
                            print(f"⚠️  Projection mode requires YOLO to be enabled. Switching to direct mode.")
                            detections_3d = self.detector_3d.detect_3d_objects_direct(
                                camera_state['position'],
                                camera_state['target'],
                                view_radius=detection_config.get('view_radius_3d', 20.0),
                                min_points=detection_config.get('min_points_3d', 50),
                                eps=detection_config.get('cluster_eps_3d', 0.8),
                                min_samples=detection_config.get('min_samples_3d', 15),
                                max_object_size=detection_config.get('max_object_size_3d', None),
                                max_horizontal_size=detection_config.get('max_horizontal_size_3d', None),
                                debug=True
                            )
                        else:
                            detections_2d = []
                            for box, stable_cls, stable_conf, track_id in stabilized_detections:
                                if stable_conf >= confidence_threshold:
                                    x1, y1, x2, y2 = box
                                    detections_2d.append({
                                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                                        'class': self.yolo_model.names[stable_cls],
                                        'confidence': float(stable_conf)
                                    })
                            
                            # Project to 3D
                            if detections_2d:
                                detections_3d = self.detector_3d.detect_3d_objects_from_2d(
                                    detections_2d,
                                    camera_state['position'],
                                    camera_state['target'],
                                    self.width,
                                    self.height
                                )
                                
                                if detections_3d:
                                    print(f"  Frame {frame_path.name}: {len(detections_3d)} 3D objects projected from 2D")
                except Exception as e:
                    print(f"⚠️  3D detection failed: {e}")
                    import traceback
                    traceback.print_exc()
            
            # Draw stabilized detections directly (2D YOLO detections)
            annotated_img = self._draw_stabilized_detections(img, stabilized_detections, confidence_threshold)
            
            # Draw 3D detections if available (for direct mode or projection mode)
            if len(detections_3d) > 0 and camera_state is not None:
                print(f"  Frame {frame_path.name}: Drawing {len(detections_3d)} 3D detections")
                annotated_img = self._draw_3d_detections(annotated_img, detections_3d, camera_state)
            elif self.detector_3d is not None and camera_state is not None:
                # Debug: check why detections aren't being drawn
                detection_config = self.config.get('detection', {})
                if detection_config.get('yolo_3d_enabled', False):
                    print(f"  Frame {frame_path.name}: 3D detection enabled but no detections found (detector_3d={self.detector_3d is not None}, camera_state={camera_state is not None}, detections_3d={len(detections_3d) if detections_3d else 0})")
            
            # Save the annotated image back (already rotated 180 degrees)
            cv2.imwrite(str(frame_path), annotated_img)
            
            # Store 3D detections if available
            if detections_3d:
                # Store in results for later use
                if not hasattr(self, '_detections_3d_all'):
                    self._detections_3d_all = []
                self._detections_3d_all.append({
                    'frame': frame_path.name,
                    'camera_state': camera_state,
                    'detections_3d': detections_3d
                })
            
            # Return original results for compatibility (but drawing uses stabilized)
            return results
            
        except Exception as e:
            print(f"⚠️  YOLO detection failed for frame {frame_path.name}: {e}")
            import traceback
            traceback.print_exc()
            # Continue without detection if it fails
            return None
    
    async def render_frames(
        self, 
        camera_path: List[Dict], 
        output_video_path: Path,
        progress_callback: Optional[callable] = None,
        max_frames: Optional[int] = None
    ) -> Path:
        """
        Render frames following a camera path and compile into video.
        
        Args:
            camera_path: List of camera positions/orientations
            output_video_path: Path to save the output video
            progress_callback: Optional callback function(frame_num, total_frames)
            max_frames: Optional limit on number of frames to render (for testing)
        
        Returns:
            Path to the output video
        """
        # Limit frames if specified (for testing)
        if max_frames is None:
            max_frames = self.render_config.get('test_frames')
        
        if max_frames and max_frames > 0:
            camera_path = camera_path[:max_frames]
            print(f"⚠️  TEST MODE: Rendering only first {max_frames} frames")
        ply_path = Path(self.scene_config['ply_file'])
        if not ply_path.is_absolute():
            ply_path = Path(__file__).parent.parent / ply_path
        
        # Create renderer HTML
        html_path = await self._create_renderer_html(ply_path)
        
        # Launch browser with fallback options
        async with async_playwright() as p:
            # Try Chromium first, fallback to Firefox if it crashes
            browser = None
            browser_type = None
            
            # Configure GPU acceleration based on platform
            is_mac_m1 = platform.system() == 'Darwin' and platform.machine() == 'arm64'
            
            browser_args = [
                '--no-sandbox',
                '--disable-setuid-sandbox',
                '--disable-dev-shm-usage',
                '--disable-web-security',
                '--disable-features=IsolateOrigins,site-per-process'
            ]
            
            if is_mac_m1:
                # Enable Metal GPU acceleration on Mac M1
                print("🍎 Detected Mac M1 - Enabling Metal GPU acceleration")
                browser_args.extend([
                    '--enable-gpu',
                    '--use-gl=angle',  # Use ANGLE with Metal backend
                    '--enable-accelerated-2d-canvas',
                    '--enable-accelerated-video-decode',
                    '--enable-accelerated-video-encode',
                ])
            else:
                # Use software rendering for other platforms (or if GPU fails)
                print("⚠️  Using software rendering (SwiftShader)")
                browser_args.extend([
                    '--disable-gpu',
                    '--use-gl=swiftshader',
                    '--disable-accelerated-2d-canvas',
                    '--disable-accelerated-video-decode',
                    '--disable-accelerated-video-encode',
                ])
            
            # Try Chromium with GPU acceleration on Mac M1, software rendering otherwise
            try:
                browser = await p.chromium.launch(
                    headless=True,
                    args=browser_args,
                    timeout=60000
                )
                browser_type = 'chromium'
            except Exception as e:
                print(f"Chromium launch failed: {e}")
                print("Trying Firefox as fallback...")
                try:
                    browser = await p.firefox.launch(
                        headless=True,
                        timeout=60000
                    )
                    browser_type = 'firefox'
                except Exception as e2:
                    print(f"Firefox launch also failed: {e2}")
                    raise RuntimeError("Failed to launch any browser. Try: playwright install chromium")
            
            if browser is None:
                raise RuntimeError("Failed to launch browser")
            
            try:
                page = await browser.new_page()
                await page.set_viewport_size({"width": self.width, "height": self.height})
                
                # Set up console logging BEFORE loading the page
                console_messages = self._setup_console_logging(page)
                print("=" * 60)
                print("Browser Console Logs (real-time):")
                print("=" * 60)
                
                # Load the renderer HTML via HTTP server
                html_filename = html_path.name
                html_url = f"http://localhost:8000/{html_filename}"
                print(f"Loading {html_url}...")
                await page.goto(html_url, wait_until="domcontentloaded", timeout=30000)
                print("Page loaded, waiting for libraries and scene...")
                
                # Wait for scene to load
                print("Waiting for scene to load...")
                scene_data = await self._wait_for_scene_load(page, console_messages)
                print(f"Scene loaded! Center: {scene_data['center']}, Size: {scene_data['size']}")
                
                # Wait for stabilization
                await page.wait_for_timeout(1000)
                
                # Render frames
                total_frames = len(camera_path)
                frames_dir = self.scene_dir / "temp_frames"
                frames_dir.mkdir(exist_ok=True)
                
                print(f"Rendering {total_frames} frames...")
                # Create progress bar
                pbar = tqdm(total=total_frames, desc="Rendering frames", unit="frame", 
                           bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
                
                # Reset tracker for new video to ensure clean tracking
                detection_config = self.config.get('detection', {})
                self.detection_tracker = DetectionTracker(
                    iou_threshold=detection_config.get('tracker_iou_threshold', 0.3),
                    history_length=detection_config.get('tracker_history_length', 5)
                )
                
                # Store last detection results to persist boxes between detection frames
                # Use a list to keep multiple recent detections for stability
                recent_detections = []  # Store (results, confidence_threshold) tuples
                max_recent_detections = 3  # Keep last 3 detections for smoothing
                
                for frame_idx, camera_state in enumerate(camera_path):
                    # Check if browser is still connected before proceeding
                    if not browser.is_connected():
                        print(f"⚠️  Browser connection lost at frame {frame_idx}. Stopping rendering.")
                        break
                    
                    try:
                        # Update camera position
                        await page.evaluate("""(state) => {
                            window.updateCamera(state.progress, state.position, state.target);
                        }""", camera_state)
                        
                        # Render frame
                        await page.evaluate("() => window.renderFrame()")
                        
                        # Wait for rendering to complete - check if canvas is ready
                        await page.wait_for_timeout(200)  # Wait longer for rendering to complete
                        
                        # Ensure canvas is ready before screenshot
                        try:
                            await page.evaluate("""() => {
                                return new Promise((resolve) => {
                                    const canvas = window.getCanvas();
                                    if (canvas && canvas.width > 0 && canvas.height > 0) {
                                        resolve(true);
                                    } else {
                                        setTimeout(() => resolve(true), 100);
                                    }
                                });
                            }""")
                        except:
                            pass  # Continue even if check fails
                    except Exception as e:
                        if "Connection closed" in str(e) or "Target closed" in str(e):
                            print(f"⚠️  Browser connection lost at frame {frame_idx}: {e}")
                            break
                        else:
                            print(f"⚠️  Error rendering frame {frame_idx}: {e}")
                            continue  # Skip this frame and continue
                    
                    # Capture screenshot and save to file
                    frame_path = frames_dir / f"frame_{frame_idx:06d}.png"
                    try:
                        # Check browser connection before screenshot
                        if not browser.is_connected():
                            print(f"⚠️  Browser disconnected before screenshot at frame {frame_idx}")
                            break
                        
                        # Take screenshot to temporary location first
                        temp_screenshot = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
                        temp_screenshot_path = temp_screenshot.name
                        temp_screenshot.close()
                        
                        await page.screenshot(
                            path=temp_screenshot_path,
                            type='png',
                            clip={"x": 0, "y": 0, "width": self.width, "height": self.height},
                            timeout=120000  # Increase timeout to 120 seconds for large/complex scenes
                        )
                        
                        # Rotate screenshot 180 degrees before saving
                        img = cv2.imread(temp_screenshot_path)
                        if img is not None:
                            h, w = img.shape[:2]
                            center = (w // 2, h // 2)
                            rotation_matrix = cv2.getRotationMatrix2D(center, 180, 1.0)
                            rotated_img = cv2.warpAffine(img, rotation_matrix, (w, h))
                            cv2.imwrite(str(frame_path), rotated_img)
                        else:
                            # Fallback: save without rotation if read fails
                            import shutil
                            shutil.move(temp_screenshot_path, str(frame_path))
                        
                        # Clean up temp file
                        import os
                        if os.path.exists(temp_screenshot_path):
                            os.unlink(temp_screenshot_path)
                            
                    except Exception as e:
                        print(f"⚠️  Screenshot failed for frame {frame_idx}: {e}")
                        # Retry once with even longer wait
                        await page.wait_for_timeout(500)
                        try:
                            temp_screenshot = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
                            temp_screenshot_path = temp_screenshot.name
                            temp_screenshot.close()
                            
                            await page.screenshot(
                                path=temp_screenshot_path,
                                type='png',
                                clip={"x": 0, "y": 0, "width": self.width, "height": self.height},
                                timeout=180000  # 3 minutes for retry
                            )
                            
                            # Rotate screenshot 180 degrees before saving
                            img = cv2.imread(temp_screenshot_path)
                            if img is not None:
                                h, w = img.shape[:2]
                                center = (w // 2, h // 2)
                                rotation_matrix = cv2.getRotationMatrix2D(center, 180, 1.0)
                                rotated_img = cv2.warpAffine(img, rotation_matrix, (w, h))
                                cv2.imwrite(str(frame_path), rotated_img)
                            else:
                                import shutil
                                shutil.move(temp_screenshot_path, str(frame_path))
                            
                            import os
                            if os.path.exists(temp_screenshot_path):
                                os.unlink(temp_screenshot_path)
                        except Exception as e2:
                            print(f"⚠️  Retry also failed for frame {frame_idx}: {e2}")
                    
                    # Run YOLO object detection and draw bounding boxes (only on detection interval frames)
                    # Run detection if enabled (works for both 2D YOLO and 3D direct mode)
                    detection_config = self.config.get('detection', {})
                    detection_enabled = detection_config.get('enabled', False)
                    yolo_3d_enabled = detection_config.get('yolo_3d_enabled', False)
                    
                    if detection_enabled and (self.yolo_model is not None or yolo_3d_enabled):
                        detection_interval = detection_config.get('detection_interval', 1)
                        confidence_threshold = detection_config.get('confidence_threshold', 0.15)
                        
                        # Only run detection on frames that match the interval
                        # This significantly speeds up processing when detection_interval > 1
                        if detection_interval <= 1 or frame_idx % detection_interval == 0:
                            # Run detection and store results (pass camera state for 3D projection)
                            detection_results = self._detect_and_draw_objects(frame_path, camera_state)
                            if detection_results is not None:
                                # Store in recent detections list
                                recent_detections.append((detection_results, confidence_threshold))
                                # Keep only recent detections
                                if len(recent_detections) > max_recent_detections:
                                    recent_detections.pop(0)
                        else:
                            # Apply most recent detection results to this frame to keep boxes visible
                            if recent_detections:
                                # Use the most recent detection (most stable)
                                last_detection_results, last_detection_confidence_threshold = recent_detections[-1]
                                try:
                                    # Read the current frame
                                    img = cv2.imread(str(frame_path))
                                    if img is not None:
                                        # Draw the stored detection boxes on this frame
                                        annotated_img = self._draw_detections_on_image(
                                            img, last_detection_results, last_detection_confidence_threshold
                                        )
                                        # Save the annotated frame
                                        cv2.imwrite(str(frame_path), annotated_img)
                                except Exception as e:
                                    print(f"⚠️  Failed to apply detection to frame {frame_idx}: {e}")
                            # For frames between detection intervals, boxes persist from last detection
                    
                    # Update progress bar
                    pbar.update(1)
                    
                    if progress_callback:
                        progress_callback(frame_idx + 1, total_frames)
                
                pbar.close()
                print("✓ All frames captured!")
                
                # Save 3D detections if available
                if hasattr(self, '_detections_3d_all') and self._detections_3d_all:
                    import json
                    detections_3d_path = self.scene_dir / "detections_3d.json"
                    with open(detections_3d_path, 'w') as f:
                        json.dump(self._detections_3d_all, f, indent=2)
                    print(f"✓ Saved {len(self._detections_3d_all)} frames of 3D detections to {detections_3d_path}")
                    # Reset for next video
                    self._detections_3d_all = []
                
            finally:
                # Safely close browser, handling connection errors
                try:
                    if browser and browser.is_connected():
                        await browser.close()
                except Exception as e:
                    print(f"⚠️  Browser cleanup warning: {e}")
                    # Try to force close if normal close fails
                    try:
                        if browser:
                            await browser.close()
                    except:
                        pass  # Ignore errors during forced cleanup
        
        # In test mode with very few frames, optionally skip video compilation
        test_mode = max_frames and max_frames > 0 and max_frames <= 5
        
        if test_mode:
            print(f"\n⚠️  TEST MODE: {len(camera_path)} frames saved to: {frames_dir}")
            print(f"   Frame files: {list(frames_dir.glob('frame_*.png'))[:5]}")
            
            # Still compile video but warn it's a test
            print("\nCompiling test video...")
            self._compile_video(frames_dir, output_video_path)
            
            # Keep frames in test mode for inspection
            print(f"✓ Test frames kept in: {frames_dir}")
        else:
            # Compile video
            print("Compiling video...")
            self._compile_video(frames_dir, output_video_path)
            
            # Clean up frames if not saving them
            if not self.output_config.get('save_frames', False):
                import shutil
                shutil.rmtree(frames_dir)
        
        return output_video_path
    
    def _compile_video(self, frames_dir: Path, output_path: Path):
        """Compile frames into video using imageio-ffmpeg."""
        # Get all frame files sorted
        frame_files = sorted(frames_dir.glob("frame_*.png"))
        
        if not frame_files:
            raise RuntimeError("No frames found to compile")
        
        # Read frames with progress bar (no rotation - already rotated during detection)
        print(f"Reading {len(frame_files)} frames...")
        frames = []
        pbar = tqdm(total=len(frame_files), desc="Reading frames", unit="frame",
                   bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
        for frame_file in frame_files:
            frame = imageio.imread(frame_file)
            frames.append(frame)
            pbar.update(1)
        pbar.close()
        
        # Write video
        print("Compiling video...")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Note: imageio.mimwrite is a blocking operation, so we show a simple progress indicator
        with tqdm(total=len(frames), desc="Writing video", unit="frame",
                 bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
            # Write video (blocking operation)
            imageio.mimwrite(
                str(output_path),
                frames,
                fps=self.fps,
                codec=self.output_config['video_codec'],
                quality=10 - (self.output_config['video_crf'] / 2)  # Convert CRF to quality
            )
            # Update progress bar to completion
            pbar.n = len(frames)
            pbar.refresh()
        
        print(f"✓ Video saved to: {output_path}")

