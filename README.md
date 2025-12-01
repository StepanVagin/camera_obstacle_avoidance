# Camera Obstacle Avoidance - Gaussian Splatting Scene Exploration

A Python-based pipeline for exploring Gaussian Splatting scenes and generating cinematic video tours.

## Project Structure

```
camera_obstacle_avoidance/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── configs/
│   └── config.yaml          # Configuration file
├── src/
│   ├── main.py              # Main pipeline
│   ├── renderer.py          # Video rendering module
│   ├── explorer.py          # Scene exploration agent
│   ├── detector.py           # Object detection module
│   └── path_planner.py      # Path planning algorithms
├── renderer_template.html   # HTML template for browser rendering
├── outputs/
│   └── scene_1/
│       ├── panorama_tour.mp4      # Required output
│       ├── object_tour.mp4        # Optional (15% bonus)
│       ├── detected_objects.json  # Optional (15% bonus)
│       └── selected_objects.json # Optional (15% bonus)
└── ConferenceHall.ply       # Input Gaussian Splatting file
```

## Setup

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Install Playwright Browsers

```bash
playwright install chromium
```

**Note:** The renderer uses CDN links for Spark.js and THREE.js, so no npm installation is required. The browser will automatically download these libraries from CDN when rendering.

### 3. Configure the Project

Edit `configs/config.yaml` to customize:
- Scene file path
- Rendering resolution and framerate
- Camera settings
- Path planning parameters
- Object detection settings

## Usage

### Basic Usage

Run the complete pipeline:

```bash
python src/main.py
```

### With Custom Config

```bash
python src/main.py --config configs/custom_config.yaml
```

## Pipeline Overview

The pipeline consists of 5 main steps:

1. **Scene Loading**: Loads the Gaussian Splatting .ply file and extracts scene metadata
2. **Scene Exploration**: Analyzes the scene to determine optimal exploration strategy
3. **Object Detection**: Detects objects in the scene (optional)
4. **Panorama Tour**: Generates a panoramic camera tour around the scene (required)
5. **Object Tour**: Generates a tour focusing on detected objects (optional - 15% bonus)

## Output Files

### Required Output
- `outputs/scene_1/panorama_tour.mp4`: Panoramic video tour of the scene

### Optional Outputs (15% bonus each)
- `outputs/scene_1/object_tour.mp4`: Video tour focusing on detected objects
- `outputs/scene_1/detected_objects.json`: List of all detected objects
- `outputs/scene_1/selected_objects.json`: Objects selected for the object tour

## Configuration

Key configuration options in `configs/config.yaml`:

- **Rendering**: Resolution (1920x1080), FPS (30), duration
- **Camera**: FOV, near/far planes, orbit settings
- **Path Planning**: Panorama type (circular_orbit, figure_eight, spiral)
- **Detection**: Enable/disable object detection, detection method

## Technical Details

- Uses **Playwright** for headless browser control
- Uses **Spark.js** and **THREE.js** for Gaussian Splatting rendering
- Uses **imageio-ffmpeg** for video compilation
- Supports multiple camera path types (circular, figure-eight, spiral)

## Troubleshooting

### Scene fails to load
- Ensure the .ply file path in config.yaml is correct
- Check that the file is a valid Gaussian Splatting format
- Increase timeout in renderer.py if the file is very large

### Video compilation fails
- Ensure imageio-ffmpeg is installed: `pip install imageio-ffmpeg`
- Check that FFmpeg is available on your system

### Browser rendering issues
- Ensure Playwright browsers are installed: `playwright install chromium`
- Check your internet connection (CDN libraries need to be downloaded)
- If CDN access is blocked, you may need to use a proxy or VPN

## Notes

- Large .ply files (like ConferenceHall.ply at 328MB) may take several minutes to load
- Rendering 10 seconds at 30fps generates 300 frames, which can take 10-30 minutes depending on hardware
- Frame rendering is done sequentially to ensure quality
