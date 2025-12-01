# Stepan Vagin
# Camera Obstacle Avoidance - Task Completion Report

REPO LINK: [link](https://github.com/StepanVagin/camera_obstacle_avoidance.git)

## Completed Tasks

1. **Render a video from inside the scene** - Implemented forward camera path that moves through the scene, generating panoramic video tours
2. **Detect objects in the rendered video** - Integrated YOLO8 for 2D object detection on rendered frames, drawing bounding boxes with class labels
3. **3D object detection** - Implemented direct 3D detection mode using point cloud clustering (YOLO3D-style) that clusters point cloud data to detect objects without requiring 2D YOLO detections

## Implementation Details

### Video Rendering
- Camera moves forward along Z-axis through the scene
- Smooth forward movement without teleporting

### 2D Object Detection
- **YOLO8 integration**: Uses YOLO8 model for 2D object detection on rendered frames
- **Detection overlay**: Draws bounding boxes with class labels and confidence scores on video frames
- **Stabilization**: Implements tracking across frames to stabilize class predictions and reduce flickering

### 3D Object Detection
Two modes were implemented:

1. **Direct mode** (working): Uses DBSCAN clustering directly on point cloud data to detect 3D objects
   - Detection radius: 200 units around camera
   - Detection zone: 180-degree hemisphere in front of camera
   - Filtering: Excludes floor, very large objects (walls/structures), and objects too far below camera
   - Projects detected 3D bounding boxes to 2D screen coordinates for visualization

2. **Projection mode** (not working correctly): Attempts to project 2D YOLO detections to 3D space using point cloud data
   - This mode has issues with accurate 3D projection and is not functioning as intended
   - The direct mode is preferred and used in the final implementation

### Output Videos

Four videos were generated:

1. **Panorama tour** (`realistic_render.mp4`) - Simple forward walkthrough without object detection
2. **2D YOLO detection** (`2d_yolo_object_detection.mp4`) - Forward movement with YOLO8 2D object detection overlays
3. **3D cloud detection** (`3d_cloud_detection.mp4`) - Forward movement with 3D point cloud detection using direct mode
4. **3D cloud detection 2** (`3d_cloud_detection2.mp4`) - Alternative 3D detection video with different parameters

**Note**: The 3D detection videos detect the floor as an object in some frames. This is likely due to the scene geometry (ConferenceHall.ply) having dense floor point clouds that pass through the filtering thresholds. A scene with more distinct objects and less dense floor geometry would better demonstrate the 3D detection capabilities. The projection mode (2D to 3D) was attempted but does not work correctly, so the direct 3D detection mode is used instead.

## Technical Approach

- Point cloud loading and KDTree construction for efficient spatial queries
- DBSCAN clustering for object segmentation
- Multiple filtering stages (height, size, flatness) to reduce false positives
- 3D to 2D projection for drawing bounding boxes on rendered frames

