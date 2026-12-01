# Real-Time Interactive Computer Vision (FrameLab)

An interactive Python application that transforms live webcam footage using computer vision techniques. The project combines artistic image filtering, geometric feature detection, motion analysis, and panorama stitching in a single graphical interface.

## Features

| Mode | Description |
| --- | --- |
| None | Displays the original live camera feed. |
| Outlines | Uses Canny edge detection to produce a sketch-like representation of the scene. |
| Orientations | Uses Sobel gradients and HSV colour mapping to visualize local gradient directions. |
| Hough Lines | Detects straight-line segments in recently changed regions and overlays them in green. A custom geometric duplicate removal algorithm reduces redundant detections. |
| Movement | Highlights temporal intensity changes using frame differencing and morphological operations. |
| Panorama | Captures overlapping camera frames and stitches them into a panoramic image. |

The application also supports adjustable Gaussian pyramid levels, Canny thresholds, Hough orientation tolerance and voting thresholds, and concurrent frame processing.

## Getting Started

### Requirements

- Python 3
- A webcam or compatible camera
- OpenCV
- NumPy
- Pygame (with SDL2 video support)
- Matplotlib

### Installation

Clone or download this repository, open a terminal in the project directory, and install the dependencies:

```bash
python -m pip install opencv-python numpy pygame matplotlib
```

Run the application:

```bash
python course_project.py
```

The application uses camera index `0` by default. If necessary, change the index in `cv2.VideoCapture(0)` to select another connected camera.

## Usage

The application opens two windows:

- **Live Image Display:** Presents the processed camera feed.
- **Interaction Panel:** Provides filter selection and processing controls.

### Live Video Filtering

- Select a filter using the interaction panel buttons. Select **None** to return to the original camera feed.
- Adjust the Gaussian processing level to change the resolution used for filtering. Higher levels reduce fine image details.
- Adjust the available Canny and Hough parameters to change feature detection behaviour.
- For Hough line detection, move an object with prominent straight edges in front of the camera. Detection is restricted to recently changed regions after initialization.
- Press `Esc` or close an application window to exit.

### Creating a Panorama

1. Select **Panorama** to begin capturing frames.
2. Slowly sweep the camera across a scene, maintaining sufficient overlap between successive views.
3. Select **Finish Panorama** after capturing at least two frames.
4. The resulting panorama is displayed if stitching succeeds.

Frames are sampled approximately once per second, with a maximum of 40 frames per capture session. Stitching runs in a separate background thread.

## How It Works

### Computer Vision Techniques

- **Canny Edge Detection:** Extracts intensity boundaries to generate outline images.

- **Sobel Gradient Analysis:** Estimates gradient magnitude and orientation from smoothed edge maps and maps orientation to colour.

- **Gaussian Pyramids:** Downsample images before processing and upsample the results for display, providing control over spatial detail.

- **Probabilistic Hough Transform:** Extracts straight-line segments from pixels selected using gradient and temporal change masks.

- **Duplicate Line Removal:** Prioritizes longer segments and rejects redundant candidates based on angular similarity, perpendicular distance, and projected interval proximity.

- **Frame Differencing:** Detects movement by comparing changes in pixel intensity between video frames.

- **Panorama Stitching:** Uses OpenCV's panorama stitching pipeline to register and combine overlapping images.

## Technologies

- [Python](https://www.python.org/)
- [OpenCV](https://opencv.org/)
- [NumPy](https://numpy.org/)
- [Pygame](https://www.pygame.org/)
- [Matplotlib](https://matplotlib.org/)
