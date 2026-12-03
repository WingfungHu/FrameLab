# Real-Time Interactive Computer Vision (FrameLab)

An interactive Python application that transforms live webcam footage using computer vision techniques. Users can switch between visual filters, detect lines and movement, and create panoramic images through a simple graphical interface.

## Features

| Mode | Description |
| --- | --- |
| None | Displays the original live camera feed. |
| Outlines | Uses Canny edge detection to produce a sketch-like representation of the scene. |
| Orientations | Colour-codes edges based on their gradient direction. |
| Hough Lines | Highlights straight lines in regions where movement is detected. |
| Movement | Highlights changes between video frames. |
| Panorama | Captures overlapping camera frames and stitches them into a panoramic image. |

Additional features include:

- Real-time filter switching
- Adjustable filter settings
- Gaussian pyramid processing
- Automatic removal of duplicate Hough lines
- Multithreaded frame processing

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
- For Hough line detection, move an object with straight edges in front of the camera.
- Press `Esc` or close either window to exit.

### Creating a Panorama

1. Select **Panorama** to begin capturing frames.
2. Slowly sweep the camera across a scene, make sure that each frame overlaps.
3. Select **Finish Panorama** after capturing at least two frames.
4. The resulting panorama is displayed if stitching succeeds.

Frames are sampled approximately once per second, with a maximum of 40 frames per capture session. Stitching runs in a separate background thread.

## How It Works

### Computer Vision Techniques

- **Canny Edge Detection:** Detects edges to create sketch-like images.

- **Sobel Gradient Analysis:** Estimates gradient magnitude and orientation and represents it with different colours.

- **Gaussian Pyramids:** Process images at different resolutions to control the level of detail.

- **Probabilistic Hough Transform:** Detect straight-line segments within an image.

- **Duplicate Line Removal:** Removes overlapping or redundant line detections based on their position and orientation.

- **Frame Differencing:** Detects movement by comparing changes in pixel intensity between video frames.

- **Panorama Stitching:** Uses OpenCV's panorama stitching pipeline to register and combine overlapping images.

## Technologies

- [Python](https://www.python.org/)
- [OpenCV](https://opencv.org/)
- [NumPy](https://numpy.org/)
- [Pygame](https://www.pygame.org/)
- [Matplotlib](https://matplotlib.org/)
