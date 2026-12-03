import cv2

import pygame
from pygame._sdl2.video import Window, Renderer, Texture
from matplotlib.colors import hsv_to_rgb

import time
import numpy as np

import threading

from pygame_custom_classes import *

from pathlib import Path

# OS will be used to retrieve how many cores are available
# This will help determine how many cores to allocate to each task
import os

# Create a lock to synchronize frame access between threads
frame_lock = threading.Lock()
output_frame_lock = threading.Lock()
processing_times_lock = threading.Lock()

# Define the variables to use in the loop (to hold the space to decrease I/O wait needs)
start_time = 0
ret, frame = None, None
frame = None
_, img, output_img = None, None, None

filter_type, tool_type = None, None

threshold_low = 50
threshold_high = 150

downsample_count = 0

hough_angle_tolerance = 180
hough_min_magnitude = 50
hough_vote_threshold = 100

movement_threshold = 1


filter_type = "outlines"

processing_times_rolling_avg = []

PANORAMA_INTERVAL_SECONDS = 1.0
PANORAMA_MAX_FRAMES = 40

# Define where to store the candidate images for the matching tool
candidate_images = None

# Buffer timed snapshots so the full sweep can be aligned in one batch.
panorama_frames = []
panorama_capture_active = False
panorama_stitching = False
panorama_finished = False
last_panorama_capture = 0.0
panorama_lock = threading.Lock()


# Define how many threads are available
total_system_threads = os.cpu_count()

def update_frame(cap):
    global img

    ret, frame = cap.read()

    # Error handling
    if not ret or frame is None:
        return

    with frame_lock:
        img = frame.copy()

### Helper Functions ###
def load_image_candidates(path_name):
    folder_path = Path(path_name)

    # Error Checking
    if not folder_path.exists() or not folder_path.is_dir():
        print(f"Warning: candidate folder not found: {folder_path}")
        return {}

    # Set up a dictionary to hold the candidates
    candidates = {}

    # Loop through everything in the folder
    for file_path in sorted(folder_path.iterdir()):
        # Check that the file is in fact a file (and not a directory)
        if file_path.is_file() and file_path.suffix.lower() == ".png":
            # Read in the image
            img = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
            candidates[file_path.stem] = img

    return candidates



def get_colour_from_gradient(magnitude, orientation):
    # Make use of the HSV spectrum to convert the magnitude and orientation into a colour
    # We can use the colour to directly map to the hue, very similar to placing the angle on a colour wheel

    # We can also map the magnitude to ensure that only pixels that have a gradient are mapped, 
    # otherwise give them a value of 0 (black)

    hsv = np.zeros((*orientation.shape, 3), dtype=float)
    hsv[..., 0] = np.mod(orientation, 2 * np.pi) / (2 * np.pi)
    hsv[..., 1] = 1
    hsv[..., 2] = magnitude > 0

    return hsv_to_rgb(hsv)[..., ::-1]

def downsample(frame):
    return cv2.pyrDown(frame)

def upsample(frame, gaussian_blur=True):
    if gaussian_blur:
        return cv2.pyrUp(frame)

    else:
        h, w = frame.shape[:2]

        return cv2.resize(frame, (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)

def to_gaussian_level(frame, levels_to_step):
    if levels_to_step > 0:
        for i in range(levels_to_step):
            # Error catching, ensures that the image can be downsampled 
            #   > Both the height and width need to be greater than 2
            h, w = frame.shape[:2]
            if h > 2 and w > 2:
                # Downsample the image
                frame = downsample(frame)

    elif levels_to_step < 0:
        for i in range(-levels_to_step):
            # Error catching, ensures that the image can be downsampled 
            #   > Both the height and width need to be greater than 2
            h, w = frame.shape[:2]
            if h > 2 and w > 2:
                # Downsample the image
                frame = upsample(frame, True)

    return frame

def length(segment):
    x1, y1, x2, y2 = segment
    return np.hypot(x2 - x1, y2 - y1)

def remove_duplicate_hough_lines(lines, angle_tolerance_degrees=5, distance_tolerance=5, gap_tolerance=10):
    # Verify that there are actual lines
    if lines is None:
        return np.empty((0, 4), dtype=np.int32)

    # Flatten each row to [x1, y1, x2, y2]
    segments = np.asarray(lines).reshape(-1, 4)

    # Prefer longer segments
    segments = sorted(segments, key=length, reverse=True)

    # Convert the angle tolerance to radians
    kept = []
    angle_tolerance = np.deg2rad(angle_tolerance_degrees)

    # Loop through each line
    for candidate in segments:
        # Get the xs, ys, dx, dy, and angle of the line
        x1, y1, x2, y2 = candidate
        dx, dy = x2 - x1, y2 - y1

        angle = np.arctan2(dy, dx) % np.pi

        # Get the direction of the line, along with its normal
        direction = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-direction[1], direction[0]])

        candidate_points = np.array([[x1, y1], [x2, y2]])
        candidate_midpoint = candidate_points.mean(axis=0)
        
        # Project the endpoint onto the line direction to compare spans
        candidate_projection = candidate_points @ direction
        candidate_span = (candidate_projection.min(), candidate_projection.max())

        is_duplicate = False

        # Loop through the existing lines we have already chosen to keep
        for existing in kept:
            # Get the existing line's details like we did before
            ex1, ey1, ex2, ey2 = existing
            edx, edy = ex2 - ex1, ey2 - ey1
            existing_angle = np.arctan2(edy, edx) % np.pi

            # Find the smallest angle between the 2 lines
            angle_difference = abs(angle - existing_angle)
            angle_difference = min(angle_difference, np.pi - angle_difference)

            # If the difference is greater than our tolerance, we are safe
            if angle_difference > angle_tolerance:
                continue

            existing_points = np.array([[ex1, ey1], [ex2, ey2]])
            existing_midpoint = existing_points.mean(axis=0)

            # Measure how far apart the 2 lines' centres are
            perpendicular_distance = abs(
                np.dot(existing_midpoint - candidate_midpoint, normal)
            )

            # If they are far enough apart, we are safe
            if perpendicular_distance > distance_tolerance:
                continue

            # Project the existing line onto the candidate's direction
            # A small span gap allows nearby fragments of the same line to count as duplicates
            existing_projection = existing_points @ direction
            existing_span = (existing_projection.min(), existing_projection.max())
            span_gap = max(
                0,
                max(candidate_span[0], existing_span[0]) - min(candidate_span[1], existing_span[1]),
            )

            # If the gap is less than our tolerance, the line is a duplicate
            if span_gap <= gap_tolerance:
                is_duplicate = True
                break

        # If the line isnt a duplicate, add it to the lines were keeping
        if not is_duplicate:
            kept.append(candidate)

    # Return the lines we kept
    return np.asarray(kept, dtype=np.int32).reshape(-1, 4)

def get_frame_diff(frame_1, frame_2, threshold):
    # Compute the diff
    diff = cv2.absdiff(frame_1, frame_2)

    # Convert to grayscale
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    # Compute a mask
    _, mask = cv2.threshold(gray_diff, threshold, 255, cv2.THRESH_BINARY)

    # Define a kernel to remove solo pixels
    kernel = np.array([
        [-1, -1, -1],
        [-1,  1, -1],
        [-1, -1, -1]
    ], dtype=np.int8)

    # Highlight where solo pixels are
    isolated_pixels = cv2.morphologyEx(mask, cv2.MORPH_HITMISS, kernel)

    # Remove solo pixels in the image
    cleaned = cv2.bitwise_and(mask, cv2.bitwise_not(isolated_pixels))

    return cleaned

def order_quads_points(pts):
    # Helper function for ordering a set of points into a 
    # top-left, top-right, bottom-left, and bottom-right array
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(s)]  # top-left
    ordered[2] = pts[np.argmax(s)]  # bottom-right

    diff = np.diff(pts, axis=1).reshape(-1)
    ordered[1] = pts[np.argmin(diff)]  # top-right
    ordered[3] = pts[np.argmax(diff)]  # bottom-left

    return ordered

def get_img_contours(img):
    # Convert the image to its gray and blurred counterparts
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Detect edges and connect dotted lines on the edges to ensure the page stays as 1 structure 
    edges = cv2.Canny(blurred, 75, 200)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Find the enclosed, continuous, outer contours within the image
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    return contours, hierarchy

def find_page_within_image(img, min_area_ratio):
    h, w = img.shape[:2]
    img_area = float(h * w)

    # Get a list of all of the contours within the image
    contours, hierarchy = get_img_contours(img)

    # Verify there was at least 1 contour found
    if not contours:
        return None

    # Sort the contours by their area
    contours_sorted = sorted(contours, key = cv2.contourArea, reverse = True)

    for contour in contours_sorted:
        # Calculate the area for the countour
        area = cv2.contourArea(contour)

        # If the area of the contour if less than the required value, stop
        # Remember, these are sorted by area
        # If this one is less than the required ratio, everything following will be
        if area < img_area * min_area_ratio:
            break

        # Compute the perimeter of the enclosed contour
        perimeter = cv2.arcLength(contour, True)

        # Attempt to simplify the polygon using different epsilon
        for eps_scale in (0.02, 0.04, 0.06):
            # Attempt to simplify the polygon, 
            # this will return a number of points (vertices) of the polygon
            approx = cv2.approxPolyDP(contour, eps_scale * perimeter, True)

            # If the number of vertices is 4, and the contour is convex, we have our page
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return order_quads_points(approx)

def estimate_page_aspect_ratio(page, img_shape):
    img_h, img_w = img_shape[:2]

    # Use the image width as the focal length
    focal_length = float(img_w)

    # Get the principal x and y
    principal_x = img_w / 2
    principal_y = img_h / 2

    # Define the intrinsic matrix. 
    # Assume square pixels and centred principal point
    camera_matrix = np.array(
        [
            [focal_length, 0.0, principal_x],
            [0.0, focal_length, principal_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    camera_inv = np.linalg.inv(camera_matrix)

    # Define the top-left, top-right, bottom-left, bottom-right
    tl, tr, br, bl = [np.asarray(pt, dtype=np.float64) for pt in page]

    # Homogeneous lines (l = p1 x p2) for opposite edge pairs
    top_line = np.cross(np.append(tl, 1.0), np.append(tr, 1.0))
    bottom_line = np.cross(np.append(bl, 1.0), np.append(br, 1.0))
    left_line = np.cross(np.append(tl, 1.0), np.append(bl, 1.0))
    right_line = np.cross(np.append(tr, 1.0), np.append(br, 1.0))

    # Vanishing points where opposite edge pairs intersect in homogeneous coordinates
    vp_horizontal = np.cross(top_line, bottom_line)
    vp_vertical = np.cross(left_line, right_line)

    # Verify that neither of our vanishing points are at infinity
    if abs(vp_horizontal[2]) < 1e-9 or abs(vp_vertical[2]) < 1e-9:
        return None

    # Normalize the vanishing points
    vp_h_norm = np.append(vp_horizontal[:2] / vp_horizontal[2], 1.0)
    vp_v_norm = np.append(vp_vertical[:2] / vp_vertical[2], 1.0)

    # Back-project vanishing points into camera ray directions
    ray_h = camera_inv @ vp_h_norm
    ray_v = camera_inv @ vp_v_norm

    # Compute homography H_rect that maps a unit square [0,1]^2, with the following,
    # tl=(0,0), tr=(1,0), br=(1,1), bl=(0,1)
    unit_square = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        dtype=np.float32,
    )
    # Define the quad for the source, and find the homography
    src_quad = np.asarray(page, dtype=np.float32).reshape(4, 2)
    homography_u2q = cv2.getPerspectiveTransform(unit_square, src_quad)

    # Under affine rectification up to scale, column 1 and column 2 of
    # K_inv @ H_rect correspond to the unnormalized basis vectors along width and height.
    metric_basis = camera_inv @ homography_u2q
    col_x = metric_basis[:, 0]
    col_y = metric_basis[:, 1]

    # When angles are near 90 deg in 3D, the ratio of norms of the 
    # basis vectors approximates true physical width / height
    norm_x = np.linalg.norm(col_x)
    norm_y = np.linalg.norm(col_y)

    # Validate that vanishing points are valid
    if norm_y < 1e-9 or np.linalg.norm(ray_h) < 1e-9 or np.linalg.norm(ray_v) < 1e-9:
        return None

    # Define the aspect ratio, and clamp it between 0.2 and 5
    aspect_ratio = float(norm_x / norm_y)
    return max(0.2, min(5.0, aspect_ratio))


def score_image_match(img, candidate):
    # Convert both images to gray
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    candidate_gray = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)

    # Blur the 2 images and get their edges
    img_edges = cv2.Canny(cv2.GaussianBlur(img_gray, (5, 5), 0), 50, 150)
    candidate_edges = cv2.Canny(cv2.GaussianBlur(candidate_gray, (3, 3), 0), 50, 150)

    # Soften/thicken edges slightly so minor tilt, wobble, or scale error still overlaps
    soft_img_edges = cv2.GaussianBlur(img_edges.astype(np.float32), (7, 7), 0)

    # Get the height and width of the image, and initiate a variable to hold the best score
    img_h, img_w = img_edges.shape[:2]
    best_score = 0.0

    # Define what scales to loop over using
    scales = [i / 100 for i in range(35, 175, 15)]

    for scale in scales:
        # Define what the candidate edge needs to be scaled to on each axis
        scaled_w = max(16, round(candidate_edges.shape[1] * scale))
        scaled_h = max(16, round(candidate_edges.shape[0] * scale))

        # Template matching needs the template to be smaller than the image
        if scaled_w >= img_w or scaled_h >= img_h:
            continue

        # Resize the candidate edge
        scaled_candidate_edges = cv2.resize(
            candidate_edges,
            (scaled_w, scaled_h),
            interpolation=cv2.INTER_AREA,
        )

        # Verify that we have a sufficient number of candidate edges
        if np.count_nonzero(scaled_candidate_edges) < 25:
            continue

        # Match the template to the image
        correlation_map = cv2.matchTemplate(
            img_edges,
            scaled_candidate_edges,
            cv2.TM_CCOEFF_NORMED,
        )
        low_correlation, peak_correlation, lowest_match, peak_match = cv2.minMaxLoc(correlation_map)

        if float(peak_correlation) > best_score:
            best_score = float(peak_correlation)

    # Clamp to [0.0, 1.0]
    return max(0.0, min(1.0, best_score))

def find_image_best_match(img):
    global candidate_images

    # Error handling
    if candidate_images is None:
        return None, False

    # Read in the candidates
    items = candidate_images.items()

    # Make a list to hold the outcomes of each image
    results = []

    # Loop through each candidate and score it against the image
    for key, candidate_img in items:
        score = score_image_match(img, candidate_img)

        # Append its score to the results list
        results.append(
            {
                "key": key,
                "score": score
            }
        )

    # Now its time to find the best score
    ranked = sorted(results, key=lambda item: item["score"], reverse=True)
    best = ranked[0]

    # If the best score is not above 20% certainty, then there was no good match
    if best["score"] < 0.2:
        return best, False

    return best, True


### Frame Reading ###
def continuous_read_frame(stop_event):
    # Initialize the camera (0 is usually the built-in webcam)
    cap = cv2.VideoCapture(0)

    while not stop_event.is_set():
        update_frame(cap)

    cap.release()


### Frame Processing ###
def filter_frame_outlines(img):
    global threshold_low, threshold_high

    canny_edges = cv2.Canny(img, threshold_low, threshold_high)

    return canny_edges

def filter_frame_magnitude_orientation(img, use_canny_edges = True):
    # First, get the edges
    if use_canny_edges:
        gradient_input = filter_frame_outlines(img)
    else:
        gradient_input = img

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gradient_input, (3, 3), 0)

    kernel_size = 3

    # Use cv2 to calculate the sobel gradients in X and Y directions
    sobelx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize = kernel_size)
    sobely = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize = kernel_size)

    # Calculate magnitude and orientation (angle)
    # cv2.cartToPolar returns magnitude and angle
    magnitude, angle = cv2.cartToPolar(
        sobelx, 
        sobely, 
        angleInDegrees = True
    )

    return magnitude, angle

def filter_frame_hough_lines(img, img_gray):
    global hough_angle_tolerance, threshold_low, hough_vote_threshold

    # Get the edges, the mangitude, and the angles
    edges = filter_frame_outlines(img_gray)
    magnitude, gradient_angle = filter_frame_magnitude_orientation(
        img_gray,
        use_canny_edges = False,
    )

    # Define the angle in which we want to search
    target_angle = 0.0

    # Convert the line angles from [0, 360] into [0, 180]
    line_angle = (gradient_angle - 90) % 180
    angle_difference = np.abs(
        (line_angle - target_angle + 90) % 180 - 90
    )

    # Define the minimum and maximum length of the line
    scale = 2 ** downsample_count
    min_line_length = 30 / scale
    max_line_gap = 10 / scale

    # Create a binary mask for pixels matching the orientation
    magnitude_mask = magnitude > 50
    angle_mask = angle_difference <= hough_angle_tolerance

    # Combine the masks to isolate the specific oriented lines
    oriented_edges = np.zeros_like(edges)
    oriented_edges[(edges > 0) & angle_mask] = 255

    # Run Hough Lines on the isolated edges to extract line coordinates
    lines = cv2.HoughLinesP(
        oriented_edges, 
        rho = 1, 
        theta = np.pi / 180, 
        threshold = hough_vote_threshold, 
        minLineLength = min_line_length, 
        maxLineGap = max_line_gap
    )

    # Remove duplicates
    lines = remove_duplicate_hough_lines(lines)

    # Draw detected lines onto the original image
    new_line = None

    for x1, y1, x2, y2 in lines:
        new_line = np.zeros_like(img)
        cv2.line(new_line, (x1, y1), (x2, y2), (0, 255, 0), 1)

        img = cv2.add(new_line, img)

    return img, lines

def pixel_movement(curr_frame, prev_frame, pyr_levels = 3):
    global movement_threshold

    # Use cv2 to calculate the optical flow
    flow = cv2.calcOpticalFlowFarneback(
        prev_frame,
        curr_frame,
        None,
        pyr_scale = 0.5,
        levels = pyr_levels,
        winsize = 15,
        iterations = 3,
        poly_n = 5,
        poly_sigma = 1.2,
        flags = 0,
    )

    # Convert the movement vectors (dx, dy) into magnitude and orientation
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    mask = magnitude > movement_threshold

    return magnitude, angle, mask

def flatten_document(img):
    page = find_page_within_image(img, 0.08)

    # If no page was found, return the blank image
    if page is None:
        return img, False

    # Define our 4 corners
    tl, tr, br, bl = page

    # Compute the widths of our page
    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)

    # Compute the heights of our page
    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)

    # Our target width and height will be the max
    # Minimum height and width is 1
    measured_w = max(1.0, max(width_top, width_bottom))
    measured_h = max(1.0, max(height_left, height_right))

    # Estimate the true width and height ratio using the 90-degree corner geometry
    estimated_ratio = estimate_page_aspect_ratio(page, img.shape)

    if estimated_ratio is not None and estimated_ratio > 0:
        width_from_height = measured_h * estimated_ratio
        if width_from_height > measured_w:
            target_w = max(1, round(width_from_height))
            target_h = max(1, round(measured_h))
        else:
            target_w = max(1, round(measured_w))
            target_h = max(1, round(measured_w / estimated_ratio))
    else:
        target_w = max(1, round(measured_w))
        target_h = max(1, round(measured_h))

    # Cap large output dimensions while preserving aspect ratio
    scale = min(1.0, 1600.0 / max(target_w, target_h))
    target_w = max(1, int(round(target_w * scale)))
    target_h = max(1, int(round(target_h * scale)))

    # Define a matrix which defines how to warp the image
    dst = np.array(
        [
            [0.0,                 0.0                ],
            [float(target_w - 1), 0.0                ],
            [float(target_w - 1), float(target_h - 1)],
            [0.0,                 float(target_h - 1)],
        ]
    )

    # Get the perspective transform
    src = np.asarray(page, dtype=np.float32).reshape(4, 2)
    dst = np.asarray(dst, dtype=np.float32).reshape(4, 2)
    matrix = cv2.getPerspectiveTransform(src, dst)

    # Warp our image to that new perspective
    warped = cv2.warpPerspective(img, matrix, (target_w, target_h))

    return warped, True


def custom_pixel_movement(curr_frame, prev_frame, pyr_levels = 3):
    # Detect up to 400 corners in I0 using Shi-Tomasi corner detector
    corners_0 = cv2.goodFeaturesToTrack(
        curr_frame, 
        maxCorners = 400, 
        qualityLevel = 0.01, 
        minDistance = 10
    )

    # Reshape from (N, 1, 2) to (N, 2)
    corners_display = corners_0.reshape(-1, 2)

    # Display the corners detected
    # Create a copy of the frame to draw the corners on
    vis_corners = curr_frame.copy()

    # Draw each point in p0_filtered
    for pt in corners_display:
        # Draw a filled green circle at each corner location
        cv2.circle(vis_corners, (int(pt[0]), int(pt[1])), radius = 3, color = (0, 255, 0), thickness = -1)

    return vis_corners



def handle_process_frame(img, prev_img, prev_filtered, filter_type):
    global output_img

    start_time = time.time()

    gray_prev = None
    gray_img = None

    if prev_img is not None:
        gray_prev = cv2.cvtColor(prev_img, cv2.COLOR_BGR2GRAY)
    if img is not None:
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    prev_state = None
    new_state = None

    if prev_filtered:
        prev_info = prev_filtered[2][:]

        changed_mask = get_frame_diff(img, prev_info[1], 15)

        # Define a kernel for dilating the mask
        kernel = np.ones((5, 5), np.uint8)

        # Dilate the mask
        changed_mask = cv2.dilate(changed_mask, kernel, iterations = 1)

        # Define the previous state
        prev_state = prev_info[2]
    else:
        # Otherwise, just use a mask thats all 1s
        changed_mask = np.ones(img.shape[:2], dtype = np.uint8) * 255

    # Downsample to the correct gaussian level
    if filter_type not in ["movement"]:
        downsampled_img = to_gaussian_level(img.copy(), downsample_count)
        downsampled_gray = to_gaussian_level(gray_img, downsample_count)

        downsampled_mask = to_gaussian_level(changed_mask, downsample_count)

    # Handle the filtering for each of the different filter types
    if filter_type == "outlines":
        new_img = filter_frame_outlines(downsampled_gray)

        # Upsample the image back to the original size
        new_img = to_gaussian_level(new_img, -downsample_count)

    elif filter_type == "orientations":
        # edge_img = filter_frame_outlines(img)

        magnitude, orientation = filter_frame_magnitude_orientation(downsampled_gray)

        # Convert the angle to a color representation for visualization
        new_img = get_colour_from_gradient(magnitude, np.deg2rad(orientation)) * 255

        # Upsample the image back to the original size
        new_img = to_gaussian_level(new_img, -downsample_count)

    elif filter_type == "hough":
        new_img, new_state = filter_frame_hough_lines(downsampled_img, downsampled_gray)

        # Upsample the image back to the original size
        new_img = to_gaussian_level(new_img, -downsample_count)

    elif filter_type == "movement":
        # Get the orientation and magnitude of the movement of pixels
        magnitude, orientation, mask = pixel_movement(gray_img, gray_prev, int(downsample_count))
        
        # Convert the angle to a color representation for visualization
        movement_img = get_colour_from_gradient(magnitude, orientation) * 255

        new_img = img.copy()

        new_img[mask] = movement_img[mask]

    elif filter_type == "image match":
        found_page, successful = flatten_document(img)

        # If not successful, draw the contours
        if not successful:
            contours, hierarchy = get_img_contours(img)
            vis_contours = img.copy()
            cv2.drawContours(vis_contours, contours, -1, (0, 255, 0), 2)

            new_img = vis_contours
        else:
            # Score the image against the known images
            best_match, successful_match = find_image_best_match(found_page)

            text = f"{best_match["key"]} - {round(best_match["score"] * 100.0)}% Certainty"
            text_location = (10, 20)
            font = cv2.FONT_HERSHEY_DUPLEX
            colour = (0, 255, 0)
            line_type = cv2.LINE_AA

            if successful_match:
                cv2.putText(
                    found_page, text, text_location, font, 1, colour, 2, line_type
                )

            new_img = found_page

    else:
        new_img = img.copy()


    # Use the mutex to lock the output frame
    with output_frame_lock:
        # Check if the current frame was submitted after the current output frame
        if (output_img is None) or (output_img[1] < time.time()):
            # Set the output frame to be the new image
            output_img = (new_img.copy(), time.time(), (filter_type, img, new_state))


    # Add the time it took to process to the rolling average
    with processing_times_lock:
        processing_times_rolling_avg.append(time.time() - start_time)

        if len(processing_times_rolling_avg) > 25:
            processing_times_rolling_avg.pop(0)

def continuous_filter_frame(stop_event):
    global filter_type, tool_type, img, output_img
    global panorama_capture_active, panorama_stitching, panorama_finished
    global last_panorama_capture
    global candidate_images

    prev_local_frame = None
    local_frame = None

    prev_processed_frame = None

    workers = []

    # Refresh the candidates
    candidate_images = load_image_candidates("Image Matches")

    while not stop_event.is_set():
        new_frame_available = False
        grabbed_frame = None

        with frame_lock:
            if (img is not None) and (local_frame is None or not np.array_equal(img, local_frame)):
                # Grab the most recent frame
                grabbed_frame = img.copy()
                img = None
                new_frame_available = True

        # If a new frame was grabbed
        if new_frame_available:
            # If the current local frame isnt none,
            # Then shift the current local frame into being the previous local frame
            if local_frame is not None:
                prev_local_frame = local_frame

            # Set the new grabbed frame as the current local frame
            local_frame = grabbed_frame


        # Use the mutex to lock the output frame
        with output_frame_lock:
            # Verify that the output image is not none
            if output_img is not None:
                # Grab the previously outputted image
                prev_processed_frame = tuple(list(output_img)[:])


        if new_frame_available:
            if filter_type == "panorama":
                workers = [worker for worker in workers if worker.is_alive()]

                # Let any already-running filter workers finish before publishing panoramas.
                if workers:
                    continue

                frames_to_stitch = None
                should_mark_limit = False

                with panorama_lock:
                    now = time.monotonic()
                    capture_due = (
                        now - last_panorama_capture >= PANORAMA_INTERVAL_SECONDS
                    )

                    # Save timed camera samples; stitching happens only on Finish.
                    if panorama_capture_active and capture_due:
                        if len(panorama_frames) >= PANORAMA_MAX_FRAMES:
                            panorama_capture_active = False
                            should_mark_limit = True
                        else:
                            panorama_frames.append(local_frame.copy())
                            last_panorama_capture = now
                            print(
                                f"Captured panorama frame "
                                f"{len(panorama_frames)}/{PANORAMA_MAX_FRAMES}"
                            )

                            if len(panorama_frames) >= 2:
                                if panorama_stitching:
                                    panorama_pending_stitch = True
                                else:
                                    panorama_stitching = True
                                    panorama_pending_stitch = False
                                    frames_to_stitch = [f.copy() for f in panorama_frames]

                if should_mark_limit:
                    print(
                        f"Panorama frame limit reached "
                        f"({PANORAMA_MAX_FRAMES}); click Finish Panorama."
                    )

                if frames_to_stitch is not None:
                    threading.Thread(
                        target=stitch_panorama_frames,
                        args=(frames_to_stitch, False),
                        daemon=True,
                    ).start()

                continue

            # Count how many workers are available
            alive_workers = []

            for worker in workers:
                if worker.is_alive():
                    alive_workers.append(worker)
            workers = alive_workers

            workers_available = total_system_threads - len(workers)

            if workers_available > 0:
                if local_frame is not None:
                    process_frame = local_frame.copy()
                else:
                    process_frame = None

                if prev_local_frame is not None:
                    process_frame_prev = prev_local_frame.copy()
                else:
                    process_frame_prev = None

                processing_thread = threading.Thread(
                    target = handle_process_frame, 
                    args = (
                        process_frame, 
                        process_frame_prev, 
                        prev_processed_frame, 
                        filter_type
                    )
                )
                processing_thread.start()

                workers.append(processing_thread)

                # Make note that the frame is being processed
                new_frame_available = False

                # Distribute the workers based on how long its taking them to process a frame (even fps)
                if len(processing_times_rolling_avg) > 0:
                    avg = sum(processing_times_rolling_avg) / len(processing_times_rolling_avg)
                    wait_time = round(avg / 4, 2)

                    time.sleep(wait_time)


def stitch_panorama_frames(frames, is_final=False):
    global output_img, panorama_stitching, panorama_finished, panorama_pending_stitch

    try:
        while frames is not None:
            try:
                stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
                status, panorama = stitcher.stitch(frames)

                if status != cv2.Stitcher_OK or panorama is None:
                    print(f"Panorama stitch failed (OpenCV status {status}).")
                else:
                    with output_frame_lock:
                        output_img = (
                            panorama,
                            time.time(),
                            ("panorama", panorama, None),
                        )
                    print(f"Panorama updated using {len(frames)} captured frames.")
                    if is_final:
                        with panorama_lock:
                            panorama_finished = True
            except cv2.error as exc:
                print(f"Panorama stitch failed: {exc}")

            with panorama_lock:
                if panorama_pending_stitch and len(panorama_frames) >= 2:
                    panorama_pending_stitch = False
                    frames = [f.copy() for f in panorama_frames]
                else:
                    frames = None
                    panorama_stitching = False
                    break
    finally:
        with panorama_lock:
            panorama_stitching = False
            panorama_pending_stitch = False


### Frame Displaying ###

def continuous_display_frame(stop_event):
    # Set up a dummy window
    pygame.display.set_mode((1, 1), pygame.HIDDEN)

    # Define the initial size of the screen
    init_screen_size = (400, 300)

    # Set up a pygame window for displaying the image
    screen = Window("Live Image Display", size=init_screen_size, position=(100, 200), resizable=True)
    screen_renderer = Renderer(screen)

    # Set up a 2nd pygame window for handling the interaction panel
    panel_window = Window("Interaction Panel", size=(400, 600), position=(550, 200))
    interaction_panel_renderer = Renderer(panel_window)


    # Set up a clock variable for handling framerate
    clock = pygame.time.Clock()


    # Create a font
    font = pygame.font.SysFont("Monospace", 20)

    # Waiting label
    waiting_text_surface = font.render("Waiting on Camera...", True, (255, 255, 255))
    waiting_text_rect = waiting_text_surface.get_rect(center=(1280 // 2, 960 // 2))

    button_size = (180, 32)
    button_normal = (46, 204, 113)
    button_hover = (39, 174, 96)

    # Keep filter buttons, panorama actions, and settings in separate panel sections.
    interaction_panel_buttons = {
        "None": Button("None", (16, 36), button_size, button_normal, button_hover,
                    interaction_panel_button, ("None",)),
        "Outlines": Button("Outlines", (204, 36), button_size, button_normal, button_hover,
                        interaction_panel_button, ("outlines",)),
        "Orientations": Button("Orientations", (16, 76), button_size, button_normal, button_hover,
                            interaction_panel_button, ("orientations",)),
        "Hough": Button("Hough Lines", (204, 76), button_size, button_normal, button_hover,
                        interaction_panel_button, ("hough",)),
        "Pixel Movement": Button("Movement", (16, 116), button_size, button_normal, button_hover,
                                interaction_panel_button, ("movement",)),
        "Page Matching": Button("Page Matching", (204, 116), button_size, button_normal, button_hover,
                                interaction_panel_button, ("image match",)),

        "Panorama": Button("Panorama", (16, 182), button_size, button_normal, button_hover,
                        interaction_panel_button, ("panorama",)),

        "Finish Panorama": Button("Finish Panorama", (204, 182), button_size,
                                button_normal, button_hover,
                                interaction_panel_button, ("finish_panorama",)),

        "Gaussian Level": Slider(20, 294, 360, 0, 10, 0, "Gaussian Processing Level",
                                handle_slider, callback_args="process level"),
        "Threshold Low": Slider(20, 354, 360, 0, 255, 50, "Threshold Low Bound",
                                handle_slider, callback_args="threshold low"),
        "Threshold High": Slider(20, 414, 360, 0, 255, 150, "Threshold High Bound",
                                handle_slider, callback_args="threshold high"),
        "Angle Tolerance": Slider(20, 474, 360, 0, 255, hough_angle_tolerance,
                                "Angle Tolerance", handle_slider,
                                callback_args="angle tolerance"),
        "Vote Threshold": Slider(20, 534, 360, 0, 500, hough_vote_threshold,
                                "Vote Threshold", handle_slider,
                                callback_args="vote threshold"),
        "Movement Threshold": Slider(20, 354, 360, 0, 100, movement_threshold,
                                    "Movement Threshold", handle_slider,
                                    callback_args="movement threshold"),
    }

    interaction_sub_panel_groups = {
        "default": ["None", "Outlines", "Orientations", "Hough", "Pixel Movement", "Page Matching"],
        "panorama_buttons": ["Panorama", "Finish Panorama"],
        "outlines": ["Threshold Low", "Threshold High"],
        "orientations": ["Threshold Low", "Threshold High"],
        "hough": ["Threshold Low", "Threshold High", "Angle Tolerance", "Vote Threshold"],
        "movement": ["Movement Threshold"],
    }


    # Main thread loop, keep it running as long as the stop event isnt set
    while not stop_event.is_set():
        # Pygame Events
        for event in pygame.event.get():
            # Pygame quit events
            if event.type == pygame.QUIT:
                stop_event.set()
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                stop_event.set()

            elif event.type == pygame.WINDOWCLOSE:
                stop_event.set()

            # Hidden controls should not receive clicks at their old slider positions.
            visible_controls = (
                interaction_sub_panel_groups["default"]
                + interaction_sub_panel_groups["panorama_buttons"]
                + ["Gaussian Level"]
                + interaction_sub_panel_groups.get(filter_type, [])
            )
            for name in visible_controls:
                interaction_panel_buttons[name].handle_event(event)

        # Interaction panel (if it returns true, it experienced a close event)
        interaction_panel(panel_window, interaction_panel_renderer, interaction_panel_buttons, interaction_sub_panel_groups)

        # The fun stuff
        # Handles displaying the image (as long as an image is available)
        new_frame = None

        with output_frame_lock:
            if output_img is not None:
                new_frame = output_img[0].copy()

        if new_frame is not None:
            screen_width, screen_height = screen.size
            image_height, image_width = new_frame.shape[:2]
            screen_scale = min(
                screen_width / image_width,
                screen_height / image_height,
            )

            # Get the number of channels in the image
            channels = new_frame.shape[2] if new_frame.ndim == 3 else 1

            # Handle gray and coloured images
            if channels == 1:
                # Convert the image from grayscale into RGB
                rgb_img = cv2.cvtColor(new_frame, cv2.COLOR_GRAY2RGB)
            else:
                try:
                    # Convert the image from BGR to RGB
                    rgb_img = cv2.cvtColor(new_frame, cv2.COLOR_BGR2RGB)
                except:
                    # If the conversion fails, just use the original image
                    rgb_img = new_frame

            # Display the image using pygame
            surface = pygame.surfarray.make_surface(rgb_img.swapaxes(0, 1))
            texture = Texture.from_surface(screen_renderer, surface)
            texture_rect = texture.get_rect()
            texture_rect.center =  (screen_width // 2, screen_height // 2)

            texture_rect = texture_rect.scale_by(screen_scale)

            screen_renderer.blit(texture, texture_rect)

            screen_renderer.present()
        else:
            screen_renderer.draw_color = (100, 100, 100, 255)
            screen_renderer.clear()

            text_texture = Texture.from_surface(screen_renderer, waiting_text_surface)
            screen_renderer.blit(text_texture, waiting_text_rect)

            screen_renderer.present()

        # Framerate
        clock.tick(30)


### Interactions ###
def draw_panel_heading(renderer, text, position, font):
    surface = font.render(text, True, (235, 238, 245))
    texture = Texture.from_surface(renderer, surface)
    texture.draw(dstrect=surface.get_rect(topleft=position))


def interaction_panel(screen, screen_renderer, buttons, sub_panel_groups):
    screen_renderer.draw_color = (28, 32, 42, 255)
    screen_renderer.clear()

    heading_font = pygame.font.SysFont("Monospace", 16)
    draw_panel_heading(screen_renderer, "FILTERS", (16, 10), heading_font)

    for name in sub_panel_groups["default"]:
        buttons[name].draw(screen_renderer)

    draw_panel_heading(screen_renderer, "PANORAMA", (16, 156), heading_font)
    for name in sub_panel_groups["panorama_buttons"]:
        buttons[name].draw(screen_renderer)

    screen_renderer.draw_color = (70, 78, 90, 255)
    screen_renderer.fill_rect(pygame.Rect(16, 224, 368, 1))
    draw_panel_heading(screen_renderer, "PROCESSING SETTINGS", (16, 234), heading_font)

    # Stack the shared Gaussian control with only the selected filter's settings.
    sliders = ["Gaussian Level"] + sub_panel_groups.get(filter_type, [])
    for row, name in enumerate(sliders):
        buttons[name].update_slider_loc(20, 294 + row * 60)
        buttons[name].draw(screen_renderer)

    screen_renderer.present()

def interaction_panel_button(button_name):
    global filter_type, processing_times_rolling_avg
    global panorama_capture_active, panorama_stitching, panorama_finished
    global last_panorama_capture

    if button_name == "panorama":
        with panorama_lock:
            if panorama_stitching:
                print("Wait for the current panorama stitch to finish.")
                return

            # Start a clean sweep; the capture loop adds frames on the timer.
            panorama_frames.clear()
            panorama_capture_active = True
            panorama_finished = False
            last_panorama_capture = 0.0

        print("Panorama capture started. Sweep steadily, then click Finish Panorama.")
    elif button_name == "finish_panorama":
        with panorama_lock:
            if panorama_stitching:
                print("The panorama is already being stitched.")
                return
            if panorama_finished:
                print("This panorama has already been stitched.")
                return
            if not panorama_frames:
                print("There are no captured panorama frames to stitch.")
                return

            if len(panorama_frames) < 2:
                print("Capture at least two panorama frames before finishing.")
                return

            panorama_capture_active = False
            # Copy under the lock, then let the background worker stitch the snapshot.
            frames = [captured.copy() for captured in panorama_frames]
            panorama_stitching = True
            filter_type = "panorama"

        threading.Thread(
            target=stitch_panorama_frames,
            args=(frames,),
            daemon=True,
        ).start()
        print(f"Stitching {len(frames)} panorama frames...")
        return

    print(f"{button_name} was just selected!")

    processing_times_rolling_avg.clear()

    filter_type = button_name

def handle_slider(callback_return):
    global downsample_count
    global threshold_low, threshold_high
    global hough_angle_tolerance, hough_vote_threshold
    global processing_times_rolling_avg
    global movement_threshold

    val, callback_args = callback_return

    if callback_args == "threshold low":
        threshold_low = min(val, threshold_high)
    elif callback_args == "threshold high":
        threshold_high = max(val, threshold_low)

    elif callback_args == "process level":
        processing_times_rolling_avg.clear()

        downsample_count = val

    elif callback_args == "angle tolerance":
        hough_angle_tolerance = val
    elif callback_args == "vote threshold":
        hough_vote_threshold = val

    elif callback_args == "movement threshold":
        movement_threshold = val / 10


def main():
    pygame.init()

    stop_event = threading.Event()

    imaging_thread = threading.Thread(target=continuous_read_frame, args=(stop_event,))
    imaging_thread.start()

    processing_thread = threading.Thread(target=continuous_filter_frame, args=(stop_event,))
    processing_thread.start()

    # Let the main loop just handle the continuous display
    try:
        continuous_display_frame(stop_event)
    finally:
        stop_event.set()

        imaging_thread.join()
        processing_thread.join()

        pygame.quit()


main()