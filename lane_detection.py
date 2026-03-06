import cv2
import numpy as np
import warnings
from numpy.polynomial.polyutils import RankWarning
warnings.filterwarnings('ignore', category=RankWarning)


def region(image):
    height, width = image.shape
    # Polygon covering the road area where lanes typically appear
    polygon = np.array([[
        (0, height),
        (int(width * 0.45), int(height * 0.55)),
        (int(width * 0.55), int(height * 0.55)),
        (width, height)
    ]], dtype=np.int32)
    mask = np.zeros_like(image)
    mask = cv2.fillPoly(mask, polygon, 255)
    mask = cv2.bitwise_and(image, mask)

    return mask

def hough_lines(image):
    return cv2.HoughLinesP(image, 2, np.pi/180, 50, np.array([]), minLineLength=20, maxLineGap=10)

def average(image, lines):
    left = []
    right = []
    mid_x = image.shape[1] // 2
    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        parameters = np.polyfit((x1, x2), (y1, y2), 1)
        slope = parameters[0]
        y_int = parameters[1]
        if abs(slope) < 0.3:  # Skip near-horizontal lines
            continue
        # Use line position to determine left vs right lane
        avg_x = (x1 + x2) / 2
        if slope < 0 and avg_x < mid_x:
            left.append((slope, y_int))
        elif slope > 0 and avg_x > mid_x:
            right.append((slope, y_int))
    result = []
    if left:
        left_avg = np.average(left, axis=0)
        result.append(make_points(image, left_avg))
    if right:
        right_avg = np.average(right, axis=0)
        result.append(make_points(image, right_avg))
    return np.array(result, dtype=np.int32)

def make_points(image, average):
    slope, y_int = average
    y1 = image.shape[0]
    y2 = int(y1 * 0.55)  # Match the region top
    x1 = int((y1 - y_int) / slope)
    x2 = int((y2 - y_int) / slope)
    return np.array([x1, y1, x2, y2], dtype=np.int32)

def display_lines(image, lines):
    line_image = np.zeros_like(image)
    if lines is not None:
        for x1, y1, x2, y2 in lines:
            cv2.line(line_image, (x1, y1), (x2, y2), (255, 0, 0), 10)
    return line_image

def process_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = region(edges)
    lines = hough_lines(edges)
    if lines is not None:
        averaged_lines = average(frame, lines)
        if len(averaged_lines) > 0:
            line_image = display_lines(frame, averaged_lines)
            return cv2.addWeighted(frame, 0.8, line_image, 1, 1)
    return frame

def process_image(image_path):
    """Process a single image and display the result."""
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Could not read image {image_path}")
        return

    result = process_frame(frame)
    cv2.imshow("Lane Detection", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def process_video(video_path):
    """Process a video file and display lane detection in real-time."""
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        result = process_frame(frame)
        cv2.imshow("Lane Detection", result)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()




if __name__ == "__main__":
    import sys

    # Default file - change this to your image or video
    DEFAULT_FILE = "video.mov"

    file_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FILE
    ext = file_path.lower().split('.')[-1]

    if ext in ['jpg', 'jpeg', 'png', 'bmp']:
        process_image(file_path)
    elif ext in ['mp4', 'mov', 'avi', 'mkv']:
        process_video(file_path)
    else:
        print(f"Unknown file format: .{ext}")



#  Code Explanation

#   ---
#   average(image, lines) — Lines 26-50

#   This function takes all the raw line segments detected by Hough transform and combines them into one left lane and one right lane.

#   left = []
#   right = []
#   mid_x = image.shape[1] // 2  # Find the center x-coordinate of the image
#   - Creates two empty lists to store left and right lane candidates
#   - mid_x = horizontal center of the image (used to separate left vs right)

#   for line in lines:
#       x1, y1, x2, y2 = line.reshape(4)  # Extract the 4 coordinates of each line
#       parameters = np.polyfit((x1, x2), (y1, y2), 1)  # Fit a 1st degree polynomial (y = mx + b)
#       slope = parameters[0]      # m (slope)
#       y_int = parameters[1]      # b (y-intercept)
#   - For each detected line segment, extract its two endpoints
#   - np.polyfit fits a line equation y = slope*x + y_intercept

#       if abs(slope) < 0.3:  # Skip near-horizontal lines
#           continue
#   - Horizontal lines (slope ≈ 0) aren't lane lines — skip them

#       avg_x = (x1 + x2) / 2
#       if slope < 0 and avg_x < mid_x:
#           left.append((slope, y_int))
#       elif slope > 0 and avg_x > mid_x:
#           right.append((slope, y_int))
#   - Left lane: negative slope (goes ↗ in image coords) AND positioned on left side
#   - Right lane: positive slope (goes ↖ in image coords) AND positioned on right side
#   - This prevents crossing lines from being misclassified

#       if left:
#           left_avg = np.average(left, axis=0)  # Average all left lane slopes & intercepts
#           result.append(make_points(image, left_avg))
#   - Average all the left lane candidates into ONE line
#   - Convert to drawable coordinates using make_points

#   ---
#   make_points(image, average) — Lines 52-58

#   Converts a line equation (slope, y-intercept) into pixel coordinates for drawing.

#   slope, y_int = average
#   y1 = image.shape[0]        # Bottom of image (max y)
#   y2 = int(y1 * 0.55)        # 55% down from top (where lanes converge)
#   - y1 = bottom of image (where lane starts)
#   - y2 = where we want the lane to end (near the vanishing point)

#   x1 = int((y1 - y_int) / slope)  # Solve for x: x = (y - b) / m
#   x2 = int((y2 - y_int) / slope)
#   - Rearranging y = mx + b to solve for x at each y position
#   - This gives us the x-coordinates at the bottom and top of the lane line

#   return np.array([x1, y1, x2, y2], dtype=np.int32)
#   - Returns [x1, y1, x2, y2] — the two endpoints of the line to draw

#   ---
#   display_lines(image, lines) — Lines 60-65

#   Creates a blank image and draws the lane lines on it.

#   line_image = np.zeros_like(image)  # Black image same size as input
#   - Creates a completely black image matching the input dimensions

#   for x1, y1, x2, y2 in lines:
#       cv2.line(line_image, (x1, y1), (x2, y2), (255, 0, 0), 10)
#   - Draws each lane line in blue (BGR: 255,0,0) with thickness 10 pixels
#   - cv2.line(image, start_point, end_point, color, thickness)

#   ---
#   process_frame(frame) — Lines 67-78

#   The main pipeline that processes a single frame.

#   gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#   - Convert color image to grayscale (needed for edge detection)

#   blur = cv2.GaussianBlur(gray, (5, 5), 0)
#   - Apply Gaussian blur with 5x5 kernel to reduce noise
#   - Noise causes false edges in Canny detection

#   edges = cv2.Canny(blur, 50, 150)
#   - Canny edge detection: finds edges in the image
#   - 50 = low threshold, 150 = high threshold
#   - Pixels with gradient > 150 are definitely edges
#   - Pixels between 50-150 are edges only if connected to strong edges

#   edges = region(edges)          # Mask to region of interest
#   lines = hough_lines(edges)     # Detect line segments

#   if lines is not None:
#       averaged_lines = average(frame, lines)
#       if len(averaged_lines) > 0:
#           line_image = display_lines(frame, averaged_lines)
#           return cv2.addWeighted(frame, 0.8, line_image, 1, 1)
#   - cv2.addWeighted(img1, α, img2, β, γ) blends two images:
#     - result = α*img1 + β*img2 + γ
#     - Here: 80% original frame + 100% lane lines = lanes overlayed on video

#   ---
#   process_image(image_path) — Lines 80-90

#   frame = cv2.imread(image_path)  # Load image from file
#   result = process_frame(frame)   # Run lane detection
#   cv2.imshow("Lane Detection", result)  # Display in window
#   cv2.waitKey(0)  # Wait forever until key press
#   cv2.destroyAllWindows()  # Close the window

#   ---
#   process_video(video_path) — Lines 92-113

#   cap = cv2.VideoCapture(video_path)  # Open video file
#   - Creates a video capture object

#   while cap.isOpened():
#       ret, frame = cap.read()  # Read next frame
#       if not ret:              # ret=False means video ended
#           break
#   - Loop through each frame until video ends

#       if cv2.waitKey(1) & 0xFF == ord('q'):
#           break
#   - waitKey(1) waits 1ms between frames (controls playback speed)
#   - & 0xFF extracts the last 8 bits (needed on some systems)
#   - If 'q' is pressed, exit the loop

#   cap.release()           # Release the video file
#   cv2.destroyAllWindows() # Close all windows

#   ---
#   Main block — Lines 118-132

#   file_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FILE
#   - Use command line argument if provided, otherwise use DEFAULT_FILE

#   ext = file_path.lower().split('.')[-1]
#   - Extract file extension (e.g., "video.mov" → "mov")

#   if ext in ['jpg', 'jpeg', 'png', 'bmp']:
#       process_image(file_path)
#   elif ext in ['mp4', 'mov', 'avi', 'mkv']:
#       process_video(file_path)
#   - Route to the appropriate function based on file type
