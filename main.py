import cv2
import numpy as np
import os

# Load the video
video_path = os.path.join(os.getcwd(), "bird_video.mp4")
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise FileNotFoundError("❌ Video file not found. Make sure bird_video.mp4 is in the same folder.")

# Background subtractor for motion tracking
fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)

# Blob detector parameters
params = cv2.SimpleBlobDetector_Params()
params.filterByArea = True
params.minArea = 200
params.maxArea = 5000
params.filterByCircularity = False
params.filterByConvexity = False
params.filterByInertia = False
detector = cv2.SimpleBlobDetector_create(params)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for consistency
    frame = cv2.resize(frame, (800, 450))

    # Apply background subtraction
    fgmask = fgbg.apply(frame)

    # Clean noise
    fgmask = cv2.medianBlur(fgmask, 5)
    _, fgmask = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)

    # Detect blobs (moving objects)
    keypoints = detector.detect(fgmask)

    # Draw detected blobs
    for kp in keypoints:
        x, y = int(kp.pt[0]), int(kp.pt[1])
        size = int(kp.size)
        cv2.rectangle(frame, (x - size, y - size), (x + size, y + size), (0, 255, 0), 2)
        cv2.putText(frame, "Bird", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Display
    cv2.imshow("Bird Tracking", frame)

    # Press 'q' to exit
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
