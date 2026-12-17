# ============================================
# HELMET DETECTION ON VIDEO USING YOLOv8
# Run this code in VS Code
# ============================================

# Install Required Libraries:
# pip install ultralytics opencv-python

from ultralytics import YOLO
import cv2

# ============================================
# LOAD TRAINED MODEL
# ============================================

# Replace with your trained model path
model = YOLO("best.pt")

# ============================================
# LOAD VIDEO
# ============================================

video_path = "helmet_video.mp4"   # Replace with your video file

cap = cv2.VideoCapture(video_path)

# Check video opened or not
if not cap.isOpened():
    print("Error opening video file")
    exit()

# ============================================
# VIDEO PROPERTIES
# ============================================

frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Save output video
out = cv2.VideoWriter(
    "output.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'),
    fps,
    (frame_width, frame_height)
)

# ============================================
# PROCESS VIDEO
# ============================================

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # YOLO Prediction
    results = model(frame)

    # Draw detections on frame
    annotated_frame = results[0].plot()

    # Show output
    cv2.imshow("Helmet Detection", annotated_frame)

    # Save output frame
    out.write(annotated_frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ============================================
# RELEASE RESOURCES
# ============================================

cap.release()
out.release()
cv2.destroyAllWindows()

print("Detection Completed")
print("Output video saved as output.mp4")