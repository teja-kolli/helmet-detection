# =====================================================
# HELMET / NO HELMET DETECTION WITH CONFIDENCE %
# =====================================================

# Install Required Libraries:
# pip install ultralytics opencv-python

from ultralytics import YOLO
import cv2

# =====================================================
# LOAD TRAINED MODEL
# =====================================================

model = YOLO("best.pt")

# =====================================================
# VIDEO INPUT
# =====================================================

video_path = "a.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error Opening Video")
    exit()

# =====================================================
# VIDEO SAVE SETTINGS
# =====================================================

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

out = cv2.VideoWriter(
    "output.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'),
    fps,
    (frame_width, frame_height)
)

# =====================================================
# CLASS NAMES
# =====================================================

class_names = {
    0: "Helmet",
    1: "No Helmet"
}

print("Press Q to Exit")

# =====================================================
# PROCESS VIDEO
# =====================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # YOLO Prediction
    results = model(frame)

    # Get detections
    boxes = results[0].boxes

    for box in boxes:

        # Bounding Box Coordinates
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Confidence Score
        conf = float(box.conf[0])

        # Convert Confidence to Percentage
        accuracy = conf * 100

        # Class ID
        cls = int(box.cls[0])

        label = class_names[cls]

        # =====================================================
        # HELMET / NO HELMET STATUS
        # =====================================================

        if label == "Helmet":

            color = (0, 255, 0)

            text = f"Helmet : {accuracy:.1f}%"

        else:

            color = (0, 0, 255)

            text = f"No Helmet : {accuracy:.1f}%"

        # Draw Rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Display Text
        cv2.putText(
            frame,
            text,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    # =====================================================
    # SHOW FPS
    # =====================================================

    cv2.imshow("Helmet Detection", frame)

    # Save Output Video
    out.write(frame)

    # Exit Key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =====================================================
# RELEASE RESOURCES
# =====================================================

cap.release()
out.release()
cv2.destroyAllWindows()

print("Detection Completed")
print("Output saved as output.mp4")