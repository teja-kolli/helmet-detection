# =====================================================
# HELMET / NO HELMET DETECTION WITH ACCURACY %
# =====================================================

# Install libraries:
# pip install ultralytics opencv-python

from ultralytics import YOLO
import cv2

# =====================================================
# LOAD TRAINED MODEL
# =====================================================

# Your trained helmet model
model = YOLO("best.pt")

# =====================================================
# START CAMERA
# =====================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("Press Q to Exit")

# =====================================================
# CLASS NAMES
# =====================================================

class_names = {
    0: "Helmet",
    1: "No Helmet"
}

# =====================================================
# DETECTION LOOP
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

        # Bounding box coordinates
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Confidence Score
        conf = float(box.conf[0])

        # Convert to Percentage
        accuracy = conf * 100

        # Class ID
        cls = int(box.cls[0])

        label = class_names[cls]

        # =====================================================
        # DRAW BOXES AND STATUS
        # =====================================================

        if label == "Helmet":

            color = (0, 255, 0)   # Green

            text = f"Person Wearing Helmet : {accuracy:.1f}%"

        else:

            color = (0, 0, 255)   # Red

            text = f"Person NOT Wearing Helmet : {accuracy:.1f}%"

        # Draw rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Put text
        cv2.putText(
            frame,
            text,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    # Show output
    cv2.imshow("Helmet Detection", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =====================================================
# RELEASE
# =====================================================

cap.release()
cv2.destroyAllWindows()