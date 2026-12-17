# ============================================
# REAL-TIME HELMET DETECTION USING WEBCAM
# ============================================

# Install libraries first:
# pip install ultralytics opencv-python

from ultralytics import YOLO
import cv2

# ============================================
# LOAD TRAINED MODEL
# ============================================

# Replace with your trained model path
model = YOLO("best.pt")

# ============================================
# START WEBCAM
# ============================================

cap = cv2.VideoCapture(0)   # 0 = default webcam

# Check camera
if not cap.isOpened():
    print("Cannot Open Camera")
    exit()

print("Press 'Q' to Exit")

# ============================================
# REAL-TIME DETECTION
# ============================================

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    # YOLO Prediction
    results = model.predict(
        source=frame,
        conf=0.4,
        show=False
    )

    # Draw detections
    annotated_frame = results[0].plot()

    # Show output
    cv2.imshow("Helmet Detection", annotated_frame)

    # Exit on pressing Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ============================================
# RELEASE RESOURCES
# ============================================

cap.release()
cv2.destroyAllWindows()