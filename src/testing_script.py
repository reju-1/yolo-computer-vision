import cv2
from ultralytics import YOLO

# Path to our model
model = YOLO("custom_models/model-x/weights/best.pt")

# "ls /dev/video*" for see webcams
cap = cv2.VideoCapture(2)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: Could not read frame.")
        break

    results = model.predict(source=frame, save=False, imgsz=640, verbose=False)

    # Annotate frame and draw bounding box centers
    annotated_frame = results[0].plot()

    for box in results[0].boxes:

        # Bounding box coordinates (converted to integers)
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        print(f"Center (x,y) = ({center_x}, {center_y})")

        # Drawing the center
        cv2.circle(
            annotated_frame,
            (center_x, center_y),
            radius=5,
            color=(255, 0, 0),
            thickness=-1,
        )

    cv2.imshow("YOLO Real-Time Detection", annotated_frame)

    # Break on 'q' key
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
