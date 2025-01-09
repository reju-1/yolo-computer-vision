import cv2
from ultralytics import YOLO

model = YOLO("custom_models/model-y/weights/best.pt")
source_img = "x-datasets/images/val/20250107_143328.jpg"
# source_img = "x-datasets/x-rf.jpg"

# Load the image
image = cv2.imread(source_img)
if image is None:
    print(f"Error: Could not load image {source_img}.")
    exit()

# Perform object detection
results = model.predict(source=image, save=False, imgsz=640, verbose=False)

# Annotate the image and draw bounding box centers
annotated_image = results[0].plot()

for box in results[0].boxes:
    # Bounding box coordinates (converted to integers)
    x1, y1, x2, y2 = map(int, box.xyxy[0])

    # Calculate the center of the bounding box
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2

    print(f"Center (x,y) = ({center_x}, {center_y})")

    # Draw the center point on the image
    cv2.circle(
        annotated_image,
        (center_x, center_y),
        radius=5,
        color=(255, 0, 0),  # Blue circle
        thickness=-1,
    )

# Resize the annotated image for a smoother and smaller display
window_width = 800  # Adjust the window width
window_height = 600  # Adjust the window height
annotated_image_resized = cv2.resize(
    annotated_image, (window_width, window_height), interpolation=cv2.INTER_AREA
)

# Display the resized annotated image in a window
cv2.imshow("YOLO Object Detection", annotated_image_resized)

# Wait for a key press to close the window
cv2.waitKey(0)
cv2.destroyAllWindows()
