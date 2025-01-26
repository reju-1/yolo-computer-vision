import cv2
from ultralytics import YOLO
import time


# Load the Trained model
model = YOLO("custom_models/model-zz/weights/best.pt")


def calculate_distance(rf_obj: tuple, detected_obj: tuple, rf_real_size_mm=40):
    """
    Calculate the distance between the reference object and the detected object in real-world units.

    Parameters:
    - rf_obj (tuple[x, y, "name", xyxy]): The reference object containing its (x, y) coordinates.
    - detected_obj (tuple[x, y, "name", xyxy]): The detected object containing its (x, y) coordinates.
    - rf_real_size_mm (float): The real-world size of the reference object in mm (default: 4mm).

    Returns:
    - dict: Contains the pixel distance and the real-world distance.
    """

    # Pixel coordinates of the reference object
    ref_x, ref_y = rf_obj[0], rf_obj[1]
    # Pixel coordinates of the detected object
    obj_x, obj_y = detected_obj[0], detected_obj[1]

    # Calculate the pixel distance using Euclidean formula
    # pixel_distance = ((obj_x - ref_x) ** 2 + (obj_y - ref_y) ** 2) ** 0.5
    pixel_distance = (obj_x**2 + obj_y**2) ** 0.5  # 0, 0

    # Calculate the pixel-to-mm ratio
    x1, y1, x2, y2 = rf_obj[3]
    abs_x, abs_y = abs(x1 - x2), abs(y1 - y2)
    ref_pixel_size = min(abs_x, abs_y)

    pixel_to_mm_ratio = rf_real_size_mm / ref_pixel_size

    # Calculate the real-world distance in mm
    real_world_distance = pixel_distance * pixel_to_mm_ratio

    print(
        f"reference_size: {ref_pixel_size * pixel_to_mm_ratio} {pixel_to_mm_ratio = }"
    )

    return {
        "pixel_distance": pixel_distance,
        "real_world_distance": real_world_distance,
    }


def pixel_to_mm_mapping(rf_obj: tuple, rf_real_size_mm=40):
    """
    give the length of single pixel in millimeter.

    Parameters:
    - rf_obj (tuple[x, y, "name", xyxy]): Reference obj center (x, y) and bounding box (xyxy).
    - rf_real_size_mm (float): The real-world size of the reference object in mm (default: 40mm).

    Returns:
    - float: pixel length in millimeter
    """

    # Calculate the pixel-to-mm ratio
    x1, y1, x2, y2 = rf_obj[3]
    abs_x, abs_y = abs(x1 - x2), abs(y1 - y2)
    ref_pixel_size = min(abs_x, abs_y)

    pixel_to_mm_ratio = rf_real_size_mm / ref_pixel_size

    # mm = pixel * pixel_to_mm_ratio
    return pixel_to_mm_ratio


def find_critical_from_reference(detect_boxes, classes_map: dict, debug=False) -> dict:
    """
    example response
    result = {
        "status": "ok", "ok/fail"
        "message": "Optional",
        "name" : "Object name",
        "x": 0,
        "y": 0,
        "row_value": "(x, y, name)"
    }

    x, y are the translated value from RF object.
    row_value is the row coordinate of x, y
    """
    ROI = (3000, 3000)  # Region of interest 3000px by 3000px

    # [x_center, y_center, name, xyxy_tuple]
    reference_object: list[tuple[int, int, str, tuple]] = []
    other_object: list[tuple[int, int, str, tuple]] = []

    for box in detect_boxes:
        # Bounding box coordinates (converted to integers)
        xyxy = tuple(map(int, box.xyxy[0]))

        x1, y1, x2, y2 = xyxy
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        # Get the class index and name
        class_index = int(box.cls[0])
        object_name = classes_map[class_index]

        if object_name == "rf":
            reference_object.append((center_x, center_y, object_name, xyxy))
        else:
            other_object.append((center_x, center_y, object_name, xyxy))

    if not (len(reference_object) == 1):
        return {
            "status": "fail",
            "message": "Multiple/None reference object presents",
        }

    rf = reference_object.pop()
    results = []
    for item in other_object:
        x = item[0] - rf[0]
        y = item[1] - rf[1]

        if x < 0 or y < 0:
            continue
        if x > ROI[0] or y > ROI[1]:
            continue

        # [x_center, y_center, name, xyxy_tuple]
        results.append((x, y, item[2], item[3]))

    if len(results) == 0:
        return {
            "status": "fail",
            "message": "No Object Presence in the ROI",
        }
    result = sorted(results, key=lambda c: c[1])[0]  # first item

    mm_ratio = pixel_to_mm_mapping(rf_obj=rf)

    if debug:
        print(f"Detected: {object_name}, Center(x, y)= {center_x},{center_y}")
        distance = calculate_distance(rf_obj=rf, detected_obj=result)
        print(f"Distance from reference: {distance} mm.")
        print(f"Pixel to mm ratio: {mm_ratio}")

    return {
        "status": "ok",
        # mm distance
        "x_mm": result[0] * mm_ratio,
        "y_mm": result[1] * mm_ratio,
        # raw pixel
        "x": result[0],
        "y": result[1],
        "name": result[2],
        "xyxy": result[3],
    }


# <---------------------------------------Benchmarking-------------------------------------------->#
# Decorator for measuring execution time
def measure_time(func):
    def wrapper(*args, **kwargs):
        t1 = time.time()
        result = func(*args, **kwargs)
        t2 = time.time()
        print(f"Time taken: {t2 - t1:.4f} seconds")
        return result

    return wrapper


@measure_time
def benchmarking(img_url, model, find_critical_from_reference):
    image = cv2.imread(img_url)
    results = model.predict(source=image, save=False, imgsz=640, verbose=False)
    obj = find_critical_from_reference(results[0].boxes, classes_map=model.names)
    print(obj)


# List of image paths
image_list = [
    "x-datasets/rf/rf-flat.jpg",
    "x-datasets/rf/rf-inverted.jpg",
    "x-datasets/rf/rf.jpg",
]

# Apply the benchmark
for img_url in image_list:
    benchmarking(img_url, model, find_critical_from_reference)
    print("-" * 100)
