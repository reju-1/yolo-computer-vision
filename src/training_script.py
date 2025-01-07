from ultralytics import YOLO

# Loading a pretrained YOLOv8 model
model = YOLO("yolov8n.pt")

model.train(
    data="x-datasets.yaml",
    imgsz=640,
    epochs=50,
    batch=10,
    project="custom_models",  # Save directory
    name="model-y",  # Experiment name
    save=True,
)
