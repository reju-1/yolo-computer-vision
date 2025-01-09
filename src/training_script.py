from ultralytics import YOLO

# Loading a pretrained YOLOv8 model
model = YOLO("yolov8n.pt")

model.train(
    data="x-datasets.yaml",
    imgsz=640,
    epochs=115,
    batch=3,
    project="custom_models",  # Save directory
    name="model-zz",  # Experiment name
    save=True,
)
