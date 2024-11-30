from ultralytics import YOLO

# Loading a pretrained YOLOv8 model
model = YOLO("yolov8n.pt")

model.train(
    data="datasets.yaml",
    imgsz=640,
    epochs=30,
    batch=10,
    project="custom_models",  # Save directory
    name="model-x",  # Experiment name
    save=True,
)
