from ultralytics import YOLO

# Load a lightweight pretrained model
model = YOLO("yolo11n.pt")

# Train on your custom dataset
model.train(
    data="dataset/data.yaml",
    epochs=20,
    imgsz=416,
    batch=4,
    device="cpu",
    workers=0,
    project="BeyondVision",
    name="sports_detection"
)
