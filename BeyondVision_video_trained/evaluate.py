
from ultralytics import YOLO

model = YOLO("runs/detect/BeyondVision/sports_detection/weights/best.pt")

metrics = model.val(
    data="dataset/data.yaml",
    split="test",
    device="cpu",
    plots=True
)

print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
