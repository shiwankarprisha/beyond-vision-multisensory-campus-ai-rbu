
from ultralytics import YOLO

model = YOLO("runs/detect/BeyondVision/sports_detection/weights/best.pt")

videos = [
    "Video_Dataset/Sports/Football.mp4",
    "Video_Dataset/Sports/Running.mp4",
    "Video_Dataset/Sports/Skating.mp4"
]

for video in videos:
    print(f"\nTesting {video}...")

    model.predict(
        source=video,
        conf=0.4,
        save=True,
        device="cpu"
    )

print("\nAll three sports videos tested successfully!")
