
import cv2
from pathlib import Path

video_folder = Path("Video_Dataset/Sports")
output_folder = Path("extracted_frames/Sports")

output_folder.mkdir(parents=True, exist_ok=True)

for video_path in video_folder.glob("*.mp4"):

    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    interval = max(1, int(fps * 2))

    frame_number = 0
    saved = 0

    video_output = output_folder / video_path.stem
    video_output.mkdir(parents=True, exist_ok=True)

    while True:
        success, frame = cap.read()

        if not success:
            break

        if frame_number % interval == 0:
            filename = video_output / f"frame_{saved:04d}.jpg"
            cv2.imwrite(str(filename), frame)
            saved += 1

        frame_number += 1

    cap.release()
    print(f"{video_path.name}: {saved} frames extracted")

print("Frame extraction completed!")
