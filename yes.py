import argparse
import time
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Run YOLO inference")
    parser.add_argument("--model", default="weights/best.pt")
    parser.add_argument("--source", default="0")  # "0" = default camera
    args = parser.parse_args()

    # If it looks like a plain integer, treat it as a camera index
    source = int(args.source) if args.source.isdigit() else args.source

    model = YOLO(args.model)

    frame_count = 0
    start_time = time.time()

    for result in model.predict(
        source=source,
        imgsz=416,
        show=True,        # keep True if you want to see the live feed
        save=False,        # turn off disk writes for speed
        verbose=False,
        stream=True,
        vid_stride=3,      # only run inference every 3rd frame
        project="output"
    ):
        frame_count += 1
        if frame_count % 30 == 0:
            elapsed = time.time() - start_time
            fps = frame_count / elapsed
            print(f"FPS: {fps:.2f}")

if __name__ == "__main__":
    main()