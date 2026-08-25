"""
SmartUmpire — Live Webcam Bowled Detector
-------------------------------------------
Runs your trained 5-class model on your laptop's live camera feed,
draws bounding boxes, and flags a possible "OUT" (bowled) when the
cricketBall box touches the stump box and the stump box changes
shape/position shortly after (confirms real disruption, not just a
ball passing close by).

Usage:
    python live_umpire.py --model weights/best.pt --source 0
    python live_umpire.py --model weights/best.pt --source video.mp4

Controls while running:
    q  -> quit
    r  -> reset the OUT flag / contact tracking (e.g. for the next delivery)
"""

import argparse
import time
from collections import deque

import cv2
from ultralytics import YOLO

# Must match your trained data.yaml order exactly:
# {0: 'bat-tip', 1: 'cricket-bat', 2: 'cricketBall', 3: 'player', 4: 'stump'}
CLASS_NAMES = {0: 'bat-tip', 1: 'cricket-bat', 2: 'cricketBall', 3: 'player', 4: 'stump'}
CLASS_BALL = 2
CLASS_STUMP = 4

CONF_THRESHOLD = 0.4
IMG_SIZE = 320          # lower = faster on weak CPUs, raise to 416/480 if you have headroom
LOOKAHEAD_FRAMES = 6    # how many frames after an overlap to check for stump disruption
SHAPE_CHANGE_THRESHOLD = 0.20  # fractional width/height change to count as "disrupted"

# --- Settings for the "locked-in then lost" trigger ---
LOCK_WINDOW_SECONDS = 1.0     # how far back to look for "was the stump consistently visible"
LOCK_MIN_RATIO = 0.6          # fraction of recent frames that must show the stump to count as "locked in"
BALL_NEARBY_SECONDS = 1.0     # ball must have been seen within this many seconds before stump vanished

BOX_COLORS = {
    'bat-tip': (255, 200, 0),
    'cricket-bat': (0, 165, 255),
    'cricketBall': (255, 0, 255),
    'player': (0, 0, 255),
    'stump': (0, 255, 0),
}


def boxes_overlap(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1)


def box_shape(b):
    return (b[2] - b[0], b[3] - b[1])


def shape_changed(before, after, threshold=SHAPE_CHANGE_THRESHOLD):
    w1, h1 = box_shape(before)
    w2, h2 = box_shape(after)
    width_change = abs(w1 - w2) / max(w1, 1)
    height_change = abs(h1 - h2) / max(h1, 1)
    return max(width_change, height_change) > threshold


def main():
    parser = argparse.ArgumentParser(description="Live cricket bowled-detection")
    parser.add_argument("--model", default="weights/best.pt")
    parser.add_argument("--source", default="0")
    parser.add_argument("--imgsz", type=int, default=IMG_SIZE)
    parser.add_argument("--speed", type=float, default=1.0,
                         help="Playback speed multiplier for video files. "
                              "0.5 = half speed (slower), 1.0 = real speed, 2.0 = double speed.")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source

    print(f"Loading model from {args.model} ...")
    model = YOLO(args.model)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Could not open video source.")
        return

    # For a single image or a video file, hold the final frame on screen
    # until the user presses a key, instead of closing instantly when
    # the source runs out of frames (this is what caused the "opens and
    # closes in a second" behavior).
    is_live_camera = isinstance(source, int)

    # For video files, pace playback to roughly match the source's real FPS
    # instead of running as fast as inference allows.
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_delay_ms = int(1000 / (source_fps * args.speed)) if (not is_live_camera and source_fps > 0) else 1

    # Tracks a pending contact event while we wait to see if the stump gets disrupted
    pending_contact = None   # {"stump_box": [...], "frames_waited": 0}
    out_flag_active = False
    out_flag_timer = 0
    paused = False

    # --- State for the "locked-in then lost" trigger ---
    recent_stump_presence = deque()   # list of (timestamp, was_stump_seen)
    last_ball_seen_time = None

    frame_count = 0
    fps_start = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            if is_live_camera:
                print("Camera read failed.")
                break
            else:
                # Image or video file finished — freeze on the last frame
                # and wait for a keypress instead of closing immediately.
                print("End of file. Press any key on the window to close.")
                cv2.waitKey(0)
                break

        frame_count += 1
        results = model.predict(frame, imgsz=args.imgsz, conf=CONF_THRESHOLD, verbose=False)
        boxes = results[0].boxes

        stump_box, ball_box = None, None

        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_name = CLASS_NAMES.get(cls_id, str(cls_id))
            color = BOX_COLORS.get(cls_name, (200, 200, 200))

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{cls_name} {conf:.2f}", (x1, max(y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            if cls_id == CLASS_STUMP:
                stump_box = [x1, y1, x2, y2]
            elif cls_id == CLASS_BALL:
                ball_box = [x1, y1, x2, y2]

        # --- Trigger 1: ball/stump box overlap, confirmed by shape change after ---
        if pending_contact is None:
            if stump_box and ball_box and boxes_overlap(stump_box, ball_box):
                pending_contact = {"stump_box": stump_box, "frames_waited": 0}
                print(f"[frame {frame_count}] Ball/stump contact detected — watching for disruption...")
        else:
            pending_contact["frames_waited"] += 1
            disrupted = False

            if stump_box is None:
                disrupted = True
                print(f"[frame {frame_count}] Stumps disappeared from view after contact.")
            elif shape_changed(pending_contact["stump_box"], stump_box):
                disrupted = True
                print(f"[frame {frame_count}] Stump box shape changed after contact.")

            if disrupted:
                out_flag_active = True
                out_flag_timer = time.time()
                pending_contact = None
                print(f"[frame {frame_count}] *** OUT — BOWLED (overlap+disruption confirmed) ***")
            elif pending_contact["frames_waited"] > LOOKAHEAD_FRAMES:
                print(f"[frame {frame_count}] Contact resolved: no disruption seen, likely a near-miss, not out.")
                pending_contact = None

        # --- Trigger 2: stump was consistently visible ("locked in"), then
        # suddenly isn't, while the ball was seen recently nearby in time.
        # This catches fast deliveries where the exact contact frame was
        # missed by the model (motion blur / frame timing), so Trigger 1
        # never fires even though a real bowled happened.
        now = time.time()

        if ball_box is not None:
            last_ball_seen_time = now

        recent_stump_presence.append((now, stump_box is not None))
        while recent_stump_presence and now - recent_stump_presence[0][0] > LOCK_WINDOW_SECONDS:
            recent_stump_presence.popleft()

        if not out_flag_active and len(recent_stump_presence) >= 3:
            seen_ratio = sum(1 for _, seen in recent_stump_presence if seen) / len(recent_stump_presence)
            was_locked_in = seen_ratio >= LOCK_MIN_RATIO
            stump_missing_now = stump_box is None
            ball_was_nearby = (
                last_ball_seen_time is not None
                and (now - last_ball_seen_time) <= BALL_NEARBY_SECONDS
            )

            if was_locked_in and stump_missing_now and ball_was_nearby:
                out_flag_active = True
                out_flag_timer = now
                pending_contact = None
                print(f"[frame {frame_count}] *** OUT — BOWLED (stump lock lost near ball) ***")
                recent_stump_presence.clear()

        # --- On-screen overlay ---
        if out_flag_active:
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), (0, 0, 200), -1)
            cv2.putText(frame, "POSSIBLE OUT - BOWLED", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
            # Keep the banner up for 3 seconds, then auto-clear
            if time.time() - out_flag_timer > 3:
                out_flag_active = False

        # FPS counter
        if frame_count % 30 == 0:
            elapsed = time.time() - fps_start
            fps = frame_count / elapsed
            print(f"FPS: {fps:.2f}")

        cv2.putText(frame, "SPACE=pause  n=step  r=reset  q=quit", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("SmartUmpire - Live", frame)
        key = cv2.waitKey(frame_delay_ms) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            out_flag_active = False
            pending_contact = None
            recent_stump_presence.clear()
            last_ball_seen_time = None
            print("Reset for next delivery.")
        elif key == ord(' '):
            paused = not paused
            print("Paused." if paused else "Resumed.")

        # While paused: freeze here, only advance one frame on 'n', or quit/reset
        while paused:
            key2 = cv2.waitKey(50) & 0xFF
            if key2 == ord(' '):
                paused = False
                print("Resumed.")
            elif key2 == ord('n'):
                print("Stepping one frame...")
                break
            elif key2 == ord('q'):
                paused = False
                cap.release()
                cv2.destroyAllWindows()
                return
            elif key2 == ord('r'):
                out_flag_active = False
                pending_contact = None
                recent_stump_presence.clear()
                last_ball_seen_time = None
                print("Reset for next delivery.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
