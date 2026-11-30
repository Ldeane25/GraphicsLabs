import argparse

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Lab 10 YOLO video detection and tracking")
    parser.add_argument("video", help="Path to a local video")
    parser.add_argument("--class-id", type=int, default=15, help="YOLO class ID (default: 15, cat)")
    parser.add_argument("--track", action="store_true", help="Track detections and count unique IDs")
    args = parser.parse_args()

    video = cv2.VideoCapture(args.video)
    if not video.isOpened():
        video.release()
        parser.error(f"Could not open video: {args.video}")

    seen_ids = set()
    try:
        model = YOLO("yolo11n.pt")
        if args.class_id not in model.names:
            parser.error(f"Unknown class ID: {args.class_id}")

        while True:
            success, frame = video.read()
            if not success:
                break

            if args.track:
                result = model.track(
                    frame, persist=True, tracker="bytetrack.yaml",
                    classes=[args.class_id], verbose=False,
                )[0]
                if result.boxes is not None and result.boxes.id is not None:
                    seen_ids.update(result.boxes.id.int().cpu().tolist())
            else:
                result = model.predict(frame, classes=[args.class_id], verbose=False)[0]

            annotated = result.plot()
            if args.track:
                label = f"Unique {model.names[args.class_id]} tracks: {len(seen_ids)}"
                cv2.putText(annotated, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2)
            cv2.imshow("YOLO video", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        video.release()
        cv2.destroyAllWindows()

    if args.track:
        print(f"Unique track IDs: {len(seen_ids)}")


if __name__ == "__main__":
    main()
