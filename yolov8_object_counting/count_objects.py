import argparse
import time
from collections import Counter
from pathlib import Path

import cv2


def load_model(model_path):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install ultralytics first: pip install ultralytics") from exc
    return YOLO(model_path)


def draw_results(frame, results, names):
    counts = Counter()
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = names.get(cls_id, str(cls_id))
        counts[label] += 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 180, 90), 2)
        cv2.putText(
            frame,
            f"{label} {conf:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (30, 180, 90),
            2,
            cv2.LINE_AA,
        )
    y = 28
    for label, count in counts.most_common():
        cv2.putText(frame, f"{label}: {count}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 240), 2)
        y += 28
    return frame, counts


def run_image(model, source, output, conf, iou):
    frame = cv2.imread(str(source))
    if frame is None:
        raise SystemExit(f"Cannot read image: {source}")
    prediction = model.predict(frame, conf=conf, iou=iou, verbose=False)[0]
    annotated, counts = draw_results(frame, prediction, model.names)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), annotated)
    print("Counts:", dict(counts))
    print("Saved:", output)


def run_video(model, source, output, conf, iou):
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    total_counts = Counter()
    prev = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        prediction = model.predict(frame, conf=conf, iou=iou, verbose=False)[0]
        annotated, counts = draw_results(frame, prediction, model.names)
        total_counts.update(counts)
        now = time.time()
        display_fps = 1.0 / max(now - prev, 1e-6)
        prev = now
        cv2.putText(annotated, f"FPS: {display_fps:.1f}", (12, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 180, 30), 2)
        writer.write(annotated)
    cap.release()
    writer.release()
    print("Accumulated counts:", dict(total_counts))
    print("Saved:", output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Input image or video path")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLOv8 model path")
    parser.add_argument("--output", default=None, help="Output path")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()

    source = Path(args.source)
    output = Path(args.output) if args.output else Path("outputs") / f"{source.stem}_counted{source.suffix}"
    model = load_model(args.model)
    if source.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        run_image(model, source, output, args.conf, args.iou)
    else:
        run_video(model, source, output, args.conf, args.iou)


if __name__ == "__main__":
    main()

