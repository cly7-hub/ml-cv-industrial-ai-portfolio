# YOLOv8 Real-Time Object Detection and Counting

This project runs YOLOv8 inference on images or videos, draws detection boxes, and exports per-class counts. It is suitable for product counting, traffic counting, and basic industrial object detection demos.

## Features

- Image and video inference
- Confidence and IoU threshold configuration
- Per-class count summary
- Annotated output export
- Optional FPS display for video

## Usage

```bash
pip install ultralytics opencv-python
python count_objects.py --source samples/test.jpg --model yolov8n.pt --conf 0.35 --iou 0.5
```

For video:

```bash
python count_objects.py --source samples/test.mp4 --model yolov8n.pt --output outputs/result.mp4
```

