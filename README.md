# ML, Computer Vision, and Industrial AI Portfolio

This repository contains practical project templates for machine learning, computer vision, and industrial inspection scenarios. The projects are designed to match common internship tasks: data preprocessing, model training, evaluation, visual inference, defect segmentation, and manufacturing-oriented predictive modeling.

## Projects

| Project | Main Skills | Output |
| --- | --- | --- |
| `yolov8_object_counting` | YOLOv8, OpenCV, detection counting | Image/video detection and per-class counts |
| `industrial_defect_detection` | OpenCV, thresholding, morphology | Defect masks, bounding boxes, area statistics |
| `structured_data_classification` | Pandas, scikit-learn, XGBoost-style workflow | Classification metrics and confusion matrix |
| `product_price_prediction` | Data cleaning, feature engineering, regression | Price prediction and feature importance |
| `predictive_maintenance` | Sensor features, sliding windows, classification | Equipment state prediction and report |
| `vla_decision_system_design` | CLIP/VLM concepts, policy learning | Reproduction notes and design plan |

## Quick Start

Create a Python environment and install common dependencies:

```bash
pip install -r requirements.txt
```

Run any project from the repository root. For example:

```bash
python structured_data_classification/train.py
python product_price_prediction/train.py
python predictive_maintenance/train.py
python industrial_defect_detection/detect_defects.py --demo
```

The YOLOv8 project needs `ultralytics` and a model weight file or online model download:

```bash
pip install ultralytics
python yolov8_object_counting/count_objects.py --source path/to/image_or_video --model yolov8n.pt
```

## Notes

These projects are original educational implementations. They can be extended with public datasets, better model tuning, experiment tracking, and deployment scripts.

