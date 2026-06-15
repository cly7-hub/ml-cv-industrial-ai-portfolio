# Industrial Surface Defect Detection

This project detects simple surface defects such as scratches, stains, and spots using classical image processing. It is useful when defects have clear contrast and explainability is more important than deep learning complexity.

## Method

1. Convert image to grayscale.
2. Enhance local contrast.
3. Apply adaptive thresholding.
4. Clean masks using morphology.
5. Filter connected components by area and aspect ratio.
6. Export bounding boxes and defect statistics.

## Usage

```bash
python detect_defects.py --demo
python detect_defects.py --image path/to/product.jpg --output outputs/defects.jpg
```

