import argparse
from pathlib import Path

import cv2
import numpy as np


def create_demo_image(width=720, height=480):
    rng = np.random.default_rng(42)
    image = np.full((height, width, 3), 188, dtype=np.uint8)
    noise = rng.normal(0, 5, image.shape).astype(np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.line(image, (80, 130), (610, 155), (55, 55, 55), 4)
    cv2.ellipse(image, (420, 300), (55, 24), 20, 0, 360, (70, 70, 70), -1)
    cv2.circle(image, (210, 330), 18, (60, 60, 60), -1)
    return image


def detect_defects(image, min_area=80, max_area=20000):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blur)
    background = cv2.medianBlur(enhanced, 31)
    diff = cv2.absdiff(enhanced, background)
    _, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    defects = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / max(h, 1)
        if aspect > 20 or aspect < 0.05:
            continue
        defects.append({"x": x, "y": y, "w": w, "h": h, "area": float(area), "aspect": round(aspect, 2)})
    return mask, defects


def annotate(image, defects):
    annotated = image.copy()
    for i, defect in enumerate(defects, start=1):
        x, y, w, h = defect["x"], defect["y"], defect["w"], defect["h"]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(annotated, f"D{i} {defect['area']:.0f}", (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    return annotated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="Input image path")
    parser.add_argument("--output", default="outputs/defects.jpg")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    if args.demo:
        image = create_demo_image()
    elif args.image:
        image = cv2.imread(args.image)
        if image is None:
            raise SystemExit(f"Cannot read image: {args.image}")
    else:
        raise SystemExit("Use --demo or provide --image")

    mask, defects = detect_defects(image)
    annotated = annotate(image, defects)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), annotated)
    cv2.imwrite(str(output.with_name(output.stem + "_mask.png")), mask)
    print(f"Detected {len(defects)} defects")
    for defect in defects:
        print(defect)
    print("Saved:", output)


if __name__ == "__main__":
    main()

