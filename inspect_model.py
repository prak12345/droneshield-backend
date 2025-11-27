# inspect_model.py
from ultralytics import YOLO
import cv2

# Path to your uploaded file (change if you move it)
model_path = "best (1).pt"

print("Loading model:", model_path)
model = YOLO(model_path)

print("Model loaded. Classes (index:name):")
for idx, name in model.names.items():
    print(idx, ":", name)

# Quick test on a sample image (replace sample.jpg with a path to a real image)
sample_image = "sample.jpg"   # put an image in same folder or change path
img = cv2.imread(sample_image)
if img is None:
    print("No sample image found at", sample_image, "- skipping image test.")
else:
    results = model(img)
    print("Detections output (summary):")
    print(results[0].boxes)   # shows boxes, class ids, confidence
    annotated = results[0].plot()
    cv2.imwrite("annotated_sample.jpg", annotated)
    print("Wrote annotated_sample.jpg with model's boxes.")
