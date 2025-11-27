# app.py

import os
import uuid
import shutil
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from ultralytics import YOLO

UPLOAD_DIR = "uploads"
SAVED_DIR = "saved"
ALLOWED_EXT = {".mp4", ".mov", ".avi", ".mkv"}

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(SAVED_DIR, exist_ok=True)

app = FastAPI(title="Droneshield Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load YOLO model once

# Model 1: General objects
model_general = YOLO("yolov8n.pt")

# Model 2: High accuracy drone model
model_drone = YOLO("best (1).pt")   


# ---------------------------
# SINGLE FRAME DETECTION (Camera feed)
# ---------------------------
@app.post("/detect_frame")
async def detect_frame(file: UploadFile = File(...)):
    frame_bytes = await file.read()
    np_arr = np.frombuffer(frame_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    # ----- GENERAL MODEL -----
    general_res = model_general(frame, verbose=False)

    detections = []
    for box in general_res[0].boxes:
        cls = int(box.cls)
        name = general_res[0].names[cls]
        conf = float(box.conf)
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]

        detections.append({
            "name": name,
            "confidence": conf,
            "bbox": [x1, y1, x2, y2]
        })

    # ----- CUSTOM DRONE MODEL -----
    drone_res = model_drone(frame, verbose=False)

    for box in drone_res[0].boxes:
        cls = int(box.cls)
        name = drone_res[0].names[cls]
        conf = float(box.conf)

        # apply confidence threshold
        if conf < 0.55:
            continue
        
        # get bbox
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]

        # apply box size threshold
        w = x2 - x1
        h = y2 - y1
        if w < 30 or h < 30:
            continue

        # append ONLY if custom model says it's drone
        detections.append({
            "name": "drone",
            "confidence": conf,
            "bbox": [x1, y1, x2, y2]
        })

    return {"detections": detections}



@app.get("/")
def home():
    return {"message": "Backend running"}
