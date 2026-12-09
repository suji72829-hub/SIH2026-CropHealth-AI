import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import re
import gc
import pandas as pd
import requests
import folium
import torch
import gradio as gr
from datetime import datetime

# Keep CPU memory/thread usage lower on small hosting instances.
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

REPORT_FILE = "sih_crop_health_reports.csv"
FOLLOWUP_FILE = "sih_crop_followup.csv"
FEEDBACK_FILE = "sih_ai_feedback.csv"

# =========================
# MEMORY-SAFE MODEL INFERENCE
# Models are loaded only when needed and one at a time.
# =========================
def predict_disease(img):
    from torchvision import models, transforms

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = torch.nn.Linear(
        model.classifier[1].in_features, 38
    )

    state = torch.load(
        "plant_disease_efficientnet_b0.pth",
        map_location="cpu",
        weights_only=True
    )
    model.load_state_dict(state)
    del state
    model.eval()

    image_tensor = transform(img).unsqueeze(0)
    with torch.inference_mode():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        disease_index = int(predicted.item())
        disease_confidence = float(confidence.item())

    del image_tensor, output, probabilities, confidence, predicted, model
    gc.collect()
    return disease_index, disease_confidence


def predict_pest(img):
    from ultralytics import YOLO

    model = YOLO("best (1).pt")
    results = model.predict(
        source=img,
        imgsz=320,
        conf=0.25,
        max_det=3,
        device="cpu",
        verbose=False
    )

    pest_name = "No pest detected"
    pest_confidence = 0.0

    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        boxes = results[0].boxes
        best_index = int(torch.argmax(boxes.conf).item())
        pest_confidence = float(boxes.conf[best_index].item())
        pest_id = int(boxes.cls[best_index].item())
        pest_name = results[0].names[pest_id]

    del results, model
    gc.collect()
    return pest_name, pest_confidence

classes = [
    'Apple___Apple_scab','Apple___Black_rot','Apple___Cedar_apple_rust',
