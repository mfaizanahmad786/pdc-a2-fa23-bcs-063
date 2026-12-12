"""Food-101 classifier served with FastAPI (CSC334 PDC Assignment 2, FA23-BCS-063).

GET  /accuracy -> metrics of the model packaged in this image (metrics.json)
POST /predict  -> multipart form, file field "image" -> {"label": ..., "confidence": ...}
"""
import io
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

BASE = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE / "model.pt"))
METRICS_PATH = Path(os.environ.get("METRICS_PATH", BASE / "metrics.json"))

ACCURACY_FIELDS = ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]

app = FastAPI(title="Food-101 classifier (FA23-BCS-063)")

torch.set_num_threads(max(1, os.cpu_count() or 1))

_ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
if isinstance(_ckpt, dict) and "state_dict" in _ckpt:
    _state = _ckpt["state_dict"]
    CLASSES = list(_ckpt["classes"])
else:
    _state = _ckpt
    CLASSES = None
_state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in _state.items()}

if CLASSES is None:
    # fallback: rebuild the sorted class list from a classes file if the checkpoint lacks it
    CLASSES = [l.strip() for l in open(BASE / "classes.txt") if l.strip()]
    CLASSES = sorted(CLASSES)

model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(_state)
model.eval()

METRICS = json.loads(METRICS_PATH.read_text())

# same preprocessing as the test evaluation in kaggle/train.py
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@app.get("/")
def root():
    return {"service": "Food-101 classifier", "student_id": METRICS.get("student_id"),
            "endpoints": ["GET /accuracy", "POST /predict"]}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in ACCURACY_FIELDS}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    data = await image.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="invalid image")
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    conf, idx = torch.max(probs, dim=0)
    return {"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)}
