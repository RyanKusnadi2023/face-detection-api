import base64
from io import BytesIO
from typing import List

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from ultralytics import YOLO

app = FastAPI(
    title="YOLOv8 Face-Crop API",
    summary="Demo API with two inference back-ends (ONNX & PyTorch)",
)

# ── Load models once at startup ─────────────────────────────────────────────────
try:
    model_onnx = YOLO("yolov8_face_detection_model.onnx")
    model_pt   = YOLO("yolov8_face_detection_model.pt")
    model_fp16 = YOLO("yolov8_face_detection_model_fp16.onnx")
except Exception as e:
    raise RuntimeError(f"Failed to load YOLO weights: {e}") from e


# ── Helper functions ───────────────────────────────────────────────────────────
def _bytes_to_rgb(bytes_data: bytes) -> np.ndarray:
    """Decode raw bytes → RGB np.ndarray."""
    img_bgr = cv2.imdecode(
        np.frombuffer(bytes_data, np.uint8),
        cv2.IMREAD_COLOR
    )
    if img_bgr is None:
        raise ValueError("Unable to decode image")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _crop_faces(img_rgb: np.ndarray, model: YOLO) -> List[np.ndarray]:
    """Run detection and return list of cropped face images."""
    results = model(source=img_rgb, verbose=False, save=False)
    if not results or not results[0].boxes:
        return []

    faces = []
    for (x1, y1, x2, y2) in results[0].boxes.xyxy:
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        x1, y1 = max(x1, 0), max(y1, 0)
        x2 = min(x2, img_rgb.shape[1])
        y2 = min(y2, img_rgb.shape[0])
        faces.append(img_rgb[y1:y2, x1:x2])
    return faces


async def _handle_request_file(
    upload: UploadFile, model: YOLO
) -> StreamingResponse:
    """
    Decode upload → detect & crop faces → pick largest → return as PNG file.
    """
    data = await upload.read()
    img_rgb = _bytes_to_rgb(data)

    faces = _crop_faces(img_rgb, model)
    if not faces:
        raise HTTPException(status_code=404, detail="No faces detected")

    # pick the largest face by area
    largest = max(faces, key=lambda im: im.shape[0] * im.shape[1])

    # encode to PNG
    ok, buf = cv2.imencode(
        ".png", 
        cv2.cvtColor(largest, cv2.COLOR_RGB2BGR)
    )
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode image")

    bytes_io = BytesIO(buf.tobytes())
    return StreamingResponse(bytes_io, media_type="image/png")


# ── API endpoints ──────────────────────────────────────────────────────────────
@app.post("/crop-largest-face/onnx", summary="Crop largest face with ONNX model")
async def crop_largest_onnx(file: UploadFile = File(...)):
    return await _handle_request_file(file, model_onnx)


@app.post("/crop-largest-face/pt", summary="Crop largest face with PyTorch model")
async def crop_largest_pt(file: UploadFile = File(...)):
    return await _handle_request_file(file, model_pt)

@app.post("/crop-largest-face/fp", summary="Crop largest face with ONNX FP16 model")
async def crop_largest_pt(file: UploadFile = File(...)):
    return await _handle_request_file(file, model_fp16)


@app.get("/", include_in_schema=False)
def _root():
    return {"msg": "Face-Crop API is up. Use /docs for Swagger UI."}
