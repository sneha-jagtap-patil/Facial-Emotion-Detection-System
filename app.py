from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from ultralytics import YOLO

import cv2
import numpy as np
import base64
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# FastAPI application
app = FastAPI(title="Facial Emotion Detection System")

# Static files
app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static"
)

# HTML templates
templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)

# Load trained YOLO model
model = YOLO(str(BASE_DIR / "best.pt"))



def run_detection(cv_image: np.ndarray):

    results = model.predict(
        source=cv_image,
        conf=0.05,
        imgsz=640,
        verbose=False
    )

    if len(results) == 0:
        raise HTTPException(
            status_code=500,
            detail="Model inference failed."
        )

    r = results[0]
    detections = []

    print("\n========== MODEL PREDICTION ==========")
    print("Model Classes:", model.names)
    print("Number of Boxes:", len(r.boxes))

    if r.boxes is not None and len(r.boxes) > 0:

        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), conf, cls in zip(
            xyxy, confs, classes
        ):

            label = model.names[int(cls)]

            print(f"Emotion: {label} | Confidence: {conf:.4f}")

            detections.append({
                "label": label,
                "confidence": float(conf),
                "box": [
                    float(x1),
                    float(y1),
                    float(x2),
                    float(y2)
                ]
            })

    else:
        print("No emotion detected!")

    annotated = r.plot()

    success, buffer = cv2.imencode(".jpg", annotated)

    if not success:
        raise HTTPException(
            status_code=500,
            detail="Image encoding failed."
        )

    image_base64 = base64.b64encode(buffer).decode("utf-8")

    return {
        "detections": detections,
        "image_data": f"data:image/jpeg;base64,{image_base64}"
    }


# Home Page
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )


# Image Upload and Emotion Detection
@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(
        (".jpg", ".jpeg", ".png")
    ):
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are supported."
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Empty image file."
        )

    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Could not decode image."
        )

    result = run_detection(image)

    return JSONResponse(result)


# Run Application
if __name__ == "__main__":

    import uvicorn

    host = "127.0.0.1"
    port = 8000

    print(f"Starting application on http://{host}:{port}")

    uvicorn.run(
        app,
        host=host,
        port=port
    )