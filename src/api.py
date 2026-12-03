import io
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

import predict

MAX_UPLOAD_MB = 15
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

_predict_lock = threading.Lock()      # one prediction at a time (keeps the model safe)


@asynccontextmanager
async def lifespan(app: FastAPI):
    predict._load()                   # load the model ONCE, when the server starts
    yield


app = FastAPI(title="Soybean Leaf Disease Prediction API", lifespan=lifespan)

# CORS lets a web page served from a different address call this API.
# "*" is fine for local development only. Restrict it before putting this online.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "Soybean leaf disease API is running. Open /docs to try it."}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_file": predict.MODEL_FILE,
        "uncertain_below": predict.UNCERTAIN_BELOW,
    }


@app.post("/predict")
def predict_endpoint(file: UploadFile = File(...)):
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413,
                            detail=f"The photo is too large (limit {MAX_UPLOAD_MB} MB).")

    try:
        with _predict_lock:
            return predict.predict_image(io.BytesIO(data))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400,
                            detail="The file is not a readable image. Please upload a JPG or PNG photo.")