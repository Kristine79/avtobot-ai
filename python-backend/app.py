from fastapi import FastAPI, File, HTTPException, UploadFile

from detector import default_detector
from photo import MAX_UPLOAD_BYTES, InvalidPhoto, PhotoTooLarge, inspect_photo
from schemas import AssessmentResult
from workflow import assess_photo

app = FastAPI(title="AvtoBot AI - Python prototype", version="0.1.0")


@app.get("/health")
def health():
    detector = default_detector()
    return {"status": "ok", "engine": "langgraph", "detector": detector.name}


@app.post("/v2/assessment/photo", response_model=AssessmentResult)
def assessment(photo: UploadFile = File(...)):
    try:
        # Bounded read; do not trust filename or supplied content type.
        data = photo.file.read(MAX_UPLOAD_BYTES + 1)
        info = inspect_photo(data)
        return assess_photo(info, image_bytes=data)
    except PhotoTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except InvalidPhoto as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        photo.file.close()
