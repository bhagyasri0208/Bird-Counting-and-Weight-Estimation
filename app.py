from fastapi import FastAPI, UploadFile, File
import shutil
from analyze_video import analyze_video

app = FastAPI()

@app.get("/")
def root():
    return {"message": "Bird Counting API is running"}

@app.get("/health")
def health():
    return {"status": "OK"}

@app.post("/analyze_video")
def analyze_video_api(file: UploadFile = File(...)):
    video_path = f"temp_{file.filename}"
    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    counts, weights = analyze_video(video_path)

    return {
        "counts": counts,
        "weight_estimates": weights,
        "artifact": "artifacts/annotated_output.mp4"
    }
