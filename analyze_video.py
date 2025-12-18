import cv2
import numpy as np
from ultralytics import YOLO
from tracker import Track, iou

model = YOLO("yolov8n.pt")


def analyze_video(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(3))
    height = int(cap.get(4))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(
        "artifacts/annotated_output.mp4",
        fourcc, fps, (width, height)
    )

    tracks = []
    next_id = 0
    counts = []

    frame_no = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)[0]
        detections = []

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append([x1, y1, x2, y2])

        updated_tracks = []

        for det in detections:
            matched = False
            for tr in tracks:
                if iou(det, tr.bbox) > 0.4:
                    tr.bbox = det
                    area = (det[2]-det[0])*(det[3]-det[1])
                    tr.areas.append(area)
                    tr.missed = 0
                    updated_tracks.append(tr)
                    matched = True
                    break

            if not matched:
                tr = Track(next_id, det)
                area = (det[2]-det[0])*(det[3]-det[1])
                tr.areas.append(area)
                updated_tracks.append(tr)
                next_id += 1

        tracks = updated_tracks

        # Draw boxes
        for tr in tracks:
            x1, y1, x2, y2 = tr.bbox
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"ID {tr.id}", (x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        count = len(tracks)
        counts.append({
            "timestamp_sec": frame_no / fps,
            "count": count
        })

        cv2.putText(frame, f"Count: {count}", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

        out.write(frame)
        frame_no += 1

    cap.release()
    out.release()

    # Weight estimation (index)
    areas = [np.mean(t.areas) for t in tracks]
    mean_area = np.mean(areas) if areas else 1

    weights = []
    for t in tracks:
        weights.append({
            "track_id": t.id,
            "weight_index": np.mean(t.areas) / mean_area
        })

    return counts, weights
