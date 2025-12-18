Here is the README.md file for Bird Counting and Weight Estimation (CCTV Video) Project:

***Bird Counting and Weight Estimation (CCTV Video)**
This project implements a prototype system for bird counting and weight estimation using a fixed-camera poultry CCTV video.
It uses YOLO-based object detection, tracking, and a FastAPI backend to expose results via an API.


***Features**

- Detect birds frame-by-frame from video
- Track birds across frames using IOU-based tracking
- Count birds over time using stable track IDs
- Estimate bird weight using bounding-box area as a proxy
- Expose results via a REST API
- Generate annotated output video


**Tech Stack**

- Python 3.9+
- FastAPI
- OpenCV
- YOLO (Ultralytics)
- NumPy