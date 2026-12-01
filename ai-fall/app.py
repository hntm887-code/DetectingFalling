import base64
import hmac
import math
import os
import secrets
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
from dotenv import load_dotenv
from flask import Flask, abort, jsonify, request

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
source = os.getenv("CAMERA_SOURCE", "demo")
pages_origin = os.getenv("PAGES_ORIGIN", "").rstrip("/")
configured_token = os.getenv("APP_TOKEN", "")
if pages_origin and (not pages_origin.startswith("https://") or len(configured_token) < 24):
    raise SystemExit("Set HTTPS PAGES_ORIGIN and APP_TOKEN with at least 24 characters.")
app = Flask(__name__, static_folder=str(ROOT / "docs"), static_url_path="/ui")
lock = threading.Lock()
state = dict(status="Đang khởi động", image=None, events=[], people=0, demo=source == "demo")


class FallTrack:
    def __init__(self):
        self.upright = None
        self.down = None
        self.alerted = False
        self.seen = 0.0

    def update(self, now, torso_angle, ratio):
        if now - self.seen > 0.8:
            self.down = None
        self.seen = now
        if torso_angle < 30 and ratio > 1.2:
            self.upright = now
            self.alerted = False
        prone = torso_angle > 55 and ratio < 1.05
        if not prone:
            self.down = None
        elif self.down is None and self.upright is not None and now - self.upright <= 2.5:
            self.down = now
        if prone and self.down is not None and now - self.down >= 1.0 and not self.alerted:
            self.alerted = True
            return True
        return False


def publish(status, frame=None, people=0, alerts=()):
    image = None
    if frame is not None:
        width = frame.shape[1]
        if width > 960:
            frame = cv2.resize(frame, (960, round(frame.shape[0] * 960 / width)))
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            image = base64.b64encode(data.tobytes()).decode("ascii")
    with lock:
        for track_id in alerts:
            state["events"].insert(0, dict(id=secrets.token_hex(8), track=track_id,
                                          time=datetime.now().astimezone().isoformat()))
        del state["events"][20:]
        state.update(status=status, image=image, people=people)


def demo():
    import numpy as np

    start = time.monotonic()
    previous = -1
    while True:
        elapsed = time.monotonic() - start
        cycle, phase = divmod(elapsed, 12)
        down = phase >= 8
        frame = np.full((486, 864, 3), (37, 26, 15), dtype=np.uint8)
        cv2.putText(frame, "SIMULATION / NO CAMERA", (36, 65), 0, 1, (235, 230, 205), 2)
        cv2.line(frame, (80, 380), (790, 380), (110, 110, 110), 2)
        color = (65, 95, 255) if down else (190, 220, 80)
        head, hip, feet = ((310, 345), (440, 345), (560, 365)) if down else (
            (425, 175), (425, 270), (425, 365))
        cv2.circle(frame, head, 17, color, 3)
        cv2.line(frame, head, hip, color, 4)
        cv2.line(frame, hip, feet, color, 4)
        alerts = [1] if phase >= 9 and cycle != previous else []
        if alerts:
            previous = cycle
        publish("Đang chạy mô phỏng", frame, 1, alerts)
        time.sleep(0.1)


class Camera:
    def __init__(self):
        self.sample = (0, None)
        self.generation = 0

    def read(self):
        while True:
            capture = None
            try:
                if source.isdecimal():
                    capture = cv2.VideoCapture(int(source))
                else:
                    capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
                        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
                    ])
                self.generation += 1
                while capture.isOpened():
                    ok, frame = capture.read()
                    if not ok:
                        break
                    self.sample = (self.generation, frame)
            except cv2.error:
                pass
            finally:
                self.sample = (self.generation, None)
                if capture is not None:
                    capture.release()
            time.sleep(2)


def monitor():
    try:
        from ultralytics import YOLO

        model = YOLO("yolo11n-pose.pt")
    except Exception:
        publish("Không tải được YOLO11 Pose. Kiểm tra cài đặt và tệp trọng số.")
        return

    camera = Camera()
    threading.Thread(target=camera.read, daemon=True).start()
    previous_frame = None
    generation = 0
    tracks = {}
    while True:
        current_generation, frame = camera.sample
        if frame is None:
            publish("Đang kết nối lại camera")
            time.sleep(0.25)
            continue
        if frame is previous_frame:
            time.sleep(0.02)
            continue
        previous_frame = frame
        if current_generation != generation:
            for tracker in getattr(model.predictor, "trackers", []):
                tracker.reset()
            tracks.clear()
            generation = current_generation
        try:
            result = model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=640,
                                 device=os.getenv("DEVICE", "cpu"), verbose=False)[0]
            now = time.monotonic()
            tracks = {key: value for key, value in tracks.items() if now - value.seen < 4}
            alerts = []
            if result.boxes.id is not None and result.keypoints is not None:
                coordinates = result.keypoints.xy.cpu().numpy()
                confidence = result.keypoints.conf.cpu().numpy()
                boxes = result.boxes.xyxy.cpu().numpy()
                for track_id, box, points, scores in zip(result.boxes.id.int().tolist(), boxes,
                                                         coordinates, confidence):
                    if min(scores[[5, 6, 11, 12]]) < 0.35:
                        continue
                    shoulder = (points[5] + points[6]) / 2
                    hip = (points[11] + points[12]) / 2
                    dx, dy = shoulder - hip
                    if math.hypot(dx, dy) < 5:
                        continue
                    angle = math.degrees(math.atan2(abs(dx), abs(dy)))
                    x1, y1, x2, y2 = box
                    ratio = (y2 - y1) / max(1, x2 - x1)
                    if tracks.setdefault(track_id, FallTrack()).update(now, angle, ratio):
                        alerts.append(track_id)
            publish("Camera trực tuyến", result.plot(), len(result.boxes), alerts)
        except Exception:
            publish("Lỗi suy luận. Kiểm tra DEVICE và môi trường PyTorch.")
            time.sleep(2)


@app.get("/")
@app.get("/index.html")
def index():
    return app.send_static_file("index.html")


@app.get("/<any(app.js,style.css):asset>")
def ui_asset(asset):
    return app.send_static_file(asset)


@app.route("/api/frame", methods=["GET", "OPTIONS"])
def get_frame():
    if request.headers.get("Host") != "127.0.0.1:8765":
        abort(403)
    origin = request.headers.get("Origin")
    same_origin = origin == "http://127.0.0.1:8765"
    if origin and not same_origin and origin != pages_origin:
        abort(403)
    if request.method == "OPTIONS":
        if not origin or origin != pages_origin:
            abort(403)
        return "", 204, {"Access-Control-Allow-Origin": pages_origin,
                         "Access-Control-Allow-Methods": "GET",
                         "Access-Control-Allow-Headers": "Authorization", "Vary": "Origin"}
    if origin == pages_origin and origin:
        scheme, _, supplied = request.headers.get("Authorization", "").partition(" ")
        if scheme != "Bearer" or not hmac.compare_digest(supplied.encode(), configured_token.encode()):
            abort(403)
    with lock:
        response = jsonify(state)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Vary"] = "Origin"
    if origin and origin == pages_origin:
        response.headers["Access-Control-Allow-Origin"] = pages_origin
    return response


if __name__ == "__main__":
    threading.Thread(target=demo if source == "demo" else monitor, daemon=True).start()
    app.run(host="127.0.0.1", port=8765, debug=False)
