import argparse
import csv
import math
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import cv2
from ultralytics import YOLO


# Ngưỡng khởi đầu để hiệu chỉnh bằng video.
KEYPOINT_CONF = 0.50
MOTION_WINDOW = 0.30
MAX_POSE_GAP = 0.35
TRACK_TIMEOUT = 2.0

DROP_SPEED = 0.65          # Số chiều cao cơ thể mỗi giây.
LOW_HIP_DROP = 0.17        # Tỷ lệ so với chiều cao trước khi ngã.
SUSPECT_ANGLE = 40.0       # Góc thân so với phương thẳng đứng.
LYING_ANGLE = 60.0
UPRIGHT_ANGLE = 25.0

CONFIRM_SECONDS = 1.0
SUSPECT_TIMEOUT = 2.5
RECOVERY_SECONDS = 0.8


class State(Enum):
    NORMAL = "BINH THUONG"
    SUSPECTED = "NGHI NGO TE NGA"
    CONFIRMED = "XAC NHAN TE NGA"


COLORS = {
    State.NORMAL: (40, 200, 40),
    State.SUSPECTED: (0, 190, 255),
    State.CONFIRMED: (0, 0, 255),
}


@dataclass
class Track:
    last_seen: float
    state: State = State.NORMAL
    history: deque = field(default_factory=deque)
    last_pose: float | None = None
    suspect_since: float = 0.0
    reference_hip: float = 0.0
    reference_height: float = 1.0
    lying_since: float | None = None
    upright_since: float | None = None

    def update(self, now, pose):
        """Trả về True đúng lúc một sự kiện té ngã được xác nhận."""
        self.last_seen = now

        if (
            self.state is State.SUSPECTED
            and now - self.suspect_since > SUSPECT_TIMEOUT
        ):
            self.state = State.NORMAL
            self.lying_since = None
            self.history.clear()

        if (
            pose is None
            or self.last_pose is None
            or now - self.last_pose > MAX_POSE_GAP
        ):
            self.history.clear()
            self.lying_since = None
            self.upright_since = None

        if pose is None:
            self.last_pose = None
            return False

        self.last_pose = now
        hip_y, angle, height = pose

        if self.state is State.CONFIRMED:
            if angle > UPRIGHT_ANGLE:
                self.upright_since = None
            elif self.upright_since is None:
                self.upright_since = now
            elif now - self.upright_since >= RECOVERY_SECONDS:
                self.state = State.NORMAL
                self.upright_since = None
                self.history.clear()
            return False

        if self.state is State.NORMAL:
            # Giữ các mẫu gần đây để tính tốc độ hạ hông.
            while self.history and now - self.history[0][0] > MOTION_WINDOW:
                self.history.popleft()

            if self.history:
                previous_t, previous_hip, previous_height = self.history[0]
                elapsed = now - previous_t
                if elapsed >= 0.10:
                    speed = (hip_y - previous_hip) / previous_height / elapsed
                    if speed >= DROP_SPEED and angle >= SUSPECT_ANGLE:
                        self.state = State.SUSPECTED
                        self.suspect_since = now
                        self.reference_hip = previous_hip
                        self.reference_height = previous_height
                        self.lying_since = None

            self.history.append((now, hip_y, height))
            if self.state is State.NORMAL:
                return False

        hip_drop = (hip_y - self.reference_hip) / self.reference_height
        if hip_drop < LOW_HIP_DROP or angle < LYING_ANGLE:
            self.lying_since = None
            return False

        if self.lying_since is None:
            self.lying_since = now
            return False

        if now - self.lying_since >= CONFIRM_SECONDS:
            self.state = State.CONFIRMED
            self.history.clear()
            return True

        return False


def measure_pose(points, box):
    # Chỉ số COCO của vai trái, vai phải, hông trái và hông phải.
    left_shoulder, right_shoulder, left_hip, right_hip = points[[5, 6, 11, 12]]
    if any(
        point[2] < KEYPOINT_CONF
        for point in (left_shoulder, right_shoulder, left_hip, right_hip)
    ):
        return None

    shoulder = (left_shoulder[:2] + right_shoulder[:2]) / 2
    hip = (left_hip[:2] + right_hip[:2]) / 2
    dx, dy = hip - shoulder
    if math.hypot(dx, dy) < 1:
        return None

    angle = math.degrees(math.atan2(abs(dx), abs(dy)))
    height = max(float(box[3] - box[1]), 1.0)
    return float(hip[1]), angle, height


def play_alarm(wav_path):
    import winsound
    if wav_path is None:
        winsound.PlaySound("SystemExclamation", winsound.SND_ALIAS | winsound.SND_ASYNC)
    else:
        winsound.PlaySound(
            str(wav_path.resolve()),
            winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="Camera index or MP4 path")
    parser.add_argument("--device", default="cpu", help="cpu or CUDA GPU index")
    parser.add_argument("--wav", type=Path, help="Optional alarm WAV file")
    parser.add_argument("--log", type=Path, default=Path("falls.csv"))
    args = parser.parse_args()

    if args.wav is not None and not args.wav.is_file():
        parser.error(f"WAV file not found: {args.wav}")

    is_camera = args.source.isdecimal()
    source = int(args.source) if is_camera else args.source
    model = YOLO("yolo11n-pose.pt")
    cap = cv2.VideoCapture(source)
    tracks = {}

    try:
        if not cap.isOpened():
            raise SystemExit(f"Cannot open source: {source}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not is_camera and (not math.isfinite(fps) or fps <= 0):
            raise SystemExit("Cannot read video FPS.")

        frame_index = 0
        started = time.monotonic()

        with args.log.open("a", newline="", encoding="utf-8") as log_file:
            writer = csv.writer(log_file)
            if log_file.tell() == 0:
                writer.writerow(["source", "seconds", "track_id", "alarm_status"])

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                now = time.monotonic() - started if is_camera else frame_index / fps
                frame_index += 1

                result = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    device=args.device,
                    verbose=False,
                )[0]
                display = result.plot()

                for track_id in list(tracks):
                    if now - tracks[track_id].last_seen > TRACK_TIMEOUT:
                        del tracks[track_id]

                if (
                    result.boxes is not None
                    and result.boxes.id is not None
                    and result.keypoints is not None
                ):
                    ids = result.boxes.id.int().cpu().tolist()
                    boxes = result.boxes.xyxy.cpu().numpy()
                    keypoints = result.keypoints.data.cpu().numpy()

                    for track_id, box, points in zip(ids, boxes, keypoints):
                        if track_id not in tracks:
                            tracks[track_id] = Track(last_seen=now)

                        track = tracks[track_id]
                        if track.update(now, measure_pose(points, box)):
                            status = "play_requested"
                            try:
                                play_alarm(args.wav)
                            except RuntimeError as exc:
                                status = "play_error"
                                print(f"Audio error: {exc}")

                            print(f"FALL t={now:.2f}s track={track_id} {status}")
                            writer.writerow([args.source, f"{now:.3f}", track_id, status])
                            log_file.flush()

                        x, y = map(int, box[:2])
                        cv2.putText(
                            display,
                            f"ID {track_id} | {track.state.value}",
                            (max(0, x), max(20, y + 22)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            COLORS[track.state],
                            2,
                        )

                cv2.imshow("Ai-Fall | Q to quit", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
