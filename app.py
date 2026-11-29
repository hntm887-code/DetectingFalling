import argparse
import csv
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import cv2
from ultralytics import YOLO


# Ngưỡng ban đầu để hiệu chỉnh bằng video.
KEYPOINT_CONF = 0.50
MOTION_WINDOW = 0.30
MIN_MOTION_INTERVAL = 0.10
MAX_POSE_GAP = 0.35
TRACK_TIMEOUT = 2.0

DROP_SPEED = 0.65       # Tốc độ hạ hông, tính theo chiều cao hộp người mỗi giây.
LOW_HIP_DROP = 0.17     # Mức hạ hông so với chiều cao hộp trước khi ngã.
SUSPECT_ANGLE = 40.0    # Góc thân so với phương thẳng đứng, tính bằng độ.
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
class Pose:
    hip_y: float
    torso_angle: float
    box_height: float


@dataclass
class Track:
    last_seen: float
    state: State = State.NORMAL
    history: deque[tuple[float, Pose]] = field(default_factory=deque)
    last_pose_at: float | None = None
    suspect_since: float = 0.0
    reference_pose: Pose | None = None
    lying_since: float | None = None
    upright_since: float | None = None

    def clear_pose_history(self):
        self.history.clear()
        self.last_pose_at = None
        self.lying_since = None
        self.upright_since = None

    def update(self, now: float, pose: Pose | None) -> bool:
        """Trả về True khi track vừa chuyển sang xác nhận té ngã."""
        self.last_seen = now

        if (
            self.last_pose_at is None
            or now - self.last_pose_at > MAX_POSE_GAP
            or pose is None
        ):
            self.clear_pose_history()

        if (
            self.state is State.SUSPECTED
            and now - self.suspect_since > SUSPECT_TIMEOUT
        ):
            self.state = State.NORMAL
            self.reference_pose = None
            self.clear_pose_history()

        if pose is None:
            return False

        self.last_pose_at = now

        if self.state is State.CONFIRMED:
            if pose.torso_angle > UPRIGHT_ANGLE:
                self.upright_since = None
            elif self.upright_since is None:
                self.upright_since = now
            elif now - self.upright_since >= RECOVERY_SECONDS:
                self.state = State.NORMAL
                self.reference_pose = None
                self.clear_pose_history()
            return False

        if self.state is State.NORMAL:
            while self.history and now - self.history[0][0] > MOTION_WINDOW:
                self.history.popleft()

            if self.history:
                previous_time, previous_pose = self.history[0]
                elapsed = now - previous_time
                if elapsed >= MIN_MOTION_INTERVAL:
                    drop = (pose.hip_y - previous_pose.hip_y) / previous_pose.box_height
                    if drop / elapsed >= DROP_SPEED and pose.torso_angle >= SUSPECT_ANGLE:
                        self.state = State.SUSPECTED
                        self.suspect_since = now
                        self.reference_pose = previous_pose
                        self.history.clear()

            if self.state is State.NORMAL:
                self.history.append((now, pose))
                return False

        reference = self.reference_pose
        hip_drop = (pose.hip_y - reference.hip_y) / reference.box_height

        if hip_drop < LOW_HIP_DROP or pose.torso_angle < LYING_ANGLE:
            self.lying_since = None
            return False

        if self.lying_since is None:
            self.lying_since = now
        elif now - self.lying_since >= CONFIRM_SECONDS:
            self.state = State.CONFIRMED
            return True

        return False


def measure_pose(points, box) -> Pose | None:
    # Chỉ số COCO của vai trái, vai phải, hông trái và hông phải.
    joints = points[[5, 6, 11, 12]]
    if any(point[2] < KEYPOINT_CONF for point in joints):
        return None

    shoulder = (joints[0, :2] + joints[1, :2]) / 2
    hip = (joints[2, :2] + joints[3, :2]) / 2
    dx, dy = hip - shoulder

    if math.hypot(dx, dy) < 1:
        return None

    return Pose(
        hip_y=float(hip[1]),
        torso_angle=math.degrees(math.atan2(abs(dx), abs(dy))),
        box_height=max(float(box[3] - box[1]), 1.0),
    )


def play_alarm(wav_path: Path | None):
    # Chỉ nạp thư viện âm thanh khi chạy chế độ có giao diện trên Windows.
    import winsound

    if wav_path is None:
        winsound.PlaySound(
            "SystemExclamation",
            winsound.SND_ALIAS | winsound.SND_ASYNC,
        )
    else:
        winsound.PlaySound(
            str(wav_path.resolve()),
            winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
        )


def main():
    parser = argparse.ArgumentParser(description="DetectingFalling")
    parser.add_argument("--source", default="0", help="Webcam index or MP4 path")
    parser.add_argument("--device", default="cpu", help="cpu or CUDA GPU index")
    parser.add_argument("--wav", type=Path, help="Custom alarm WAV file")
    parser.add_argument("--log", type=Path, default=Path("falls.csv"))
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Process a video without a display window or speaker alarm",
    )
    args = parser.parse_args()

    is_camera = args.source.isdecimal()
    source = int(args.source) if is_camera else args.source

    if args.headless and is_camera:
        parser.error("--headless requires a video file, for example --source VID20261008154844.mp4")
    if not args.headless and os.name != "nt":
        parser.error("Use --headless on Linux or GitHub Codespaces")
    if not is_camera and not Path(args.source).is_file():
        parser.error(f"Video file not found: {args.source}")
    if args.wav is not None and not args.headless and not args.wav.is_file():
        parser.error(f"WAV file not found: {args.wav}")

    cap = cv2.VideoCapture(source)
    tracks: dict[int, Track] = {}
    processed_frames = 0
    confirmed_falls = 0

    try:
        if not cap.isOpened():
            raise SystemExit(f"Cannot open source: {source}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not is_camera and (not math.isfinite(fps) or fps <= 0):
            raise SystemExit("Cannot read video FPS.")

        model = YOLO("yolo11n-pose.pt")
        started = time.monotonic()
        print(f"Processing: {args.source}", flush=True)

        with args.log.open("a", encoding="utf-8", newline="") as log_file:
            writer = csv.writer(log_file)
            if log_file.tell() == 0:
                writer.writerow(["source", "seconds", "track_id", "alarm_status"])

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                # Với MP4, dùng thời gian trong video để tránh phụ thuộc tốc độ CPU.
                now = (
                    time.monotonic() - started
                    if is_camera
                    else processed_frames / fps
                )
                processed_frames += 1

                result = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    device=args.device,
                    verbose=False,
                )[0]
                display = None if args.headless else result.plot()
                observed_ids = set()

                if (
                    result.boxes is not None
                    and result.boxes.id is not None
                    and result.keypoints is not None
                ):
                    ids = result.boxes.id.int().cpu().tolist()
                    boxes = result.boxes.xyxy.cpu().numpy()
                    keypoints = result.keypoints.data.cpu().numpy()

                    for track_id, box, points in zip(ids, boxes, keypoints):
                        observed_ids.add(track_id)
                        track = tracks.get(track_id)
                        if track is None or now - track.last_seen > TRACK_TIMEOUT:
                            track = tracks[track_id] = Track(last_seen=now)

                        if track.update(now, measure_pose(points, box)):
                            confirmed_falls += 1
                            status = "headless"

                            if not args.headless:
                                try:
                                    play_alarm(args.wav)
                                    status = "play_requested"
                                except RuntimeError as exc:
                                    status = "play_error"
                                    print(f"Audio error: {exc}", flush=True)

                            print(
                                f"FALL t={now:.2f}s track={track_id} {status}",
                                flush=True,
                            )
                            writer.writerow(
                                [args.source, f"{now:.3f}", track_id, status]
                            )
                            log_file.flush()

                        if display is not None:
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

                for track_id in tracks.keys() - observed_ids:
                    track = tracks[track_id]
                    if now - track.last_seen > TRACK_TIMEOUT:
                        del tracks[track_id]
                    else:
                        # Khung hình thiếu người làm gián đoạn chuỗi xác nhận tư thế.
                        track.clear_pose_history()

                if display is not None:
                    cv2.imshow("DetectingFalling | Q to quit", display)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    if processed_frames == 0:
        raise SystemExit("No video frames were decoded.")

    print(f"Processed frames: {processed_frames}")
    print(f"Confirmed falls: {confirmed_falls}")
    print(f"CSV log: {args.log.resolve()}")


if __name__ == "__main__":
    main()
