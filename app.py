"""DetectingFalling: YOLO11 Pose + ByteTrack + temporal fall rules."""
import argparse
import csv
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from getpass import getpass
from pathlib import Path


class State(Enum):
    NORMAL = "BINH THUONG"
    SUSPECTED = "NGHI NGO TE NGA"
    CONFIRMED = "XAC NHAN TE NGA"


COLORS = {
    State.NORMAL: (40, 200, 40),
    State.SUSPECTED: (0, 190, 255),
    State.CONFIRMED: (0, 0, 255),
}


@dataclass(frozen=True)
class Pose:
    hip_y: float
    angle: float
    height: float


@dataclass
class Track:
    last_seen: float
    state: State = State.NORMAL
    history: deque = field(default_factory=deque)
    last_pose_at: float | None = None
    suspect_at: float = 0.0
    reference: Pose | None = None
    lying_since: float | None = None
    upright_since: float | None = None
    drop_speed: float | None = None
    hip_drop: float | None = None
    required_angle: float | None = None
    lying_duration: float = 0.0

    def update(self, now, pose, confirm_seconds):
        self.last_seen = now
        self.drop_speed = self.hip_drop = self.required_angle = None
        self.lying_duration = 0.0

        if self.state is State.SUSPECTED and now - self.suspect_at > 2.5:
            self.state = State.NORMAL
            self.reference = None
            self.history.clear()
            self.lying_since = None

        # A missing pose or a long gap breaks continuous posture evidence.
        if pose is None or self.last_pose_at is None or now - self.last_pose_at > 0.35:
            self.history.clear()
            self.lying_since = self.upright_since = None
        self.last_pose_at = now if pose is not None else None
        if pose is None:
            return False

        if self.state is State.CONFIRMED:
            if pose.angle > 25.0:
                self.upright_since = None
            elif self.upright_since is None:
                self.upright_since = now
            elif now - self.upright_since >= 0.8:
                self.state = State.NORMAL
                self.reference = None
                self.lying_since = self.upright_since = None
            return False

        if self.state is State.NORMAL:
            while self.history and now - self.history[0][0] > 0.30 + 1e-9:
                self.history.popleft()
            if self.history:
                previous_time, previous_pose = self.history[0]
                elapsed = now - previous_time
                if elapsed >= 0.10 - 1e-9:
                    self.drop_speed = (pose.hip_y - previous_pose.hip_y) / (
                        previous_pose.height * elapsed
                    )
                    if self.drop_speed >= 0.65 and pose.angle >= 40.0:
                        self.state = State.SUSPECTED
                        self.suspect_at = now
                        self.reference = previous_pose
                        self.history.clear()
            if self.state is State.NORMAL:
                self.history.append((now, pose))
                return False

        reference = self.reference
        hip_drop = (pose.hip_y - reference.hip_y) / reference.height
        self.hip_drop = hip_drop
        self.required_angle = 60.0 if self.lying_since is None else 58.0
        if hip_drop < 0.17 or pose.angle < self.required_angle:
            self.lying_since = None
            return False

        if self.lying_since is None:
            self.lying_since = now
        self.lying_duration = now - self.lying_since
        if self.lying_duration + 1e-9 >= confirm_seconds:
            self.state = State.CONFIRMED
            return True
        return False


def measure_pose(points, box):
    joints = points[[5, 6, 11, 12]]
    if any(not math.isfinite(float(value)) for joint in joints for value in joint):
        return None
    if any(joint[2] < 0.50 for joint in joints):
        return None

    shoulder = (joints[0, :2] + joints[1, :2]) / 2
    hip = (joints[2, :2] + joints[3, :2]) / 2
    dx, dy = hip - shoulder
    height = float(box[3] - box[1])
    if math.hypot(dx, dy) < 1 or not math.isfinite(height) or height < 1:
        return None
    return Pose(float(hip[1]), math.degrees(math.atan2(abs(dx), abs(dy))), height)


def debug_pose(now, track_id, previous_state, track, pose):
    def number(value):
        return "-" if value is None else f"{value:.3f}"

    state = track.state.name
    if previous_state is not track.state:
        state = f"{previous_state.name} -> {state}"
    print(
        f"DEBUG t={now:.3f}s id={track_id} state={state} "
        f"angle={number(pose.angle if pose else None)} "
        f"required={number(track.required_angle)} "
        f"drop_speed={number(track.drop_speed)} hip_drop={number(track.hip_drop)} "
        f"lying={track.lying_duration:.3f}s",
        flush=True,
    )


def play_alarm(wav_path):
    import winsound

    if wav_path is None:
        winsound.PlaySound(
            "SystemExclamation", winsound.SND_ALIAS | winsound.SND_ASYNC
        )
    else:
        winsound.PlaySound(
            str(wav_path.resolve()),
            winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
        )


def main():
    parser = argparse.ArgumentParser(description="DetectingFalling")
    parser.add_argument("--source", default="0", help="Video path, webcam index, or rtsp")
    parser.add_argument("--device", default="cpu", help="cpu or CUDA device index")
    parser.add_argument("--wav", type=Path, help="Optional Windows alarm WAV")
    parser.add_argument("--log", type=Path, default=Path("falls.csv"))
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--confirm-seconds", type=float, default=0.20)
    args = parser.parse_args()

    if not math.isfinite(args.confirm_seconds) or args.confirm_seconds <= 0:
        parser.error("--confirm-seconds must be a positive finite number")
    if not args.headless and os.name != "nt":
        parser.error("Use --headless on Linux or GitHub Codespaces")
    if not args.headless and args.wav is not None and not args.wav.is_file():
        parser.error(f"WAV file not found: {args.wav}")

    is_camera = args.source.isdecimal()
    is_rtsp = args.source.lower() == "rtsp"
    is_live = is_camera or is_rtsp
    if is_rtsp:
        source = getpass("RTSP URL: ").strip()
        if not source.lower().startswith(("rtsp://", "rtsps://")):
            parser.error("Enter an RTSP URL")
    elif is_camera:
        source = int(args.source)
    else:
        source = args.source
        video = Path(source)
        if not video.is_file():
            parser.error(f"Video file not found: {source}")
        if args.log.resolve() == video.resolve() or (
            args.log.exists() and args.log.samefile(video)
        ):
            parser.error("--log must be a different file from the source video")

    import cv2
    from ultralytics import YOLO

    cap = cv2.VideoCapture(source)
    tracks = {}
    frames = confirmed_falls = tracked_poses = valid_poses = 0

    try:
        if not cap.isOpened():
            raise SystemExit(f"Cannot open source: {args.source}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not is_live and (not math.isfinite(fps) or fps <= 0):
            raise SystemExit("Cannot read video FPS.")

        model = YOLO("yolo11n-pose.pt")
        started = time.monotonic()
        print(f"Processing: {args.source} | confirm={args.confirm_seconds:g}s", flush=True)

        with args.log.open("a", newline="", encoding="utf-8") as log_file:
            writer = csv.writer(log_file)
            if log_file.tell() == 0:
                writer.writerow(["source", "seconds", "track_id", "alarm_status"])

            while True:
                ok, frame = cap.read()
                if not ok:
                    if is_live:
                        print("Live stream stopped or could not be read.", flush=True)
                    break
                now = time.monotonic() - started if is_live else frames / fps
                frames += 1

                result = model.track(
                    frame, persist=True, tracker="bytetrack.yaml",
                    device=args.device, show=False, verbose=False,
                )[0]
                display = None if args.headless else result.plot()

                for track_id in list(tracks):
                    if now - tracks[track_id].last_seen > 2.0:
                        del tracks[track_id]

                boxes = result.boxes
                keypoints = result.keypoints
                if boxes is not None and boxes.id is not None and keypoints is not None:
                    ids = boxes.id.int().cpu().tolist()
                    coordinates = boxes.xyxy.cpu().numpy()
                    joints = keypoints.data.cpu().numpy()

                    for track_id, box, points in zip(ids, coordinates, joints):
                        track = tracks.get(track_id)
                        if track is None:
                            track = tracks[track_id] = Track(last_seen=now)

                        pose = measure_pose(points, box)
                        tracked_poses += 1
                        valid_poses += pose is not None
                        previous_state = track.state
                        confirmed = track.update(now, pose, args.confirm_seconds)

                        if args.debug:
                            debug_pose(now, track_id, previous_state, track, pose)

                        if confirmed:
                            confirmed_falls += 1
                            status = "headless"
                            if not args.headless:
                                try:
                                    play_alarm(args.wav)
                                    status = "play_requested"
                                except (ImportError, RuntimeError, OSError) as error:
                                    status = "play_error"
                                    print(f"Audio error: {error}", flush=True)
                            print(f"FALL t={now:.3f}s track={track_id} {status}", flush=True)
                            writer.writerow([args.source, f"{now:.3f}", track_id, status])
                            log_file.flush()

                        if display is not None:
                            x, y = map(int, box[:2])
                            cv2.putText(
                                display, f"ID {track_id} | {track.state.value}",
                                (max(0, x), max(20, y + 22)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[track.state], 2,
                            )

                if display is not None:
                    cv2.imshow("DetectingFalling | Q to quit", display)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    if not frames:
        raise SystemExit("No video frames were decoded.")
    print(f"Processed frames: {frames}")
    print(f"Confirmed falls: {confirmed_falls}")
    print(f"Valid poses: {valid_poses}/{tracked_poses}")
    print(f"CSV log: {args.log.resolve()}")


if __name__ == "__main__":
    main()
