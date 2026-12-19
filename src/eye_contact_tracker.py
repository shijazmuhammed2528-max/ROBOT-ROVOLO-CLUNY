"""Laptop eye-contact vision server for ESP32-S3 camera + ESP32 neck servo.

Workflow:
  1. Connects to ESP32-S3 camera MJPEG stream (static IP 192.168.111.201:81/stream).
  2. Runs MediaPipe FaceLandmarker to detect faces, gaze/head orientation
     (looking at the camera), and lip movement (Mouth Aspect Ratio + jawOpen).
  3. When the user speaks (reported by the voice loop or standalone mic mode),
     locks onto the person who is looking at the camera with moving lips.
  4. Tracks that locked person left/right and sends smooth neck servo angles to
     the ESP32 servo controller (TCP server + UDP to static IP 192.168.111.202:4210).
  5. Releases the lock once the robot finishes playing its spoken response.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import math
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

# ---------------------------------------------------------------------------
# Network & Hardware Configuration (Auto-discovers active Wi-Fi/hotspot subnet)
# ---------------------------------------------------------------------------
DISCOVERY_UDP_PORT = int(os.environ.get("CLUNY_DISCOVERY_PORT", "4211"))
CAM_STATIC_HOST_OCTET = 201
SERVO_STATIC_HOST_OCTET = 202

CAMERA_STREAM_URL = os.environ.get("ESP32_CAM_STREAM_URL", "auto")
SERVO_STATIC_IP = os.environ.get("ESP32_SERVO_IP", "auto")
SERVO_UDP_PORT = int(os.environ.get("ESP32_SERVO_UDP_PORT", "4210"))
LAPTOP_TCP_HOST = "0.0.0.0"
LAPTOP_TCP_PORT = int(os.environ.get("LAPTOP_SERVO_TCP_PORT", "8766"))
PREVIEW_HTTP_PORT = int(os.environ.get("VISION_PREVIEW_PORT", "8080"))


def _get_local_ipv4() -> str:
    """Return the active local IPv4 address on the Wi-Fi / LAN interface."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    finally:
        sock.close()
    try:
        host_ip = socket.gethostbyname(socket.gethostname())
        if host_ip and not host_ip.startswith("127."):
            return host_ip
    except OSError:
        pass
    return "192.168.111.111"


def _default_subnet_ip(host_octet: int) -> str:
    parts = _get_local_ipv4().split(".")
    if len(parts) == 4:
        return f"{parts[0]}.{parts[1]}.{parts[2]}.{host_octet}"
    return f"192.168.111.{host_octet}"

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"
MODEL_DOWNLOAD_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

# ---------------------------------------------------------------------------
# Servo & Eye-Contact Tuning
# ---------------------------------------------------------------------------
SERVO_MIN_DEG = 10.0
SERVO_MAX_DEG = 170.0
SERVO_CENTER_DEG = 90.0

DEFAULT_CAMERA_ON_NECK = True
DEFAULT_INVERT_DIRECTION = False
DEFAULT_RETURN_TO_CENTER = True

NECK_DEADBAND_X = 0.045         # Ignore small center jitter (+/- 4.5% of width)
NECK_CLOSED_LOOP_GAIN = 26.0    # Degrees step scaling per frame when camera moves with neck
NECK_FIXED_CAM_SPAN_DEG = 95.0  # Full left-to-right angle span when camera is stationary

EYE_CONTACT_MAX_YAW_DEG = 26.0
EYE_CONTACT_MAX_PITCH_DEG = 24.0
EYE_CONTACT_MAX_NOSE_RATIO = 0.30

LIP_DELTA_THRESHOLD = 0.040     # MAR+jaw variation over recent window
LIP_JAW_OPEN_THRESHOLD = 0.13
LIP_HOLD_SECONDS = 0.80         # Keep lip_moving active briefly between words
TRACK_MATCH_MAX_DIST = 0.18     # Max normalized centroid distance across frames
TRACK_EXPIRE_SECONDS = 1.5
LOCKED_LOST_TIMEOUT_SECONDS = 4.0

SMILE_THRESHOLD = 0.42          # Average mouthSmileLeft/Right score to detect a smile
SMILE_MIN_FRAMES = 2            # Require 2 consecutive frames to avoid flicker
SMILE_HOLD_SECONDS = 3.0        # Keep OLED smiling for 3 seconds
SMILE_COOLDOWN_SECONDS = 4.5    # Wait before triggering another smile

_LOVE_WORDS = (
    "love", "adore", "sweetheart", "heart", "hug", "kiss", "miss you",
    "care about you", "crush", "dear", "lovely", "affection", "<3",
)
_HAPPY_WORDS = (
    "happy", "glad", "great", "awesome", "wonderful", "fantastic", "yay",
    "haha", "hehe", "lol", "lmao", "congrats", "congratulations", "fun",
    "excited", "exciting", "delighted", "cheerful", "smile", "laugh",
    "brilliant", "nice", "cool", "pleasure", "welcome", "good news", "hurray",
)
_SAD_WORDS = (
    "sorry", "sad", "unfortunately", "apologize", "apologies", "hurt",
    "lonely", "tough", "hard day", "tired", "exhausted", "cry", "crying",
    "awful", "terrible", "regret", "disappointed", "heartbroken", "miss them",
    "bad news", "painful", "upset", "depressed", "worried",
)
_WINK_WORDS = (
    "kidding", "just joking", "joke", "wink", "secret", "tease", "teasing",
    "cheeky", "sly", "bet you", "you know it", "naughty", "hehehe",
)
_SURPRISED_WORDS = (
    "whoa", "wow", "omg", "oh my", "no way", "seriously", "unbelievable",
    "incredible", "shocked", "shocking", "amazing", "wait what", "mind blown",
    "astonishing", "woah",
)
_ANGRY_WORDS = (
    "angry", "mad", "furious", "annoying", "annoyed", "frustrated",
    "frustrating", "hate", "ugh", "ridiculous", "unfair", "outrageous",
)


def classify_response_emotion(text: str) -> str:
    """Classify LLM response text into an eye mood: love/happy/sad/wink/surprised/angry/auto."""
    lower = text.lower().strip()
    if not lower:
        return "auto"

    # Emoji & emoticon cues
    if any(tok in text for tok in ("❤️", "💕", "💖", "😍", "🥰", "😘", "<3")):
        return "love"
    if any(tok in text for tok in ("😉", "😜", ";)", ";-)")):
        return "wink"
    if any(tok in text for tok in ("😢", "😭", "😔", "😞", "💔", ":(")):
        return "sad"
    if any(tok in text for tok in ("😮", "😲", "🤯", "😱")):
        return "surprised"
    if any(tok in text for tok in ("😠", "😡", "🤬")):
        return "angry"
    if any(tok in text for tok in ("😊", "😄", "😁", "🎉", "🥳", ":)", ":-)")):
        return "happy"

    scores: dict[str, float] = {
        "love": 0.0,
        "happy": 0.0,
        "sad": 0.0,
        "wink": 0.0,
        "surprised": 0.0,
        "angry": 0.0,
    }

    def _count_matches(words: tuple[str, ...]) -> float:
        total = 0.0
        for w in words:
            if " " in w or w == "<3":
                if w in lower:
                    total += 1.5
            elif re.search(rf"\b{re.escape(w)}\b", lower):
                total += 1.0
        return total

    scores["love"] += _count_matches(_LOVE_WORDS)
    scores["happy"] += _count_matches(_HAPPY_WORDS)
    scores["sad"] += _count_matches(_SAD_WORDS)
    scores["wink"] += _count_matches(_WINK_WORDS)
    scores["surprised"] += _count_matches(_SURPRISED_WORDS)
    scores["angry"] += _count_matches(_ANGRY_WORDS)

    # Negation adjustment (e.g. "not happy" -> sad, "don't be sad" -> happy)
    if re.search(r"\bnot (happy|good|great|glad)\b", lower):
        scores["happy"] = max(0.0, scores["happy"] - 1.5)
        scores["sad"] += 1.2
    if re.search(r"\b(don't|do not|no need to) (worry|be sad|cry)\b", lower):
        scores["sad"] = max(0.0, scores["sad"] - 1.5)
        scores["happy"] += 1.0

    # Upbeat exclamation boost if positive/neutral
    excl = text.count("!")
    if excl >= 2 and scores["sad"] == 0 and scores["angry"] == 0:
        scores["happy"] += 0.6

    best_mood = max(scores, key=lambda k: scores[k])
    if scores[best_mood] < 0.9:
        return "auto"
    return best_mood


def ensure_face_landmarker_model(model_path: Path = MODEL_PATH) -> Path:
    """Download the official MediaPipe FaceLandmarker model if missing."""
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Vision] Downloading face_landmarker.task to {model_path}...")
    urllib.request.urlretrieve(MODEL_DOWNLOAD_URL, str(model_path))
    return model_path


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass
class FaceObservation:
    """Single-frame face measurements extracted from MediaPipe landmarks."""

    cx: float
    cy: float
    width: float
    height: float
    bbox_norm: tuple[float, float, float, float]
    looking_at_camera: bool
    yaw_deg: float
    pitch_deg: float
    nose_yaw_ratio: float
    mouth_value: float
    jaw_open: float
    smile_score: float = 0.0
    smiling: bool = False


@dataclass
class TrackedPerson:
    """Cross-frame tracked person with rolling lip-motion history."""

    track_id: int
    obs: FaceObservation
    last_seen_at: float
    mouth_history: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    lip_active_until: float = 0.0
    lip_delta: float = 0.0

    def update(self, obs: FaceObservation, now: float) -> None:
        self.obs = obs
        self.last_seen_at = now
        self.mouth_history.append(obs.mouth_value)
        if len(self.mouth_history) >= 3:
            self.lip_delta = max(self.mouth_history) - min(self.mouth_history)
            stdev = float(np.std(self.mouth_history))
        else:
            self.lip_delta = 0.0
            stdev = 0.0

        moving_now = (
            self.lip_delta >= LIP_DELTA_THRESHOLD
            or (obs.jaw_open >= LIP_JAW_OPEN_THRESHOLD and stdev >= 0.012)
        )
        if moving_now:
            self.lip_active_until = now + LIP_HOLD_SECONDS

    def is_lip_moving(self, now: float) -> bool:
        return now <= self.lip_active_until


def extract_face_observations(result: mp_vision.FaceLandmarkerResult) -> list[FaceObservation]:
    """Convert MediaPipe FaceLandmarkerResult into FaceObservation records."""
    observations: list[FaceObservation] = []
    if not result.face_landmarks:
        return observations

    for idx, landmarks in enumerate(result.face_landmarks):
        xs = [lm.x for lm in landmarks]
        ys = [lm.y for lm in landmarks]
        min_x = _clamp(min(xs), 0.0, 1.0)
        max_x = _clamp(max(xs), 0.0, 1.0)
        min_y = _clamp(min(ys), 0.0, 1.0)
        max_y = _clamp(max(ys), 0.0, 1.0)
        width = max(max_x - min_x, 1e-4)
        height = max(max_y - min_y, 1e-4)
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)

        # Eye-contact geometric check using outer eye corners (33, 263) and nose tip (1)
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        nose = landmarks[1]
        eye_mid_x = 0.5 * (left_eye.x + right_eye.x)
        eye_span = math.hypot(right_eye.x - left_eye.x, right_eye.y - left_eye.y)
        nose_yaw_ratio = abs(nose.x - eye_mid_x) / max(eye_span, 1e-4)

        yaw_deg = 0.0
        pitch_deg = 0.0
        if result.facial_transformation_matrixes and idx < len(result.facial_transformation_matrixes):
            mat = result.facial_transformation_matrixes[idx]
            rot = mat[:3, :3]
            fx, fy, fz = float(rot[0, 2]), float(rot[1, 2]), float(rot[2, 2])
            yaw_deg = math.degrees(math.atan2(fx, abs(fz) + 1e-6))
            pitch_deg = math.degrees(math.atan2(fy, abs(fz) + 1e-6))

        looking = (
            eye_span >= 0.03
            and nose_yaw_ratio <= EYE_CONTACT_MAX_NOSE_RATIO
            and abs(yaw_deg) <= EYE_CONTACT_MAX_YAW_DEG
            and abs(pitch_deg) <= EYE_CONTACT_MAX_PITCH_DEG
        )

        # Lip motion: inner lips (13, 14) normalized by mouth corners (78, 308)
        top_lip = landmarks[13]
        bot_lip = landmarks[14]
        left_mouth = landmarks[78]
        right_mouth = landmarks[308]
        mouth_w = math.hypot(right_mouth.x - left_mouth.x, right_mouth.y - left_mouth.y)
        mouth_h = math.hypot(bot_lip.x - top_lip.x, bot_lip.y - top_lip.y)
        mar = mouth_h / max(mouth_w, 1e-4)

        jaw_open = 0.0
        smile_left = 0.0
        smile_right = 0.0
        if result.face_blendshapes and idx < len(result.face_blendshapes):
            for cat in result.face_blendshapes[idx]:
                if cat.category_name == "jawOpen":
                    jaw_open = float(cat.score)
                elif cat.category_name == "mouthSmileLeft":
                    smile_left = float(cat.score)
                elif cat.category_name == "mouthSmileRight":
                    smile_right = float(cat.score)

        smile_score = 0.5 * (smile_left + smile_right)
        smiling = smile_score >= SMILE_THRESHOLD and eye_span >= 0.03
        mouth_value = 0.65 * mar + 0.35 * jaw_open
        observations.append(
            FaceObservation(
                cx=cx,
                cy=cy,
                width=width,
                height=height,
                bbox_norm=(min_x, min_y, max_x, max_y),
                looking_at_camera=looking,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                nose_yaw_ratio=nose_yaw_ratio,
                mouth_value=mouth_value,
                jaw_open=jaw_open,
                smile_score=smile_score,
                smiling=smiling,
            )
        )

    return observations


class PersonTracker:
    """Nearest-centroid tracker assigning persistent IDs to faces across frames."""

    def __init__(self) -> None:
        self._next_id = 1
        self.people: dict[int, TrackedPerson] = {}

    def update(self, observations: list[FaceObservation], now: float) -> list[TrackedPerson]:
        unmatched_tracks = set(self.people.keys())
        matched_tracks: list[TrackedPerson] = []

        # Greedy closest-centroid matching
        pairs: list[tuple[float, int, int]] = []
        for obs_idx, obs in enumerate(observations):
            for tid in unmatched_tracks:
                prev = self.people[tid].obs
                dist = math.hypot(obs.cx - prev.cx, obs.cy - prev.cy)
                if dist <= TRACK_MATCH_MAX_DIST:
                    pairs.append((dist, obs_idx, tid))
        pairs.sort(key=lambda item: item[0])

        assigned_obs: set[int] = set()
        for _, obs_idx, tid in pairs:
            if obs_idx in assigned_obs or tid not in unmatched_tracks:
                continue
            assigned_obs.add(obs_idx)
            unmatched_tracks.remove(tid)
            person = self.people[tid]
            person.update(observations[obs_idx], now)
            matched_tracks.append(person)

        for obs_idx, obs in enumerate(observations):
            if obs_idx in assigned_obs:
                continue
            tid = self._next_id
            self._next_id += 1
            person = TrackedPerson(track_id=tid, obs=obs, last_seen_at=now)
            person.update(obs, now)
            self.people[tid] = person
            matched_tracks.append(person)

        expired = [
            tid
            for tid, person in self.people.items()
            if now - person.last_seen_at > TRACK_EXPIRE_SECONDS
        ]
        for tid in expired:
            del self.people[tid]

        return matched_tracks


class ServoLinkServer:
    """TCP server for ESP32 servo + UDP sender to ESP32 servo static IP."""

    def __init__(
        self,
        tcp_host: str = LAPTOP_TCP_HOST,
        tcp_port: int = LAPTOP_TCP_PORT,
        udp_ip: str = SERVO_STATIC_IP,
        udp_port: int = SERVO_UDP_PORT,
    ) -> None:
        self._tcp_host = tcp_host
        self._tcp_port = tcp_port
        resolved_ip = (
            _default_subnet_ip(SERVO_STATIC_HOST_OCTET)
            if udp_ip == "auto"
            else udp_ip
        )
        self._udp_target = (resolved_ip, udp_port)
        self._udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._tcp_server: socket.socket | None = None
        self._clients: list[socket.socket] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._accept_thread: threading.Thread | None = None
        self._last_sent_angle = -999.0
        self._last_sent_at = 0.0

    def start(self) -> None:
        if self._accept_thread is not None:
            return
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self._tcp_host, self._tcp_port))
        srv.listen(4)
        srv.settimeout(0.5)
        self._tcp_server = srv
        self._stop.clear()
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._tcp_server is not None:
            try:
                self._tcp_server.close()
            except OSError:
                pass
            self._tcp_server = None
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=1.5)
            self._accept_thread = None
        with self._lock:
            for cli in self._clients:
                try:
                    cli.close()
                except OSError:
                    pass
            self._clients.clear()
        try:
            self._udp_sock.close()
        except OSError:
            pass

    def tcp_client_count(self) -> int:
        with self._lock:
            return len(self._clients)

    def set_udp_ip(self, ip: str) -> None:
        with self._lock:
            if ip and ip != self._udp_target[0]:
                self._udp_target = (ip, self._udp_target[1])
                print(f"\n[Servo] Target IP updated to {ip}:{self._udp_target[1]}")

    def current_udp_ip(self) -> str:
        with self._lock:
            return self._udp_target[0]

    def send_angle(self, angle_deg: float, force: bool = False) -> None:
        now = time.monotonic()
        if (
            not force
            and abs(angle_deg - self._last_sent_angle) < 0.4
            and (now - self._last_sent_at) < 0.12
        ):
            return
        self._last_sent_angle = angle_deg
        self._last_sent_at = now
        self._broadcast(f"ANGLE:{angle_deg:.1f}")

    def send_lock(self, locked: bool) -> None:
        self._broadcast("LOCK:1" if locked else "LOCK:0")

    def send_center(self) -> None:
        self._last_sent_angle = SERVO_CENTER_DEG
        self._last_sent_at = time.monotonic()
        self._broadcast("CENTER")

    def send_mood(self, mood: str) -> None:
        clean = mood.strip().upper() or "AUTO"
        self._broadcast(f"MOOD:{clean}")

    def _broadcast(self, line: str) -> None:
        payload = (line + "\n").encode("ascii")
        try:
            self._udp_sock.sendto(payload, self._udp_target)
        except OSError:
            pass

        dead: list[socket.socket] = []
        with self._lock:
            for cli in self._clients:
                try:
                    cli.sendall(payload)
                except OSError:
                    dead.append(cli)
            for cli in dead:
                self._clients.remove(cli)
                try:
                    cli.close()
                except OSError:
                    pass

    def _accept_loop(self) -> None:
        while not self._stop.is_set() and self._tcp_server is not None:
            try:
                conn, addr = self._tcp_server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(0.2)
            with self._lock:
                self._clients.append(conn)
                if addr and addr[0]:
                    self._udp_target = (addr[0], self._udp_target[1])
            threading.Thread(
                target=self._read_client_loop, args=(conn, addr), daemon=True
            ).start()

    def _read_client_loop(self, conn: socket.socket, addr: tuple[str, int]) -> None:
        try:
            while not self._stop.is_set():
                try:
                    data = conn.recv(256)
                    if not data:
                        break
                except socket.timeout:
                    continue
                except OSError:
                    break
        finally:
            with self._lock:
                if conn in self._clients:
                    self._clients.remove(conn)
            try:
                conn.close()
            except OSError:
                pass


class LatestFrameStream:
    """Low-latency background reader for ESP32-S3 MJPEG stream or local webcam."""

    def __init__(self, source: str) -> None:
        self.source = source
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_frame: np.ndarray | None = None
        self._latest_ts = 0.0
        self._discovered_url: str | None = None
        self.active_url: str = (
            f"http://{_default_subnet_ip(CAM_STATIC_HOST_OCTET)}:81/stream"
            if source == "auto"
            else source
        )
        self.connected = False

    def set_discovered_ip(self, ip: str) -> None:
        if not ip:
            return
        url = f"http://{ip}:81/stream"
        with self._lock:
            if self._discovered_url != url:
                self._discovered_url = url
                print(f"\n[Vision] Discovered ESP32-S3 camera at {url}")

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def get_latest(self) -> tuple[np.ndarray | None, float]:
        with self._lock:
            if self._latest_frame is None:
                return None, 0.0
            return self._latest_frame.copy(), self._latest_ts

    def _set_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            self._latest_frame = frame
            self._latest_ts = time.monotonic()

    def _candidate_urls(self) -> list[str]:
        if self.source != "auto":
            return [self.source]
        urls: list[str] = []
        with self._lock:
            if self._discovered_url:
                urls.append(self._discovered_url)
        subnet_url = f"http://{_default_subnet_ip(CAM_STATIC_HOST_OCTET)}:81/stream"
        for candidate in (subnet_url, "http://esp32-cam.local:81/stream"):
            if candidate not in urls:
                urls.append(candidate)
        return urls

    def _run(self) -> None:
        if self.source.isdigit():
            self._run_webcam(int(self.source))
        else:
            self._run_mjpeg()

    def _run_webcam(self, index: int) -> None:
        while not self._stop.is_set():
            cap = cv2.VideoCapture(index)
            if not cap.isOpened():
                self.connected = False
                self._stop.wait(1.0)
                continue
            self.connected = True
            try:
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    self._set_frame(frame)
            finally:
                self.connected = False
                cap.release()

    def _run_mjpeg(self) -> None:
        idx = 0
        while not self._stop.is_set():
            candidates = self._candidate_urls()
            url = candidates[idx % len(candidates)]
            idx += 1
            self.active_url = url
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "ClunyVision/1.0"})
                with urllib.request.urlopen(req, timeout=3.5) as resp:
                    self.connected = True
                    buf = bytearray()
                    while not self._stop.is_set():
                        chunk = resp.read(8192)
                        if not chunk:
                            break
                        buf.extend(chunk)
                        while True:
                            start = buf.find(b"\xff\xd8")
                            if start == -1:
                                if len(buf) > 131072:
                                    del buf[:-2]
                                break
                            end = buf.find(b"\xff\xd9", start + 2)
                            if end == -1:
                                if start > 0:
                                    del buf[:start]
                                break
                            jpg = bytes(buf[start : end + 2])
                            del buf[: end + 2]
                            arr = np.frombuffer(jpg, dtype=np.uint8)
                            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            if frame is not None:
                                self._set_frame(frame)
            except Exception:
                self.connected = False
                self._stop.wait(0.6)
            finally:
                self.connected = False


class _DiscoveryService:
    """UDP discovery beacon/listener on port 4211 for ESP32-S3 cam & ESP32 servo."""

    def __init__(
        self,
        stream: LatestFrameStream,
        servo: ServoLinkServer,
        tcp_port: int,
        allow_cam_discovery: bool,
        allow_servo_discovery: bool,
    ) -> None:
        self._stream = stream
        self._servo = servo
        self._tcp_port = tcp_port
        self._allow_cam = allow_cam_discovery
        self._allow_servo = allow_servo_discovery
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _run(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        try:
            sock.bind(("0.0.0.0", DISCOVERY_UDP_PORT))
        except OSError:
            pass
        sock.settimeout(0.4)

        last_announce = 0.0
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if now - last_announce >= 2.0:
                    last_announce = now
                    local_ip = _get_local_ipv4()
                    parts = local_ip.split(".")
                    bcast_ip = (
                        f"{parts[0]}.{parts[1]}.{parts[2]}.255"
                        if len(parts) == 4
                        else "255.255.255.255"
                    )
                    for target in (bcast_ip, "255.255.255.255"):
                        try:
                            sock.sendto(
                                f"CLUNY_SERVER {local_ip} {self._tcp_port}\n".encode("ascii"),
                                (target, DISCOVERY_UDP_PORT),
                            )
                            sock.sendto(b"DISCOVER_CLUNY\n", (target, DISCOVERY_UDP_PORT))
                        except OSError:
                            pass

                try:
                    data, addr = sock.recvfrom(256)
                except socket.timeout:
                    continue
                except OSError:
                    break

                msg = data.decode("ascii", errors="ignore").strip()
                if msg.startswith("CLUNY_CAM ") and self._allow_cam:
                    ip = msg.split(None, 1)[1].strip() or addr[0]
                    self._stream.set_discovered_ip(ip)
                elif msg.startswith("CLUNY_SERVO ") and self._allow_servo:
                    ip = msg.split(None, 1)[1].strip() or addr[0]
                    self._servo.set_udp_ip(ip)
        finally:
            sock.close()


class _PreviewServer:
    """Lightweight HTTP MJPEG preview server at http://127.0.0.1:8080/."""

    def __init__(self, port: int) -> None:
        self.port = port
        self._jpeg_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def update_frame(self, frame_bgr: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self._jpeg_lock:
                self._latest_jpeg = buf.tobytes()

    def get_jpeg(self) -> bytes | None:
        with self._jpeg_lock:
            return self._latest_jpeg

    def start(self) -> None:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/stream":
                    self.send_response(200)
                    self.send_header(
                        "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                    )
                    self.end_headers()
                    try:
                        while True:
                            jpg = parent.get_jpeg()
                            if jpg is not None:
                                self.wfile.write(
                                    b"--frame\r\nContent-Type: image/jpeg\r\n"
                                    + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                                    + jpg
                                    + b"\r\n"
                                )
                            time.sleep(0.06)
                    except OSError:
                        return
                else:
                    html = (
                        b"<html><body style='margin:0;background:#0f172a;color:#f8fafc;"
                        b"font-family:sans-serif;display:flex;flex-direction:column;"
                        b"align-items:center;padding:16px;'>"
                        b"<h3>Cluny Eye-Contact Vision</h3>"
                        b"<img src='/stream' style='max-width:95vw;max-height:85vh;"
                        b"border:1px solid #334155;border-radius:8px;'/>"
                        b"</body></html>"
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(html)

            def log_message(self, format: str, *args: object) -> None:
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None


class EyeContactTracker:
    """Coordinates video face/lip analysis, speaker lock state, and neck servo."""

    def __init__(
        self,
        camera_source: str = CAMERA_STREAM_URL,
        servo_ip: str = SERVO_STATIC_IP,
        servo_udp_port: int = SERVO_UDP_PORT,
        tcp_port: int = LAPTOP_TCP_PORT,
        preview_port: int | None = PREVIEW_HTTP_PORT,
        show_cv_window: bool = True,
        require_mic_to_lock: bool = True,
        camera_mounted_on_neck: bool = DEFAULT_CAMERA_ON_NECK,
        invert_direction: bool = DEFAULT_INVERT_DIRECTION,
        return_to_center_on_release: bool = DEFAULT_RETURN_TO_CENTER,
    ) -> None:
        self.camera_mounted_on_neck = camera_mounted_on_neck
        self.invert_direction = invert_direction
        self.return_to_center_on_release = return_to_center_on_release
        self.require_mic_to_lock = require_mic_to_lock
        self.show_cv_window = show_cv_window

        self._state_lock = threading.Lock()
        self._mic_speaking = False
        self._awaiting_response = False
        self._response_emotion_active = False
        self._locked_person_id: int | None = None
        self._locked_last_seen_at = 0.0
        self._current_angle = SERVO_CENTER_DEG
        self._smile_streak = 0
        self._smile_active_until = 0.0
        self._smile_cooldown_until = 0.0

        self._stream = LatestFrameStream(camera_source)
        self._servo = ServoLinkServer(
            tcp_port=tcp_port, udp_ip=servo_ip, udp_port=servo_udp_port
        )
        self._discovery = _DiscoveryService(
            stream=self._stream,
            servo=self._servo,
            tcp_port=tcp_port,
            allow_cam_discovery=(camera_source == "auto"),
            allow_servo_discovery=(servo_ip == "auto"),
        )
        self._preview = _PreviewServer(preview_port) if preview_port else None
        self._tracker = PersonTracker()

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_frame_ts = 0.0

    # --- Lifecycle -----------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        ensure_face_landmarker_model()
        self._servo.start()
        self._stream.start()
        self._discovery.start()
        if self._preview is not None:
            try:
                self._preview.start()
            except OSError as exc:
                print(f"[Vision] Preview HTTP server disabled ({exc})")
                self._preview = None
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None
        self._discovery.stop()
        self._stream.stop()
        self._servo.send_center()
        self._servo.stop()
        if self._preview is not None:
            self._preview.stop()
        if self.show_cv_window:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    # --- Hooks called by the voice chatbot -----------------------------------

    def on_speech_detected(self) -> None:
        """Called when the microphone detects active human speech."""
        with self._state_lock:
            self._mic_speaking = True

    def on_speech_finished_waiting_reply(self) -> None:
        """Called when user finished speaking and response generation/TTS begins."""
        with self._state_lock:
            self._mic_speaking = False
            if self._locked_person_id is not None:
                self._awaiting_response = True

    def on_speech_aborted(self) -> None:
        """Called when a mic trigger was too short or produced no speech."""
        should_center = False
        with self._state_lock:
            self._mic_speaking = False
            if not self._awaiting_response and self._locked_person_id is not None:
                self._locked_person_id = None
                should_center = True
        if should_center:
            self._servo.send_lock(False)
            if self.return_to_center_on_release:
                with self._state_lock:
                    self._current_angle = SERVO_CENTER_DEG
                self._servo.send_center()

    def set_response_emotion(self, mood: str) -> None:
        """Send an expressive eye mood to the ESP32 OLED while responding."""
        with self._state_lock:
            self._response_emotion_active = mood.strip().lower() not in ("", "auto", "clear")
        self._servo.send_mood(mood)

    def on_response_finished(self) -> None:
        """Called once the robot finishes playing its spoken answer."""
        with self._state_lock:
            self._response_emotion_active = False
        self._servo.send_mood("auto")
        self.release_lock()

    def release_lock(self) -> None:
        """Release any active person lock and optionally return neck to center."""
        with self._state_lock:
            was_locked = self._locked_person_id is not None
            self._locked_person_id = None
            self._mic_speaking = False
            self._awaiting_response = False
            self._response_emotion_active = False
            self._smile_active_until = 0.0
            if self.return_to_center_on_release:
                self._current_angle = SERVO_CENTER_DEG
        self._servo.send_mood("auto")
        self._servo.send_lock(False)
        if self.return_to_center_on_release:
            self._servo.send_center()
        if was_locked:
            print("\n[EyeContact] Lock released.")

    def status_summary(self) -> str:
        with self._state_lock:
            lock_txt = f"LOCKED #{self._locked_person_id}" if self._locked_person_id else "SEARCHING"
            angle = self._current_angle
        cam_txt = "OK" if self._stream.connected else "WAIT"
        tcp_cnt = self._servo.tcp_client_count()
        mount = "Neck" if self.camera_mounted_on_neck else "Fixed"
        return (
            f"Cam:{cam_txt} | ServoTCP:{tcp_cnt} | {lock_txt} | "
            f"Angle:{angle:.1f}deg | Mount:{mount}"
        )

    # --- Core Vision & Tracking Step (also callable in unit tests) -----------

    def _update_smile_state(self, observations: list[FaceObservation], now: float) -> None:
        """Smile the OLED for SMILE_HOLD_SECONDS when a user smiles at the camera."""
        someone_smiling = any(obs.smiling for obs in observations)

        with self._state_lock:
            if self._response_emotion_active:
                return

            if self._smile_active_until > 0.0:
                if now >= self._smile_active_until:
                    self._smile_active_until = 0.0
                    self._smile_cooldown_until = now + SMILE_COOLDOWN_SECONDS
                    should_reset = True
                else:
                    should_reset = False
                should_trigger = False
            else:
                should_reset = False
                if someone_smiling and now >= self._smile_cooldown_until:
                    self._smile_streak += 1
                    if self._smile_streak >= SMILE_MIN_FRAMES:
                        self._smile_streak = 0
                        self._smile_active_until = now + SMILE_HOLD_SECONDS
                        should_trigger = True
                    else:
                        should_trigger = False
                else:
                    self._smile_streak = 0
                    should_trigger = False

        if should_trigger:
            self._servo.send_mood("happy")
            print("\n[EyeContact] Smile detected — OLED smiling!")
        elif should_reset:
            self._servo.send_mood("auto")

    def process_observations(
        self, observations: list[FaceObservation], now: float
    ) -> tuple[int | None, float]:
        """Update tracked people, lock state, and desired servo angle."""
        self._update_smile_state(observations, now)
        people = self._tracker.update(observations, now)

        with self._state_lock:
            locked_id = self._locked_person_id
            mic_active = self._mic_speaking
            awaiting_reply = self._awaiting_response
            angle = self._current_angle

        if locked_id is None:
            can_lock = mic_active or not self.require_mic_to_lock
            if can_lock and people:
                candidates = [
                    p
                    for p in people
                    if p.obs.looking_at_camera and p.is_lip_moving(now)
                ]
                if candidates:
                    # Rank by lip movement strength + frontal eye-contact alignment + size
                    best = max(
                        candidates,
                        key=lambda p: (
                            p.lip_delta * 4.0
                            + p.obs.jaw_open * 1.5
                            + (p.obs.width * p.obs.height)
                            - p.obs.nose_yaw_ratio
                        ),
                    )
                    with self._state_lock:
                        self._locked_person_id = best.track_id
                        self._locked_last_seen_at = now
                        locked_id = best.track_id
                    self._servo.send_lock(True)
                    print(f"\n[EyeContact] Locked onto speaker #{locked_id}")

        if locked_id is not None:
            target = next((p for p in people if p.track_id == locked_id), None)
            if target is not None:
                with self._state_lock:
                    self._locked_last_seen_at = now
                err_x = target.obs.cx - 0.5
                if abs(err_x) < NECK_DEADBAND_X:
                    err_x = 0.0

                direction = 1.0 if self.invert_direction else -1.0
                if self.camera_mounted_on_neck:
                    new_angle = _clamp(
                        angle + direction * NECK_CLOSED_LOOP_GAIN * err_x,
                        SERVO_MIN_DEG,
                        SERVO_MAX_DEG,
                    )
                else:
                    new_angle = _clamp(
                        SERVO_CENTER_DEG + direction * NECK_FIXED_CAM_SPAN_DEG * err_x,
                        SERVO_MIN_DEG,
                        SERVO_MAX_DEG,
                    )

                with self._state_lock:
                    self._current_angle = new_angle
                angle = new_angle
                self._servo.send_angle(angle)
            else:
                with self._state_lock:
                    lost_elapsed = now - self._locked_last_seen_at
                if not awaiting_reply and not mic_active and lost_elapsed > LOCKED_LOST_TIMEOUT_SECONDS:
                    self.release_lock()
                    return None, SERVO_CENTER_DEG if self.return_to_center_on_release else angle

        return locked_id, angle

    # --- Internal Processing Loop --------------------------------------------

    def _run_loop(self) -> None:
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=4,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            min_tracking_confidence=0.45,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )

        start_ms = int(time.monotonic() * 1000)
        last_ts_ms = -1
        win_name = "Cluny Eye-Contact Tracker"
        window_created = False

        with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
            while not self._stop.is_set():
                frame, frame_ts = self._stream.get_latest()
                if frame is None or frame_ts <= self._last_frame_ts:
                    if self.show_cv_window and not window_created:
                        placeholder = np.zeros((360, 640, 3), dtype=np.uint8)
                        cv2.putText(
                            placeholder,
                            "Connecting to ESP32-S3 Camera...",
                            (85, 170),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (56, 189, 248),
                            2,
                        )
                        cv2.putText(
                            placeholder,
                            self._stream.active_url,
                            (110, 210),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (148, 163, 184),
                            1,
                        )
                        try:
                            cv2.imshow(win_name, placeholder)
                            cv2.waitKey(1)
                            window_created = True
                        except Exception:
                            self.show_cv_window = False
                    elif self.show_cv_window and window_created:
                        try:
                            cv2.waitKey(1)
                        except Exception:
                            self.show_cv_window = False
                    elif not self.show_cv_window and window_created:
                        try:
                            cv2.destroyWindow(win_name)
                        except Exception:
                            pass
                        window_created = False
                    time.sleep(0.02)
                    continue
                self._last_frame_ts = frame_ts

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = max(last_ts_ms + 1, int(time.monotonic() * 1000) - start_ms)
                last_ts_ms = ts_ms

                result = landmarker.detect_for_video(mp_img, ts_ms)
                now = time.monotonic()
                observations = extract_face_observations(result)
                locked_id, angle = self.process_observations(observations, now)

                if self._preview is not None or self.show_cv_window:
                    annotated = self._annotate_frame(frame, now, locked_id, angle)
                    if self._preview is not None:
                        self._preview.update_frame(annotated)
                    if self.show_cv_window:
                        try:
                            cv2.imshow(win_name, annotated)
                            window_created = True
                            key = cv2.waitKey(1) & 0xFF
                            if key == 27 or cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                                self.show_cv_window = False
                                cv2.destroyWindow(win_name)
                                window_created = False
                        except Exception:
                            self.show_cv_window = False
                    elif window_created:
                        try:
                            cv2.destroyWindow(win_name)
                        except Exception:
                            pass
                        window_created = False

    def _annotate_frame(
        self, frame: np.ndarray, now: float, locked_id: int | None, angle: float
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        out = frame.copy()

        # Subtle center deadband lines for neck-tracking alignment
        left_db = int((0.5 - NECK_DEADBAND_X) * w)
        right_db = int((0.5 + NECK_DEADBAND_X) * w)
        cv2.line(out, (left_db, 34), (left_db, h), (51, 65, 85), 1)
        cv2.line(out, (right_db, 34), (right_db, h), (51, 65, 85), 1)

        for tid, person in list(self._tracker.people.items()):
            if now - person.last_seen_at > 0.35:
                continue
            x1, y1, x2, y2 = person.obs.bbox_norm
            px1 = max(0, int(x1 * w))
            py1 = max(32, int(y1 * h))
            px2 = min(w - 1, int(x2 * w))
            py2 = min(h - 1, int(y2 * h))
            looking = person.obs.looking_at_camera
            lips = person.is_lip_moving(now)
            speak_txt = "SPEAK" if lips else "NOT SPEAK"
            smile_suffix = " | SMILE" if person.obs.smiling else ""

            if tid == locked_id:
                color = (0, 220, 0)
                tag = f"#{tid} {speak_txt} [LOCKED]{smile_suffix}"
            elif lips and looking:
                color = (0, 215, 255)
                tag = f"#{tid} {speak_txt} (LOOKING){smile_suffix}"
            elif lips:
                color = (0, 165, 255)
                tag = f"#{tid} {speak_txt}{smile_suffix}"
            elif looking:
                color = (255, 190, 0)
                tag = f"#{tid} {speak_txt} (LOOKING){smile_suffix}"
            else:
                color = (60, 60, 235)
                tag = f"#{tid} {speak_txt}{smile_suffix}"

            cv2.rectangle(out, (px1, py1), (px2, py2), color, 2)
            label = f"{tag}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            box_y1 = max(32, py1 - th - 10)
            box_y2 = box_y1 + th + 10
            cv2.rectangle(out, (px1, box_y1), (min(w - 1, px1 + tw + 10), box_y2), color, -1)
            cv2.putText(
                out,
                label,
                (px1 + 5, box_y2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 23, 42),
                2,
            )

        with self._state_lock:
            mic_txt = "SPEAKING" if self._mic_speaking else "IDLE"
            smiling_oled = now < self._smile_active_until
        hud = (
            f"Mic:{mic_txt} | {'LOCKED #' + str(locked_id) if locked_id else 'SEARCHING'} | "
            f"Servo:{angle:.1f}deg | {'SMILE' if smiling_oled else 'NORMAL'}"
        )
        cv2.rectangle(out, (0, 0), (w, 30), (15, 23, 42), -1)
        cv2.putText(out, hud, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (248, 250, 252), 1)
        return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone eye-contact servo tracker")
    parser.add_argument("--camera", default=CAMERA_STREAM_URL, help="MJPEG URL or webcam index")
    parser.add_argument("--servo-ip", default=SERVO_STATIC_IP, help="ESP32 servo static IP")
    parser.add_argument("--no-mic-gate", action="store_true", help="Lock on vision alone (no mic needed)")
    parser.add_argument("--fixed-camera", action="store_true", help="Camera is stationary, not on neck")
    parser.add_argument("--invert", action="store_true", help="Invert servo left/right direction")
    parser.add_argument("--no-window", action="store_true", help="Disable OpenCV preview window")
    args = parser.parse_args()

    tracker = EyeContactTracker(
        camera_source=args.camera,
        servo_ip=args.servo_ip,
        show_cv_window=not args.no_window,
        require_mic_to_lock=not args.no_mic_gate,
        camera_mounted_on_neck=not args.fixed_camera,
        invert_direction=args.invert,
    )
    print(f"[Vision] Camera stream: {args.camera}")
    print(f"[Vision] Servo UDP target: {args.servo_ip}:{SERVO_UDP_PORT} | TCP port: {LAPTOP_TCP_PORT}")
    print(f"[Vision] Web preview: http://127.0.0.1:{PREVIEW_HTTP_PORT}/")
    tracker.start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[Vision] Stopping...")
    finally:
        tracker.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
