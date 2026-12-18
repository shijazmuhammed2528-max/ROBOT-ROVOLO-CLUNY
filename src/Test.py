"""Two-mode voice chatbot using Groq STT/LLM and Edge Neural TTS.

Modes:
  [W] Normal mode (hands-free Gemini-style conversation via voice activity detection)
  [P] Push-to-talk mode (hold [Q] to record, release [Q] to send)
"""

from __future__ import annotations

import array
import asyncio
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import ctypes.wintypes as wt
import getpass
import json
import math
import msvcrt
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave

import aiohttp
import edge_tts

try:
    from eye_contact_tracker import (
        CAMERA_STREAM_URL,
        PREVIEW_HTTP_PORT,
        SERVO_STATIC_IP,
        EyeContactTracker,
        classify_response_emotion,
    )
except ImportError:
    EyeContactTracker = None  # type: ignore[assignment]
    CAMERA_STREAM_URL = ""
    SERVO_STATIC_IP = ""
    PREVIEW_HTTP_PORT = 8080

    def classify_response_emotion(text: str) -> str:
        return "auto"

_EYE_TRACKER: EyeContactTracker | None = None


def _tracker_notify(method: str, *args: object) -> None:
    """Invoke a lifecycle hook on the active EyeContactTracker if running."""
    tracker = _EYE_TRACKER
    if tracker is not None:
        getattr(tracker, method)(*args)

BASE_URL = "https://api.groq.com/openai/v1"
PREFERRED_CHAT_MODELS = (
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "allam-2-7b",
)
NON_CHAT_KEYWORDS = ("whisper", "orpheus", "prompt-guard", "safeguard", "tts")

STT_MODEL = "whisper-large-v3"
EDGE_FEMALE_VOICES = (
    ("en-US-AvaNeural", "Ava (US, natural & warm)"),
    ("en-US-JennyNeural", "Jenny (US, friendly)"),
    ("en-US-AriaNeural", "Aria (US, expressive)"),
    ("en-GB-SoniaNeural", "Sonia (UK, warm)"),
)

VK_Q = 0x51
SAMPLE_RATE = 16000
CHANNELS = 1
BITS_PER_SAMPLE = 16
CHUNK_MS = 100
CHUNK_BYTES = SAMPLE_RATE * CHANNELS * (BITS_PER_SAMPLE // 8) * CHUNK_MS // 1000
MIN_AUDIO_BYTES = 8000  # ~0.25s at 16kHz 16-bit mono
VAD_PRE_ROLL_CHUNKS = 4          # 0.4s before speech trigger
VAD_START_MIN_CHUNKS = 2         # 0.2s above threshold to trigger
VAD_SILENCE_STOP_CHUNKS = 11     # 1.1s silence after speech to stop
VAD_MAX_SPEECH_CHUNKS = 300      # 30s safety cap
VAD_CALIBRATE_CHUNKS = 4         # 0.4s ambient noise calibration
VAD_MIN_SPEECH_CHUNKS = 3        # require >= 0.3s active speech
WAVE_MAPPER = 0xFFFFFFFF
WHDR_DONE = 0x00000001
CALLBACK_EVENT = 0x00050000

SYSTEM_PROMPT = (
    "You are talking to the user as a real human friend, not an AI or chatbot. "
    "Never say robotic or assistant phrases like 'How can I help you?' or 'As an AI'. "
    "Sound natural, casual, and genuinely human. "
    "Always speak ONLY in English—if the input seems to be in another language or a "
    "misheard transcription error, treat it as a hearing slip and reply naturally in English. "
    "Speak less: keep every reply very brief (1 to 2 short, casual sentences) so voice playback is fast."
)

_user32 = ctypes.windll.user32
_user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
_user32.GetAsyncKeyState.restype = ctypes.c_short


def _load_dotenv_key(var_name: str) -> str:
    """Read var_name from a local .env file if present."""
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (
        os.path.join(os.path.dirname(here), ".env"),
        os.path.join(here, ".env"),
    ):
        if not os.path.isfile(candidate):
            continue
        with open(candidate, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == var_name:
                    return v.strip().strip('"').strip("'")
    return ""


def get_api_key() -> str:
    """Return the Groq API key from the environment, .env, or prompt."""
    api_key = (os.environ.get("GROQ_API_KEY", "") or _load_dotenv_key("GROQ_API_KEY")).strip()
    if not api_key and sys.stdin.isatty():
        api_key = getpass.getpass("Enter your Groq API key: ").strip()
    if not api_key:
        raise ValueError(
            "No API key provided. Set GROQ_API_KEY in .env or the environment."
        )
    return api_key


def build_request(
    endpoint: str,
    api_key: str,
    payload: dict | None = None,
    raw_body: bytes | None = None,
    content_type: str | None = None,
) -> urllib.request.Request:
    """Build an authenticated urllib Request for the Groq API."""
    url = f"{BASE_URL}/{endpoint.lstrip('/')}"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "groq-voice-chatbot/2.0",
    }
    data = raw_body
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    elif content_type:
        headers["Content-Type"] = content_type
    return urllib.request.Request(url, data=data, headers=headers)


def fetch_chat_models(api_key: str) -> list[str]:
    """Fetch available models and filter out non-chat models."""
    request = build_request("models", api_key)
    with urllib.request.urlopen(request, timeout=20) as response:
        data = json.loads(response.read().decode("utf-8"))
    all_models = [item["id"] for item in data.get("data", [])]
    chat_models = [
        m for m in all_models
        if not any(kw in m.lower() for kw in NON_CHAT_KEYWORDS)
    ]
    return chat_models or all_models


def pick_default_model(models: list[str]) -> str:
    """Choose the best available chat model."""
    for candidate in PREFERRED_CHAT_MODELS:
        if candidate in models:
            return candidate
    return models[0]


class _WAVEFORMATEX(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("wFormatTag", wt.WORD),
        ("nChannels", wt.WORD),
        ("nSamplesPerSec", wt.DWORD),
        ("nAvgBytesPerSec", wt.DWORD),
        ("nBlockAlign", wt.WORD),
        ("wBitsPerSample", wt.WORD),
        ("cbSize", wt.WORD),
    ]


class _WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_void_p),
        ("dwBufferLength", wt.DWORD),
        ("dwBytesRecorded", wt.DWORD),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", wt.DWORD),
        ("dwLoops", wt.DWORD),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


_WINMM = ctypes.windll.winmm
_KERNEL32 = ctypes.windll.kernel32
_LAPTOP_MIC_KEYWORDS = ("realtek", "microphone array", "internal", "built-in")
_WINMM.waveInGetDevCapsW.argtypes = [ctypes.c_size_t, ctypes.c_void_p, wt.UINT]
_WINMM.waveInOpen.argtypes = [
    ctypes.POINTER(ctypes.c_void_p),
    wt.UINT,
    ctypes.POINTER(_WAVEFORMATEX),
    ctypes.c_size_t,
    ctypes.c_size_t,
    wt.DWORD,
]
_WINMM.waveInPrepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), wt.UINT]
_WINMM.waveInUnprepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), wt.UINT]
_WINMM.waveInAddBuffer.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), wt.UINT]
_WINMM.waveInStart.argtypes = [ctypes.c_void_p]
_WINMM.waveInReset.argtypes = [ctypes.c_void_p]
_WINMM.waveInClose.argtypes = [ctypes.c_void_p]
_WINMM.waveOutOpen.argtypes = [
    ctypes.POINTER(ctypes.c_void_p),
    wt.UINT,
    ctypes.POINTER(_WAVEFORMATEX),
    ctypes.c_size_t,
    ctypes.c_size_t,
    wt.DWORD,
]
_WINMM.waveOutPrepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), wt.UINT]
_WINMM.waveOutUnprepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), wt.UINT]
_WINMM.waveOutWrite.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), wt.UINT]
_WINMM.waveOutReset.argtypes = [ctypes.c_void_p]
_WINMM.waveOutClose.argtypes = [ctypes.c_void_p]
_KERNEL32.CreateEventW.argtypes = [ctypes.c_void_p, wt.BOOL, wt.BOOL, wt.LPCWSTR]
_KERNEL32.CreateEventW.restype = ctypes.c_void_p
_KERNEL32.WaitForSingleObject.argtypes = [ctypes.c_void_p, wt.DWORD]
_KERNEL32.WaitForSingleObject.restype = wt.DWORD
_KERNEL32.CloseHandle.argtypes = [ctypes.c_void_p]


def _pcm_rms(pcm_bytes: bytes) -> float:
    """Compute root-mean-square amplitude for 16-bit signed mono PCM."""
    if len(pcm_bytes) < 2:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm_bytes[: len(pcm_bytes) - (len(pcm_bytes) % 2)])
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def _write_wav_pcm(output_path: str, pcm_chunks: list[bytes]) -> None:
    """Write 16kHz 16-bit mono PCM chunks to a WAV file."""
    with wave.open(output_path, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(BITS_PER_SAMPLE // 8)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b"".join(pcm_chunks))


class WaveInRecorder:
    """Streaming Windows waveIn PCM microphone reader via ctypes."""

    def __init__(self, device_id: int = WAVE_MAPPER, num_buffers: int = 4) -> None:
        self.device_id = device_id
        self.num_buffers = num_buffers
        self.hwi = ctypes.c_void_p()
        self.event = None
        self.bufs: list[ctypes.Array] = []
        self.hdrs: list[_WAVEHDR] = []

    def __enter__(self) -> "WaveInRecorder":
        if _WINMM.waveInGetNumDevs() < 1:
            raise RuntimeError("No microphone input device detected.")
        self.event = _KERNEL32.CreateEventW(None, False, False, None)
        wfx = _WAVEFORMATEX(
            1,
            CHANNELS,
            SAMPLE_RATE,
            SAMPLE_RATE * CHANNELS * (BITS_PER_SAMPLE // 8),
            CHANNELS * (BITS_PER_SAMPLE // 8),
            BITS_PER_SAMPLE,
            0,
        )
        res = _WINMM.waveInOpen(
            ctypes.byref(self.hwi),
            self.device_id,
            ctypes.byref(wfx),
            self.event,
            0,
            CALLBACK_EVENT,
        )
        if res != 0:
            if self.event:
                _KERNEL32.CloseHandle(self.event)
                self.event = None
            raise RuntimeError(f"waveInOpen failed on device {self.device_id} (code {res}).")

        self.bufs = [(ctypes.c_char * CHUNK_BYTES)() for _ in range(self.num_buffers)]
        self.hdrs = [
            _WAVEHDR(ctypes.addressof(buf), CHUNK_BYTES, 0, 0, 0, 0, None, 0)
            for buf in self.bufs
        ]
        for hdr in self.hdrs:
            _WINMM.waveInPrepareHeader(self.hwi, ctypes.byref(hdr), ctypes.sizeof(hdr))
            _WINMM.waveInAddBuffer(self.hwi, ctypes.byref(hdr), ctypes.sizeof(hdr))
        _WINMM.waveInStart(self.hwi)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.hwi.value:
            _WINMM.waveInReset(self.hwi)
            for hdr in self.hdrs:
                _WINMM.waveInUnprepareHeader(self.hwi, ctypes.byref(hdr), ctypes.sizeof(hdr))
            _WINMM.waveInClose(self.hwi)
            self.hwi = ctypes.c_void_p()
        if self.event:
            _KERNEL32.CloseHandle(self.event)
            self.event = None

    def read_chunks(self, wait_ms: int = 50) -> list[bytes]:
        """Wait briefly for completed audio buffers and return their PCM bytes."""
        _KERNEL32.WaitForSingleObject(self.event, wait_ms)
        out: list[bytes] = []
        for buf, hdr in zip(self.bufs, self.hdrs):
            if hdr.dwFlags & WHDR_DONE:
                if hdr.dwBytesRecorded > 0:
                    out.append(bytes(buf)[: hdr.dwBytesRecorded])
                hdr.dwBytesRecorded = 0
                _WINMM.waveInAddBuffer(self.hwi, ctypes.byref(hdr), ctypes.sizeof(hdr))
        return out


class PersistentMicStream:
    """Keep one waveIn capture stream continuously open so USB mics never sleep."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._device_id: int | None = None
        self._capturing = False
        self._queue: queue.Queue[bytes] = queue.Queue(maxsize=500)
        self._last_chunk_at = 0.0
        self._first_chunk = threading.Event()

    def open_device(self, device_id: int, wait_audio_s: float = 0.45) -> bool:
        """Open (or switch to) device_id and keep it streaming continuously."""
        self.close()
        self._device_id = device_id
        self._stop.clear()
        self._first_chunk.clear()
        self._last_chunk_at = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self._first_chunk.wait(timeout=wait_audio_s)

    def start_capture(self) -> None:
        with self._lock:
            self._drain_queue()
            self._capturing = True

    def stop_capture(self) -> None:
        with self._lock:
            self._capturing = False
            self._drain_queue()

    def get_chunks(self, timeout_s: float = 0.04) -> list[bytes]:
        items: list[bytes] = []
        try:
            items.append(self._queue.get(timeout=timeout_s))
        except queue.Empty:
            return items
        while True:
            try:
                items.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return items

    def seconds_since_audio(self) -> float:
        return time.monotonic() - self._last_chunk_at

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.5)
            self._thread = None
        self._capturing = False
        self._drain_queue()

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _run(self) -> None:
        while not self._stop.is_set() and self._device_id is not None:
            try:
                with WaveInRecorder(device_id=self._device_id, num_buffers=4) as rec:
                    last_ok = time.monotonic()
                    while not self._stop.is_set():
                        chunks = rec.read_chunks(wait_ms=40)
                        now = time.monotonic()
                        if chunks:
                            last_ok = now
                            self._last_chunk_at = now
                            self._first_chunk.set()
                            if self._capturing:
                                for chunk in chunks:
                                    try:
                                        self._queue.put_nowait(chunk)
                                    except queue.Full:
                                        try:
                                            self._queue.get_nowait()
                                        except queue.Empty:
                                            pass
                                        self._queue.put_nowait(chunk)
                        elif now - last_ok > 2.5:
                            # Reset/reopen the same USB mic handle to wake it from D3 idle sleep
                            break
            except RuntimeError:
                self._stop.wait(0.3)


_MIC_STREAM = PersistentMicStream()


def _list_wavein_devices() -> list[dict[str, object]]:
    """Return available waveIn capture devices classified as External or Laptop."""
    num_devs = _WINMM.waveInGetNumDevs()
    devices: list[dict[str, object]] = []
    for dev_id in range(num_devs):
        cap = (ctypes.c_byte * 128)()
        if _WINMM.waveInGetDevCapsW(dev_id, cap, 128) != 0:
            continue
        raw = bytes(cap)
        name = raw[8:72].decode("utf-16-le", errors="ignore").split("\x00", 1)[0].strip()
        if not name:
            name = f"Microphone #{dev_id}"
        is_laptop = any(kw in name.lower() for kw in _LAPTOP_MIC_KEYWORDS)
        devices.append({
            "id": dev_id,
            "name": name,
            "kind": "Laptop" if is_laptop else "External",
        })
    return devices


def _switch_mic_device(state: dict, target_kind: str | None = None) -> tuple[int, str, str]:
    """Switch mic between External and Laptop (or to target_kind if given)."""
    devices = _list_wavein_devices()
    if not devices:
        raise RuntimeError("No microphone input device detected.")

    if target_kind is None:
        current = state.get("mic_source", "Laptop")
        target_kind = "Laptop" if current == "External" else "External"

    candidates = [d for d in devices if d["kind"] == target_kind]
    if not candidates:
        print(f"\n[Mic] No {target_kind} microphone found; keeping {state.get('mic_source', 'current')} mic.")
        return (
            int(state["mic_device_id"]),
            str(state.get("mic_source", "Unknown")),
            str(state.get("mic_name", "")),
        )

    for dev in candidates:
        dev_id = int(dev["id"])
        kind = str(dev["kind"])
        name = str(dev["name"])
        try:
            got_audio = _MIC_STREAM.open_device(dev_id, wait_audio_s=0.45)
            state["mic_device_id"] = dev_id
            state["mic_source"] = kind
            state["mic_name"] = name
            state["noise_floor"] = None
            print(f"\n[MIC -> {kind} ({name})]")
            if kind == "External" and not got_audio:
                print("[Mic Note] External mic selected and kept awake; waiting for wireless transmitter audio.")
            return (dev_id, kind, name)
        except RuntimeError:
            continue

    raise RuntimeError(f"Could not open {target_kind} microphone device.")


def _select_mic_device(state: dict | None = None, announce: bool = False) -> tuple[int, str, str]:
    """Select External mic first if available and active; otherwise fall back to Laptop mic."""
    devices = _list_wavein_devices()
    if not devices:
        raise RuntimeError("No microphone input device detected.")

    ordered = [d for d in devices if d["kind"] == "External"] + [
        d for d in devices if d["kind"] == "Laptop"
    ]
    failed_external: list[str] = []

    for dev in ordered:
        dev_id = int(dev["id"])
        kind = str(dev["kind"])
        name = str(dev["name"])
        wait_s = 0.85 if kind == "External" else 1.5
        try:
            if _MIC_STREAM.open_device(dev_id, wait_audio_s=wait_s):
                if state is not None:
                    state["mic_device_id"] = dev_id
                    state["mic_source"] = kind
                    state["mic_name"] = name
                if failed_external:
                    print(
                        f"[Mic] External mic ({', '.join(failed_external)}) "
                        f"is not sending audio (ensure wireless transmitter is ON/paired); "
                        f"using Laptop mic."
                    )
                if announce:
                    print(f"[MIC -> {kind} ({name})]")
                return (dev_id, kind, name)
            _MIC_STREAM.close()
        except RuntimeError:
            pass
        if kind == "External":
            failed_external.append(name)

    # Last resort: keep the first openable Laptop mic even if slow on initial buffer
    for dev in [d for d in ordered if d["kind"] == "Laptop"]:
        dev_id = int(dev["id"])
        name = str(dev["name"])
        _MIC_STREAM.open_device(dev_id, wait_audio_s=0.3)
        if state is not None:
            state["mic_device_id"] = dev_id
            state["mic_source"] = "Laptop"
            state["mic_name"] = name
        if failed_external:
            print(
                f"[Mic] External mic ({', '.join(failed_external)}) "
                f"is not sending audio; using Laptop mic."
            )
        return (dev_id, "Laptop", name)

    raise RuntimeError(
        "No active microphone device produced audio samples "
        "(check that your external/laptop mic is enabled and turned on)."
    )


def _mci(command: str) -> str:
    """Execute a Windows MCI audio command via winmm.dll."""
    winmm = ctypes.windll.winmm
    buf = ctypes.create_unicode_buffer(256)
    err = winmm.mciSendStringW(command, buf, 256, 0)
    if err:
        err_buf = ctypes.create_unicode_buffer(256)
        winmm.mciGetErrorStringW(err, err_buf, 256)
        raise RuntimeError(err_buf.value or f"MCI error code {err}")
    return buf.value


def _is_q_held() -> bool:
    """Return True if the physical Q key is currently pressed down."""
    return bool(_user32.GetAsyncKeyState(VK_Q) & 0x8000)


def _drain_keyboard_buffer() -> None:
    """Discard queued console keystrokes (such as Q auto-repeat)."""
    while msvcrt.kbhit():
        msvcrt.getwch()


def _poll_control_key() -> str | None:
    """Read a non-Q control keypress from the console if one is waiting."""
    while msvcrt.kbhit():
        key = msvcrt.getwch()
        if key in {"\x00", "\xe0"}:
            if msvcrt.kbhit():
                msvcrt.getwch()
            continue
        if key in {"\x03", "\x1b"}:
            return key
        lower = key.lower()
        if lower != "q":
            return lower
    return None


def record_while_q_held(output_path: str, state: dict | None = None) -> bool:
    """Record 16kHz mono WAV from the persistent mic stream until Q is released."""
    dev_id = state.get("mic_device_id") if state else None
    if dev_id is None:
        dev_id, _, _ = _select_mic_device(state)
    elif _MIC_STREAM._device_id != dev_id or _MIC_STREAM._thread is None:
        _MIC_STREAM.open_device(int(dev_id), wait_audio_s=0.35)

    mic_source = state.get("mic_source", "Mic") if state else "Mic"
    pcm_chunks: list[bytes] = []
    _MIC_STREAM.start_capture()
    _tracker_notify("on_speech_detected")
    try:
        print(f"\rListening [{mic_source}]... (hold [Q], release to send)   ", end="", flush=True)
        released_streak = 0
        while True:
            _drain_keyboard_buffer()
            pcm_chunks.extend(_MIC_STREAM.get_chunks(timeout_s=0.02))
            if _is_q_held():
                released_streak = 0
            else:
                released_streak += 1
                if released_streak >= 2:
                    break
    finally:
        _MIC_STREAM.stop_capture()
        _drain_keyboard_buffer()

    total_bytes = sum(len(c) for c in pcm_chunks)
    if total_bytes == 0 and state is not None and state.get("mic_source") == "External":
        _tracker_notify("on_speech_aborted")
        print("\r[Mic] No audio from External mic (check wireless transmitter or press [M] for Laptop mic).")
        return False
    if total_bytes >= MIN_AUDIO_BYTES:
        _write_wav_pcm(output_path, pcm_chunks)
    else:
        _tracker_notify("on_speech_aborted")
    print("\rListening... Done.                                         ")
    return total_bytes >= MIN_AUDIO_BYTES and os.path.exists(output_path)


def record_vad_utterance(output_path: str, state: dict) -> tuple[str, str | None]:
    """Listen hands-free via the persistent mic stream and record one spoken utterance."""
    dev_id = state.get("mic_device_id")
    if dev_id is None:
        dev_id, _, _ = _select_mic_device(state)
    elif _MIC_STREAM._device_id != dev_id or _MIC_STREAM._thread is None:
        _MIC_STREAM.open_device(int(dev_id), wait_audio_s=0.35)

    mic_source = state.get("mic_source", "Mic")
    pre_roll: deque[bytes] = deque(maxlen=VAD_PRE_ROLL_CHUNKS)
    speech_chunks: list[bytes] = []
    noise_samples: list[float] = []
    noise_floor = state.get("noise_floor")

    speaking = False
    trigger_streak = 0
    silence_streak = 0
    active_speech_chunks = 0
    warned_waiting = False

    _MIC_STREAM.start_capture()
    try:
        if noise_floor is None:
            print(f"\rCalibrating mic [{mic_source}]...                        ", end="", flush=True)
        else:
            print(f"\rListening [{mic_source}]... (speak anytime | [P] Q-mode) ", end="", flush=True)

        while True:
            ctrl = _poll_control_key()
            if ctrl is not None:
                print("\r                                                           \r", end="", flush=True)
                return ("key", ctrl)

            chunks = _MIC_STREAM.get_chunks(timeout_s=0.04)
            if not chunks:
                if _MIC_STREAM.seconds_since_audio() > 4.0 and not warned_waiting:
                    warned_waiting = True
                    print(
                        f"\r[Mic] Waiting for audio from {mic_source} mic (waking USB / press [M] to switch)...",
                        end="",
                        flush=True,
                    )
                continue
            if warned_waiting:
                warned_waiting = False
                print(f"\rListening [{mic_source}]... (speak anytime | [P] Q-mode) ", end="", flush=True)

            for chunk in chunks:
                rms = _pcm_rms(chunk)

                if noise_floor is None:
                    noise_samples.append(rms)
                    pre_roll.append(chunk)
                    if len(noise_samples) >= VAD_CALIBRATE_CHUNKS:
                        noise_floor = sum(noise_samples) / len(noise_samples)
                        state["noise_floor"] = noise_floor
                        print(f"\rListening [{mic_source}]... (speak anytime | [P] Q-mode) ", end="", flush=True)
                    continue

                speech_thresh = max(180.0, noise_floor * 2.8)
                silence_thresh = max(120.0, noise_floor * 1.9)

                if not speaking:
                    pre_roll.append(chunk)
                    if rms >= speech_thresh:
                        trigger_streak += 1
                        if trigger_streak >= VAD_START_MIN_CHUNKS:
                            speaking = True
                            silence_streak = 0
                            active_speech_chunks = trigger_streak
                            speech_chunks = list(pre_roll)
                            _tracker_notify("on_speech_detected")
                            print(f"\rHearing you [{mic_source}]... (stop speaking to send)  ", end="", flush=True)
                    else:
                        trigger_streak = 0
                        noise_floor = 0.95 * noise_floor + 0.05 * rms
                        state["noise_floor"] = noise_floor
                else:
                    speech_chunks.append(chunk)
                    if rms >= silence_thresh:
                        silence_streak = 0
                        active_speech_chunks += 1
                    else:
                        silence_streak += 1
                    if silence_streak >= VAD_SILENCE_STOP_CHUNKS or len(speech_chunks) >= VAD_MAX_SPEECH_CHUNKS:
                        total_bytes = sum(len(c) for c in speech_chunks)
                        if active_speech_chunks >= VAD_MIN_SPEECH_CHUNKS and total_bytes >= MIN_AUDIO_BYTES:
                            _write_wav_pcm(output_path, speech_chunks)
                            _tracker_notify("on_speech_finished_waiting_reply")
                            print("\rListening... Done.                                         ")
                            return ("audio", None)
                        _tracker_notify("on_speech_aborted")
                        speaking = False
                        trigger_streak = 0
                        silence_streak = 0
                        active_speech_chunks = 0
                        speech_chunks.clear()
                        pre_roll.clear()
                        print(f"\rListening [{mic_source}]... (speak anytime | [P] Q-mode) ", end="", flush=True)
    finally:
        _MIC_STREAM.stop_capture()


def transcribe_audio(api_key: str, wav_path: str, stt_model: str = STT_MODEL) -> str:
    """Transcribe a WAV file using Groq Whisper STT."""
    with open(wav_path, "rb") as audio_file:
        wav_bytes = audio_file.read()

    boundary = uuid.uuid4().hex
    body = b"".join([
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="model"\r\n\r\n'
            f"{stt_model}\r\n"
        ).encode("utf-8"),
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="response_format"\r\n\r\n'
            f"json\r\n"
        ).encode("utf-8"),
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="language"\r\n\r\n'
            f"en\r\n"
        ).encode("utf-8"),
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8") + wav_bytes + b"\r\n",
        f"--{boundary}--\r\n".encode("utf-8"),
    ])

    request = build_request(
        "audio/transcriptions",
        api_key,
        raw_body=body,
        content_type=f"multipart/form-data; boundary={boundary}",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        result = json.loads(response.read().decode("utf-8"))
    return result.get("text", "").strip()


TTS_RATE = "+12%"
_SENTENCE_BREAK_RE = re.compile(r"([.!?]+(?:\s+|$)|\n+)")


class AudioKeepAlive:
    """Keep Windows audio output awake with silent PCM so TTS never fades in."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _run(self) -> None:
        hwo = ctypes.c_void_p()
        wfx = _WAVEFORMATEX(1, 1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16, 0)
        if _WINMM.waveOutOpen(ctypes.byref(hwo), WAVE_MAPPER, ctypes.byref(wfx), 0, 0, 0) != 0:
            return
        chunk_bytes = 6400  # 200ms zero PCM at 16kHz mono
        bufs = [(ctypes.c_char * chunk_bytes)() for _ in range(2)]
        hdrs = [
            _WAVEHDR(ctypes.addressof(b), chunk_bytes, 0, 0, 0, 0, None, 0)
            for b in bufs
        ]
        try:
            for hdr in hdrs:
                _WINMM.waveOutPrepareHeader(hwo, ctypes.byref(hdr), ctypes.sizeof(hdr))
                _WINMM.waveOutWrite(hwo, ctypes.byref(hdr), ctypes.sizeof(hdr))
            while not self._stop.is_set():
                for hdr in hdrs:
                    if hdr.dwFlags & WHDR_DONE:
                        _WINMM.waveOutWrite(hwo, ctypes.byref(hdr), ctypes.sizeof(hdr))
                self._stop.wait(0.05)
        finally:
            _WINMM.waveOutReset(hwo)
            for hdr in hdrs:
                _WINMM.waveOutUnprepareHeader(hwo, ctypes.byref(hdr), ctypes.sizeof(hdr))
            _WINMM.waveOutClose(hwo)


class EdgeTtsRunner:
    """Persistent asyncio loop + TCP connector for lower-latency Edge Neural TTS."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._connector: aiohttp.TCPConnector | None = None
        self._ready = threading.Event()
        self._lock = threading.Lock()

    def _ensure_started(self) -> None:
        with self._lock:
            if self._loop is not None:
                return
            self._ready.clear()
            self._thread = threading.Thread(target=self._loop_main, daemon=True)
            self._thread.start()
            self._ready.wait(timeout=3.0)

    def _loop_main(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()
        if self._connector is not None:
            self._loop.run_until_complete(self._connector.close())
            self._connector = None
        self._loop.close()

    def synthesize(self, text: str, voice_id: str, output_path: str) -> None:
        self._ensure_started()
        assert self._loop is not None
        fut = asyncio.run_coroutine_threadsafe(
            self._synth_coro(text, voice_id, output_path), self._loop
        )
        fut.result(timeout=20)

    async def _synth_coro(self, text: str, voice_id: str, output_path: str) -> None:
        if self._connector is None:
            self._connector = aiohttp.TCPConnector(ttl_dns_cache=300)
        communicate = edge_tts.Communicate(
            text, voice_id, rate=TTS_RATE, connector=self._connector
        )
        await communicate.save(output_path)

    def close(self) -> None:
        if self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(timeout=1.5)
            self._thread = None
            self._loop = None


class LocalSapiWorker:
    """Persistent Windows System.Speech synthesizer for fast offline WAV TTS."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()

    def _ensure_proc(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            ps_script = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Female); "
                "$s.Rate = 1; "
                "while (($line = [Console]::In.ReadLine()) -ne $null) { "
                "  $parts = $line.Split([char]9, 2); "
                "  if ($parts.Length -eq 2) { "
                "    $s.SetOutputToWaveFile($parts[0]); "
                "    $s.Speak($parts[1]); "
                "    $s.SetOutputToNull(); "
                "    [Console]::Out.WriteLine('OK'); "
                "    [Console]::Out.Flush(); "
                "  } "
                "} "
                "$s.Dispose()"
            )
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps_script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
            )
        return self._proc

    def synthesize_wav(self, text: str, wav_path: str) -> None:
        clean = text.replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()
        if not clean:
            return
        with self._lock:
            proc = self._ensure_proc()
            assert proc.stdin and proc.stdout
            proc.stdin.write(f"{wav_path}\t{clean}\n")
            proc.stdin.flush()
            resp = proc.stdout.readline().strip()
            if resp != "OK":
                raise RuntimeError("Local SAPI synthesizer failed.")

    def close(self) -> None:
        with self._lock:
            if self._proc and self._proc.poll() is None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.close()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    self._proc.kill()
            self._proc = None


_EDGE_TTS = EdgeTtsRunner()
_LOCAL_SAPI = LocalSapiWorker()
_AUDIO_KEEP_ALIVE = AudioKeepAlive()


def stream_chat_completion(
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    on_sentence: callable | None = None,
) -> str:
    """Stream a chat completion to stdout, optionally dispatching sentences early."""
    request = build_request(
        "chat/completions",
        api_key,
        payload={"model": model, "messages": messages, "stream": True},
    )
    chunks: list[str] = []
    pending = ""

    with urllib.request.urlopen(request, timeout=60) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            event = json.loads(data_str)
            token = event["choices"][0].get("delta", {}).get("content")
            if token:
                print(token, end="", flush=True)
                chunks.append(token)
                if on_sentence is not None:
                    pending += token
                    while True:
                        m = _SENTENCE_BREAK_RE.search(pending)
                        if not m:
                            break
                        end_idx = m.end()
                        piece = clean_for_speech(pending[:end_idx])
                        pending = pending[end_idx:]
                        if piece:
                            on_sentence(piece)

    if on_sentence is not None:
        tail = clean_for_speech(pending)
        if tail:
            on_sentence(tail)

    print()
    return "".join(chunks).strip()


def clean_for_speech(text: str) -> str:
    """Strip markdown formatting so spoken output sounds natural."""
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"[`*_#>-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def play_audio_file(audio_path: str, media_type: str = "mpegvideo") -> str | None:
    """Play an MP3 or WAV file via Windows MCI, allowing mode/quit keys to interrupt."""
    alias = f"groqtts_{uuid.uuid4().hex[:8]}"
    interrupted_key: str | None = None
    try:
        _mci(f'open "{audio_path}" type {media_type} alias {alias}')
        _mci(f"play {alias}")
        while True:
            key = _poll_control_key()
            if key in {"\x03", "\x1b", "p", "w", "m", "n", "f"}:
                _mci(f"stop {alias}")
                interrupted_key = key
                break
            mode_status = _mci(f"status {alias} mode").strip().lower()
            if mode_status != "playing":
                break
            time.sleep(0.03)
    finally:
        ctypes.windll.winmm.mciSendStringW(f"close {alias}", None, 0, 0)
    return interrupted_key


def _synthesize_segment(text: str, voice_id: str, fast_local: bool) -> tuple[str, str]:
    """Synthesize a text segment to a temp audio file and return (path, media_type)."""
    spoken = clean_for_speech(text)
    if not spoken:
        return ("", "")

    if not fast_local:
        fd, mp3_path = tempfile.mkstemp(suffix=".mp3", prefix="edge_tts_")
        os.close(fd)
        try:
            _EDGE_TTS.synthesize(spoken, voice_id, mp3_path)
            return (mp3_path, "mpegvideo")
        except Exception as exc:
            if os.path.exists(mp3_path):
                os.remove(mp3_path)
            print(f"\n[TTS Warning] {exc}. Using fast local voice fallback.")

    fd, wav_path = tempfile.mkstemp(suffix=".wav", prefix="sapi_tts_")
    os.close(fd)
    try:
        _LOCAL_SAPI.synthesize_wav(spoken, wav_path)
        return (wav_path, "waveaudio")
    except Exception:
        if os.path.exists(wav_path):
            os.remove(wav_path)
        raise


def speak_text(text: str, voice_id: str, fast_local: bool = False) -> str | None:
    """Convert text to natural speech and play it without fade-in."""
    audio_path = ""
    try:
        audio_path, media_type = _synthesize_segment(text, voice_id, fast_local=fast_local)
        if not audio_path:
            return None
        return play_audio_file(audio_path, media_type=media_type)
    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)


def capture_voice_prompt(api_key: str, stt_model: str, state: dict | None = None) -> str:
    """Record speech while Q is held and return the transcribed text."""
    fd, mic_path = tempfile.mkstemp(suffix=".wav", prefix="groq_mic_")
    os.close(fd)
    try:
        has_audio = record_while_q_held(mic_path, state=state)
        if not has_audio:
            print("[Too short — hold Q while speaking, then release.]\n")
            return ""
        _tracker_notify("on_speech_finished_waiting_reply")
        print("Transcribing...", end=" ", flush=True)
        text = transcribe_audio(api_key, mic_path, stt_model=stt_model)
        print("Done.")
        if not text:
            _tracker_notify("on_speech_aborted")
            print("[Could not detect speech.]\n")
            return ""
        print(f"You: {text}")
        return text
    finally:
        if os.path.exists(mic_path):
            os.remove(mic_path)


def capture_vad_prompt(api_key: str, stt_model: str, state: dict) -> tuple[str, str | None]:
    """Listen hands-free in Normal mode and return (transcribed_text, control_key)."""
    fd, mic_path = tempfile.mkstemp(suffix=".wav", prefix="groq_vad_")
    os.close(fd)
    try:
        status, ctrl_key = record_vad_utterance(mic_path, state)
        if status == "key":
            return ("", ctrl_key)
        print("Transcribing...", end=" ", flush=True)
        text = transcribe_audio(api_key, mic_path, stt_model=stt_model)
        print("Done.")
        if not text:
            _tracker_notify("on_speech_aborted")
            print("[Could not detect speech.]\n")
            return ("", None)
        print(f"You: {text}")
        return (text, None)
    finally:
        if os.path.exists(mic_path):
            os.remove(mic_path)


def handle_user_message(api_key: str, state: dict, user_text: str) -> str | None:
    """Send user_text to the LLM, stream the response, and overlap TTS playback."""
    state["messages"].append({"role": "user", "content": user_text})
    print("Bot: ", end="", flush=True)
    interrupted_key: str | None = None
    voice_id = EDGE_FEMALE_VOICES[state["voice_idx"]][0]
    fast_local = bool(state.get("fast_tts", False))
    speak_enabled = not state["muted"]

    futures: list[Future[tuple[str, str]]] = []
    pool: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=2) if speak_enabled else None
    )

    accumulated_sentences: list[str] = []
    active_emotion = ""

    def _update_emotion(text_chunk: str) -> None:
        nonlocal active_emotion
        emotion = classify_response_emotion(text_chunk)
        if emotion != active_emotion:
            active_emotion = emotion
            _tracker_notify("set_response_emotion", emotion)

    def _enqueue_sentence(sentence: str) -> None:
        accumulated_sentences.append(sentence)
        _update_emotion(" ".join(accumulated_sentences))
        if pool is not None:
            futures.append(pool.submit(_synthesize_segment, sentence, voice_id, fast_local))

    try:
        reply = stream_chat_completion(
            api_key,
            state["model"],
            state["messages"],
            on_sentence=_enqueue_sentence,
        )
        if reply:
            _update_emotion(reply)
            state["messages"].append({"role": "assistant", "content": reply})
            for fut in futures:
                if interrupted_key is not None:
                    fut.cancel()
                    continue
                audio_path, media_type = fut.result()
                try:
                    if audio_path and interrupted_key is None:
                        interrupted_key = play_audio_file(audio_path, media_type=media_type)
                finally:
                    if audio_path and os.path.exists(audio_path):
                        os.remove(audio_path)
        else:
            print("(No text returned by model)")
            state["messages"].pop()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"\n[API Error HTTP {exc.code}]: {body}")
        state["messages"].pop()
    except urllib.error.URLError as exc:
        print(f"\n[Network Error]: {exc.reason}")
        state["messages"].pop()
    except (KeyError, IndexError, json.JSONDecodeError) as exc:
        print(f"\n[Response Error]: {exc}")
        state["messages"].pop()
    finally:
        for fut in futures:
            if fut.done() and not fut.cancelled():
                try:
                    p, _ = fut.result()
                    if p and os.path.exists(p):
                        os.remove(p)
                except Exception:
                    pass
        if pool is not None:
            pool.shutdown(wait=False)
        _tracker_notify("on_response_finished")
    print()
    return interrupted_key


def print_controls(state: dict) -> None:
    """Print interactive keyboard controls."""
    voice_id, voice_label = EDGE_FEMALE_VOICES[state["voice_idx"]]
    mode_label = (
        "Normal Mode (hands-free conversation, no Q needed)"
        if state["mode"] == "normal"
        else "Push-to-Talk Mode (hold [Q] to speak)"
    )
    mic_source = state.get("mic_source", "Unknown")
    mic_name = state.get("mic_name", "")
    mic_display = f"{mic_source} ({mic_name})" if mic_name else mic_source
    tts_mode = (
        "Fast Local (Microsoft Zira offline)"
        if state.get("fast_tts")
        else f"Edge Neural ({voice_id} - {voice_label}, {TTS_RATE})"
    )
    vision_line = (
        f"  Vision: {_EYE_TRACKER.status_summary()} | Preview: http://127.0.0.1:{PREVIEW_HTTP_PORT}/\n"
        if _EYE_TRACKER is not None
        else "  Vision: Disabled\n"
    )
    print(
        f"\nGroq Voice Chatbot\n"
        f"  Mode:  {mode_label}\n"
        f"  MIC -> {mic_display}\n"
        f"  Chat:  {state['model']}\n"
        f"  STT:   {STT_MODEL}\n"
        f"  TTS:   {tts_mode}\n"
        f"{vision_line}"
        "Controls:\n"
        "  [W]       Normal mode (hands-free Gemini-like conversation, auto-detects speech)\n"
        "  [P]       Q-pressed mode (hold [Q] to record, release to send)\n"
        "  Hold [Q]  Speak while in [P] mode\n"
        "  [M]       Switch mic (External <-> Laptop)\n"
        "  [F]       Toggle Fast Local TTS vs Edge Neural TTS\n"
        "  [K]       Toggle camera mount (Neck-mounted <-> Fixed)\n"
        "  [I]       Invert neck servo left/right direction\n"
        "  [O]       Toggle OpenCV video window\n"
        "  [L]       Release eye-contact lock & center neck\n"
        "  [T]       Type a text message\n"
        "  [V]       Switch female voice\n"
        "  [N]       Mute / unmute voice playback\n"
        "  [C]       Clear conversation history\n"
        "  [H]       Show controls\n"
        "  [Esc]     Quit\n"
    )


def _apply_control_key(api_key: str, state: dict, key: str) -> bool:
    """Handle shared control keys; return False if the user asked to quit."""
    if key in {"\x03", "\x1b"}:
        print("\nGoodbye!")
        return False

    lower = key.lower()
    if lower == "w":
        if state["mode"] != "normal":
            state["mode"] = "normal"
            state["noise_floor"] = None
            if state.get("mic_device_id") is None:
                _select_mic_device(state, announce=True)
            print("\n[Switched to Normal Mode — speak naturally, no [Q] press needed]")
    elif lower == "p":
        if state["mode"] != "ptt":
            state["mode"] = "ptt"
            if state.get("mic_device_id") is None:
                _select_mic_device(state, announce=True)
            print("\n[Switched to [P] Q-Pressed Mode — hold [Q] to record, release to send]")
            print("Ready. Hold [Q] to speak...")
    elif lower == "m":
        try:
            _switch_mic_device(state)
        except RuntimeError as exc:
            print(f"\n[Mic Switch Error] {exc}")
        if state["mode"] == "ptt":
            print("Ready. Hold [Q] to speak...")
    elif lower == "f":
        state["fast_tts"] = not state.get("fast_tts", False)
        label = "Fast Local (Microsoft Zira)" if state["fast_tts"] else "Edge Neural (overlapped)"
        print(f"\n[TTS switched to {label}]")
    elif lower == "t":
        typed = input("\nType message: ").strip()
        if typed:
            interrupted = handle_user_message(api_key, state, typed)
            if interrupted:
                return _apply_control_key(api_key, state, interrupted)
        if state["mode"] == "ptt":
            print("Ready. Hold [Q] to speak...")
    elif lower == "v":
        state["voice_idx"] = (state["voice_idx"] + 1) % len(EDGE_FEMALE_VOICES)
        voice_id, label = EDGE_FEMALE_VOICES[state["voice_idx"]]
        print(f"\n[Voice switched to {voice_id} - {label}]")
    elif lower == "n":
        state["muted"] = not state["muted"]
        print(f"\n[Audio output {'muted' if state['muted'] else 'unmuted'}]")
    elif lower == "c":
        state["messages"][:] = [{"role": "system", "content": SYSTEM_PROMPT}]
        print("\n[Conversation cleared]")
    elif lower == "k" and _EYE_TRACKER is not None:
        _EYE_TRACKER.camera_mounted_on_neck = not _EYE_TRACKER.camera_mounted_on_neck
        mount = "Neck-mounted" if _EYE_TRACKER.camera_mounted_on_neck else "Fixed"
        print(f"\n[Vision camera mount switched to {mount}]")
    elif lower == "i" and _EYE_TRACKER is not None:
        _EYE_TRACKER.invert_direction = not _EYE_TRACKER.invert_direction
        print(f"\n[Servo direction {'inverted' if _EYE_TRACKER.invert_direction else 'normal'}]")
    elif lower == "o" and _EYE_TRACKER is not None:
        _EYE_TRACKER.show_cv_window = not _EYE_TRACKER.show_cv_window
        print(f"\n[OpenCV video window {'enabled' if _EYE_TRACKER.show_cv_window else 'hidden'}]")
    elif lower == "l" and _EYE_TRACKER is not None:
        _EYE_TRACKER.release_lock()
        print("\n[Eye-contact lock released & neck centered]")
    elif lower == "h":
        print_controls(state)
    return True


def run_tty_loop(api_key: str, state: dict) -> None:
    """Run the two-mode voice loop ([W] Normal hands-free / [P] hold-Q)."""
    print_controls(state)
    if state["mode"] == "ptt":
        print("Ready. Hold [Q] to speak (or press [W] for Normal mode)...")

    while True:
        try:
            if state["mode"] == "normal":
                try:
                    user_text, ctrl_key = capture_vad_prompt(api_key, STT_MODEL, state)
                except (KeyboardInterrupt, RuntimeError, urllib.error.HTTPError, urllib.error.URLError) as exc:
                    print(f"\n[Voice Input Error] {exc}\n")
                    try:
                        state["noise_floor"] = None
                        _select_mic_device(state, announce=True)
                    except RuntimeError:
                        state["mode"] = "ptt"
                        print("Switched back to [P] Q-Pressed Mode. Hold [Q] to speak...")
                    continue

                if ctrl_key is not None:
                    if not _apply_control_key(api_key, state, ctrl_key):
                        break
                    continue

                if user_text:
                    interrupted = handle_user_message(api_key, state, user_text)
                    if interrupted and not _apply_control_key(api_key, state, interrupted):
                        break
                continue

            if not msvcrt.kbhit():
                time.sleep(0.02)
                continue
            key = msvcrt.getwch()
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break

        if key in {"\x00", "\xe0"}:
            if msvcrt.kbhit():
                msvcrt.getwch()
            continue

        lower = key.lower()
        if lower == "q":
            try:
                user_text = capture_voice_prompt(api_key, STT_MODEL, state=state)
            except (KeyboardInterrupt, RuntimeError, urllib.error.HTTPError, urllib.error.URLError) as exc:
                print(f"\n[Voice Input Error] {exc}\n")
                state["mic_device_id"] = None
                user_text = ""
            if user_text:
                interrupted = handle_user_message(api_key, state, user_text)
                if interrupted and not _apply_control_key(api_key, state, interrupted):
                    break
            if state["mode"] == "ptt":
                print("Ready. Hold [Q] to speak...")
        else:
            if not _apply_control_key(api_key, state, key):
                break


def run_piped_loop(api_key: str, state: dict) -> None:
    """Fallback text loop when stdin is not an interactive TTY."""
    for raw_line in sys.stdin:
        text = raw_line.strip()
        if not text:
            continue
        if text.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        handle_user_message(api_key, state, text)


def main() -> int:
    """Initialize the push-to-talk Groq voice chatbot."""
    global _EYE_TRACKER
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    enable_vision = "--no-vision" not in sys.argv[1:]
    show_window = "--no-window" not in sys.argv[1:]

    try:
        api_key = get_api_key()
        models = fetch_chat_models(api_key)
        if not models:
            print("[ERROR] No models available for this API key.")
            return 1
        state = {
            "model": pick_default_model(models),
            "models": models,
            "mode": "ptt",
            "voice_idx": 0,
            "muted": False,
            "fast_tts": False,
            "mic_device_id": None,
            "mic_source": "Unknown",
            "mic_name": "",
            "noise_floor": None,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}],
        }
        if sys.stdin.isatty():
            if enable_vision and EyeContactTracker is not None:
                _EYE_TRACKER = EyeContactTracker(
                    camera_source=CAMERA_STREAM_URL,
                    servo_ip=SERVO_STATIC_IP,
                    show_cv_window=show_window,
                    require_mic_to_lock=True,
                )
                _EYE_TRACKER.start()
            _AUDIO_KEEP_ALIVE.start()
            _select_mic_device(state)
            try:
                run_tty_loop(api_key, state)
            finally:
                if _EYE_TRACKER is not None:
                    _EYE_TRACKER.stop()
                    _EYE_TRACKER = None
                _MIC_STREAM.close()
                _AUDIO_KEEP_ALIVE.stop()
                _EDGE_TTS.close()
                _LOCAL_SAPI.close()
        else:
            run_piped_loop(api_key, state)
        return 0
    except ValueError as exc:
        print(f"[ERROR] {exc}")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"[ERROR] HTTP {exc.code}: {body}")
    except urllib.error.URLError as exc:
        print(f"[ERROR] Network error: {exc.reason}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
