# ROBOT ROVOLO CLUNY

Project repository for **ROBOT ROVOLO CLUNY**, combining an ESP32-S3 camera node, an ESP32 neck servo node, and a laptop server for human-like eye-contact tracking and voice conversation.

## Project Structure

```text
ROBOT-ROVOLO-CLUNY/
├── firmware/
│   ├── Esp32_camara/
│   │   ├── Esp32_camara.ino     # ESP32-S3 camera stream (Static IP 192.168.111.201)
│   │   └── secrets.example.h    # Template for Wi-Fi credentials
│   └── ESP32_servo/
│       └── ESP32_servo.ino      # ESP32 MG995 neck servo (Static IP 192.168.111.202)
├── src/
│   ├── Test.py                  # Voice chatbot + eye-contact tracking orchestrator
│   └── eye_contact_tracker.py   # OpenCV + MediaPipe FaceLandmarker speaker lock & servo server
├── docs/
├── .gitignore
└── README.md
```

## Components

### 1. ESP32-S3 Camera (`firmware/Esp32_camara/Esp32_camara.ino`)
- Static IP `192.168.111.201` (gateway/DNS `192.168.111.53`).
- Streams MJPEG on port `81` (`/stream`) at `12` FPS and serves web UI + `/capture` + `/fps` on port `80`.

### 2. ESP32 Neck Servo (`firmware/ESP32_servo/ESP32_servo.ino`)
- Static IP `192.168.111.202` driving an MG995 180° servo on `GPIO 18` with smooth easing.
- Connects to the laptop TCP server (`192.168.111.111:8766`) and accepts UDP (`4210`) + HTTP (`80`: `/status`, `/angle?deg=...`, `/center`).

### 3. Laptop Server (`src/Test.py` & `src/eye_contact_tracker.py`)
- Streams video from `192.168.111.201:81/stream`, detects faces/head pose/lip motion via MediaPipe `FaceLandmarker`, and renders an OpenCV live window (`SPEAK` / `NOT SPEAK` bounding boxes) plus a browser preview at `http://127.0.0.1:8080/`.
- Locks onto the speaker who is looking at the camera with moving lips, tracks them left/right with the neck servo, and releases the lock after TTS response playback completes.
- Create `.env` (gitignored) with `GROQ_API_KEY=...` or set `GROQ_API_KEY` in your environment before running:

```bash
python src/Test.py
```
