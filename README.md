# ROBOT ROVOLO CLUNY

Project repository for **ROBOT ROVOLO CLUNY**, containing the ESP32-S3 camera firmware and the Python voice chatbot.

## Project Structure

```text
ROBOT-ROVOLO-CLUNY/
├── firmware/
│   └── Esp32_camara/
│       ├── Esp32_camara.ino     # ESP32-S3 GC2145/OV camera web stream (640x480 @ 8 FPS)
│       └── secrets.example.h    # Template for Wi-Fi credentials (copy to secrets.h)
├── src/
│   └── Test.py                  # Two-mode Groq voice chatbot ([W] Normal / [P] Hold-Q)
├── docs/
├── .gitignore
└── README.md
```

## Components

### 1. ESP32-S3 Camera Firmware (`firmware/Esp32_camara/Esp32_camara.ino`)
- Supports ESP32-S3 camera modules with hardware JPEG or software SIMD JPEG fallback (`esp_new_jpeg` for sensors like `GC2145`).
- Streams MJPEG on port `81` (`/stream`), web UI + `/capture` + `/fps` on port `80` (default `640x480` at `8 FPS`).
- Copy `firmware/Esp32_camara/secrets.example.h` to `secrets.h` and set `WIFI_SSID` / `WIFI_PASS` before flashing.

### 2. Voice Chatbot (`src/Test.py`)
- **Two modes:**
  - `[W]` **Normal Mode:** Hands-free continuous conversation using live RMS voice activity detection.
  - `[P]` **Push-to-Talk Mode:** Hold `[Q]` to record and release to send.
- Prioritizes external USB-C/USB microphones first (`MIC -> External`), falling back to the built-in laptop mic (`MIC -> Laptop`) if unavailable.
- Requires `edge-tts` (`pip install edge-tts`) and `GROQ_API_KEY` set in the environment (or entered at prompt).

## Getting Started

```bash
git clone https://github.com/shijazmuhammed2528-max/ROBOT-ROVOLO-CLUNY.git
cd ROBOT-ROVOLO-CLUNY
```
