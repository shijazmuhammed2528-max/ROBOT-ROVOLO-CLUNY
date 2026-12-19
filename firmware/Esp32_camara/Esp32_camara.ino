#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <ESPmDNS.h>
#include <lwip/sockets.h>
#include "esp_camera.h"
#include "esp_http_server.h"
#include "esp_timer.h"
#include "img_converters.h"
#include "esp_jpeg_enc.h"

// ---------------------------------------------------------------------------
// WiFi Credentials
// ---------------------------------------------------------------------------
const char *WIFI_SSID = "Asus H";
const char *WIFI_PASS = "12345678";

// ---------------------------------------------------------------------------
// Auto-Subnet Static IP & UDP Discovery (works even when hotspot subnet changes)
// ---------------------------------------------------------------------------
constexpr uint8_t CAM_STATIC_HOST_OCTET = 201;
constexpr uint16_t DISCOVERY_UDP_PORT = 4211;

WiFiUDP discoveryUdp;
static unsigned long lastBeaconMs = 0;

// ---------------------------------------------------------------------------
// Camera Pin Map: ESP32-S3-WROOM CAM / ESP32-S3-EYE (CH343 USB-UART boards)
// ---------------------------------------------------------------------------
#define PWDN_GPIO_NUM -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 15
#define SIOD_GPIO_NUM 4
#define SIOC_GPIO_NUM 5

#define Y9_GPIO_NUM 16
#define Y8_GPIO_NUM 17
#define Y7_GPIO_NUM 18
#define Y6_GPIO_NUM 12
#define Y5_GPIO_NUM 10
#define Y4_GPIO_NUM 8
#define Y3_GPIO_NUM 9
#define Y2_GPIO_NUM 11

#define VSYNC_GPIO_NUM 6
#define HREF_GPIO_NUM 7
#define PCLK_GPIO_NUM 13

#define PART_BOUNDARY "123456789000000000000987654321"
static const char *STREAM_CONTENT_TYPE =
    "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char *STREAM_HEADER_FMT =
    "\r\n--" PART_BOUNDARY
    "\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

httpd_handle_t camera_httpd = NULL;
httpd_handle_t stream_httpd = NULL;

static SemaphoreHandle_t cam_mutex = NULL;
static volatile bool stream_reinit_requested = false;
static volatile bool capture_pending = false;

static bool use_hw_jpeg = false;
static pixformat_t active_pixformat = PIXFORMAT_JPEG;
static framesize_t active_framesize = FRAMESIZE_VGA;
static uint8_t sw_jpeg_quality = 70;

#define TARGET_STREAM_FPS 12

static jpeg_enc_handle_t jpeg_enc = NULL;
static uint8_t *enc_in_aligned = NULL;
static size_t enc_in_aligned_cap = 0;
static uint8_t *enc_out_buf = NULL;
static size_t enc_out_buf_cap = 0;

static volatile float live_fps = 0.0f;
static volatile int live_width = 640;
static volatile int live_height = 480;

static const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ESP32-S3 Camera</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      justify-content: center;
      padding: 20px;
    }
    .container {
      width: 100%;
      max-width: 920px;
      display: grid;
      gap: 16px;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 18px;
    }
    h1 {
      margin: 0;
      font-size: 1.2rem;
    }
    .status {
      font-size: 0.9rem;
      color: var(--muted);
      display: flex;
      gap: 14px;
      align-items: center;
    }
    .fps-badge {
      background: #0f172a;
      border: 1px solid var(--border);
      color: var(--accent);
      font-weight: 700;
      padding: 4px 10px;
      border-radius: 999px;
      font-variant-numeric: tabular-nums;
    }
    .video-card {
      background: #020617;
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      justify-content: center;
      align-items: center;
      min-height: 320px;
    }
    .video-card img {
      width: 100%;
      max-height: 75vh;
      object-fit: contain;
      display: block;
    }
    .controls {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      align-items: end;
    }
    label {
      display: flex;
      flex-direction: column;
      gap: 6px;
      font-size: 0.85rem;
      color: var(--muted);
    }
    select, input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
    }
    select {
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
    }
    .buttons {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }
    button {
      background: var(--accent);
      color: #082f49;
      border: none;
      border-radius: 8px;
      padding: 9px 14px;
      font-weight: 600;
      cursor: pointer;
    }
    button.secondary {
      background: #334155;
      color: var(--text);
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>ESP32-S3 Camera Live Stream</h1>
      <div class="status">
        <span class="fps-badge" id="fpsBadge">-- FPS</span>
        <span id="status">Connecting...</span>
      </div>
    </header>

    <div class="video-card">
      <img id="stream" alt="ESP32-S3 Camera Feed" />
    </div>

    <div class="controls">
      <label>
        Resolution
        <select id="framesize" onchange="changeResolution(this.value)">
          <option value="10" selected>VGA (640x480)</option>
          <option value="8">CIF (400x296)</option>
          <option value="6">QVGA (320x240) - Fast</option>
          <option value="5">240x240</option>
          <option value="1">QQVGA (160x120) - Fastest</option>
        </select>
      </label>

      <label>
        JPEG Quality (higher = sharper): <span id="qVal">70</span>
        <input type="range" id="quality" min="30" max="95" value="70"
          oninput="qVal.textContent=this.value"
          onchange="setControl('quality', this.value)" />
      </label>

      <label>
        Brightness: <span id="bVal">0</span>
        <input type="range" id="brightness" min="-2" max="2" value="0"
          oninput="bVal.textContent=this.value"
          onchange="setControl('brightness', this.value)" />
      </label>

      <div class="buttons">
        <button onclick="toggleFlip('hmirror')">Mirror</button>
        <button onclick="toggleFlip('vflip')">Flip</button>
        <button class="secondary" onclick="takeSnapshot()">Snapshot</button>
        <button class="secondary" onclick="startStream()">Reconnect</button>
      </div>
    </div>
  </div>

  <script>
    const state = { hmirror: 0, vflip: 0 };
    const streamImg = document.getElementById('stream');
    const statusEl = document.getElementById('status');
    const fpsBadge = document.getElementById('fpsBadge');
    const framesizeSel = document.getElementById('framesize');
    const streamUrl = `${location.protocol}//${location.hostname}:81/stream`;

    function startStream() {
      statusEl.textContent = 'Connecting...';
      streamImg.src = `${streamUrl}?t=${Date.now()}`;
    }

    streamImg.onload = () => { statusEl.textContent = 'Live'; };
    streamImg.onerror = () => { statusEl.textContent = 'Disconnected (click Reconnect)'; };

    async function setControl(name, val) {
      try {
        await fetch(`/control?var=${encodeURIComponent(name)}&val=${encodeURIComponent(val)}`);
      } catch (e) {
        console.error(e);
      }
    }

    async function changeResolution(val) {
      statusEl.textContent = 'Switching resolution...';
      await setControl('framesize', val);
      setTimeout(startStream, 350);
    }

    function toggleFlip(name) {
      state[name] = state[name] ? 0 : 1;
      setControl(name, state[name]);
    }

    function takeSnapshot() {
      const a = document.createElement('a');
      a.href = `/capture?t=${Date.now()}`;
      a.download = `esp32-s3-${Date.now()}.jpg`;
      a.click();
    }

    async function pollStats() {
      try {
        const res = await fetch('/fps');
        if (res.ok) {
          const d = await res.json();
          fpsBadge.textContent = `${d.fps.toFixed(1)} FPS (${d.width}x${d.height})`;
          if (framesizeSel.value !== String(d.framesize)) {
            framesizeSel.value = String(d.framesize);
          }
        }
      } catch (_) {}
    }

    startStream();
    pollStats();
    setInterval(pollStats, 1000);
  </script>
</body>
</html>
)rawliteral";

static void closeSoftwareEncoder() {
  if (jpeg_enc) {
    jpeg_enc_close(jpeg_enc);
    jpeg_enc = NULL;
  }
}

static bool ensureSoftwareEncoder(int width, int height, pixformat_t fmt) {
  closeSoftwareEncoder();

  jpeg_pixel_format_t src_type = JPEG_PIXEL_FORMAT_YCbYCr;
  if (fmt == PIXFORMAT_YUV422) {
    src_type = JPEG_PIXEL_FORMAT_YCbYCr;
  } else if (fmt == PIXFORMAT_RGB565) {
    src_type = JPEG_PIXEL_FORMAT_RGB565_BE;
  } else {
    return false;
  }

  jpeg_enc_config_t enc_cfg = DEFAULT_JPEG_ENC_CONFIG();
  enc_cfg.width = width;
  enc_cfg.height = height;
  enc_cfg.src_type = src_type;
  enc_cfg.subsampling = JPEG_SUBSAMPLE_420;
  enc_cfg.quality = sw_jpeg_quality;
  enc_cfg.rotate = JPEG_ROTATE_0D;
  enc_cfg.task_enable = true;
  enc_cfg.hfm_task_priority = 13;
  enc_cfg.hfm_task_core = 1;

  jpeg_error_t err = jpeg_enc_open(&enc_cfg, &jpeg_enc);
  if (err != JPEG_ERR_OK || !jpeg_enc) {
    Serial.printf("jpeg_enc_open failed: %d (task fallback)\n", (int)err);
    enc_cfg.task_enable = false;
    err = jpeg_enc_open(&enc_cfg, &jpeg_enc);
    if (err != JPEG_ERR_OK || !jpeg_enc) {
      Serial.printf("jpeg_enc_open failed completely: %d\n", (int)err);
      jpeg_enc = NULL;
      return false;
    }
  }

  size_t needed_in = (size_t)width * (size_t)height * 2;
  if (needed_in > enc_in_aligned_cap) {
    if (enc_in_aligned) {
      jpeg_free_align(enc_in_aligned);
    }
    enc_in_aligned = (uint8_t *)jpeg_calloc_align(needed_in, 16);
    enc_in_aligned_cap = enc_in_aligned ? needed_in : 0;
  }

  size_t needed_out = 160 * 1024;
  if (needed_out > enc_out_buf_cap) {
    if (enc_out_buf) {
      free(enc_out_buf);
    }
    enc_out_buf = (uint8_t *)heap_caps_malloc(needed_out, MALLOC_CAP_SPIRAM |
                                                              MALLOC_CAP_8BIT);
    if (!enc_out_buf) {
      enc_out_buf = (uint8_t *)malloc(needed_out);
    }
    enc_out_buf_cap = enc_out_buf ? needed_out : 0;
  }

  return (enc_in_aligned != NULL && enc_out_buf != NULL);
}

static bool encodeFrameToJpeg(camera_fb_t *fb, const uint8_t **out_ptr,
                              size_t *out_len) {
  if (!fb)
    return false;

  if (fb->format == PIXFORMAT_JPEG) {
    *out_ptr = fb->buf;
    *out_len = fb->len;
    return true;
  }

  if (!jpeg_enc || fb->width != live_width || fb->height != live_height) {
    live_width = fb->width;
    live_height = fb->height;
    if (!ensureSoftwareEncoder(fb->width, fb->height, fb->format)) {
      return false;
    }
  }

  const uint8_t *src = fb->buf;
  if (((uintptr_t)src & 0x0F) != 0) {
    if (fb->len > enc_in_aligned_cap)
      return false;
    memcpy(enc_in_aligned, src, fb->len);
    src = enc_in_aligned;
  }

  int jpeg_size = 0;
  jpeg_error_t err = jpeg_enc_process(jpeg_enc, src, (int)fb->len, enc_out_buf,
                                      (int)enc_out_buf_cap, &jpeg_size);
  if (err != JPEG_ERR_OK || jpeg_size <= 0) {
    return false;
  }

  *out_ptr = enc_out_buf;
  *out_len = (size_t)jpeg_size;
  return true;
}

static camera_config_t makeBaseCameraConfig(pixformat_t fmt, framesize_t fs) {
  camera_config_t config;
  memset(&config, 0, sizeof(config));
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = fmt;
  config.frame_size = fs;
  config.grab_mode = CAMERA_GRAB_LATEST;

  if (psramFound()) {
    config.jpeg_quality = 12;
    config.fb_count = 2;
    config.fb_location = CAMERA_FB_IN_PSRAM;
  } else {
    config.jpeg_quality = 14;
    config.fb_count = 1;
    config.fb_location = CAMERA_FB_IN_DRAM;
  }
  return config;
}

static void updateDimensionsFromFramesize(framesize_t fs) {
  switch (fs) {
  case FRAMESIZE_QQVGA:
    live_width = 160;
    live_height = 120;
    break;
  case FRAMESIZE_240X240:
    live_width = 240;
    live_height = 240;
    break;
  case FRAMESIZE_QVGA:
    live_width = 320;
    live_height = 240;
    break;
  case FRAMESIZE_CIF:
    live_width = 400;
    live_height = 296;
    break;
  case FRAMESIZE_HVGA:
    live_width = 480;
    live_height = 320;
    break;
  case FRAMESIZE_VGA:
    live_width = 640;
    live_height = 480;
    break;
  default:
    live_width = 320;
    live_height = 240;
    break;
  }
}

bool initCamera(framesize_t target_fs) {
  active_framesize = target_fs;
  updateDimensionsFromFramesize(target_fs);

  camera_config_t config = makeBaseCameraConfig(PIXFORMAT_JPEG, target_fs);
  esp_err_t err = esp_camera_init(&config);
  if (err == ESP_OK) {
    use_hw_jpeg = true;
    active_pixformat = PIXFORMAT_JPEG;
  } else if (err == ESP_ERR_NOT_SUPPORTED) {
    use_hw_jpeg = false;
    Serial.println(
        "Sensor lacks hardware JPEG; trying YUV422 + ESP32-S3 SIMD JPEG");
    esp_camera_deinit();

    config = makeBaseCameraConfig(PIXFORMAT_YUV422, target_fs);
    err = esp_camera_init(&config);
    if (err != ESP_OK) {
      Serial.printf("YUV422 init failed (0x%x), falling back to RGB565\n", err);
      esp_camera_deinit();
      config = makeBaseCameraConfig(PIXFORMAT_RGB565, target_fs);
      err = esp_camera_init(&config);
    }
    active_pixformat = config.pixel_format;
  }

  if (err != ESP_OK) {
    Serial.printf("Camera init failed with error 0x%x\n", err);
    return false;
  }

  sensor_t *s = esp_camera_sensor_get();
  if (s) {
    Serial.printf(
        "Camera sensor detected: PID=0x%04X, pixformat=%d, framesize=%d\n",
        s->id.PID, (int)s->pixformat, (int)target_fs);
    if (s->id.PID == OV3660_PID) {
      s->set_vflip(s, 1);
      s->set_brightness(s, 1);
      s->set_saturation(s, -2);
    }
  }

  if (!use_hw_jpeg) {
    if (!ensureSoftwareEncoder(live_width, live_height, active_pixformat)) {
      Serial.println("Failed to initialize ESP32-S3 JPEG encoder");
      return false;
    }
  }
  return true;
}

static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, INDEX_HTML, strlen(INDEX_HTML));
}

static esp_err_t fps_handler(httpd_req_t *req) {
  char json[128];
  snprintf(json, sizeof(json),
           "{\"fps\":%.1f,\"width\":%d,\"height\":%d,\"framesize\":%d}",
           live_fps, live_width, live_height, (int)active_framesize);
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, json, strlen(json));
}

static esp_err_t capture_handler(httpd_req_t *req) {
  capture_pending = true;
  if (xSemaphoreTake(cam_mutex, pdMS_TO_TICKS(3000)) != pdTRUE) {
    capture_pending = false;
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    xSemaphoreGive(cam_mutex);
    capture_pending = false;
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  const uint8_t *jpg_buf = NULL;
  size_t jpg_len = 0;
  bool ok = encodeFrameToJpeg(fb, &jpg_buf, &jpg_len);

  uint8_t *send_copy = NULL;
  if (ok && jpg_buf && jpg_len > 0) {
    send_copy = (uint8_t *)heap_caps_malloc(jpg_len, MALLOC_CAP_SPIRAM |
                                                         MALLOC_CAP_8BIT);
    if (!send_copy) {
      send_copy = (uint8_t *)malloc(jpg_len);
    }
    if (send_copy) {
      memcpy(send_copy, jpg_buf, jpg_len);
    }
  }

  esp_camera_fb_return(fb);
  xSemaphoreGive(cam_mutex);
  capture_pending = false;

  if (!send_copy) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Content-Disposition",
                     "inline; filename=capture.jpg");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  esp_err_t res = httpd_resp_send(req, (const char *)send_copy, jpg_len);
  free(send_copy);
  return res;
}

static esp_err_t stream_handler(httpd_req_t *req) {
  esp_err_t res = httpd_resp_set_type(req, STREAM_CONTENT_TYPE);
  if (res != ESP_OK) {
    return res;
  }
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "X-Framerate", "12");

  int fd = httpd_req_to_sockfd(req);
  int nodelay = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

  size_t stream_buf_cap = 160 * 1024;
  uint8_t *stream_buf = (uint8_t *)heap_caps_malloc(
      stream_buf_cap, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!stream_buf) {
    stream_buf = (uint8_t *)malloc(stream_buf_cap);
  }
  if (!stream_buf) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  char part_hdr[160];
  const int64_t min_frame_us = 1000000LL / TARGET_STREAM_FPS;
  int64_t fps_window_start = esp_timer_get_time();
  int fps_frame_count = 0;

  while (true) {
    int64_t frame_start = esp_timer_get_time();
    if (stream_reinit_requested || capture_pending) {
      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }

    if (xSemaphoreTake(cam_mutex, pdMS_TO_TICKS(500)) != pdTRUE) {
      continue;
    }

    int64_t t_get0 = esp_timer_get_time();
    camera_fb_t *fb = esp_camera_fb_get();
    int64_t t_get1 = esp_timer_get_time();
    if (!fb) {
      xSemaphoreGive(cam_mutex);
      Serial.println("Camera capture failed");
      res = ESP_FAIL;
      break;
    }

    const uint8_t *jpg_buf = NULL;
    size_t jpg_len = 0;
    bool aligned16 = (((uintptr_t)fb->buf & 0x0F) == 0);
    bool ok = encodeFrameToJpeg(fb, &jpg_buf, &jpg_len);
    int64_t t_enc1 = esp_timer_get_time();
    bool copied = false;
    if (ok && jpg_buf && jpg_len > 0 && jpg_len <= stream_buf_cap) {
      memcpy(stream_buf, jpg_buf, jpg_len);
      copied = true;
    }
    esp_camera_fb_return(fb);
    xSemaphoreGive(cam_mutex);

    if (!copied) {
      Serial.println("JPEG encode failed");
      res = ESP_FAIL;
      break;
    }

    int hlen = snprintf(part_hdr, sizeof(part_hdr), STREAM_HEADER_FMT,
                        (unsigned int)jpg_len);
    res = httpd_resp_send_chunk(req, part_hdr, hlen);
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, (const char *)stream_buf, jpg_len);
    }
    int64_t t_send1 = esp_timer_get_time();

    if (fps_frame_count == 0) {
      Serial.printf(
          "Frame timing: get=%ldms enc=%ldms send=%ldms bytes=%u aligned=%d\n",
          (long)((t_get1 - t_get0) / 1000), (long)((t_enc1 - t_get1) / 1000),
          (long)((t_send1 - t_enc1) / 1000), (unsigned int)jpg_len,
          (int)aligned16);
    }

    if (res != ESP_OK) {
      break;
    }

    int64_t remaining_us = min_frame_us - (esp_timer_get_time() - frame_start);
    if (remaining_us > 1000) {
      vTaskDelay(pdMS_TO_TICKS((uint32_t)(remaining_us / 1000)));
    }

    fps_frame_count++;
    int64_t now = esp_timer_get_time();
    int64_t elapsed_us = now - fps_window_start;
    if (elapsed_us >= 500000) {
      live_fps = (float)fps_frame_count * 1000000.0f / (float)elapsed_us;
      fps_frame_count = 0;
      fps_window_start = now;
    }
  }

  free(stream_buf);
  return res;
}

static esp_err_t control_handler(httpd_req_t *req) {
  char query[128];
  char var[32];
  char val_str[16];

  if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK) {
    httpd_resp_send_404(req);
    return ESP_FAIL;
  }

  if (httpd_query_key_value(query, "var", var, sizeof(var)) != ESP_OK ||
      httpd_query_key_value(query, "val", val_str, sizeof(val_str)) != ESP_OK) {
    httpd_resp_send_404(req);
    return ESP_FAIL;
  }

  int val = atoi(val_str);
  int res = 0;

  if (strcmp(var, "framesize") == 0) {
    framesize_t new_fs = (framesize_t)val;
    if (use_hw_jpeg) {
      sensor_t *s = esp_camera_sensor_get();
      if (s) {
        res = s->set_framesize(s, new_fs);
        if (res == 0) {
          active_framesize = new_fs;
          updateDimensionsFromFramesize(new_fs);
        }
      } else {
        res = -1;
      }
    } else {
      stream_reinit_requested = true;
      if (xSemaphoreTake(cam_mutex, pdMS_TO_TICKS(3000)) == pdTRUE) {
        closeSoftwareEncoder();
        esp_camera_deinit();
        if (!initCamera(new_fs)) {
          res = -1;
        }
        xSemaphoreGive(cam_mutex);
      } else {
        res = -1;
      }
      stream_reinit_requested = false;
    }
  } else if (strcmp(var, "quality") == 0) {
    if (use_hw_jpeg) {
      sensor_t *s = esp_camera_sensor_get();
      res = s ? s->set_quality(s, val) : -1;
    } else {
      int q = constrain(val, 10, 95);
      sw_jpeg_quality = (uint8_t)q;
      if (xSemaphoreTake(cam_mutex, pdMS_TO_TICKS(1000)) == pdTRUE) {
        if (jpeg_enc) {
          jpeg_enc_set_quality(jpeg_enc, sw_jpeg_quality);
        }
        xSemaphoreGive(cam_mutex);
      }
      res = 0;
    }
  } else if (strcmp(var, "brightness") == 0) {
    sensor_t *s = esp_camera_sensor_get();
    res = s ? s->set_brightness(s, val) : -1;
  } else if (strcmp(var, "hmirror") == 0) {
    sensor_t *s = esp_camera_sensor_get();
    res = s ? s->set_hmirror(s, val) : -1;
  } else if (strcmp(var, "vflip") == 0) {
    sensor_t *s = esp_camera_sensor_get();
    res = s ? s->set_vflip(s, val) : -1;
  } else {
    res = -1;
  }

  if (res != 0) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, "OK", 2);
}

void startCameraServer() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;
  config.ctrl_port = 32768;
  config.stack_size = 16384;
  config.core_id = 0;

  httpd_uri_t index_uri = {.uri = "/",
                           .method = HTTP_GET,
                           .handler = index_handler,
                           .user_ctx = NULL};

  httpd_uri_t fps_uri = {.uri = "/fps",
                         .method = HTTP_GET,
                         .handler = fps_handler,
                         .user_ctx = NULL};

  httpd_uri_t capture_uri = {.uri = "/capture",
                             .method = HTTP_GET,
                             .handler = capture_handler,
                             .user_ctx = NULL};

  httpd_uri_t control_uri = {.uri = "/control",
                             .method = HTTP_GET,
                             .handler = control_handler,
                             .user_ctx = NULL};

  if (httpd_start(&camera_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(camera_httpd, &index_uri);
    httpd_register_uri_handler(camera_httpd, &fps_uri);
    httpd_register_uri_handler(camera_httpd, &capture_uri);
    httpd_register_uri_handler(camera_httpd, &control_uri);
  }

  httpd_config_t stream_config = HTTPD_DEFAULT_CONFIG();
  stream_config.server_port = 81;
  stream_config.ctrl_port = 32769;
  stream_config.stack_size = 16384;
  stream_config.core_id = 0;

  httpd_uri_t stream_uri = {.uri = "/stream",
                            .method = HTTP_GET,
                            .handler = stream_handler,
                            .user_ctx = NULL};

  if (httpd_start(&stream_httpd, &stream_config) == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &stream_uri);
  }
}

bool hasValidIp() {
  IPAddress ip = WiFi.localIP();
  IPAddress gw = WiFi.gatewayIP();
  return WiFi.status() == WL_CONNECTED && ip[0] != 0 && ip[0] != 255 && gw[0] != 0 && gw[0] != 255;
}

bool connectWifiWithTimeout(unsigned long timeoutMs, bool requireGateway = true) {
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  unsigned long startMs = millis();
  while (millis() - startMs < timeoutMs) {
    if (requireGateway ? hasValidIp()
                       : (WiFi.status() == WL_CONNECTED && WiFi.localIP()[0] != 0 && WiFi.localIP()[0] != 255)) {
      Serial.println();
      return true;
    }
    delay(250);
    Serial.print(".");
  }
  Serial.println();
  return false;
}

void connectWifiAutoStaticIp() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);

  // Step 1: Join via DHCP (0.0.0.0 clears any static IP) to learn active hotspot subnet
  WiFi.disconnect(false);
  WiFi.config(IPAddress((uint32_t)0), IPAddress((uint32_t)0), IPAddress((uint32_t)0));
  Serial.printf("Connecting to WiFi \"%s\" (DHCP subnet check)...", WIFI_SSID);
  while (!connectWifiWithTimeout(15000, true)) {
    Serial.println("Retrying WiFi...");
    WiFi.disconnect(false);
  }

  IPAddress dhcpIp = WiFi.localIP();
  IPAddress gw = WiFi.gatewayIP();
  IPAddress mask = WiFi.subnetMask();
  IPAddress dns = WiFi.dnsIP();
  if (dns[0] == 0 || dns[0] == 255) {
    dns = gw;
  }
  IPAddress fixedIp(dhcpIp[0], dhcpIp[1], dhcpIp[2], CAM_STATIC_HOST_OCTET);

  // Step 2: Lock static host .201 on the active subnet
  if (dhcpIp != fixedIp) {
    Serial.printf("Locking static IP %s (gw %s)...\n",
                  fixedIp.toString().c_str(), gw.toString().c_str());
    WiFi.disconnect(false);
    delay(150);
    if (WiFi.config(fixedIp, gw, mask, dns, IPAddress(8, 8, 8, 8))) {
      if (!connectWifiWithTimeout(8000, true)) {
        Serial.println("Static IP timeout; falling back to DHCP...");
        WiFi.disconnect(false);
        WiFi.config(IPAddress((uint32_t)0), IPAddress((uint32_t)0), IPAddress((uint32_t)0));
        connectWifiWithTimeout(15000, true);
      }
    }
  }
}

void sendDiscoveryBeacon(const IPAddress &target, uint16_t port) {
  if (WiFi.status() != WL_CONNECTED) {
    return;
  }
  discoveryUdp.beginPacket(target, port);
  discoveryUdp.printf("CLUNY_CAM %s\n", WiFi.localIP().toString().c_str());
  discoveryUdp.endPacket();
}

void handleDiscoveryUdp() {
  if (WiFi.status() != WL_CONNECTED) {
    return;
  }
  int pktSize = discoveryUdp.parsePacket();
  while (pktSize > 0) {
    char buf[96];
    int len = discoveryUdp.read(buf, sizeof(buf) - 1);
    if (len > 0) {
      buf[len] = '\0';
      if (strncmp(buf, "DISCOVER_CLUNY", 14) == 0) {
        sendDiscoveryBeacon(discoveryUdp.remoteIP(), DISCOVERY_UDP_PORT);
      }
    }
    pktSize = discoveryUdp.parsePacket();
  }

  unsigned long now = millis();
  if (now - lastBeaconMs >= 2000) {
    lastBeaconMs = now;
    IPAddress bcast = WiFi.localIP();
    bcast[3] = 255;
    sendDiscoveryBeacon(bcast, DISCOVERY_UDP_PORT);
  }
}

void setup() {
  Serial.begin(115200);
  Serial.setDebugOutput(true);
  delay(800);
  Serial.println("\n=== ESP32-S3 Camera Web Server ===");

  cam_mutex = xSemaphoreCreateMutex();

  if (!initCamera(FRAMESIZE_VGA)) {
    Serial.println(
        "Camera initialization failed! Check ribbon cable / pin map.");
    return;
  }

  connectWifiAutoStaticIp();

  Serial.println("WiFi connected!");
  Serial.print("Camera IP: http://");
  Serial.println(WiFi.localIP());
  Serial.print("MJPEG Stream: http://");
  Serial.print(WiFi.localIP());
  Serial.println(":81/stream");

  if (MDNS.begin("esp32-cam")) {
    Serial.println("mDNS ready: http://esp32-cam.local");
  }

  discoveryUdp.begin(DISCOVERY_UDP_PORT);
  startCameraServer();
  Serial.println("Camera web server started.");
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi disconnected, reconnecting...");
    connectWifiAutoStaticIp();
  } else {
    handleDiscoveryUdp();
  }
  delay(100);
}
