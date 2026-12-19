#include <Arduino.h>
#include <Wire.h>
#include <U8g2lib.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <ctype.h>
#include <math.h>

// ---------------------------------------------------------------------------
// Dual 1.3-inch OLED Display Configuration (each OLED = one eye, address 0x3C)
// ---------------------------------------------------------------------------
// OLED 1 (Left Eye)  -> Wire  (Hardware I2C 0): SDA=GPIO 21, SCL/SCK=GPIO 22
// OLED 2 (Right Eye) -> Wire1 (Hardware I2C 1): SDA=GPIO 25, SCL/SCK=GPIO 26
// Set to 1 for 1.3" SH1106 OLED (most common), or 0 for SSD1306
#define OLED_DRIVER_SH1106 1
// Set to 1 for two 1.3" OLEDs (one eye per OLED); 0 for single OLED (both eyes)
#define DUAL_OLED_MODE 1
// Set to 1 if eye left/right direction looks mirrored relative to servo turn
#define EYE_INVERT_X 0

constexpr int OLED1_SDA_PIN = 21;
constexpr int OLED1_SCL_PIN = 22;
constexpr uint8_t OLED1_ADDR = 0x3C;

constexpr int OLED2_SDA_PIN = 25;
constexpr int OLED2_SCL_PIN = 26;
constexpr uint8_t OLED2_ADDR = 0x3C;

#if OLED_DRIVER_SH1106
using OledLeftDisplay = U8G2_SH1106_128X64_NONAME_F_HW_I2C;
#else
using OledLeftDisplay = U8G2_SSD1306_128X64_NONAME_F_HW_I2C;
#endif

OledLeftDisplay oledLeft(U8G2_R0, U8X8_PIN_NONE);

enum EyeMood : uint8_t {
  MOOD_CLOSED = 0,
  MOOD_TRACKING,
  MOOD_IDLE,
  MOOD_HAPPY,
  MOOD_LOVE,
  MOOD_SAD,
  MOOD_WINK,
  MOOD_SURPRISED,
  MOOD_ANGRY,
};

#if DUAL_OLED_MODE
extern "C" uint8_t u8x8_byte_esp32_wire1(
    u8x8_t *u8x8, uint8_t msg, uint8_t arg_int, void *arg_ptr) {
  switch (msg) {
    case U8X8_MSG_BYTE_SEND:
      Wire1.write((uint8_t *)arg_ptr, (int)arg_int);
      break;
    case U8X8_MSG_BYTE_INIT:
      if (u8x8->bus_clock == 0) {
        u8x8->bus_clock = u8x8->display_info->i2c_bus_clock_100kHz * 100000UL;
      }
      Wire1.begin(OLED2_SDA_PIN, OLED2_SCL_PIN, u8x8->bus_clock);
      break;
    case U8X8_MSG_BYTE_SET_DC:
      break;
    case U8X8_MSG_BYTE_START_TRANSFER:
      Wire1.setClock(u8x8->bus_clock);
      Wire1.beginTransmission(u8x8_GetI2CAddress(u8x8) >> 1);
      break;
    case U8X8_MSG_BYTE_END_TRANSFER:
      Wire1.endTransmission();
      break;
    default:
      return 0;
  }
  return 1;
}

class OledRightWire1 : public U8G2 {
 public:
  explicit OledRightWire1(const u8g2_cb_t *rotation) : U8G2() {
#if OLED_DRIVER_SH1106
    u8g2_Setup_sh1106_i2c_128x64_noname_f(
        &u8g2, rotation, u8x8_byte_esp32_wire1, u8x8_gpio_and_delay_arduino);
#else
    u8g2_Setup_ssd1306_i2c_128x64_noname_f(
        &u8g2, rotation, u8x8_byte_esp32_wire1, u8x8_gpio_and_delay_arduino);
#endif
    u8x8_SetPin_HW_I2C(getU8x8(), U8X8_PIN_NONE);
  }
};

OledRightWire1 oledRight(U8G2_R0);
#endif

// ---------------------------------------------------------------------------
// Wi-Fi & Auto-Subnet Static IP (locks .202 on whatever subnet hotspot uses)
// ---------------------------------------------------------------------------
const char *WIFI_SSID = "Asus H";
const char *WIFI_PASS = "12345678";

constexpr uint8_t SERVO_STATIC_HOST_OCTET = 202;
constexpr uint16_t SERVO_UDP_PORT = 4210;
constexpr uint16_t DISCOVERY_UDP_PORT = 4211;
constexpr uint16_t DEFAULT_LAPTOP_TCP_PORT = 8766;

WiFiUDP discoveryUdp;
static IPAddress discoveredLaptopIp;
static uint16_t discoveredLaptopPort = DEFAULT_LAPTOP_TCP_PORT;
static bool hasLaptopServer = false;
static unsigned long lastBeaconMs = 0;

// ---------------------------------------------------------------------------
// MG995 Neck Servo Configuration (180-degree servo on GPIO 18)
// ---------------------------------------------------------------------------
constexpr uint8_t SERVO_PIN = 18;
constexpr uint32_t SERVO_FREQ_HZ = 50;
constexpr uint8_t SERVO_PWM_RES_BITS = 16;
constexpr uint32_t SERVO_PERIOD_US = 20000;
constexpr uint32_t SERVO_MIN_US = 500;
constexpr uint32_t SERVO_MAX_US = 2500;

constexpr float SERVO_MIN_DEG = 0.0f;
constexpr float SERVO_MAX_DEG = 180.0f;
constexpr float SERVO_CENTER_DEG = 90.0f;

// Smooth human-like neck movement tuning (eyes lead first, head follows)
constexpr uint32_t SMOOTH_TICK_MS = 15;
constexpr float SMOOTH_ALPHA = 0.24f;
constexpr float MAX_STEP_PER_TICK_DEG = 2.4f;
constexpr uint32_t HEAD_LEAD_DELAY_MS = 95; // Delay head start slightly so eyes glance first

// Eye animation timing
constexpr uint32_t OLED_FRAME_MS = 33;          // ~30 FPS
constexpr uint32_t IDLE_AFTER_COMMAND_MS = 2800; // Enter mood cycle if idle & unlocked
constexpr uint32_t MOOD_DURATION_MS = 4500;

#if !defined(ESP_ARDUINO_VERSION_MAJOR) || ESP_ARDUINO_VERSION_MAJOR < 3
constexpr uint8_t SERVO_LEDC_CHANNEL = 0;
#endif

WebServer httpServer(80);
WiFiUDP udpServer;
WiFiClient laptopClient;

static float currentAngleDeg = SERVO_CENTER_DEG;
static float targetAngleDeg = SERVO_CENTER_DEG;
static float desiredGazeDeg = SERVO_CENTER_DEG;
static float lastWrittenDeg = -999.0f;
static bool personLocked = false;

static unsigned long headReleaseAtMs = 0;
static unsigned long lastSmoothTickMs = 0;
static unsigned long lastLaptopRetryMs = 0;
static unsigned long lastWifiRetryMs = 0;
static unsigned long lastActivityMs = 0;
static unsigned long lastOledFrameMs = 0;
static String tcpRxBuffer;

// Eye state
static float eyeOffsetX = 0.0f;
static float eyeOffsetY = 0.0f;
static float eyeTargetX = 0.0f;
static float eyeTargetY = 0.0f;

static bool isBlinking = false;
static unsigned long blinkStartMs = 0;
static unsigned long nextBlinkMs = 2500;
constexpr uint32_t BLINK_HALF_MS = 85;

static EyeMood forcedMood = MOOD_IDLE;
static bool hasForcedMood = false;
static unsigned long lastIdleGlanceMs = 0;
static float idleGlanceX = 0.0f;
static float idleGlanceY = 0.0f;

const char *moodName(EyeMood mood) {
  switch (mood) {
    case MOOD_CLOSED:   return "closed";
    case MOOD_TRACKING: return "tracking";
    case MOOD_IDLE:     return "idle";
    case MOOD_HAPPY:    return "happy";
    case MOOD_LOVE:     return "love";
    case MOOD_SAD:       return "sad";
    case MOOD_WINK:      return "wink";
    case MOOD_SURPRISED: return "surprised";
    case MOOD_ANGRY:     return "angry";
    default:             return "idle";
  }
}

void writeServoAngleFloat(float angleDeg) {
  float clamped = constrain(angleDeg, SERVO_MIN_DEG, SERVO_MAX_DEG);
  uint32_t pulseUs = (uint32_t)lroundf(
      SERVO_MIN_US + (clamped / 180.0f) * (float)(SERVO_MAX_US - SERVO_MIN_US));
  uint32_t maxDuty = (1UL << SERVO_PWM_RES_BITS) - 1;
  uint32_t duty = (pulseUs * maxDuty) / SERVO_PERIOD_US;

#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(SERVO_PIN, duty);
#else
  ledcWrite(SERVO_LEDC_CHANNEL, duty);
#endif
  lastWrittenDeg = clamped;
}

void setTargetAngle(float angleDeg) {
  float clamped = constrain(angleDeg, SERVO_MIN_DEG, SERVO_MAX_DEG);
  unsigned long now = millis();
  bool headWasSettled = fabsf(targetAngleDeg - currentAngleDeg) < 2.0f;
  bool bigNewMove = fabsf(clamped - desiredGazeDeg) >= 2.5f;

  desiredGazeDeg = clamped;
  lastActivityMs = now;

  // If head was stationary and a new turn begins, let eyes saccade first before head moves
  if (headWasSettled && bigNewMove) {
    headReleaseAtMs = now + HEAD_LEAD_DELAY_MS;
  } else if (now >= headReleaseAtMs) {
    targetAngleDeg = clamped;
  }
}

void handleMoodCommand(const String &name) {
  String m = name;
  m.trim();
  m.toLowerCase();
  if (m == "auto" || m == "clear") {
    hasForcedMood = false;
  } else if (m == "happy") {
    forcedMood = MOOD_HAPPY;
    hasForcedMood = true;
  } else if (m == "love" || m == "heart") {
    forcedMood = MOOD_LOVE;
    hasForcedMood = true;
  } else if (m == "sad") {
    forcedMood = MOOD_SAD;
    hasForcedMood = true;
  } else if (m == "wink") {
    forcedMood = MOOD_WINK;
    hasForcedMood = true;
  } else if (m == "surprised" || m == "excited" || m == "wow") {
    forcedMood = MOOD_SURPRISED;
    hasForcedMood = true;
  } else if (m == "angry" || m == "mad") {
    forcedMood = MOOD_ANGRY;
    hasForcedMood = true;
  } else if (m == "idle") {
    forcedMood = MOOD_IDLE;
    hasForcedMood = true;
  } else if (m == "closed" || m == "sleep") {
    forcedMood = MOOD_CLOSED;
    hasForcedMood = true;
  }
}

void handleCommandString(const String &rawCmd) {
  String cmd = rawCmd;
  cmd.trim();
  if (cmd.length() == 0) {
    return;
  }

  if (cmd.equalsIgnoreCase("CENTER")) {
    personLocked = false;
    hasForcedMood = false;
    setTargetAngle(SERVO_CENTER_DEG);
    return;
  }
  if (cmd.equalsIgnoreCase("LOCK:1")) {
    personLocked = true;
    hasForcedMood = false;
    lastActivityMs = millis();
    return;
  }
  if (cmd.equalsIgnoreCase("LOCK:0")) {
    personLocked = false;
    hasForcedMood = false;
    lastActivityMs = millis();
    return;
  }
  if (cmd.equalsIgnoreCase("PING")) {
    if (laptopClient.connected()) {
      laptopClient.printf("PONG %.1f\n", currentAngleDeg);
    }
    return;
  }
  if (cmd.startsWith("MOOD:") || cmd.startsWith("mood:")) {
    handleMoodCommand(cmd.substring(5));
    return;
  }

  String anglePart = cmd;
  if (cmd.startsWith("ANGLE:") || cmd.startsWith("angle:")) {
    anglePart = cmd.substring(6);
    anglePart.trim();
  }

  if (anglePart.length() > 0 &&
      (isdigit((unsigned char)anglePart[0]) || anglePart[0] == '-' || anglePart[0] == '+')) {
    float deg = anglePart.toFloat();
    setTargetAngle(deg);
  }
}

EyeMood resolveCurrentMood(unsigned long now) {
  if (WiFi.status() != WL_CONNECTED) {
    return MOOD_CLOSED;
  }
  if (hasForcedMood) {
    return forcedMood;
  }
  if (personLocked || (now - lastActivityMs < IDLE_AFTER_COMMAND_MS)) {
    return MOOD_TRACKING;
  }
  return MOOD_IDLE;
}

void sendStatusJson() {
  EyeMood m = resolveCurrentMood(millis());
  char json[260];
  snprintf(json, sizeof(json),
           "{\"ip\":\"%s\",\"current\":%.1f,\"target\":%.1f,\"locked\":%s,"
           "\"laptop_connected\":%s,\"mood\":\"%s\"}",
           WiFi.localIP().toString().c_str(),
           currentAngleDeg,
           desiredGazeDeg,
           personLocked ? "true" : "false",
           laptopClient.connected() ? "true" : "false",
           moodName(m));
  httpServer.sendHeader("Access-Control-Allow-Origin", "*");
  httpServer.send(200, "application/json", json);
}

void setupHttpEndpoints() {
  httpServer.on("/", HTTP_GET, sendStatusJson);
  httpServer.on("/status", HTTP_GET, sendStatusJson);

  httpServer.on("/angle", HTTP_GET, []() {
    if (!httpServer.hasArg("deg")) {
      httpServer.send(400, "application/json", "{\"error\":\"missing deg\"}");
      return;
    }
    setTargetAngle(httpServer.arg("deg").toFloat());
    sendStatusJson();
  });

  httpServer.on("/center", HTTP_GET, []() {
    personLocked = false;
    setTargetAngle(SERVO_CENTER_DEG);
    sendStatusJson();
  });

  httpServer.on("/mood", HTTP_GET, []() {
    if (!httpServer.hasArg("name")) {
      httpServer.send(400, "application/json", "{\"error\":\"missing name\"}");
      return;
    }
    handleMoodCommand(httpServer.arg("name"));
    sendStatusJson();
  });

  httpServer.begin();
}

// ---------------------------------------------------------------------------
// OLED Eye Drawing Helpers
// ---------------------------------------------------------------------------
// Safe rounded-box wrapper: prevents uint16_t underflow inside u8g2_DrawRBox
// when 2 * r >= min(w, h) or coordinates go negative.
void safeDrawRBox(U8G2 &disp, int x, int y, int w, int h, int r) {
  if (w <= 0 || h <= 0) {
    return;
  }
  if (x < 0) {
    w += x;
    x = 0;
  }
  if (y < 0) {
    h += y;
    y = 0;
  }
  if (w <= 0 || h <= 0) {
    return;
  }
  int maxR = (min(w, h) - 1) / 2;
  int safeR = constrain(r, 0, max(0, maxR));
  if (safeR <= 0) {
    disp.drawBox((u8g2_uint_t)x, (u8g2_uint_t)y, (u8g2_uint_t)w, (u8g2_uint_t)h);
  } else {
    disp.drawRBox((u8g2_uint_t)x, (u8g2_uint_t)y, (u8g2_uint_t)w, (u8g2_uint_t)h, (u8g2_uint_t)safeR);
  }
}

void drawHeartShape(U8G2 &disp, int cx, int cy, float scale) {
  int r = max(3, (int)lroundf(7.5f * scale));
  int dx = max(3, (int)lroundf(7.0f * scale));
  int topY = max(r, cy - (int)lroundf(4.0f * scale));
  int triTopY = cy - (int)lroundf(1.5f * scale);
  int triHalfW = max(6, (int)lroundf(14.5f * scale));
  int botY = min(63, cy + (int)lroundf(15.0f * scale));

  disp.setDrawColor(1);
  disp.drawDisc(cx - dx, topY, r);
  disp.drawDisc(cx + dx, topY, r);
  disp.drawTriangle(cx - triHalfW, triTopY, cx + triHalfW, triTopY, cx, botY);
}

void drawOneEye(
    U8G2 &disp,
    int cx,
    int cy,
    int baseW,
    int baseH,
    EyeMood mood,
    bool isLeftEye,
    float blinkRatio,
    float pulse,
    unsigned long now) {
  if (mood == MOOD_CLOSED) {
    disp.setDrawColor(1);
    int lidW = baseW;
    safeDrawRBox(disp, cx - lidW / 2, cy - 1, lidW, 4, 1);
    return;
  }

  if (mood == MOOD_LOVE) {
    float heartScale = (baseW / 32.0f) * pulse;
    drawHeartShape(disp, cx, cy, heartScale);
    // Cute sparkling highlight inside the beating heart
    disp.setDrawColor(0);
    disp.drawDisc(cx - max(2, (int)lroundf(7.0f * heartScale)),
                  cy - max(2, (int)lroundf(5.0f * heartScale)),
                  max(1, (int)lroundf(2.0f * heartScale)));
    disp.setDrawColor(1);
    return;
  }

  // Wink: left eye stays open, right eye forms a cute happy arc
  bool drawHappyArc = (mood == MOOD_HAPPY) || (mood == MOOD_WINK && !isLeftEye);
  if (drawHappyArc) {
    int bounceY = (mood == MOOD_HAPPY) ? (int)lroundf(2.0f * sinf((float)now * 0.012f)) : 0;
    int hy = cy + bounceY;
    int arcW = baseW + 4;
    int arcH = max(20, (baseH * 3) / 4);
    int arcR = min(arcW / 3, (arcH - 2) / 2);

    disp.setDrawColor(1);
    safeDrawRBox(disp, cx - arcW / 2, hy - arcH / 2, arcW, arcH, arcR);
    disp.setDrawColor(0);
    safeDrawRBox(disp, cx - arcW / 2 - 2, hy - arcH / 2 + 10, arcW + 4, arcH, arcR);
    disp.setDrawColor(1);
    return;
  }

  // Surprised / Excited: extra wide & tall eyes with bright catchlight
  int drawW = (mood == MOOD_SURPRISED) ? (baseW + 4) : baseW;
  int drawHBase = (mood == MOOD_SURPRISED) ? (baseH + 8)
                : (mood == MOOD_ANGRY) ? max(18, (baseH * 3) / 4)
                : baseH;
  int curH = max(4, (int)lroundf((float)drawHBase * blinkRatio));
  int x0 = cx - drawW / 2;
  int y0 = cy - curH / 2;
  int radius = min(10, (min(drawW, curH) - 1) / 2);

  disp.setDrawColor(1);
  safeDrawRBox(disp, x0, y0, drawW, curH, radius);

  if (mood == MOOD_SURPRISED && curH > 16) {
    // Expressive dark pupil + tiny white sparkle catchlight
    int pupilR = max(4, drawW / 6);
    disp.setDrawColor(0);
    disp.drawDisc(cx, cy, pupilR);
    disp.setDrawColor(1);
    disp.drawDisc(cx - pupilR / 2, cy - pupilR / 2, max(1, pupilR / 3));
  } else if (mood == MOOD_SAD && curH > 12) {
    // Drooping outer eyelid + animated falling teardrop
    disp.setDrawColor(0);
    int cutH = (curH * 48) / 100;
    if (isLeftEye) {
      disp.drawTriangle(x0 - 1, y0 - 1, x0 + drawW + 1, y0 - 1, x0 - 1, y0 + cutH);
    } else {
      disp.drawTriangle(x0 - 1, y0 - 1, x0 + drawW + 1, y0 - 1, x0 + drawW + 1, y0 + cutH);
    }
    disp.setDrawColor(1);
    if (!isLeftEye) {
      int dropOffset = (int)((now / 55UL) % 14UL);
      int tearX = cx + drawW / 4;
      int tearY = y0 + curH + 1 + dropOffset;
      if (tearY < 62) {
        disp.drawDisc(tearX, tearY, 2);
      }
    }
  } else if (mood == MOOD_ANGRY && curH > 10) {
    // Sharp inner-slanted brow cut (\ /)
    disp.setDrawColor(0);
    int cutH = (curH * 52) / 100;
    if (isLeftEye) {
      disp.drawTriangle(x0 - 1, y0 - 1, x0 + drawW + 1, y0 - 1, x0 + drawW + 1, y0 + cutH);
    } else {
      disp.drawTriangle(x0 - 1, y0 - 1, x0 + drawW + 1, y0 - 1, x0 - 1, y0 + cutH);
    }
    disp.setDrawColor(1);
  }
}

void updateAndDrawEyes() {
  unsigned long now = millis();
  if (now - lastOledFrameMs < OLED_FRAME_MS) {
    return;
  }
  lastOledFrameMs = now;

  EyeMood mood = resolveCurrentMood(now);

  // Compute gaze target (keep tracking speaker left/right even while expressing a response mood!)
  if (mood == MOOD_CLOSED) {
    eyeTargetX = 0.0f;
    eyeTargetY = 0.0f;
  } else if (mood == MOOD_TRACKING || personLocked || (hasForcedMood && (now - lastActivityMs < IDLE_AFTER_COMMAND_MS))) {
    float angleFromCenter = desiredGazeDeg - SERVO_CENTER_DEG;
    float leadError = desiredGazeDeg - currentAngleDeg;
    float normGaze = (angleFromCenter / 42.0f) * 0.65f + (leadError / 16.0f) * 0.85f;
    normGaze = constrain(normGaze, -1.0f, 1.0f);
    if (EYE_INVERT_X) {
      normGaze = -normGaze;
    }
    float maxTravel = DUAL_OLED_MODE ? 24.0f : 14.0f;
    eyeTargetX = -normGaze * maxTravel;
    eyeTargetY = (mood == MOOD_SAD) ? 3.0f : 0.0f;
  } else if (mood == MOOD_SAD) {
    eyeTargetX = 0.0f;
    eyeTargetY = 4.0f;
  } else if (mood == MOOD_HAPPY || mood == MOOD_LOVE || mood == MOOD_WINK || mood == MOOD_SURPRISED) {
    eyeTargetX = 0.0f;
    eyeTargetY = -1.0f;
  } else {
    // MOOD_IDLE: playful occasional glances left/right/center while blinking
    if (now - lastIdleGlanceMs >= 1600) {
      lastIdleGlanceMs = now;
      long r = random(0, 5);
      float span = DUAL_OLED_MODE ? 18.0f : 11.0f;
      if (r == 0) {
        idleGlanceX = -span;
      } else if (r == 1) {
        idleGlanceX = span;
      } else {
        idleGlanceX = 0.0f;
      }
      idleGlanceY = (r == 3) ? -3.0f : 0.0f;
    }
    eyeTargetX = idleGlanceX;
    eyeTargetY = idleGlanceY;
  }

  // Fast saccade easing for human-like eye darting
  eyeOffsetX += (eyeTargetX - eyeOffsetX) * 0.45f;
  eyeOffsetY += (eyeTargetY - eyeOffsetY) * 0.35f;

  // Periodic natural blink when awake
  float blinkRatio = 1.0f;
  if (mood != MOOD_CLOSED && mood != MOOD_LOVE) {
    if (!isBlinking && now >= nextBlinkMs) {
      isBlinking = true;
      blinkStartMs = now;
    }
    if (isBlinking) {
      unsigned long elapsed = now - blinkStartMs;
      if (elapsed < BLINK_HALF_MS) {
        blinkRatio = 1.0f - (float)elapsed / (float)BLINK_HALF_MS;
      } else if (elapsed < BLINK_HALF_MS * 2) {
        blinkRatio = (float)(elapsed - BLINK_HALF_MS) / (float)BLINK_HALF_MS;
      } else {
        isBlinking = false;
        blinkRatio = 1.0f;
        nextBlinkMs = now + (unsigned long)random(2600, 4800);
      }
    }
  } else {
    isBlinking = false;
  }

  float pulse = 1.0f + 0.14f * sinf((float)now * 0.008f);
  int ox = (int)lroundf(eyeOffsetX);
  int oy = (int)lroundf(eyeOffsetY);

#if DUAL_OLED_MODE
  oledLeft.clearBuffer();
  drawOneEye(oledLeft, 64 + ox, 32 + oy, 56, 48, mood, true, blinkRatio, pulse, now);
  oledLeft.sendBuffer();

  oledRight.clearBuffer();
  drawOneEye(oledRight, 64 + ox, 32 + oy, 56, 48, mood, false, blinkRatio, pulse, now);
  oledRight.sendBuffer();
#else
  oledLeft.clearBuffer();
  drawOneEye(oledLeft, 36 + ox, 32 + oy, 32, 36, mood, true, blinkRatio, pulse, now);
  drawOneEye(oledLeft, 92 + ox, 32 + oy, 32, 36, mood, false, blinkRatio, pulse, now);
  oledLeft.sendBuffer();
#endif
}

void initOleds() {
  Wire.begin(OLED1_SDA_PIN, OLED1_SCL_PIN, 400000);
  Wire.setTimeOut(20);
  oledLeft.setI2CAddress(OLED1_ADDR * 2);
  oledLeft.begin();

#if DUAL_OLED_MODE
  Wire1.begin(OLED2_SDA_PIN, OLED2_SCL_PIN, 400000);
  Wire1.setTimeOut(20);
  oledRight.setI2CAddress(OLED2_ADDR * 2);
  oledRight.begin();
#endif

  // Show closed eyes immediately at boot before Wi-Fi connects
  updateAndDrawEyes();
}

// ---------------------------------------------------------------------------
// Wi-Fi, Auto-Discovery, TCP/UDP & Smooth Servo Loop
// ---------------------------------------------------------------------------
bool hasValidWifiIp() {
  IPAddress ip = WiFi.localIP();
  IPAddress gw = WiFi.gatewayIP();
  return WiFi.status() == WL_CONNECTED && ip[0] != 0 && ip[0] != 255 && gw[0] != 0 && gw[0] != 255;
}

bool waitWifiConnected(unsigned long timeoutMs) {
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  unsigned long startMs = millis();
  while (millis() - startMs < timeoutMs) {
    if (hasValidWifiIp()) {
      Serial.println();
      return true;
    }
    updateAndDrawEyes(); // Keep showing closed eyes while connecting
    delay(40);
  }
  Serial.println();
  return false;
}

void connectWifiAutoStaticIp() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);

  // Step 1: Join via DHCP (0.0.0.0 clears any static IP) to discover active hotspot subnet
  WiFi.disconnect(false);
  WiFi.config(IPAddress((uint32_t)0), IPAddress((uint32_t)0), IPAddress((uint32_t)0));
  Serial.printf("Connecting to WiFi \"%s\" (DHCP subnet check)...", WIFI_SSID);
  if (!waitWifiConnected(15000)) {
    Serial.println("Initial WiFi connection timed out; will keep retrying in loop().");
    return;
  }

  IPAddress dhcpIp = WiFi.localIP();
  IPAddress gw = WiFi.gatewayIP();
  IPAddress mask = WiFi.subnetMask();
  IPAddress dns = WiFi.dnsIP();
  if (dns[0] == 0 || dns[0] == 255) {
    dns = gw;
  }
  IPAddress fixedIp(dhcpIp[0], dhcpIp[1], dhcpIp[2], SERVO_STATIC_HOST_OCTET);

  // Step 2: Lock static host .202 on that active subnet
  if (dhcpIp != fixedIp) {
    Serial.printf("Locking static IP %s (gw %s)...\n",
                  fixedIp.toString().c_str(), gw.toString().c_str());
    WiFi.disconnect(false);
    delay(150);
    if (WiFi.config(fixedIp, gw, mask, dns, IPAddress(8, 8, 8, 8))) {
      if (!waitWifiConnected(8000)) {
        Serial.println("Static IP timeout; falling back to DHCP...");
        WiFi.disconnect(false);
        WiFi.config(IPAddress((uint32_t)0), IPAddress((uint32_t)0), IPAddress((uint32_t)0));
        waitWifiConnected(12000);
      }
    }
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("WiFi connected! Servo IP: ");
    Serial.println(WiFi.localIP());
    lastActivityMs = millis() - IDLE_AFTER_COMMAND_MS; // Start normal blinking eyes
  }
}

void sendServoBeacon(const IPAddress &target, uint16_t port) {
  if (WiFi.status() != WL_CONNECTED) {
    return;
  }
  discoveryUdp.beginPacket(target, port);
  discoveryUdp.printf("CLUNY_SERVO %s\n", WiFi.localIP().toString().c_str());
  discoveryUdp.endPacket();
}

void pollDiscoveryUdp() {
  int pktSize = discoveryUdp.parsePacket();
  while (pktSize > 0) {
    char buf[96];
    int len = discoveryUdp.read(buf, sizeof(buf) - 1);
    if (len > 0) {
      buf[len] = '\0';
      String msg(buf);
      msg.trim();
      if (msg.startsWith("DISCOVER_CLUNY")) {
        sendServoBeacon(discoveryUdp.remoteIP(), DISCOVERY_UDP_PORT);
      } else if (msg.startsWith("CLUNY_SERVER ")) {
        int sp1 = msg.indexOf(' ');
        int sp2 = msg.indexOf(' ', sp1 + 1);
        String ipStr = (sp2 > sp1) ? msg.substring(sp1 + 1, sp2) : msg.substring(sp1 + 1);
        IPAddress parsed;
        if (parsed.fromString(ipStr)) {
          discoveredLaptopIp = parsed;
          if (sp2 > sp1) {
            int p = msg.substring(sp2 + 1).toInt();
            if (p > 0 && p <= 65535) {
              discoveredLaptopPort = (uint16_t)p;
            }
          }
          hasLaptopServer = true;
        }
      }
    }
    pktSize = discoveryUdp.parsePacket();
  }

  unsigned long now = millis();
  if (now - lastBeaconMs >= 2000) {
    lastBeaconMs = now;
    IPAddress bcast = WiFi.localIP();
    bcast[3] = 255;
    sendServoBeacon(bcast, DISCOVERY_UDP_PORT);
  }
}

void maintainLaptopConnection() {
  if (WiFi.status() != WL_CONNECTED || !hasLaptopServer) {
    return;
  }

  if (!laptopClient.connected()) {
    unsigned long now = millis();
    if (now - lastLaptopRetryMs >= 2500) {
      lastLaptopRetryMs = now;
      if (laptopClient.connect(discoveredLaptopIp, discoveredLaptopPort, 250)) {
        laptopClient.setNoDelay(true);
        laptopClient.printf("HELLO ESP32_SERVO %s %.1f\n",
                            WiFi.localIP().toString().c_str(),
                            currentAngleDeg);
        Serial.printf("Connected to laptop server %s:%u\n",
                      discoveredLaptopIp.toString().c_str(), discoveredLaptopPort);
      }
    }
    return;
  }

  while (laptopClient.available() > 0) {
    char c = (char)laptopClient.read();
    if (c == '\n' || c == '\r') {
      if (tcpRxBuffer.length() > 0) {
        handleCommandString(tcpRxBuffer);
        tcpRxBuffer = "";
      }
    } else if (tcpRxBuffer.length() < 64) {
      tcpRxBuffer += c;
    }
  }
}

void pollUdpCommands() {
  int packetSize = udpServer.parsePacket();
  while (packetSize > 0) {
    if (!hasLaptopServer) {
      discoveredLaptopIp = udpServer.remoteIP();
      hasLaptopServer = true;
    }
    char buf[96];
    int len = udpServer.read(buf, sizeof(buf) - 1);
    if (len > 0) {
      buf[len] = '\0';
      handleCommandString(String(buf));
    }
    packetSize = udpServer.parsePacket();
  }
}

void updateSmoothServo() {
  unsigned long now = millis();
  if (now >= headReleaseAtMs) {
    targetAngleDeg = desiredGazeDeg;
  }

  if (now - lastSmoothTickMs < SMOOTH_TICK_MS) {
    return;
  }
  lastSmoothTickMs = now;

  float diff = targetAngleDeg - currentAngleDeg;
  if (fabsf(diff) < 0.25f) {
    currentAngleDeg = targetAngleDeg;
  } else {
    float step = diff * SMOOTH_ALPHA;
    if (step > MAX_STEP_PER_TICK_DEG) {
      step = MAX_STEP_PER_TICK_DEG;
    } else if (step < -MAX_STEP_PER_TICK_DEG) {
      step = -MAX_STEP_PER_TICK_DEG;
    }
    currentAngleDeg += step;
  }

  if (fabsf(currentAngleDeg - lastWrittenDeg) >= 0.1f) {
    writeServoAngleFloat(currentAngleDeg);
  }
}

void setup() {
  Serial.begin(115200);
  delay(250);
  Serial.println("\n=== ESP32 Neck Servo + OLED Eyes ===");
  randomSeed((uint32_t)esp_random());

#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(SERVO_PIN, SERVO_FREQ_HZ, SERVO_PWM_RES_BITS);
#else
  ledcSetup(SERVO_LEDC_CHANNEL, SERVO_FREQ_HZ, SERVO_PWM_RES_BITS);
  ledcAttachPin(SERVO_PIN, SERVO_LEDC_CHANNEL);
#endif

  writeServoAngleFloat(SERVO_CENTER_DEG);
  Serial.printf("Servo centered at %.1f deg on GPIO %u\n", SERVO_CENTER_DEG, SERVO_PIN);

  initOleds();
  Serial.printf("OLED1 (Left Eye)  -> SDA=%d SCL=%d addr=0x%02X\n",
                OLED1_SDA_PIN, OLED1_SCL_PIN, OLED1_ADDR);
#if DUAL_OLED_MODE
  Serial.printf("OLED2 (Right Eye) -> SDA=%d SCL=%d addr=0x%02X\n",
                OLED2_SDA_PIN, OLED2_SCL_PIN, OLED2_ADDR);
#endif

  connectWifiAutoStaticIp();

  if (MDNS.begin("esp32-servo")) {
    Serial.println("mDNS ready: http://esp32-servo.local");
  }

  udpServer.begin(SERVO_UDP_PORT);
  discoveryUdp.begin(DISCOVERY_UDP_PORT);
  setupHttpEndpoints();
  Serial.printf("UDP listening on %u (discovery %u) | HTTP listening on 80\n",
                SERVO_UDP_PORT, DISCOVERY_UDP_PORT);
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    unsigned long now = millis();
    if (now - lastWifiRetryMs >= 5000) {
      lastWifiRetryMs = now;
      Serial.println("WiFi disconnected, reconnecting...");
      connectWifiAutoStaticIp();
    }
  } else {
    httpServer.handleClient();
    pollUdpCommands();
    pollDiscoveryUdp();
    maintainLaptopConnection();
  }

  updateSmoothServo();
  updateAndDrawEyes();
  delay(1);
}
