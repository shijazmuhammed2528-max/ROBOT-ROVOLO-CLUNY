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
// OLED Display Configuration (1.3-inch I2C 128x64: SDA=GPIO21, SCL=GPIO22)
// ---------------------------------------------------------------------------
// Set to 1 for 1.3" SH1106 OLED (most common), or 0 for SSD1306
#define OLED_DRIVER_SH1106 1
// Set to 0 for 1 OLED showing both eyes; set to 1 when you add a 2nd OLED (0x3D)
#define DUAL_OLED_MODE 0
// Set to 1 if eye left/right direction looks mirrored relative to servo turn
#define EYE_INVERT_X 0

constexpr int OLED_SDA_PIN = 21;
constexpr int OLED_SCL_PIN = 22;
constexpr uint8_t OLED_ADDR_LEFT = 0x3C;
constexpr uint8_t OLED_ADDR_RIGHT = 0x3D;

#if OLED_DRIVER_SH1106
using OledDisplay = U8G2_SH1106_128X64_NONAME_F_HW_I2C;
#else
using OledDisplay = U8G2_SSD1306_128X64_NONAME_F_HW_I2C;
#endif

OledDisplay oledLeft(U8G2_R0, U8X8_PIN_NONE);
#if DUAL_OLED_MODE
OledDisplay oledRight(U8G2_R0, U8X8_PIN_NONE);
#endif

// ---------------------------------------------------------------------------
// Wi-Fi & Static IP Configuration (match your Wi-Fi / hotspot subnet)
// ---------------------------------------------------------------------------
const char *WIFI_SSID = "Asus H";
const char *WIFI_PASS = "12345678";

const IPAddress SERVO_STATIC_IP(192, 168, 111, 202);
const IPAddress WIFI_GATEWAY(192, 168, 111, 53);
const IPAddress WIFI_SUBNET(255, 255, 255, 0);
const IPAddress WIFI_DNS1(192, 168, 111, 53);
const IPAddress WIFI_DNS2(8, 8, 8, 8);

// Laptop server (ESP32 servo connects here AND also accepts UDP/HTTP at its static IP)
const char *LAPTOP_SERVER_IP = "192.168.111.111";
const uint16_t LAPTOP_SERVER_PORT = 8766;
const uint16_t SERVO_UDP_PORT = 4210;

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
void drawHeartShape(U8G2 &disp, int cx, int cy, float scale) {
  int r = max(3, (int)lroundf(7.5f * scale));
  int dx = max(3, (int)lroundf(7.0f * scale));
  int topY = cy - (int)lroundf(4.0f * scale);
  int triTopY = cy - (int)lroundf(1.5f * scale);
  int triHalfW = max(6, (int)lroundf(14.5f * scale));
  int botY = cy + (int)lroundf(15.0f * scale);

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
    disp.drawRBox(cx - lidW / 2, cy - 1, lidW, 4, 2);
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
    disp.setDrawColor(1);
    int arcW = baseW + 6;
    int arcH = max(16, (baseH * 3) / 4);
    disp.drawRBox(cx - arcW / 2, hy - arcH / 2, arcW, arcH, arcW / 3);
    disp.setDrawColor(0);
    disp.drawRBox(cx - arcW / 2 - 2, hy - arcH / 2 + 8, arcW + 4, arcH, arcW / 3);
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
  int radius = min(10, min(drawW / 2, curH / 2));

  disp.setDrawColor(1);
  disp.drawRBox(x0, y0, drawW, curH, radius);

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
  Wire.begin(OLED_SDA_PIN, OLED_SCL_PIN);
  Wire.setClock(400000);

  oledLeft.setI2CAddress(OLED_ADDR_LEFT * 2);
  oledLeft.begin();
#if DUAL_OLED_MODE
  oledRight.setI2CAddress(OLED_ADDR_RIGHT * 2);
  oledRight.begin();
#endif

  // Show closed eyes immediately at boot before Wi-Fi connects
  updateAndDrawEyes();
}

// ---------------------------------------------------------------------------
// Wi-Fi, TCP/UDP & Smooth Servo Loop
// ---------------------------------------------------------------------------
void connectWifiWithStaticIp() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  if (!WiFi.config(SERVO_STATIC_IP, WIFI_GATEWAY, WIFI_SUBNET, WIFI_DNS1, WIFI_DNS2)) {
    Serial.println("WARNING: Failed to configure static IP!");
  }
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  Serial.printf("Connecting to WiFi \"%s\"", WIFI_SSID);
  unsigned long startMs = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - startMs < 20000) {
    updateAndDrawEyes(); // Keep showing closed eyes while connecting
    delay(40);
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("WiFi connected! Static IP: ");
    Serial.println(WiFi.localIP());
    lastActivityMs = millis() - IDLE_AFTER_COMMAND_MS; // Start blinking & idle animations
  } else {
    Serial.println("Initial WiFi connection timed out; will keep retrying in loop().");
  }
}

void maintainLaptopConnection() {
  if (WiFi.status() != WL_CONNECTED) {
    return;
  }

  if (!laptopClient.connected()) {
    unsigned long now = millis();
    if (now - lastLaptopRetryMs >= 2500) {
      lastLaptopRetryMs = now;
      if (laptopClient.connect(LAPTOP_SERVER_IP, LAPTOP_SERVER_PORT, 250)) {
        laptopClient.setNoDelay(true);
        laptopClient.printf("HELLO ESP32_SERVO %s %.1f\n",
                            WiFi.localIP().toString().c_str(),
                            currentAngleDeg);
        Serial.printf("Connected to laptop server %s:%u\n",
                      LAPTOP_SERVER_IP, LAPTOP_SERVER_PORT);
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
  Serial.printf("OLED initialized on SDA=%d SCL=%d (SH1106=%d, DUAL=%d)\n",
                OLED_SDA_PIN, OLED_SCL_PIN, OLED_DRIVER_SH1106, DUAL_OLED_MODE);

  connectWifiWithStaticIp();

  if (MDNS.begin("esp32-servo")) {
    Serial.println("mDNS ready: http://esp32-servo.local");
  }

  udpServer.begin(SERVO_UDP_PORT);
  setupHttpEndpoints();
  Serial.printf("UDP listening on %u | HTTP listening on 80\n", SERVO_UDP_PORT);
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    unsigned long now = millis();
    if (now - lastWifiRetryMs >= 5000) {
      lastWifiRetryMs = now;
      Serial.println("WiFi disconnected, reconnecting with static IP...");
      WiFi.disconnect();
      WiFi.config(SERVO_STATIC_IP, WIFI_GATEWAY, WIFI_SUBNET, WIFI_DNS1, WIFI_DNS2);
      WiFi.begin(WIFI_SSID, WIFI_PASS);
    }
  } else {
    httpServer.handleClient();
    pollUdpCommands();
    maintainLaptopConnection();
  }

  updateSmoothServo();
  updateAndDrawEyes();
  delay(1);
}
