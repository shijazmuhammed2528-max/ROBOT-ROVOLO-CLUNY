#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <ctype.h>
#include <math.h>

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
// MG995 Neck Servo Configuration (180-degree servo)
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

// Smooth human-like neck movement tuning
constexpr uint32_t SMOOTH_TICK_MS = 15;
constexpr float SMOOTH_ALPHA = 0.24f;        // Exponential easing factor per tick
constexpr float MAX_STEP_PER_TICK_DEG = 2.4f; // ~160 deg/s max turn speed

#if !defined(ESP_ARDUINO_VERSION_MAJOR) || ESP_ARDUINO_VERSION_MAJOR < 3
constexpr uint8_t SERVO_LEDC_CHANNEL = 0;
#endif

WebServer httpServer(80);
WiFiUDP udpServer;
WiFiClient laptopClient;

static float currentAngleDeg = SERVO_CENTER_DEG;
static float targetAngleDeg = SERVO_CENTER_DEG;
static float lastWrittenDeg = -999.0f;
static bool personLocked = false;
static unsigned long lastSmoothTickMs = 0;
static unsigned long lastLaptopRetryMs = 0;
static unsigned long lastWifiRetryMs = 0;
static String tcpRxBuffer;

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
  targetAngleDeg = constrain(angleDeg, SERVO_MIN_DEG, SERVO_MAX_DEG);
}

void handleCommandString(const String &rawCmd) {
  String cmd = rawCmd;
  cmd.trim();
  if (cmd.length() == 0) {
    return;
  }

  if (cmd.equalsIgnoreCase("CENTER")) {
    personLocked = false;
    setTargetAngle(SERVO_CENTER_DEG);
    return;
  }
  if (cmd.equalsIgnoreCase("LOCK:1")) {
    personLocked = true;
    return;
  }
  if (cmd.equalsIgnoreCase("LOCK:0")) {
    personLocked = false;
    return;
  }
  if (cmd.equalsIgnoreCase("PING")) {
    if (laptopClient.connected()) {
      laptopClient.printf("PONG %.1f\n", currentAngleDeg);
    }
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

void sendStatusJson() {
  char json[224];
  snprintf(json, sizeof(json),
           "{\"ip\":\"%s\",\"current\":%.1f,\"target\":%.1f,\"locked\":%s,\"laptop_connected\":%s}",
           WiFi.localIP().toString().c_str(),
           currentAngleDeg,
           targetAngleDeg,
           personLocked ? "true" : "false",
           laptopClient.connected() ? "true" : "false");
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
    float deg = httpServer.arg("deg").toFloat();
    setTargetAngle(deg);
    sendStatusJson();
  });

  httpServer.on("/center", HTTP_GET, []() {
    personLocked = false;
    setTargetAngle(SERVO_CENTER_DEG);
    sendStatusJson();
  });

  httpServer.begin();
}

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
    delay(400);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("WiFi connected! Static IP: ");
    Serial.println(WiFi.localIP());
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
      if (laptopClient.connect(LAPTOP_SERVER_IP, LAPTOP_SERVER_PORT, 350)) {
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
  delay(300);
  Serial.println("\n=== ESP32 Neck Servo Controller ===");

#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(SERVO_PIN, SERVO_FREQ_HZ, SERVO_PWM_RES_BITS);
#else
  ledcSetup(SERVO_LEDC_CHANNEL, SERVO_FREQ_HZ, SERVO_PWM_RES_BITS);
  ledcAttachPin(SERVO_PIN, SERVO_LEDC_CHANNEL);
#endif

  writeServoAngleFloat(SERVO_CENTER_DEG);
  Serial.printf("Servo centered at %.1f deg on GPIO %u\n", SERVO_CENTER_DEG, SERVO_PIN);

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
  delay(1);
}
