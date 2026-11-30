/*
 * Trust-Aware Self-Healing Graph Neural Traffic Control
 * ESP32 Edge Traffic Controller Firmware - Ultra-Responsive Fallback Edition
 *
 * Microsecond Actuation Mapping:
 *   'G' -> GREEN LED (GPIO 27)
 *   'Y' -> YELLOW LED (GPIO 26)
 *   'R' -> RED LED (GPIO 25)
 */

#include <WiFi.h>
#include <WiFiUdp.h>

// ============================================================
// 1. Hardware Pin Definitions
// ============================================================
#define PIN_LED_RED       25
#define PIN_LED_YELLOW    26
#define PIN_LED_GREEN     27

#define PIN_TRIG          33
#define PIN_ECHO          32
#define PIN_IR            35

// ============================================================
// 2. Network Configuration (Optional UDP Telemetry / Wi-Fi)
// ============================================================
// Primary deterministic link is USB Serial (115200 baud).
// For Wi-Fi telemetry, create "secrets.h" from "secrets.h.example".
#if __has_include("secrets.h")
  #include "secrets.h"
#else
  #define WIFI_SSID     "YOUR_WIFI_SSID"
  #define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"
  #define LAPTOP_IP     192, 168, 1, 100
#endif

const char* ssid = WIFI_SSID;
const char* password = WIFI_PASSWORD;

WiFiUDP udp;
const unsigned int localUdpPort = 4210;
const unsigned int laptopUdpPort = 4211;
IPAddress laptopIP(LAPTOP_IP);

// ============================================================
// 3. Timing Constants
// ============================================================
const unsigned long COMMAND_TIMEOUT_MS = 1000; // 1.0s fast watchdog trip on blackout
const unsigned long MIN_GREEN_MS       = 3000; // 3.0s minimum green dwell time
const unsigned long SENSOR_INTERVAL_MS = 150;  // High rate sensor telemetry (6.6 Hz)

enum ControlMode { MODE_CENTRAL_GAT = 0, MODE_EDGE_FALLBACK = 1 };
enum SignalState { STATE_RED, STATE_YELLOW, STATE_GREEN };

ControlMode currentMode = MODE_EDGE_FALLBACK;
SignalState currentSignal = STATE_RED;

unsigned long lastCommandTime = 0;
unsigned long lastSensorReadTime = 0;
unsigned long stateChangeTime = 0;
int currentPhase = 2; // 0: Green, 1: Yellow, 2: Red

float distanceCm = 999.0;
bool irDetected = false;
int localPressure = 0;

// ============================================================
// 4. Actuation (Direct Speed, <1 Microsecond)
// ============================================================
inline void setLeds(bool red, bool yellow, bool green) {
  digitalWrite(PIN_LED_RED, red ? HIGH : LOW);
  digitalWrite(PIN_LED_YELLOW, yellow ? HIGH : LOW);
  digitalWrite(PIN_LED_GREEN, green ? HIGH : LOW);
}

void setPhase(int phase) {
  if (phase == 0) {
    setLeds(false, false, true);
    currentSignal = STATE_GREEN;
    currentPhase = 0;
  } else if (phase == 1) {
    setLeds(false, true, false);
    currentSignal = STATE_YELLOW;
    currentPhase = 1;
  } else {
    setLeds(true, false, false);
    currentSignal = STATE_RED;
    currentPhase = 2;
  }
}

// ============================================================
// 5. Ultrasonic Sensor Precision Read
// ============================================================
float readUltrasonicDistance() {
  digitalWrite(PIN_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(PIN_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(PIN_TRIG, LOW);

  // 12ms timeout max (~2m) avoids loop blocking
  long duration = pulseIn(PIN_ECHO, HIGH, 12000);
  if (duration == 0) return 999.0;
  return duration * 0.0343 / 2.0;
}

void updateSensors() {
  distanceCm = readUltrasonicDistance();
  irDetected = (digitalRead(PIN_IR) == LOW);

  // Clean, physical ultrasonic trigger (hand between 2cm and 22cm)
  bool handDetected = (distanceCm > 1.5 && distanceCm < 22.0);

  if (handDetected) {
    localPressure = 3; // High queue demand from hand
  } else {
    localPressure = 0; // Clear approach
  }
}

void processCommandString(const char* cmdStr) {
  if (strncmp(cmdStr, "CMD", 3) == 0) {
    int phase = 0;
    float trust = 0.0;
    if (sscanf(cmdStr, "CMD,%d,%f", &phase, &trust) >= 2 && trust >= 0.65) {
      currentMode = MODE_CENTRAL_GAT;
      lastCommandTime = millis();
      setPhase(phase);
    }
  } else if (strncmp(cmdStr, "TEST", 4) == 0) {
    if (strstr(cmdStr, "RED")) setPhase(2);
    else if (strstr(cmdStr, "YELLOW")) setPhase(1);
    else if (strstr(cmdStr, "GREEN")) setPhase(0);
  }
}

// ============================================================
// 6. Setup
// ============================================================
void setup() {
  Serial.begin(115200);
  Serial.setTimeout(2);

  pinMode(PIN_LED_RED, OUTPUT);
  pinMode(PIN_LED_YELLOW, OUTPUT);
  pinMode(PIN_LED_GREEN, OUTPUT);

  pinMode(PIN_TRIG, OUTPUT);
  pinMode(PIN_ECHO, INPUT);
  pinMode(PIN_IR, INPUT);

  // Startup Quick Test
  setLeds(true, false, false); delay(250);
  setLeds(false, true, false); delay(250);
  setLeds(false, false, true); delay(250);
  setPhase(2); // Initial safe Red idle
  stateChangeTime = millis();

  // Non-blocking Wi-Fi probe (Max 1.8s)
  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid, password);
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 6) {
    delay(300);
    attempts++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    udp.begin(localUdpPort);
  }
  Serial.println("[READY] ESP32 Traffic Node Active.\n");
}

// ============================================================
// 7. Main Loop (Instant Hand-Triggered Fallback)
// ============================================================
void loop() {
  unsigned long now = millis();

  // 1. Process 1-Byte Central Commands over USB Serial
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 'G') {
      setPhase(0);
      currentMode = MODE_CENTRAL_GAT;
      lastCommandTime = now;
    } else if (c == 'Y') {
      setPhase(1);
      currentMode = MODE_CENTRAL_GAT;
      lastCommandTime = now;
    } else if (c == 'R') {
      setPhase(2);
      currentMode = MODE_CENTRAL_GAT;
      lastCommandTime = now;
    } else if (c == 'C') {
      String line = "C" + Serial.readStringUntil('\n');
      processCommandString(line.c_str());
    } else if (c == 'T') {
      String line = "T" + Serial.readStringUntil('\n');
      processCommandString(line.c_str());
    }
  }

  // 2. Incoming UDP Commands
  if (WiFi.status() == WL_CONNECTED) {
    int packetSize = udp.parsePacket();
    if (packetSize) {
      char packetBuffer[64];
      int len = udp.read(packetBuffer, 63);
      if (len > 0) {
        packetBuffer[len] = 0;
        processCommandString(packetBuffer);
      }
    }
  }

  // 3. Watchdog: Transition to Edge Fallback on silence (>1.0s)
  if (currentMode == MODE_CENTRAL_GAT && (now - lastCommandTime > COMMAND_TIMEOUT_MS)) {
    currentMode = MODE_EDGE_FALLBACK;
    // Enter safe holding state on communication drop
    if (currentSignal == STATE_GREEN) {
      setPhase(1); // Yellow clearance
      delay(700);
      setPhase(2); // Settle in safe RED
      stateChangeTime = millis();
    }
  }

  // 4. Edge Fallback Mode (Autonomous Local Sensor Max-Pressure)
  if (currentMode == MODE_EDGE_FALLBACK) {
    if (localPressure >= 2) {
      // Hand detected! Turn Green immediately without delay
      if (currentSignal != STATE_GREEN) {
        setPhase(0); // GREEN ON (GPIO 27)
        stateChangeTime = now;
      }
    } else {
      // No hand detected: hold safe RED
      if (currentSignal == STATE_GREEN && (now - stateChangeTime >= MIN_GREEN_MS)) {
        // Minimum green expired and lane clear -> transition back to RED
        setPhase(1); // Yellow clearance
        delay(700);
        setPhase(2); // RED ON (GPIO 25)
        stateChangeTime = millis();
      } else if (currentSignal != STATE_GREEN && currentSignal != STATE_RED) {
        setPhase(2); // Settle in safe RED
      }
    }
  }

  // 5. Periodic Sensor Telemetry (6.6 Hz)
  if (now - lastSensorReadTime >= SENSOR_INTERVAL_MS) {
    updateSensors();
    lastSensorReadTime = now;

    char teleBuffer[64];
    snprintf(teleBuffer, sizeof(teleBuffer), "TELEM,%.1f,%d,%d,%d,%d",
             distanceCm, irDetected ? 1 : 0, localPressure, currentMode, currentPhase);
    Serial.println(teleBuffer);

    if (WiFi.status() == WL_CONNECTED) {
      udp.beginPacket(laptopIP, laptopUdpPort);
      udp.write((const uint8_t*)teleBuffer, strlen(teleBuffer));
      udp.endPacket();
    }
  }
}
