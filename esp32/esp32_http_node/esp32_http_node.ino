#include <WiFi.h>
#include <WebServer.h>
#include <ArduinoJson.h>

// Local Wi-Fi & shared secret token (never expose this endpoint to the public internet)
const char* WIFI_SSID = "YOUR_LOCAL_SSID";
const char* WIFI_PASS = "YOUR_LOCAL_PASSWORD";
const char* SHARED_TOKEN = "change-me-local-secret";

// Hardware pin allow-list
const int FAN_PIN = 26;
const int LED_PIN = 2;
const int RELAY_PIN = 27;
const int SERVO_PWM_PIN = 14;
const int TEMP_ADC_PIN = 34;

WebServer server(80);

bool checkAuth() {
  if (!server.hasHeader("X-Edge-Token")) return false;
  String token = server.header("X-Edge-Token");
  if (token.length() != strlen(SHARED_TOKEN)) return false;
  uint8_t diff = 0;
  for (size_t i = 0; i < token.length(); i++) {
    diff |= (uint8_t)token[i] ^ (uint8_t)SHARED_TOKEN[i];
  }
  return diff == 0;
}

float readTemperatureC() {
  // Replace with DHT22/BME280 read; ADC thermistor fallback shown here
  int raw = analogRead(TEMP_ADC_PIN);
  if (raw <= 0) return 25.0;
  return 20.0 + (raw / 4095.0) * 20.0;
}

void handleCmd() {
  if (!checkAuth()) {
    server.send(401, "application/json", "{\"error\":\"unauthorized\"}");
    return;
  }

  StaticJsonDocument<384> doc;
  DeserializationError err = deserializeJson(doc, server.arg("plain"));
  if (err) {
    server.send(400, "application/json", "{\"error\":\"invalid_json\"}");
    return;
  }

  String tool = doc["tool"] | "";
  if (tool == "esp32_read") {
    String sensor = doc["args"]["sensor"] | "";
    if (sensor == "temp") {
      float t = readTemperatureC();
      server.send(200, "application/json", "{\"result\":" + String(t, 2) + ",\"unit\":\"C\"}");
      return;
    }
    if (sensor == "light") {
      int lum = analogRead(TEMP_ADC_PIN);
      server.send(200, "application/json", "{\"result\":" + String(lum) + ",\"unit\":\"raw\"}");
      return;
    }
    server.send(403, "application/json", "{\"error\":\"sensor_not_allowed\"}");
    return;
  }

  if (tool == "esp32_write") {
    String dev = doc["args"]["pin_or_device"] | "";
    int val = doc["args"]["value"] | 0;
    if (dev == "fan") {
      digitalWrite(FAN_PIN, val ? HIGH : LOW);
      server.send(200, "application/json", "{\"status\":\"ok\",\"device\":\"fan\"}");
      return;
    }
    if (dev == "led") {
      digitalWrite(LED_PIN, val ? HIGH : LOW);
      server.send(200, "application/json", "{\"status\":\"ok\",\"device\":\"led\"}");
      return;
    }
    if (dev == "relay") {
      digitalWrite(RELAY_PIN, val ? HIGH : LOW);
      server.send(200, "application/json", "{\"status\":\"ok\",\"device\":\"relay\"}");
      return;
    }
    server.send(403, "application/json", "{\"error\":\"device_not_allowed\"}");
    return;
  }

  server.send(400, "application/json", "{\"error\":\"unknown_tool\"}");
}

void setup() {
  Serial.begin(115200);
  pinMode(FAN_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  pinMode(RELAY_PIN, OUTPUT);
  digitalWrite(FAN_PIN, LOW);
  digitalWrite(LED_PIN, LOW);
  digitalWrite(RELAY_PIN, LOW);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) delay(250);

  const char* headerKeys[] = {"X-Edge-Token"};
  server.collectHeaders(headerKeys, 1);
  server.on("/cmd", HTTP_POST, handleCmd);
  server.on("/health", HTTP_GET, []() { server.send(200, "application/json", "{\"status\":\"ready\"}"); });
  server.begin();
  Serial.println("ESP32 HTTP Edge Node ready at: " + WiFi.localIP().toString());
}

void loop() {
  server.handleClient();
}
