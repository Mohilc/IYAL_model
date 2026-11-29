#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>

// Multi-node offline MQTT receiver (connects to local Mosquitto broker on laptop/Pi)
const char* WIFI_SSID = "YOUR_LOCAL_SSID";
const char* WIFI_PASS = "YOUR_LOCAL_PASSWORD";
const char* MQTT_BROKER = "192.168.1.10";
const int MQTT_PORT = 1883;
const char* NODE_ID = "room1";
const char* SHARED_TOKEN = "change-me-local-secret";

const int FAN_PIN = 26;
const int LED_PIN = 2;
const int RELAY_PIN = 27;

WiFiClient wifiClient;
PubSubClient mqtt(wifiClient);

String topicCmd = String("edge/") + NODE_ID + "/cmd";
String topicRes = String("edge/") + NODE_ID + "/res";
String topicStatus = String("edge/") + NODE_ID + "/status";

void publishJson(const char* payload) {
  mqtt.publish(topicRes.c_str(), payload, false);
}

void onMqttMessage(char* topic, byte* payload, unsigned int length) {
  StaticJsonDocument<384> doc;
  if (deserializeJson(doc, payload, length)) {
    publishJson("{\"error\":\"invalid_json\"}");
    return;
  }

  String token = doc["token"] | "";
  if (token != SHARED_TOKEN) {
    publishJson("{\"error\":\"unauthorized\"}");
    return;
  }

  String tool = doc["tool"] | "";
  if (tool == "esp32_read") {
    String sensor = doc["args"]["sensor"] | "";
    if (sensor == "temp") {
      float tempC = 28.5; // Hook DHT22/BME280 read here
      String out = "{\"node\":\"" + String(NODE_ID) + "\",\"target\":\"temp\",\"value\":" + String(tempC, 2) + ",\"unit\":\"C\"}";
      publishJson(out.c_str());
      return;
    }
    publishJson("{\"error\":\"sensor_not_allowed\"}");
    return;
  }

  if (tool == "esp32_write") {
    String dev = doc["args"]["pin_or_device"] | "";
    int val = doc["args"]["value"] | 0;
    if (dev == "fan") {
      digitalWrite(FAN_PIN, val ? HIGH : LOW);
      publishJson("{\"status\":\"ok\",\"target\":\"fan\"}");
      return;
    }
    if (dev == "led") {
      digitalWrite(LED_PIN, val ? HIGH : LOW);
      publishJson("{\"status\":\"ok\",\"target\":\"led\"}");
      return;
    }
    if (dev == "relay") {
      digitalWrite(RELAY_PIN, val ? HIGH : LOW);
      publishJson("{\"status\":\"ok\",\"target\":\"relay\"}");
      return;
    }
    publishJson("{\"error\":\"device_not_allowed\"}");
    return;
  }

  publishJson("{\"error\":\"unknown_tool\"}");
}

void ensureMqtt() {
  while (!mqtt.connected()) {
    String clientId = String("esp32-") + NODE_ID;
    if (mqtt.connect(clientId.c_str(), nullptr, nullptr, topicStatus.c_str(), 1, true, "offline")) {
      mqtt.publish(topicStatus.c_str(), "online", true);
      mqtt.subscribe(topicCmd.c_str(), 1);
    } else {
      delay(1500);
    }
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(FAN_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  pinMode(RELAY_PIN, OUTPUT);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) delay(250);

  mqtt.setServer(MQTT_BROKER, MQTT_PORT);
  mqtt.setCallback(onMqttMessage);
}

void loop() {
  if (!mqtt.connected()) ensureMqtt();
  mqtt.loop();
}
