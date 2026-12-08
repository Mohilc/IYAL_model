//! Multi-node ESP32 bridge (Virtual Sim + Local LAN HTTP) with safety bounds & confirmation gates.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

#[cfg(feature = "esp32-http")]
use crate::http::{http_post_json, is_local_lan_host, parse_http_url};
use crate::json::{json_obj, parse_json, JsonValue};

#[derive(Debug, Clone)]
pub struct Esp32NodeConfig {
    pub node_id: String,
    pub transport: String, // "sim" | "http"
    pub endpoint: String,
    pub shared_token: String,
}

const ALLOWED_SENSORS: &[&str] = &["temp", "humidity", "light", "motion", "battery"];
const ALLOWED_DEVICES: &[&str] = &["fan", "led", "relay", "servo", "display", "heater", "motor", "lock", "pump"];
const CONFIRM_TARGETS: &[&str] = &["relay", "mains", "heater", "motor", "lock", "door", "pump", "oven", "stove"];

pub type ConfirmationFn = dyn FnMut(&str, &JsonValue, &str) -> bool;
pub type TokenFn = dyn FnMut(&str);
pub type StepFn = dyn FnMut(usize, &str, &JsonValue, &JsonValue);

pub struct Esp32Bridge {
    pub lan_only: bool,
    pub nodes: BTreeMap<String, Esp32NodeConfig>,
    pub sim_sensors: HashMap<String, HashMap<String, f64>>,
    pub sim_devices: HashMap<String, HashMap<String, i64>>,
}

impl Esp32Bridge {
    pub fn new(lan_only: bool) -> Self {
        let mut nodes = BTreeMap::new();
        nodes.insert(
            "room1".into(),
            Esp32NodeConfig {
                node_id: "room1".into(),
                transport: "sim".into(),
                endpoint: "http://192.168.1.50".into(),
                shared_token: "change-me-local-secret".into(),
            },
        );
        let mut sim_sensors = HashMap::new();
        let mut r1_s = HashMap::new();
        r1_s.insert("temp".into(), 32.4);
        r1_s.insert("humidity".into(), 54.0);
        r1_s.insert("light".into(), 410.0);
        r1_s.insert("motion".into(), 0.0);
        r1_s.insert("battery".into(), 96.0);
        sim_sensors.insert("room1".into(), r1_s);

        let mut sim_devices = HashMap::new();
        let mut r1_d = HashMap::new();
        r1_d.insert("fan".into(), 0);
        r1_d.insert("led".into(), 0);
        r1_d.insert("relay".into(), 0);
        r1_d.insert("servo".into(), 0);
        r1_d.insert("heater".into(), 0);
        r1_d.insert("lock".into(), 1);
        sim_devices.insert("room1".into(), r1_d);

        Self { lan_only, nodes, sim_sensors, sim_devices }
    }

    pub fn load_nodes_file(&mut self, path: &Path) {
        let Ok(raw) = std::fs::read_to_string(path) else { return };
        let Ok(v) = parse_json(&raw) else { return };
        if let Some(arr) = v.get("nodes").and_then(|x| x.as_array()) {
            for item in arr {
                if let Some(id) = item.get("node_id").and_then(|x| x.as_str()) {
                    let transport = item.get("transport").and_then(|x| x.as_str()).unwrap_or("http").to_string();
                    let endpoint = item.get("endpoint").and_then(|x| x.as_str()).unwrap_or("http://192.168.1.50").to_string();
                    let token = item.get("shared_token").and_then(|x| x.as_str()).unwrap_or("change-me-local-secret").to_string();
                    self.register_node(Esp32NodeConfig {
                        node_id: id.to_string(),
                        transport,
                        endpoint,
                        shared_token: token,
                    });
                }
            }
        }
    }

    pub fn register_node(&mut self, cfg: Esp32NodeConfig) {
        let id = cfg.node_id.clone();
        if cfg.transport == "sim" && !self.sim_sensors.contains_key(&id) {
            let mut s = HashMap::new();
            s.insert("temp".into(), 24.5);
            s.insert("humidity".into(), 48.0);
            s.insert("battery".into(), 100.0);
            self.sim_sensors.insert(id.clone(), s);
            self.sim_devices.entry(id.clone()).or_default();
        }
        self.nodes.insert(id, cfg);
    }

    pub fn list_nodes(&self) -> Vec<String> {
        self.nodes.keys().cloned().collect()
    }

    pub fn set_sim_sensor(&mut self, node: &str, sensor: &str, value: f64) {
        self.sim_sensors.entry(node.to_string()).or_default().insert(sensor.to_string(), value);
    }

    pub fn room_status_json(&self, node: &str) -> JsonValue {
        let sensors = self
            .sim_sensors
            .get(node)
            .map(|m| m.iter().map(|(k, v)| (k.clone(), JsonValue::Number(*v))).collect())
            .unwrap_or_default();
        let devices = self
            .sim_devices
            .get(node)
            .map(|m| m.iter().map(|(k, v)| (k.clone(), JsonValue::Number(*v as f64))).collect())
            .unwrap_or_default();
        json_obj([("sensors", JsonValue::Object(sensors)), ("devices", JsonValue::Object(devices))])
    }

    pub fn execute(&mut self, args: &JsonValue, confirm: Option<&mut ConfirmationFn>) -> JsonValue {
        let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("read").to_lowercase();
        let node = args.get("node").and_then(|v| v.as_str()).unwrap_or("room1");
        let target = args.get("target").and_then(|v| v.as_str()).unwrap_or("temp").to_lowercase();
        if !target.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return json_obj([("error", JsonValue::String("Invalid target identifier".into()))]);
        }

        let Some(cfg) = self.nodes.get(node).cloned() else {
            return json_obj([("error", JsonValue::String(format!("Unknown ESP32 node '{node}'")))]);
        };

        if action == "read" {
            if !ALLOWED_SENSORS.contains(&target.as_str()) {
                return json_obj([("error", JsonValue::String(format!("Sensor '{target}' is not allowed on '{node}'")))]);
            }
            if cfg.transport == "sim" {
                let val = self.sim_sensors.get(node).and_then(|m| m.get(&target)).copied().unwrap_or(25.0);
                let unit = match target.as_str() {
                    "temp" => "C",
                    "humidity" | "battery" => "%",
                    "light" => "lux",
                    _ => "",
                };
                return json_obj([
                    ("node", JsonValue::String(node.into())),
                    ("target", JsonValue::String(target)),
                    ("value", JsonValue::Number(val)),
                    ("unit", JsonValue::String(unit.into())),
                ]);
            }
            if cfg.transport == "http" {
                let payload = json_obj([
                    ("tool", JsonValue::String("esp32_read".into())),
                    ("args", json_obj([("node", JsonValue::String(node.into())), ("sensor", JsonValue::String(target.clone()))])),
                ]);
                return self.dispatch_http(&cfg, &payload, Some(&target));
            }
            return json_obj([("error", JsonValue::String(format!("Transport '{}' requires MQTT/HTTP bridge", cfg.transport)))]);
        }

        if action != "write" {
            return json_obj([("error", JsonValue::String(format!("Invalid ESP32 action '{action}'")))]);
        }
        if !ALLOWED_DEVICES.contains(&target.as_str()) {
            return json_obj([("error", JsonValue::String(format!("Device '{target}' is not in hardware allow-list")))]);
        }

        let val_num = args.get("value").and_then(|v| v.as_f64()).unwrap_or(1.0);
        if !val_num.is_finite() {
            return json_obj([("error", JsonValue::String("Device value must be finite".into()))]);
        }
        if target == "servo" && !(0.0..=180.0).contains(&val_num) {
            return json_obj([("error", JsonValue::String("Servo angle must be between 0 and 180 degrees".into()))]);
        }

        if CONFIRM_TARGETS.contains(&target.as_str()) {
            let reason = format!("Confirm ESP32 write on high-risk device '{target}' (node={node}, value={val_num}).");
            let approved = match confirm {
                Some(cb) => cb("esp32_control", args, &reason),
                None => false,
            };
            if !approved {
                return json_obj([
                    ("status", JsonValue::String("confirmation_required".into())),
                    ("reason", JsonValue::String(reason)),
                ]);
            }
        }

        if cfg.transport == "sim" {
            self.sim_devices.entry(node.to_string()).or_default().insert(target.clone(), val_num as i64);
            return json_obj([
                ("status", JsonValue::String("ok".into())),
                ("node", JsonValue::String(node.into())),
                ("target", JsonValue::String(target)),
                ("value", JsonValue::Number(val_num)),
            ]);
        }

        if cfg.transport == "http" {
            let payload = json_obj([
                ("tool", JsonValue::String("esp32_write".into())),
                ("args", json_obj([
                    ("node", JsonValue::String(node.into())),
                    ("pin_or_device", JsonValue::String(target.clone())),
                    ("value", JsonValue::Number(val_num)),
                ])),
            ]);
            let ack = self.dispatch_http(&cfg, &payload, None);
            if ack.get("error").is_some() || ack.get("value").is_some() {
                return ack;
            }
            // Firmware may acknowledge a successful write without echoing the value; record the
            // acknowledged request value (never a substituted zero).
            return json_obj([
                ("status", JsonValue::String(ack.get("status").and_then(|v| v.as_str()).unwrap_or("ok").into())),
                ("node", JsonValue::String(node.into())),
                ("target", JsonValue::String(target)),
                ("value", JsonValue::Number(val_num)),
            ]);
        }

        json_obj([("error", JsonValue::String(format!("Unsupported transport '{}'", cfg.transport)))])
    }

    #[cfg(feature = "esp32-http")]
    fn dispatch_http(&self, cfg: &Esp32NodeConfig, payload: &JsonValue, read_target: Option<&str>) -> JsonValue {
        let Ok((host, _, _)) = parse_http_url(&cfg.endpoint) else {
            return json_obj([("error", JsonValue::String("Invalid ESP32 endpoint URL".into()))]);
        };
        if self.lan_only && !is_local_lan_host(&host) {
            return json_obj([("error", JsonValue::String("Blocked non-LAN endpoint by privacy policy".into()))]);
        }
        let url = format!("{}/cmd", cfg.endpoint.trim_end_matches('/'));
        match http_post_json(&url, &[("X-Edge-Token", &cfg.shared_token)], &payload.to_json_string(), 4) {
            Ok((200, body)) => match parse_json(&body) {
                Ok(parsed) => {
                    if let Some(tgt) = read_target {
                        if let Some(res) = parsed.get("result") {
                            if parsed.get("value").is_none() {
                                return json_obj([
                                    ("node", JsonValue::String(cfg.node_id.clone())),
                                    ("target", JsonValue::String(tgt.into())),
                                    ("value", res.clone()),
                                ]);
                            }
                        }
                    }
                    parsed
                }
                Err(e) => json_obj([("error", JsonValue::String(e))]),
            },
            Ok((code, body)) => {
                let (redacted, _) = crate::safety::redact_sensitive_output(&body, &[cfg.shared_token.as_str()]);
                let short: String = redacted.chars().take(200).collect();
                json_obj([("error", JsonValue::String(format!("HTTP {code}: {short}")))])
            }
            Err(e) => json_obj([("error", JsonValue::String(e))]),
        }
    }

    #[cfg(not(feature = "esp32-http"))]
    fn dispatch_http(&self, _cfg: &Esp32NodeConfig, _payload: &JsonValue, _read_target: Option<&str>) -> JsonValue {
        json_obj([("error", JsonValue::String("ESP32 HTTP transport disabled in this build profile".into()))])
    }
}
