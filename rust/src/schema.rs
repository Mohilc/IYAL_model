//! Constrained JSON schema, GBNF grammar, and resilient turn parsing.

use crate::json::{json_obj, parse_first_json_object, parse_json, JsonValue};

#[allow(dead_code)]
pub const AGENT_GBNF_GRAMMAR: &str = r#"root   ::= ws (tool-call | final-answer) ws
tool-call ::= "{" ws "\"tool\"" ws ":" ws string ws "," ws "\"args\"" ws ":" ws object ws "}"
final-answer ::= "{" ws "\"final\"" ws ":" ws string ws "}"

value  ::= object | array | string | number | ("true" | "false" | "null") ws
object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws
array  ::= "[" ws ( value ("," ws value)* )? "]" ws
string ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}) )* "\"" ws
number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws
ws     ::= [ \t\n\r]*"#;

#[allow(dead_code)]
pub fn ollama_flat_json_schema() -> JsonValue {
    json_obj([
        ("type", JsonValue::String("object".into())),
        (
            "properties",
            json_obj([
                ("tool", json_obj([("type", JsonValue::String("string".into()))])),
                ("args", json_obj([("type", JsonValue::String("object".into()))])),
                ("final", json_obj([("type", JsonValue::String("string".into()))])),
            ]),
        ),
    ])
}

#[allow(dead_code)]
pub fn agent_json_schema() -> JsonValue {
    json_obj([
        ("type", JsonValue::String("object".into())),
        (
            "anyOf",
            JsonValue::Array(vec![
                json_obj([
                    ("type", JsonValue::String("object".into())),
                    (
                        "properties",
                        json_obj([
                            ("tool", json_obj([("type", JsonValue::String("string".into()))])),
                            ("args", json_obj([("type", JsonValue::String("object".into()))])),
                        ]),
                    ),
                    (
                        "required",
                        JsonValue::Array(vec![JsonValue::String("tool".into()), JsonValue::String("args".into())]),
                    ),
                    ("additionalProperties", JsonValue::Bool(false)),
                ]),
                json_obj([
                    ("type", JsonValue::String("object".into())),
                    (
                        "properties",
                        json_obj([("final", json_obj([("type", JsonValue::String("string".into()))]))]),
                    ),
                    ("required", JsonValue::Array(vec![JsonValue::String("final".into())])),
                    ("additionalProperties", JsonValue::Bool(false)),
                ]),
            ]),
        ),
    ])
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ParsedTurn {
    pub kind: String, // "tool" | "final"
    pub tool: Option<String>,
    pub args: Option<JsonValue>,
    pub final_text: Option<String>,
    pub thought: Option<String>,
    pub repaired: bool,
}

pub fn extract_thought_and_payload(raw: &str) -> (Option<String>, String) {
    let mut thoughts = Vec::new();
    let mut cur = raw.to_string();
    loop {
        let lower = cur.to_lowercase();
        let Some(a) = lower.find("<think>") else { break };
        let Some(b) = lower[a..].find("</think>").map(|rel| a + rel) else { break };
        let inner = cur[a + 7..b].trim().to_string();
        if !inner.is_empty() {
            thoughts.push(inner);
        }
        cur.replace_range(a..b + 8, "");
    }
    let thought = if thoughts.is_empty() { None } else { Some(thoughts.join("\n")) };
    (thought, cur.trim().to_string())
}

pub fn parse_agent_turn(raw: &str) -> ParsedTurn {
    let (thought, cleaned) = extract_thought_and_payload(raw);
    let (obj_opt, mut repaired) = match parse_json(&cleaned) {
        Ok(v @ JsonValue::Object(_)) => (Some(v), false),
        _ => (parse_first_json_object(&cleaned), true),
    };

    let Some(data) = obj_opt else {
        return ParsedTurn {
            kind: "final".into(),
            tool: None,
            args: None,
            final_text: Some(if cleaned.is_empty() {
                "I could not format a valid response.".into()
            } else {
                cleaned
            }),
            thought,
            repaired: true,
        };
    };

    if let Some(tool_raw) = data.get("tool").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()) {
        // Repair rare tiny-model glitch where JSON syntax leaked into the "tool" string value.
        if tool_raw.contains("args") && tool_raw.contains('{') {
            let synthetic = format!("{{\"tool\":\"{tool_raw}");
            if let Some(fixed) = parse_first_json_object(&synthetic) {
                if let Some(t) = fixed.get("tool").and_then(|v| v.as_str()) {
                    let args = fixed.get("args").cloned().unwrap_or_else(|| json_obj([]));
                    return ParsedTurn {
                        kind: "tool".into(),
                        tool: Some(t.to_string()),
                        args: Some(args),
                        final_text: None,
                        thought,
                        repaired: true,
                    };
                }
            }
        }
        let args = match data.get("args") {
            Some(a @ JsonValue::Object(_)) => a.clone(),
            _ => {
                repaired = true;
                json_obj([])
            }
        };
        return ParsedTurn {
            kind: "tool".into(),
            tool: Some(tool_raw.to_string()),
            args: Some(args),
            final_text: None,
            thought,
            repaired,
        };
    }

    if let Some(fin) = data.get("final") {
        let s = fin.as_str().map(str::to_string).unwrap_or_else(|| fin.to_json_string());
        if s.trim().is_empty() {
            return ParsedTurn {
                kind: "final".into(),
                tool: None,
                args: None,
                final_text: None,
                thought,
                repaired: true,
            };
        }
        return ParsedTurn {
            kind: "final".into(),
            tool: None,
            args: None,
            final_text: Some(s),
            thought,
            repaired,
        };
    }

    ParsedTurn {
        kind: "final".into(),
        tool: None,
        args: None,
        final_text: Some(data.to_json_string()),
        thought,
        repaired: true,
    }
}
