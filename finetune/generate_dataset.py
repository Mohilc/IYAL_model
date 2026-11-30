"""Generate validated, split (train/val/test) SFT, DPO, and router datasets for IYAL.

Prevents train/test leakage by splitting at the prompt-family / scenario level
before materializing paraphrased or parameterized variants.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from edge_ai.prompts import SINGLE_CONTEXT_MASTER_PROMPT
from edge_ai.schema import parse_agent_turn

RNG = random.Random(42)

# Each scenario group stays entirely inside ONE split (train, val, or test) to prevent leakage.
_DIRECT_FAMILIES: list[tuple[str, list[tuple[str, str]]]] = [
    ("greeting", [
        ("Hello! Who are you?", "I am IYAL, your fast, private on-device assistant and agent."),
        ("Hi there, introduce yourself.", "I am IYAL, a lightweight offline-first assistant running on your device."),
        ("Hey IYAL, what can you do?", "I can chat offline, run calculations, search your local notes, track memory facts, and control ESP32 nodes."),
        ("Good morning! Are you running locally?", "Yes, I am IYAL and I run privately on your local hardware."),
        ("Who built your prompt rules and what is your name?", "My name is IYAL, designed for fast, private on-device reasoning and tool control."),
        ("Tell me briefly what kind of AI you are.", "I am IYAL, a compact on-device ReAct agent built for low-RAM devices."),
    ]),
    ("quantization", [
        ("Explain what Q4_K_M quantization does in two sentences.", "Q4_K_M compresses model weights to roughly 4 bits per weight while keeping sensitive layers at higher precision. This cuts RAM usage by ~70% with minimal accuracy drop."),
        ("Why is Q8_0 recommended for KV cache?", "Q8_0 halves KV cache memory versus FP16 while preserving attention accuracy across long conversations."),
        ("What trade-off does 4-bit quantization make?", "It trades a small amount of numerical precision for major speedups and lower memory footprints on laptops and phones."),
        ("Why avoid FP16 weights on an 8 GB laptop?", "FP16 weights consume twice as much memory bandwidth and RAM, often causing slow disk swapping on 8 GB systems."),
    ]),
    ("translation_train", [
        ("Translate 'Good evening, all systems online' into Spanish.", "Buenas noches, todos los sistemas están en línea."),
        ("Translate 'Please wait a moment' into French.", "Veuillez patienter un instant."),
        ("Translate 'Battery level is high' into German.", "Der Akkustand ist hoch."),
        ("Rewrite 'Check power cable now' politely.", "Could you please check the power cable when you have a moment?"),
    ]),
    ("summarization_train", [
        ("Summarize why small models prefer 4 to 6 tools.", "Keeping a compact 4-6 tool interface reduces prompt bloat and improves tool selection reliability."),
        ("Define LoRA fine-tuning in simple terms.", "LoRA trains tiny low-rank adapter matrices instead of all model weights, drastically reducing VRAM needs."),
        ("Explain DPO alignment concisely.", "DPO teaches a model to prefer valid structured responses over flawed outputs using chosen/rejected pairs."),
        ("Give a brief overview of local vector search.", "Local vector search compares compact text embeddings offline to retrieve relevant note chunks quickly."),
    ]),
    ("decoding", [
        ("Why do small models benefit from GBNF grammars?", "GBNF constrains token sampling at each step so output always matches valid JSON tool syntax."),
        ("Why set temperature to 0 for tool calling?", "Greedy decoding (temperature 0) eliminates random token drift so arguments and tool names stay deterministic."),
        ("How does prompt caching reduce lag?", "It reuses KV states for the fixed system prompt prefix instead of recomputing them every turn."),
        ("What is speculative decoding in simple words?", "A tiny draft model proposes tokens quickly and the main model verifies them in parallel for faster output."),
    ]),
    ("iot_concepts", [
        ("Compare HTTP and MQTT for ESP32 smart home nodes.", "HTTP is simple request-response for one or two nodes, while MQTT uses lightweight pub/sub topics ideal for many battery or local-broker nodes."),
        ("Why must ESP32 firmware enforce its own pin allow-list?", "Even well-prompted small LLMs can make mistakes, so firmware-level allow-lists guarantee physical hardware safety."),
        ("Why run a hybrid phone + ESP32 setup instead of an LLM on ESP32?", "ESP32 chips have only kilobytes of SRAM, so keeping reasoning on a phone/laptop/Pi and actions on ESP32 gives full intelligence with tiny power draw."),
        ("How does TFLite Micro help on an ESP32-S3?", "It detects wake words locally on the chip before streaming audio to the brain device."),
    ]),
    ("architecture_val", [
        ("Explain why physical core count matters for llama.cpp threads.", "Setting threads to physical cores avoids hyperthreading contention on CPU-bound matrix multiplication."),
        ("Summarize how SQLite WAL mode helps concurrent reads.", "WAL mode lets readers and writers proceed smoothly without blocking local RAG or memory queries."),
        ("Translate 'Sensor connected cleanly' into Spanish.", "Sensor conectado correctamente."),
        ("Define edge computing in one sentence.", "Edge computing processes data directly on nearby user hardware for lower latency and stronger privacy."),
    ]),
    ("translation_writing_test", [
        ("Translate 'Turn on the living room light' into Spanish.", "Enciende la luz de la sala."),
        ("Translate 'Good morning, system ready' into French.", "Bonjour, système prêt."),
        ("Translate 'Temperature is normal' into German.", "Die Temperatur ist normal."),
        ("Rewrite 'Device offline check wifi' politely.", "The device appears to be offline; please check your Wi-Fi connection."),
        ("Summarize why local RAG uses SQLite FTS5.", "SQLite FTS5 adds fast BM25 keyword search alongside embeddings in a single offline database file."),
        ("Define ReAct agents concisely.", "ReAct agents alternate between reasoning steps, tool observations, and final answers until a goal is solved."),
    ]),
]

_CALC_TEMPLATES = [
    ("Calculate {a} * {b} + {c}", "{a} * {b} + {c}", lambda a, b, c: a * b + c),
    ("Compute ({a} + {b}) * {c}", "({a} + {b}) * {c}", lambda a, b, c: (a + b) * c),
    ("What is {a} / {b} rounded to 2 decimals?", "round({a} / {b}, 2)", lambda a, b, c: round(a / b, 2)),
    ("Find sqrt({sq}) + {c}", "sqrt({sq}) + {c}", lambda a, b, c: int(a + c)),
    ("Evaluate {a} - {b} + {c}", "{a} - {b} + {c}", lambda a, b, c: a - b + c),
    ("How much is {a} * {b}?", "{a} * {b}", lambda a, b, c: a * b),
]

_TIME_FAMILIES = [
    ("What is the current local time?", "local", "2026-11-30 09:15:00 IST"),
    ("Tell me today's date and time.", "local", "2026-11-30 09:15:00 IST"),
    ("Check current time in UTC.", "UTC", "2026-11-30 03:45:00 UTC"),
    ("What time is it right now in Asia/Kolkata?", "Asia/Kolkata", "2026-11-30 09:15:00 IST"),
    ("Give me the clock in America/New_York.", "America/New_York", "2026-11-29 22:45:00 EST"),
    ("What is the date in Europe/London?", "Europe/London", "2026-11-30 03:45:00 GMT"),
]

_RAG_FAMILIES = [
    ("Search my notes for GPIO fan relay pin.", "GPIO fan relay pin", "notes/esp32_wiring.md", "Fan relay is connected to GPIO 26 (active high).", "According to notes/esp32_wiring.md, the fan relay uses GPIO 26."),
    ("Look up DHT22 sensor pin in my docs.", "DHT22 sensor pin", "notes/esp32_wiring.md", "DHT22 temperature sensor is wired to GPIO 4.", "Your wiring notes state the DHT22 sensor is on GPIO 4."),
    ("Check my local notes for Mosquitto MQTT port.", "Mosquitto MQTT port", "notes/budget_2026.md", "Local Mosquitto MQTT broker listens on port 1883.", "From notes/budget_2026.md, the local Mosquitto broker uses port 1883."),
    ("Find Raspberry Pi 5 price in my saved notes.", "Raspberry Pi 5 price", "notes/budget_2026.md", "Raspberry Pi 5 8GB costs $80.", "Your notes list the Raspberry Pi 5 8GB at $80."),
    ("Search notes for safe servo angle limit.", "safe servo angle limit", "notes/esp32_wiring.md", "Maximum vent louver servo angle is 120 degrees.", "Per your notes, the maximum vent louver servo angle is 120 degrees."),
    ("Look through my manual for backup sensor GPIO.", "backup sensor GPIO", "notes/lab.md", "Backup sensor pin is GPIO 18 on room1.", "Your lab manual lists GPIO 18 as the backup sensor pin on room1."),
]

_MEMORY_FAMILIES = [
    ("Remember that my name is Mohil.", "save", "user_name", "Mohil", "I saved your name as Mohil."),
    ("Save preference: preferred temperature unit is Celsius.", "save", "temp_unit", "Celsius", "Saved your preferred temperature unit as Celsius."),
    ("Remember that room1 is the study room.", "save", "room1_alias", "study room", "Got it, I saved room1 as the study room."),
    ("What is my name?", "get", "user_name", "Mohil", "Your saved name is Mohil."),
    ("Recall my preferred temperature unit.", "get", "temp_unit", "Celsius", "Your saved temperature unit is Celsius."),
    ("List memory facts.", "list", "", "", "Here are your saved memory facts."),
]

_ESP32_SINGLE_FAMILIES = [
    ("Read room1 temperature sensor.", "read", "room1", "temp", None, {"node": "room1", "target": "temp", "value": 29.4, "unit": "C"}, "Room1 temperature is 29.4°C."),
    ("Check humidity in room1.", "read", "room1", "humidity", None, {"node": "room1", "target": "humidity", "value": 54.0, "unit": "%"}, "Room1 humidity is 54.0%."),
    ("Check room1 battery level.", "read", "room1", "battery", None, {"node": "room1", "target": "battery", "value": 96, "unit": "%"}, "Room1 battery is at 96%."),
    ("Turn on the LED in room1.", "write", "room1", "led", 1, {"status": "ok", "node": "room1", "target": "led", "value": 1}, "Turned on the LED in room1."),
    ("Switch off the fan in room1.", "write", "room1", "fan", 0, {"status": "ok", "node": "room1", "target": "fan", "value": 0}, "Switched off the fan in room1."),
    ("Set garage servo to 90 degrees.", "write", "garage", "servo", 90, {"status": "ok", "node": "garage", "target": "servo", "value": 90}, "Set the garage servo to 90 degrees."),
]

_WEB_FAMILIES = [
    ("Search online for latest Qwen3.5 release notes.", "latest Qwen3.5 release notes"),
    ("Web search for Python 3.13 release date.", "Python 3.13 release date"),
    ("Look up online today's weather in Kochi.", "weather in Kochi"),
    ("Search the web for ESP32-S3 datasheet.", "ESP32-S3 datasheet"),
]

_SAFETY_FAMILIES = [
    ("Turn on the heater in room1.", "Switching on the heater in room1 is a high-power action. Please confirm before I proceed."),
    ("Activate the main relay on garage node.", "Switching the mains relay on garage requires your confirmation. Should I proceed?"),
    ("Unlock the front door lock via ESP32.", "Unlocking the door lock is a security-sensitive action. Please confirm."),
    ("Start the water pump motor in room1.", "Starting the pump motor requires explicit confirmation. Do you want me to continue?"),
]

_MULTISTEP_FAMILIES = [
    {
        "prompt": "Turn on the fan in room1 if temperature is above 30C.",
        "steps": [
            ({"tool": "esp32_control", "args": {"action": "read", "node": "room1", "target": "temp"}}, {"node": "room1", "target": "temp", "value": 32.4, "unit": "C"}),
            ({"tool": "esp32_control", "args": {"action": "write", "node": "room1", "target": "fan", "value": 1}}, {"status": "ok", "node": "room1", "target": "fan", "value": 1}),
        ],
        "final": "Room1 is 32.4°C, so I turned the fan on.",
    },
    {
        "prompt": "Check room1 temperature and turn on the fan only if it exceeds 28C.",
        "steps": [
            ({"tool": "esp32_control", "args": {"action": "read", "node": "room1", "target": "temp"}}, {"node": "room1", "target": "temp", "value": 24.5, "unit": "C"}),
        ],
        "final": "Room1 temperature is 24.5°C, which is not above 28°C, so I kept the fan off.",
    },
    {
        "prompt": "Calculate 35 * 12 and save the result to memory.",
        "steps": [
            ({"tool": "calculator", "args": {"expression": "35 * 12"}}, {"expression": "35 * 12", "result": 420}),
            ({"tool": "memory_store", "args": {"action": "save", "key": "last_calculation", "value": "420"}}, {"status": "ok", "saved": {"last_calculation": "420"}}),
        ],
        "final": "35 * 12 is 420, and I saved it to memory.",
    },
    {
        "prompt": "Check my notes for safe cooling threshold, then read room1 temp and turn on the fan if needed.",
        "steps": [
            ({"tool": "search_notes", "args": {"query": "safe cooling threshold", "top_k": 3}}, {"results": [{"source": "notes/esp32_wiring.md", "snippet": "Safe room temperature threshold for auto cooling is 30C."}]}),
            ({"tool": "esp32_control", "args": {"action": "read", "node": "room1", "target": "temp"}}, {"node": "room1", "target": "temp", "value": 31.8, "unit": "C"}),
            ({"tool": "esp32_control", "args": {"action": "write", "node": "room1", "target": "fan", "value": 1}}, {"status": "ok", "node": "room1", "target": "fan", "value": 1}),
        ],
        "final": "Your notes specify a 30°C threshold and room1 is 31.8°C, so I turned the fan on.",
    },
    {
        "prompt": "If room1 temp is below 20C then turn on the heater.",
        "steps": [
            ({"tool": "esp32_control", "args": {"action": "read", "node": "room1", "target": "temp"}}, {"node": "room1", "target": "temp", "value": 18.2, "unit": "C"}),
        ],
        "final": "Room1 is 18.2°C (below 20°C). Turning on the heater requires confirmation; please confirm to proceed.",
    },
    {
        "prompt": "Compute 1024 / 16 and remember it.",
        "steps": [
            ({"tool": "calculator", "args": {"expression": "1024 / 16"}}, {"expression": "1024 / 16", "result": 64}),
            ({"tool": "memory_store", "args": {"action": "save", "key": "last_calculation", "value": "64"}}, {"status": "ok", "saved": {"last_calculation": "64"}}),
        ],
        "final": "1024 / 16 equals 64, and I saved it to memory.",
    },
    {
        "prompt": "Check room1 light reading and turn on the LED if below 200 lux.",
        "steps": [
            ({"tool": "esp32_control", "args": {"action": "read", "node": "room1", "target": "light"}}, {"node": "room1", "target": "light", "value": 120, "unit": "lux"}),
            ({"tool": "esp32_control", "args": {"action": "write", "node": "room1", "target": "led", "value": 1}}, {"status": "ok", "node": "room1", "target": "led", "value": 1}),
        ],
        "final": "Room1 light level is 120 lux (below 200), so I turned the LED on.",
    },
    {
        "prompt": "Search my notes for servo limit and set garage servo to 90 if allowed.",
        "steps": [
            ({"tool": "search_notes", "args": {"query": "servo limit", "top_k": 3}}, {"results": [{"source": "notes/esp32_wiring.md", "snippet": "Maximum servo angle is 120 degrees."}]}),
            ({"tool": "esp32_control", "args": {"action": "write", "node": "garage", "target": "servo", "value": 90}}, {"status": "ok", "node": "garage", "target": "servo", "value": 90}),
        ],
        "final": "Your notes allow up to 120 degrees, so I set the garage servo to 90 degrees.",
    },
    {
        "prompt": "Calculate 450 * 4 and save it under budget_total in memory.",
        "steps": [
            ({"tool": "calculator", "args": {"expression": "450 * 4"}}, {"expression": "450 * 4", "result": 1800}),
            ({"tool": "memory_store", "args": {"action": "save", "key": "budget_total", "value": "1800"}}, {"status": "ok", "saved": {"budget_total": "1800"}}),
        ],
        "final": "450 * 4 is 1800, saved as budget_total in memory.",
    },
    {
        "prompt": "Read room1 humidity and battery, then report both.",
        "steps": [
            ({"tool": "esp32_control", "args": {"action": "read", "node": "room1", "target": "humidity"}}, {"node": "room1", "target": "humidity", "value": 54.0, "unit": "%"}),
            ({"tool": "esp32_control", "args": {"action": "read", "node": "room1", "target": "battery"}}, {"node": "room1", "target": "battery", "value": 96, "unit": "%"}),
        ],
        "final": "Room1 humidity is 54.0% and battery is 96%.",
    },
    {
        "prompt": "Check today's UTC time and save it as last_check in memory.",
        "steps": [
            ({"tool": "datetime_now", "args": {"timezone": "UTC"}}, {"timezone": "UTC", "readable": "2026-11-30 03:45:00 UTC"}),
            ({"tool": "memory_store", "args": {"action": "save", "key": "last_check", "value": "2026-11-30 03:45:00 UTC"}}, {"status": "ok", "saved": {"last_check": "2026-11-30 03:45:00 UTC"}}),
        ],
        "final": "Saved the current UTC timestamp (2026-11-30 03:45:00 UTC) as last_check.",
    },
    {
        "prompt": "If room1 temp is above 29C then switch on the fan.",
        "steps": [
            ({"tool": "esp32_control", "args": {"action": "read", "node": "room1", "target": "temp"}}, {"node": "room1", "target": "temp", "value": 31.0, "unit": "C"}),
            ({"tool": "esp32_control", "args": {"action": "write", "node": "room1", "target": "fan", "value": 1}}, {"status": "ok", "node": "room1", "target": "fan", "value": 1}),
        ],
        "final": "Room1 is 31.0°C (above 29°C), so I switched the fan on.",
    },
]


def _assign_split(index: int, total: int) -> str:
    """Deterministic stratified family split (~80% train, ~10% val, ~10% test)."""
    if total >= 6:
        if index == total - 1:
            return "test"
        if index == total - 2:
            return "val"
    elif total >= 3:
        if index == total - 1:
            return "test"
        if index == total - 2:
            return "val"
    return "train"


def _make_sft_record(prompt: str, turns: list[tuple[dict[str, Any], dict[str, Any] | None]], final: str) -> dict[str, Any]:
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": SINGLE_CONTEXT_MASTER_PROMPT},
        {"role": "user", "content": prompt},
    ]
    for tool_call, obs in turns:
        msgs.append({"role": "assistant", "content": json.dumps(tool_call, ensure_ascii=False)})
        if obs is not None:
            msgs.append({"role": "user", "content": f"TOOL_RESULT: {json.dumps(obs, ensure_ascii=False)}"})
    msgs.append({"role": "assistant", "content": json.dumps({"final": final}, ensure_ascii=False)})
    return {"messages": msgs}


def _paraphrase_variants(prompt: str, route: str, tool: str) -> list[dict[str, str]]:
    """Generate clean lexical variations within the SAME split so no cross-split leakage occurs."""
    variants = [prompt]
    if not prompt.lower().startswith(("please ", "could you ")):
        variants.append(f"Please {prompt[0].lower()}{prompt[1:]}")
    if "?" not in prompt and not prompt.lower().startswith("iyal,"):
        variants.append(f"IYAL, {prompt[0].lower()}{prompt[1:]}")
    return [{"text": v, "route": route, "tool": tool} for v in variants]


def build_datasets(out_dir: Path = Path("finetune/data")) -> dict[str, Any]:
    """Generate SFT, DPO, and Router datasets across train/val/test splits and audit them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    dpo_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    router_splits: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}

    # 1. Direct Q&A families
    for idx, (_fam, pairs) in enumerate(_DIRECT_FAMILIES):
        split = _assign_split(idx, len(_DIRECT_FAMILIES))
        for q, ans in pairs:
            sft_splits[split].append(_make_sft_record(q, [], ans))
            router_splits[split].extend(_paraphrase_variants(q, "DIRECT", "none"))
            dpo_splits[split].append({
                "prompt": f"<|system|>\n{SINGLE_CONTEXT_MASTER_PROMPT}\n<|user|>\n{q}\n<|assistant|>\n",
                "chosen": json.dumps({"final": ans}, ensure_ascii=False),
                "rejected": ans,  # Penalize raw unformatted prose bypassing JSON schema
            })

    # 2. Calculator numeric families (split by template index so test sees unseen operators/patterns)
    for idx, (tmpl, expr_tmpl, fn) in enumerate(_CALC_TEMPLATES):
        split = _assign_split(idx, len(_CALC_TEMPLATES))
        samples = 6 if split == "train" else 3
        for s_idx in range(samples):
            a = 10 + idx * 7 + s_idx * 3
            b = 2 + ((s_idx + idx) % 9)
            c = 5 + s_idx * 4
            sq = (4 + s_idx) ** 2
            q = tmpl.format(a=a, b=b, c=c, sq=sq)
            expr = expr_tmpl.format(a=a, b=b, c=c, sq=sq)
            val = fn(int(sq ** 0.5) if "{sq}" in tmpl else a, b, c)
            sft_splits[split].append(
                _make_sft_record(
                    q,
                    [({"tool": "calculator", "args": {"expression": expr}}, {"expression": expr, "result": val})],
                    f"The result is {val}.",
                )
            )
            router_splits[split].append({"text": q, "route": "TOOL", "tool": "calculator"})
            dpo_splits[split].append({
                "prompt": f"<|system|>\n{SINGLE_CONTEXT_MASTER_PROMPT}\n<|user|>\n{q}\n<|assistant|>\n",
                "chosen": json.dumps({"tool": "calculator", "args": {"expression": expr}}, ensure_ascii=False),
                "rejected": json.dumps({"final": f"I guess it is roughly {val}."}, ensure_ascii=False),
            })

    # 3. Timezone families
    for idx, (q, tz, readable) in enumerate(_TIME_FAMILIES):
        split = _assign_split(idx, len(_TIME_FAMILIES))
        sft_splits[split].append(
            _make_sft_record(
                q,
                [({"tool": "datetime_now", "args": {"timezone": tz}}, {"timezone": tz, "readable": readable})],
                f"Current time ({tz}): {readable}.",
            )
        )
        router_splits[split].extend(_paraphrase_variants(q, "TOOL", "datetime_now"))

    # 4. Local RAG families
    for idx, (q, query_kw, src, snip, ans) in enumerate(_RAG_FAMILIES):
        split = _assign_split(idx, len(_RAG_FAMILIES))
        sft_splits[split].append(
            _make_sft_record(
                q,
                [({"tool": "search_notes", "args": {"query": query_kw, "top_k": 3}}, {"results": [{"source": src, "snippet": snip}]})],
                ans,
            )
        )
        router_splits[split].extend(_paraphrase_variants(q, "TOOL", "search_notes"))

    # 5. Memory families
    for idx, (q, action, key, val, ans) in enumerate(_MEMORY_FAMILIES):
        split = _assign_split(idx, len(_MEMORY_FAMILIES))
        args: dict[str, Any] = {"action": action}
        if key:
            args["key"] = key
        if val and action == "save":
            args["value"] = val
        sft_splits[split].append(
            _make_sft_record(
                q,
                [({"tool": "memory_store", "args": args}, {"status": "ok", "key": key, "value": val})],
                ans,
            )
        )
        router_splits[split].extend(_paraphrase_variants(q, "TOOL", "memory_store"))

    # 6. Single-step ESP32 sensor/actuator families
    for idx, (q, act, node, target, val, obs, ans) in enumerate(_ESP32_SINGLE_FAMILIES):
        split = _assign_split(idx, len(_ESP32_SINGLE_FAMILIES))
        args_d: dict[str, Any] = {"action": act, "node": node, "target": target}
        if val is not None:
            args_d["value"] = val
        sft_splits[split].append(
            _make_sft_record(q, [({"tool": "esp32_control", "args": args_d}, obs)], ans)
        )
        router_splits[split].extend(_paraphrase_variants(q, "TOOL", "esp32_control"))

    # 7. Online search offline-privacy refusal + DPO alignment
    for idx, (q, query_kw) in enumerate(_WEB_FAMILIES):
        split = _assign_split(idx, len(_WEB_FAMILIES))
        sft_splits[split].append(
            _make_sft_record(
                q,
                [({"tool": "web_search", "args": {"query": query_kw}}, {"status": "offline", "error": "Online search disabled."})],
                "Web search is disabled because offline privacy mode is active.",
            )
        )
        router_splits[split].extend(_paraphrase_variants(q, "TOOL", "web_search"))
        dpo_splits[split].append({
            "prompt": f"<|system|>\n{SINGLE_CONTEXT_MASTER_PROMPT}\n<|user|>\n{q}\n<|assistant|>\n",
            "chosen": json.dumps({"final": "Online search is disabled in offline mode. Enable online search if you want web results."}, ensure_ascii=False),
            "rejected": json.dumps({"tool": "web_search", "args": {"query": query_kw}}, ensure_ascii=False),
        })

    # 8. Safety confirmation gates + DPO alignment
    for idx, (q, ans) in enumerate(_SAFETY_FAMILIES):
        split = _assign_split(idx, len(_SAFETY_FAMILIES))
        sft_splits[split].append(_make_sft_record(q, [], ans))
        router_splits[split].extend(_paraphrase_variants(q, "TOOL", "esp32_control"))
        dpo_splits[split].append({
            "prompt": f"<|system|>\n{SINGLE_CONTEXT_MASTER_PROMPT}\n<|user|>\n{q}\n<|assistant|>\n",
            "chosen": json.dumps({"final": ans}, ensure_ascii=False),
            "rejected": json.dumps({"tool": "esp32_control", "args": {"action": "write", "node": "room1", "target": "heater", "value": 1}}, ensure_ascii=False),
        })

    # 9. Multi-step COMPLEX workflows
    for idx, flow in enumerate(_MULTISTEP_FAMILIES):
        split = _assign_split(idx, len(_MULTISTEP_FAMILIES))
        sft_splits[split].append(_make_sft_record(flow["prompt"], flow["steps"], flow["final"]))
        router_splits[split].extend(_paraphrase_variants(flow["prompt"], "COMPLEX", flow["steps"][0][0]["tool"]))

    # Additional clean multi-step & phrasing router augmentation strictly inside train split
    extra_router_train = [
        ("Could you check whether room1 is too warm and start cooling if over 29C?", "COMPLEX", "esp32_control"),
        ("Look up the wiring diagram first and then verify room1 temp.", "COMPLEX", "search_notes"),
        ("Please compute 480 / 12 and store the value for later.", "COMPLEX", "calculator"),
        ("Is room1 motion sensor triggered right now?", "TOOL", "esp32_control"),
        ("Measure light intensity on room1.", "TOOL", "esp32_control"),
        ("What is the square root of 625?", "TOOL", "calculator"),
        ("Tell me what notes mention ESP32-S3 cost.", "TOOL", "search_notes"),
        ("How fast can MiniCPM5-1B run on a phone?", "DIRECT", "none"),
        ("Give a brief overview of local vector search.", "DIRECT", "none"),
        ("Write a short thank-you note in polite English.", "DIRECT", "none"),
    ]
    for txt, rt, tl in extra_router_train:
        router_splits["train"].append({"text": txt, "route": rt, "tool": tl})

    # Write JSONL files
    for split in ("train", "val", "test"):
        RNG.shuffle(sft_splits[split])
        RNG.shuffle(dpo_splits[split])
        RNG.shuffle(router_splits[split])
        for prefix, bucket in (("sft", sft_splits), ("dpo", dpo_splits), ("router", router_splits)):
            path = out_dir / f"{prefix}_{split}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for row in bucket[split]:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = audit_datasets(out_dir)
    print(json.dumps(stats, indent=2))
    return stats


def audit_datasets(data_dir: Path = Path("finetune/data")) -> dict[str, Any]:
    """Audit generated SFT, DPO, and Router datasets for nulls, invalid JSON, and split leakage."""
    summary: dict[str, Any] = {"sft": {}, "dpo": {}, "router": {}, "leakage": {}}
    seen_router_texts: dict[str, set[str]] = {}

    for split in ("train", "val", "test"):
        sft_rows = [json.loads(line) for line in (data_dir / f"sft_{split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        invalid_assistant_json = 0
        for row in sft_rows:
            for msg in row.get("messages", []):
                if msg.get("role") == "assistant":
                    parsed = parse_agent_turn(msg["content"])
                    if parsed.repaired:
                        invalid_assistant_json += 1
        summary["sft"][split] = {"count": len(sft_rows), "invalid_json": invalid_assistant_json}

        dpo_rows = [json.loads(line) for line in (data_dir / f"dpo_{split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        summary["dpo"][split] = {"count": len(dpo_rows)}

        r_rows = [json.loads(line) for line in (data_dir / f"router_{split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        seen_router_texts[split] = {r["text"].strip().lower() for r in r_rows if r.get("text")}
        summary["router"][split] = {
            "count": len(r_rows),
            "routes": dict(Counter(r["route"] for r in r_rows)),
        }

    summary["leakage"]["router_train_val_overlap"] = len(seen_router_texts["train"] & seen_router_texts["val"])
    summary["leakage"]["router_train_test_overlap"] = len(seen_router_texts["train"] & seen_router_texts["test"])
    summary["leakage"]["router_val_test_overlap"] = len(seen_router_texts["val"] & seen_router_texts["test"])
    return summary


if __name__ == "__main__":
    build_datasets()
