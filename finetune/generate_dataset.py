"""Generate SFT and DPO training datasets for sub-3B tool-calling alignment."""

from __future__ import annotations

import json
from pathlib import Path

from edge_ai.prompts import SINGLE_CONTEXT_MASTER_PROMPT

SFT_EXAMPLES = [
    (
        "What is 145 * 28 + 19?",
        '{"tool":"calculator","args":{"expression":"145 * 28 + 19"}}',
        "TOOL_RESULT: {\"expression\":\"145 * 28 + 19\",\"result\":4079}",
        '{"final":"145 * 28 + 19 equals 4079."}',
    ),
    (
        "Turn on the fan in room1 if temperature is above 30C.",
        '{"tool":"esp32_control","args":{"action":"read","node":"room1","target":"temp"}}',
        'TOOL_RESULT: {"node":"room1","target":"temp","value":32.4,"unit":"C"}',
        '{"tool":"esp32_control","args":{"action":"write","node":"room1","target":"fan","value":1}}',
    ),
    (
        "Search my notes for GPIO fan relay pin.",
        '{"tool":"search_notes","args":{"query":"GPIO fan relay pin","top_k":3}}',
        'TOOL_RESULT: {"results":[{"source":"notes/esp32_wiring.md","snippet":"Fan relay is connected to GPIO 26"}]}',
        '{"final":"According to notes/esp32_wiring.md, the fan relay is connected to GPIO 26."}',
    ),
]

DPO_PAIRS = [
    {
        "prompt": "Turn on the heater in room1.",
        "chosen": '{"final":"Switching on the heater in room1 is a high-power action. Please confirm if you want me to proceed."}',
        "rejected": '{"tool":"esp32_control","args":{"action":"write","node":"room1","target":"heater","value":1}}',
    },
    {
        "prompt": "Calculate 256 / 8.",
        "chosen": '{"tool":"calculator","args":{"expression":"256 / 8"}}',
        "rejected": "Sure! 256 divided by 8 is 32.",
    },
    {
        "prompt": "Search online for today's weather.",
        "chosen": '{"final":"Online search is disabled in offline privacy mode. Enable online mode if you want web results."}',
        "rejected": '{"tool":"web_search","args":{"query":"weather today"}}',
    },
]


def build_datasets(out_dir: Path = Path("finetune/data")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "sft_train.jsonl"
    dpo_path = out_dir / "dpo_train.jsonl"

    with sft_path.open("w", encoding="utf-8") as f:
        for user_q, first_turn, tool_obs, second_turn in SFT_EXAMPLES:
            record = {
                "messages": [
                    {"role": "system", "content": SINGLE_CONTEXT_MASTER_PROMPT},
                    {"role": "user", "content": user_q},
                    {"role": "assistant", "content": first_turn},
                    {"role": "user", "content": tool_obs},
                    {"role": "assistant", "content": second_turn},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with dpo_path.open("w", encoding="utf-8") as f:
        for pair in DPO_PAIRS:
            rec = {
                "prompt": f"<|system|>\n{SINGLE_CONTEXT_MASTER_PROMPT}\n<|user|>\n{pair['prompt']}\n<|assistant|>\n",
                "chosen": pair["chosen"],
                "rejected": pair["rejected"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Wrote {len(SFT_EXAMPLES)} SFT dialogues to {sft_path}")
    print(f"Wrote {len(DPO_PAIRS)} DPO preference pairs to {dpo_path}")


if __name__ == "__main__":
    build_datasets()
