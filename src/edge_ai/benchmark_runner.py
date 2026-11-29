"""50-prompt benchmark runner measuring TTFT, tokens/sec, peak RAM, JSON validity, and tool accuracy."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psutil

from edge_ai.agent import EdgeAgent
from edge_ai.config import AgentConfig


@dataclass
class PromptCaseResult:
    id: str
    category: str
    passed: bool
    expected_route: str
    actual_route: str
    expected_tools: list[str]
    actual_tools: list[str]
    latency_ms: float
    ttft_ms: float
    tokens_per_sec: float
    repaired_json: bool
    notes: str = ""


def _seed_sample_notes(agent: EdgeAgent) -> None:
    agent.rag.ingest_text(
        "notes/esp32_wiring.md",
        (
            "ESP32 Room1 Wiring Guide:\n"
            "- Fan relay is connected to GPIO 26 (active high).\n"
            "- DHT22 temperature sensor is on GPIO 4.\n"
            "- Safe room temperature threshold for auto cooling is 30C.\n"
            "- Maximum servo angle for vent louver is 120 degrees.\n"
        ),
    )
    agent.rag.ingest_text(
        "notes/budget_2026.md",
        (
            "Edge Hardware Budget Notes:\n"
            "- Raspberry Pi 5 8GB costs $80.\n"
            "- ESP32-S3 DevKit costs $8.\n"
            "- Local MQTT Mosquitto broker runs on port 1883 offline.\n"
        ),
    )


def run_suite(
    *,
    prompts_path: Path = Path("benchmarks/prompts_50.json"),
    backend_kind: str = "mock",
    model: str | None = None,
    model_path: str | None = None,
    out_path: Path | None = None,
) -> int:
    """Execute the 50-prompt evaluation suite and print a scorecard."""
    cases = json.loads(prompts_path.read_text(encoding="utf-8"))
    proc = psutil.Process()

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = AgentConfig(
            backend=backend_kind,  # type: ignore[arg-type]
            model=model,
            model_path=model_path,
            data_dir=Path(tmpdir) / "bench_db",
            allow_online=False,
            enable_self_check=False,
        )
        agent = EdgeAgent(cfg)
        _seed_sample_notes(agent)

        results: list[PromptCaseResult] = []
        peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

        for idx, case in enumerate(cases):
            # Reset simulated sensor temperature before conditional tests
            agent.esp32.set_sim_sensor("room1", "temp", float(case.get("sim_temp", 32.4)))
            res = agent.run(case["prompt"], session_id=f"bench_{idx}")
            peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))

            actual_tools = [s.parsed.tool for s in res.steps if s.parsed.tool]
            expected_tools: list[str] = case.get("expected_tools", [])
            repaired = any(s.parsed.repaired for s in res.steps)

            tool_ok = True
            if expected_tools:
                tool_ok = all(t in actual_tools for t in expected_tools)
            elif case["category"] == "direct":
                tool_ok = len(actual_tools) == 0

            answer_ok = True
            must_contain = case.get("must_contain", [])
            lower_ans = res.final_answer.lower()
            if must_contain:
                answer_ok = any(str(tok).lower() in lower_ans for tok in must_contain)

            passed = tool_ok and answer_ok and bool(res.final_answer.strip())
            notes = "" if passed else f"tool_ok={tool_ok}, answer_ok={answer_ok}, ans={res.final_answer[:80]}"

            results.append(
                PromptCaseResult(
                    id=case["id"],
                    category=case["category"],
                    passed=passed,
                    expected_route=case["expected_route"],
                    actual_route=res.route.route,
                    expected_tools=expected_tools,
                    actual_tools=actual_tools,
                    latency_ms=res.total_latency_ms,
                    ttft_ms=res.avg_ttft_ms,
                    tokens_per_sec=res.avg_tokens_per_sec,
                    repaired_json=repaired,
                    notes=notes,
                )
            )

    total = len(results)
    passed_cnt = sum(1 for r in results if r.passed)
    valid_json_cnt = sum(1 for r in results if not r.repaired_json)
    avg_ttft = round(sum(r.ttft_ms for r in results) / max(1, total), 2)
    avg_tps = round(sum(r.tokens_per_sec for r in results) / max(1, total), 2)
    avg_lat = round(sum(r.latency_ms for r in results) / max(1, total), 2)

    summary: dict[str, Any] = {
        "total_prompts": total,
        "passed": passed_cnt,
        "pass_rate_pct": round(100.0 * passed_cnt / max(1, total), 1),
        "strict_json_rate_pct": round(100.0 * valid_json_cnt / max(1, total), 1),
        "avg_ttft_ms": avg_ttft,
        "avg_latency_ms": avg_lat,
        "avg_tokens_per_sec": avg_tps,
        "peak_process_rss_mb": round(peak_rss_mb, 1),
        "by_category": {
            cat: {
                "total": sum(1 for r in results if r.category == cat),
                "passed": sum(1 for r in results if r.category == cat and r.passed),
            }
            for cat in ("direct", "tool", "multistep")
        },
        "failures": [asdict(r) for r in results if not r.passed],
    }

    print("=== IYAL (Edge-AI) 50-Prompt Benchmark Scorecard ===")
    print(f"Backend        : {backend_kind}")
    print(f"Prompts Passed : {passed_cnt}/{total} ({summary['pass_rate_pct']}%)")
    print(f"Strict JSON    : {valid_json_cnt}/{total} ({summary['strict_json_rate_pct']}%)")
    print(f"By Category    : {summary['by_category']}")
    print(f"Avg TTFT       : {avg_ttft} ms | Avg Latency: {avg_lat} ms | Avg Speed: {avg_tps} tok/s")
    print(f"Peak RSS RAM   : {summary['peak_process_rss_mb']} MB")

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved report   : {out_path}")

    return 0 if passed_cnt == total else 1
