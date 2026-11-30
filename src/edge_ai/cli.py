"""Command-line interface for Edge-AI agent, hardware diagnostics, RAG, ESP32, and benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from edge_ai.agent import EdgeAgent
from edge_ai.config import AgentConfig
from edge_ai.hardware import detect_device, recommend_model
from edge_ai.prompts import SINGLE_CONTEXT_MASTER_PROMPT


def _cli_confirm(tool_name: str, args: dict[str, Any], reason: str) -> bool:
    print(f"\n[SAFETY CONFIRM] {reason} ({tool_name} {json.dumps(args)})", flush=True)
    try:
        ans = input("Allow this action? [y/N]: ").strip().lower()
    except EOFError:
        return False
    return ans in {"y", "yes"}


def _build_agent(args: argparse.Namespace) -> EdgeAgent:
    cfg = AgentConfig(
        backend=args.backend,
        model=args.model,
        model_path=args.model_path,
        allow_online=bool(getattr(args, "online", False)),
        thinking_mode=getattr(args, "think", "auto"),
        data_dir=Path(args.data_dir),
    )
    return EdgeAgent(cfg, confirmation_handler=_cli_confirm)


def _cmd_hardware() -> int:
    prof = detect_device()
    rec = recommend_model(prof)
    print("=== Device Profile ===")
    print(f"OS / Arch       : {prof.os_name} ({prof.machine})")
    print(f"RAM (Avail/Tot) : {prof.available_ram_gb:.2f} GB / {prof.total_ram_gb:.2f} GB")
    print(f"CPU Cores       : {prof.physical_cores} physical / {prof.logical_cores} logical")
    print(f"Battery         : {'On battery' if prof.on_battery else 'Plugged / Desktop'}" + (f" ({prof.battery_percent:.0f}%)" if prof.battery_percent is not None else ""))
    print("\n=== Auto-Selected Tier & Settings ===")
    print(f"Tier            : {rec.tier.value}")
    print(f"Primary Model   : {rec.primary_model} ({rec.quant}) -> Ollama `{rec.ollama_tag}` | HF `{rec.hf_repo}`")
    print(f"Estimated RAM   : ~{rec.estimated_ram_mb} MB")
    print(f"Speed Flags     : n_ctx={rec.n_ctx}, n_threads={rec.n_threads}, kv_cache={rec.kv_cache}, flash_attn={rec.flash_attn}")
    print(f"Neural Router   : {rec.use_neural_router} (router={rec.router_model})")
    print(f"Why             : {rec.reason}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    agent = _build_agent(args)
    print(f"[backend={agent.backend.name} model={agent.backend.model_name} tier={agent.recommendation.tier.value}]", flush=True)
    res = agent.run(args.query, session_id=args.session)
    print(f"\nAnswer ({res.route.route}, {res.tool_calls_made} tool(s), {res.total_latency_ms} ms, {res.avg_tokens_per_sec} tok/s):")
    print(res.final_answer)
    if args.trace:
        for s in res.steps:
            print(f"  step {s.step}: kind={s.parsed.kind} tool={s.parsed.tool} args={s.parsed.args} result={s.tool_result}")
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    agent = _build_agent(args)
    print(f"{agent.config.ai_name} interactive chat [backend={agent.backend.name} | model={agent.backend.model_name} | tier={agent.recommendation.tier.value}]")
    print("Commands: /stats /nodes /memory /online on|off /think on|off|auto /quit")
    last_stats = ""
    while True:
        try:
            user_in = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0
        if not user_in:
            continue
        if user_in == "/quit":
            return 0
        if user_in == "/stats":
            print(last_stats or "No turns yet.")
            continue
        if user_in == "/nodes":
            print("ESP32 nodes:", agent.esp32.list_nodes(), agent.esp32.get_sim_state("room1"))
            continue
        if user_in == "/memory":
            print("Saved facts:", agent.memory.list_facts())
            continue
        if user_in.startswith("/online "):
            flag = user_in.split(maxsplit=1)[1].lower() == "on"
            agent.set_online(flag)
            print(f"Online search: {flag}")
            continue
        if user_in.startswith("/think "):
            mode = user_in.split(maxsplit=1)[1].lower()
            if mode in {"on", "off", "auto"}:
                agent.router.thinking_mode = mode
                print(f"Thinking mode: {mode}")
            continue

        res = agent.run(user_in, session_id=args.session)
        print(f"{agent.config.ai_name}> {res.final_answer}")
        last_stats = (
            f"route={res.route.route} thinking={res.route.use_thinking} "
            f"tools={res.tool_calls_made} total={res.total_latency_ms}ms "
            f"ttft={res.avg_ttft_ms}ms tps={res.avg_tokens_per_sec}"
        )


def _cmd_ingest(args: argparse.Namespace) -> int:
    agent = _build_agent(args)
    target = Path(args.path)
    if not target.exists():
        print(f"Path not found: {target}", file=sys.stderr)
        return 1
    added = agent.rag.ingest_path(target)
    print(f"Ingested {added} chunk(s) into {agent.rag.db_path} (total chunks: {agent.rag.count_chunks()}).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="edge-ai", description="Zero-lag lightweight LLM + ReAct agent")
    parser.add_argument("--backend", default="auto", choices=["auto", "ollama", "llamacpp", "llama_server", "openai", "mock"])
    parser.add_argument("--model", default=None, help="Ollama tag or model name override")
    parser.add_argument("--model-path", default=None, help="Path to local .gguf file for llama.cpp")
    parser.add_argument("--data-dir", default=".edge_ai", help="SQLite memory & RAG directory")
    parser.add_argument("--online", action="store_true", help="Allow web_search tool (offline by default)")
    parser.add_argument("--think", default="auto", choices=["auto", "on", "off"], help="Reasoning toggle")
    parser.add_argument("--session", default="default", help="Conversation session ID")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("hardware", help="Inspect device hardware and auto-selected model tier")
    sub.add_parser("prompt", help="Print the compact single-context master prompt")

    p_run = sub.add_parser("run", help="Run a single query through the agent")
    p_run.add_argument("query", help="User prompt")
    p_run.add_argument("--trace", action="store_true", help="Print tool step trace")

    sub.add_parser("chat", help="Start interactive agent REPL")

    p_ingest = sub.add_parser("ingest", help="Ingest notes/docs/PDFs into local SQLite RAG")
    p_ingest.add_argument("path", help="File or directory path")

    p_bench = sub.add_parser("bench", help="Run the 50-prompt benchmark suite")
    p_bench.add_argument("--prompts", default="benchmarks/prompts_50.json")
    p_bench.add_argument("--out", default=None)

    p_ui = sub.add_parser("ui", help="Start the local IYAL web UI & SSE streaming server")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 for phone LAN access)")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--open", action="store_true", help="Open browser after server binds")

    sub.add_parser("setup", help="Print exact Ollama & llama.cpp setup commands for this device")

    args = parser.parse_args(argv)
    if args.command == "hardware":
        return _cmd_hardware()
    if args.command == "setup":
        rec = recommend_model(detect_device())
        print(f"Recommended tier : {rec.tier.value} ({rec.primary_model} {rec.quant})")
        print(f"1) Ollama        : ollama pull {rec.ollama_tag} && iyal --backend ollama --model {rec.ollama_tag} ui")
        print(
            f"2) llama-server  : llama-server -hf {rec.hf_repo} -c {rec.n_ctx} -t {rec.n_threads} "
            f"-ctk {rec.kv_cache} -ctv {rec.kv_cache} -fa on --port 8080"
        )
        print("   Then launch   : iyal --backend llama_server ui")
        return 0
    if args.command == "ui":
        from edge_ai.server import serve_ui

        cfg = AgentConfig(
            backend=args.backend,
            model=args.model,
            model_path=args.model_path,
            allow_online=bool(args.online),
            thinking_mode=args.think,
            data_dir=Path(args.data_dir),
        )
        serve_ui(cfg, host=args.host, port=args.port, open_browser=bool(args.open))
        return 0
    if args.command == "prompt":
        print(SINGLE_CONTEXT_MASTER_PROMPT)
        return 0
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "chat":
        return _cmd_chat(args)
    if args.command == "ingest":
        return _cmd_ingest(args)
    if args.command == "bench":
        from edge_ai.benchmark_runner import run_suite

        return run_suite(
            prompts_path=Path(args.prompts),
            backend_kind=args.backend,
            model=args.model,
            model_path=args.model_path,
            out_path=Path(args.out) if args.out else None,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
