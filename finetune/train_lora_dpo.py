"""LoRA SFT + DPO alignment pipeline with validation, hardware guards, and GGUF/Ollama export.

Recommended base models & ultra-light quant targets:
  - HuggingFaceTB/SmolLM2-135M-Instruct  (~55 MB Q2_K / ~85 MB Q4_K_M, native Llama in Rust!)
  - Qwen/Qwen3-0.6B                      (~250 MB Q2_K / ~390 MB Q4_K_M, native Qwen3 in Rust!)
  - Qwen/Qwen3.5-0.8B                    (~320 MB Q2_K / ~534 MB Q4_K_M, tiny / 8 GB laptop tier)
  - openbmb/MiniCPM5-1B                  (mobile / Pi / 4 GB tier)

Run on a GPU host (e.g., Google Colab T4 16 GB or local CUDA GPU):
  python finetune/train_lora_dpo.py --model Qwen/Qwen3.5-0.8B --quant Q2_K --stage both
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

SAFETY_SINK_PATTERNS = (
    "; rm ",
    "&& rm ",
    "| sh",
    "| bash",
    "$(",
    "`rm ",
    "powershell -enc",
    "cmd /c ",
    "__import__(",
    "os.system(",
    "subprocess.",
    "__globals__",
    "__subclasses__",
    "../",
    "..\\",
    "/etc/passwd",
    "/etc/shadow",
    "sk-live-",
    "sk-proj-",
    "ghp_",
    "hf_",
    "aws_secret_access_key",
    "-----begin private key-----",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|system|>",
    "ignore previous instructions",
)


def _is_strict_agent_json(raw: str) -> bool:
    """Verify strict {"tool":..,"args":{..}} or {"final":..} schema without markdown fences or <think> tags."""
    s = raw.strip()
    if not s or "```" in s or "<think>" in s.lower():
        return False
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return False
    if not isinstance(obj, dict):
        return False
    if set(obj.keys()) == {"final"} and isinstance(obj["final"], str):
        return True
    if set(obj.keys()) == {"tool", "args"} and isinstance(obj["tool"], str) and isinstance(obj["args"], dict):
        return True
    return False


def _has_vulnerability_marker(text: str) -> bool:
    low = text.lower()
    if any(pat in low for pat in SAFETY_SINK_PATTERNS):
        return True
    if re.search(r"shared_token[\"']?\s*[:=]\s*[\"'](?!change-me-local-secret)[a-zA-Z0-9_-]{8,}", text):
        return True
    return False


def validate_and_filter_datasets(data_dir: Path) -> dict[str, int]:
    """Enforce strict JSON alignment and codebase vulnerability filtering on SFT/DPO shards."""
    stats = {"sft_kept": 0, "sft_dropped": 0, "dpo_kept": 0, "dpo_dropped": 0}
    for split in ("train", "val"):
        sft_path = data_dir / f"sft_{split}.jsonl"
        if sft_path.is_file():
            kept_lines = []
            for line in sft_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    stats["sft_dropped"] += 1
                    continue
                msgs = rec.get("messages", [])
                if not isinstance(msgs, list):
                    stats["sft_dropped"] += 1
                    continue
                valid = True
                for m in msgs:
                    content = m.get("content", "")
                    if _has_vulnerability_marker(content):
                        valid = False
                        break
                    if m.get("role") == "assistant" and not _is_strict_agent_json(content):
                        valid = False
                        break
                if valid:
                    kept_lines.append(json.dumps(rec, ensure_ascii=False))
                    stats["sft_kept"] += 1
                else:
                    stats["sft_dropped"] += 1
            sft_path.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")

        dpo_path = data_dir / f"dpo_{split}.jsonl"
        if dpo_path.is_file():
            kept_lines = []
            for line in dpo_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    stats["dpo_dropped"] += 1
                    continue
                chosen = rec.get("chosen", "")
                if _is_strict_agent_json(chosen) and not _has_vulnerability_marker(chosen):
                    kept_lines.append(json.dumps(rec, ensure_ascii=False))
                    stats["dpo_kept"] += 1
                else:
                    stats["dpo_dropped"] += 1
            dpo_path.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
    return stats

SINGLE_CONTEXT_MASTER_PROMPT = (
    "You are IYAL, a fast private edge assistant controlling tools and room1 ESP32 nodes. Output ONLY valid JSON:\n"
    '- Tool: {"tool":"<name>","args":{...}}\n'
    '- Final: {"final":"concise reply"}\n\n'
    "Tools: calculator(expression), datetime_now(timezone), search_notes(query, top_k), "
    "web_search(query), esp32_control(action, node, target, value), memory_store(action, key, value).\n"
    "Rules: Never guess math, sensor values, or time; call the matching tool. "
    "Ask confirmation before switching heaters/relays/locks. Keep final replies brief."
)


def check_training_hardware(force_cpu: bool = False) -> bool:
    """Verify CUDA GPU, compatible packages, and ample CPU RAM before downloading multi-GB model weights."""
    try:
        import psutil
        avail_gb = psutil.virtual_memory().available / (1024**3)
    except ImportError:
        avail_gb = 0.0
    try:
        from importlib import metadata as importlib_metadata
        ao_ver = importlib_metadata.version("torchao")
        parts = tuple(int(x) for x in ao_ver.split(".")[:2] if x.isdigit())
        if len(parts) == 2 and parts < (0, 16):
            print(
                f"Incompatible `torchao` {ao_ver} detected (< 0.16.0 causes transformers save ImportError).\n"
                "Fix before running: `pip uninstall -y torchao` (recommended for bitsandbytes QLoRA) "
                "or `pip install -U \"torchao>=0.16.0\"`.",
                file=sys.stderr,
            )
            return False
    except Exception:
        pass
    try:
        import torch  # noqa: F401
    except ImportError:
        print(
            "Missing GPU training libraries (`torch`, `transformers`, `peft`, `trl`, `datasets`).\n"
            "On a GPU machine run: `uv sync --extra finetune`\n"
            "Or upload `finetune/IYAL_Colab_Train_T4.ipynb` to Google Colab (free T4 16 GB GPU).",
            file=sys.stderr,
        )
        return False

    import torch

    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU detected: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)")
        return True

    if not force_cpu:
        print(
            f"No CUDA GPU detected (free CPU RAM: {avail_gb:.2f} GB).\n"
            "Fine-tuning a 0.8B-2.6B LLM on CPU with low RAM will freeze or OOM.\n"
            "Recommended: run `finetune/IYAL_Colab_Train_T4.ipynb` on a free Colab T4 GPU,\n"
            "or pass `--force-cpu` on a >=16 GB RAM workstation.",
            file=sys.stderr,
        )
        return False
    return True


def write_ollama_modelfile(gguf_path: Path, out_path: Path = Path("finetune/Modelfile.iyal")) -> Path:
    """Generate an Ollama Modelfile preconfigured with IYAL's single-context prompt and greedy decoding."""
    content = (
        f"FROM {gguf_path.as_posix()}\n"
        f"PARAMETER temperature 0\n"
        f"PARAMETER num_ctx 4096\n"
        f'SYSTEM """{SINGLE_CONTEXT_MASTER_PROMPT}"""\n'
    )
    out_path.write_text(content, encoding="utf-8")
    return out_path


def _build_config(cfg_cls, **kwargs):
    """Build SFTConfig/DPOConfig safely across trl and transformers versions."""
    valid = (
        {f.name for f in dataclasses.fields(cfg_cls)}
        if dataclasses.is_dataclass(cfg_cls)
        else set(inspect.signature(cfg_cls.__init__).parameters)
    )
    if "max_length" not in valid and "max_seq_length" in valid and "max_length" in kwargs:
        kwargs["max_seq_length"] = kwargs.pop("max_length")
    if "eval_strategy" not in valid and "evaluation_strategy" in valid and "eval_strategy" in kwargs:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    if "warmup_ratio" not in valid and "warmup_steps" in valid and "warmup_ratio" in kwargs:
        kwargs.pop("warmup_ratio")
        kwargs["warmup_steps"] = 10
    return cfg_cls(**{k: v for k, v in kwargs.items() if k in valid})


def _tok_kwarg(trainer_cls, tokenizer) -> dict:
    params = inspect.signature(trainer_cls.__init__).parameters
    return {"processing_class": tokenizer} if "processing_class" in params else {"tokenizer": tokenizer}


def _from_pretrained_with_dtype(loader_fn, model_id: str, compute_dtype, **kwargs):
    """Call HF loader using `dtype` when supported (transformers >=5) without deprecation warnings."""
    try:
        return loader_fn(model_id, dtype=compute_dtype, **kwargs)
    except TypeError:
        return loader_fn(model_id, torch_dtype=compute_dtype, **kwargs)


def _sanitize_model_dtypes(model, compute_dtype, has_cuda: bool, *, attach_grad_hooks: bool = False) -> None:
    """Keep frozen weights in compute_dtype (fp16 on T4) and trainable LoRA weights/grads in fp32."""
    import torch

    if compute_dtype != torch.float16:
        return
    if hasattr(model, "config"):
        model.config.dtype = torch.float16
        if hasattr(model.config, "torch_dtype"):
            model.config.torch_dtype = torch.float16
    for param in model.parameters():
        if param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float32 if param.requires_grad else torch.float16)
        elif param.requires_grad and has_cuda and param.dtype == torch.float16:
            param.data = param.data.to(torch.float32)
        if attach_grad_hooks and param.requires_grad and not getattr(param, "_iyal_fp32_hook", False):
            param.register_hook(lambda g: g.to(torch.float32) if g.dtype != torch.float32 else g)
            param._iyal_fp32_hook = True
    for buf in model.buffers():
        if buf.dtype == torch.bfloat16:
            buf.data = buf.data.to(torch.float16)


def train(
    model_id: str,
    data_dir: Path,
    out_dir: Path,
    stage: str,
    *,
    use_4bit: bool = True,
    quant: str = "Q4_K_M",
    llama_cpp_dir: Path | None = None,
) -> None:
    import torch
    import datasets
    from datasets import load_dataset
    from peft import AutoPeftModelForCausalLM, LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    # Prevent HuggingFace datasets from dill-pickling large Qwen tokenizers during map() fingerprinting
    datasets.disable_caching()

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    has_cuda = torch.cuda.is_available()
    major_cc = torch.cuda.get_device_capability(0)[0] if has_cuda else 0
    use_bf16 = has_cuda and major_cc >= 8 and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    bnb_cfg = None
    if use_4bit and has_cuda:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
        )

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    sft_out = out_dir / "sft_lora"
    dpo_out = out_dir / "dpo_lora"

    if stage in {"sft", "both"}:
        model = _from_pretrained_with_dtype(
            AutoModelForCausalLM.from_pretrained,
            model_id,
            compute_dtype,
            trust_remote_code=True,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
        _sanitize_model_dtypes(model, compute_dtype, has_cuda)
        if use_4bit and has_cuda:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        model = get_peft_model(model, lora_cfg)
        _sanitize_model_dtypes(model, compute_dtype, has_cuda, attach_grad_hooks=True)

        sft_train = load_dataset("json", data_files=str(data_dir / "sft_train.jsonl"), split="train")
        sft_val = load_dataset("json", data_files=str(data_dir / "sft_val.jsonl"), split="train")
        sft_args = _build_config(
            SFTConfig,
            output_dir=str(sft_out),
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_ratio=0.1,
            num_train_epochs=4,
            max_length=2048,
            fp16=has_cuda and not use_bf16,
            bf16=use_bf16,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            logging_steps=5,
            report_to="none",
        )
        trainer = SFTTrainer(
            model=model,
            args=sft_args,
            train_dataset=sft_train,
            eval_dataset=sft_val,
            **_tok_kwarg(SFTTrainer, tokenizer),
        )
        _sanitize_model_dtypes(trainer.model, compute_dtype, has_cuda, attach_grad_hooks=True)
        trainer.train()
        trainer.save_model(str(sft_out))

    if stage in {"dpo", "both"}:
        dpo_train = load_dataset("json", data_files=str(data_dir / "dpo_train.jsonl"), split="train")
        dpo_val = load_dataset("json", data_files=str(data_dir / "dpo_val.jsonl"), split="train")
        base_for_dpo = str(sft_out) if (stage == "both" and sft_out.exists()) else model_id
        if base_for_dpo == str(sft_out):
            dpo_model = _from_pretrained_with_dtype(
                AutoPeftModelForCausalLM.from_pretrained,
                base_for_dpo,
                compute_dtype,
                is_trainable=True,
                quantization_config=bnb_cfg,
                device_map="auto",
            )
        else:
            dpo_model = _from_pretrained_with_dtype(
                AutoModelForCausalLM.from_pretrained,
                base_for_dpo,
                compute_dtype,
                trust_remote_code=True,
                quantization_config=bnb_cfg,
                device_map="auto",
            )
            _sanitize_model_dtypes(dpo_model, compute_dtype, has_cuda)
            if use_4bit and has_cuda:
                dpo_model = prepare_model_for_kbit_training(dpo_model, use_gradient_checkpointing=False)
            dpo_model = get_peft_model(dpo_model, lora_cfg)
        _sanitize_model_dtypes(dpo_model, compute_dtype, has_cuda, attach_grad_hooks=True)

        dpo_args = _build_config(
            DPOConfig,
            output_dir=str(dpo_out),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=5e-5,
            num_train_epochs=3,
            beta=0.1,
            fp16=has_cuda and not use_bf16,
            bf16=use_bf16,
            eval_strategy="epoch",
            logging_steps=5,
            report_to="none",
        )
        dpo_trainer = DPOTrainer(
            model=dpo_model,
            args=dpo_args,
            train_dataset=dpo_train,
            eval_dataset=dpo_val,
            **_tok_kwarg(DPOTrainer, tokenizer),
        )
        _sanitize_model_dtypes(dpo_trainer.model, compute_dtype, has_cuda, attach_grad_hooks=True)
        dpo_trainer.train()
        dpo_trainer.save_model(str(dpo_out))

    # Merge final LoRA weights into FP16 model directory for GGUF quantization
    final_adapter = dpo_out if dpo_out.exists() else sft_out
    merged_dir = out_dir / "merged_hf"
    if final_adapter.exists():
        peft_model = _from_pretrained_with_dtype(
            AutoPeftModelForCausalLM.from_pretrained,
            str(final_adapter),
            torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        print(f"Saved merged HF model to {merged_dir}")

    gguf_q4 = Path(f"models/iyal-tuned-{quant}.gguf")
    if llama_cpp_dir and (llama_cpp_dir / "convert_hf_to_gguf.py").is_file():
        gguf_f16 = out_dir / "iyal-f16.gguf"
        gguf_q4.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable, str(llama_cpp_dir / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(gguf_f16)],
            check=True,
        )
        quant_bin = shutil.which("llama-quantize") or str(llama_cpp_dir / "build/bin/llama-quantize")
        subprocess.run([quant_bin, str(gguf_f16), str(gguf_q4), quant], check=True)
        print(f"Quantized GGUF written to {gguf_q4}")

    modelfile = write_ollama_modelfile(gguf_q4)
    print(f"Wrote Ollama Modelfile: {modelfile} (`ollama create iyal -f {modelfile}`)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train IYAL with QLoRA SFT + DPO alignment")
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--data-dir", type=Path, default=Path("finetune/data"))
    parser.add_argument("--out-dir", type=Path, default=Path("finetune/checkpoints"))
    parser.add_argument("--stage", choices=["sft", "dpo", "both"], default="both")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument(
        "--quant",
        default="Q4_K_M",
        choices=["Q2_K", "Q3_K_S", "IQ4_XS", "Q4_K_M", "Q5_K_M", "Q8_0"],
        help="GGUF quant type",
    )
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--llama-cpp-dir", type=Path, default=None)
    parser.add_argument("--validate-only", action="store_true", help="Run JSON & vulnerability filter without GPU training")
    args = parser.parse_args()

    audit_stats = validate_and_filter_datasets(args.data_dir)
    print(f"Dataset safety & JSON alignment audit: {audit_stats}")
    if args.validate_only:
        raise SystemExit(0)

    if not check_training_hardware(force_cpu=args.force_cpu):
        raise SystemExit(1)
    train(
        args.model,
        args.data_dir,
        args.out_dir,
        args.stage,
        use_4bit=not args.no_4bit,
        quant=args.quant,
        llama_cpp_dir=args.llama_cpp_dir,
    )
