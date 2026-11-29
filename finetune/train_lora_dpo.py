"""LoRA SFT + DPO alignment pipeline for sub-3B tool-calling edge agents.

Recommended base models:
  - openbmb/MiniCPM5-1B      (mobile / Pi / 4 GB tier)
  - LiquidAI/LFM2.5-2.6B     (8 GB laptop tier)
  - Qwen/Qwen3.5-0.8B / 4B   (tiny router or 16 GB workstation)

Install optional deps before training on a GPU host:
  uv sync --extra finetune
"""

from __future__ import annotations

import argparse
from pathlib import Path


def train(model_id: str, data_dir: Path, out_dir: Path, stage: str) -> None:
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, device_map="auto")
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    if stage in {"sft", "both"}:
        sft_ds = load_dataset("json", data_files=str(data_dir / "sft_train.jsonl"), split="train")
        sft_args = SFTConfig(
            output_dir=str(out_dir / "sft_lora"),
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            num_train_epochs=3,
            max_length=2048,
            logging_steps=10,
        )
        trainer = SFTTrainer(model=model, args=sft_args, train_dataset=sft_ds, peft_config=lora_cfg, processing_class=tokenizer)
        trainer.train()
        trainer.save_model(str(out_dir / "sft_lora"))

    if stage in {"dpo", "both"}:
        dpo_ds = load_dataset("json", data_files=str(data_dir / "dpo_train.jsonl"), split="train")
        dpo_args = DPOConfig(
            output_dir=str(out_dir / "dpo_lora"),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=5e-5,
            num_train_epochs=2,
            beta=0.1,
            logging_steps=5,
        )
        dpo_trainer = DPOTrainer(model=model, args=dpo_args, train_dataset=dpo_ds, peft_config=lora_cfg, processing_class=tokenizer)
        dpo_trainer.train()
        dpo_trainer.save_model(str(out_dir / "dpo_lora"))

    print("Training finished. Convert merged weights to Q4_K_M GGUF via llama.cpp convert_hf_to_gguf.py + llama-quantize.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="openbmb/MiniCPM5-1B")
    parser.add_argument("--data-dir", type=Path, default=Path("finetune/data"))
    parser.add_argument("--out-dir", type=Path, default=Path("finetune/checkpoints"))
    parser.add_argument("--stage", choices=["sft", "dpo", "both"], default="both")
    args = parser.parse_args()
    train(args.model, args.data_dir, args.out_dir, args.stage)
