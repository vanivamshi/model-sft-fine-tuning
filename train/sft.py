"""Full-parameter SFT of Qwen2.5-1.5B (base) on the verified synthetic set.

Loss is computed on the completion only (prompt tokens are masked).

    accelerate launch train/sft.py --data data/sft/train.jsonl --out ckpt/sft-62k
    python train/sft.py --data data/sft/train.jsonl --out ckpt/sft-lora --lora   # small GPU
"""
import argparse

from datasets import load_dataset
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--data", default="data/sft/train.jsonl")
    p.add_argument("--out", default="ckpt/sft")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch", type=int, default=8, help="per-device batch size")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lora", action="store_true")
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args()

    ds = load_dataset("json", data_files=a.data, split="train")
    ds = ds.select_columns(["prompt", "completion"])
    split = ds.train_test_split(test_size=min(500, len(ds) // 50), seed=a.seed)

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    cfg = SFTConfig(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        learning_rate=a.lr if not a.lora else max(a.lr, 1e-4),
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # float < 1 = ratio of total steps (warmup_ratio was removed in transformers 5)
        weight_decay=0.0,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum,
        gradient_checkpointing=True,
        bf16=True,
        max_length=a.max_len,
        completion_only_loss=True,
        packing=False,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="epoch",
        save_total_limit=2,
        seed=a.seed,
        report_to="wandb" if a.wandb else "none",
        model_init_kwargs={"torch_dtype": "bfloat16", "attn_implementation": "sdpa"},
    )

    peft_config = None
    if a.lora:
        from peft import LoraConfig
        peft_config = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, task_type="CAUSAL_LM",
                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                 "gate_proj", "up_proj", "down_proj"])

    trainer = SFTTrainer(model=a.model, args=cfg, train_dataset=split["train"],
                         eval_dataset=split["test"], processing_class=tok,
                         peft_config=peft_config)
    trainer.train()

    if a.lora:
        trainer.model = trainer.model.merge_and_unload()
    trainer.save_model(f"{a.out}/final")
    tok.save_pretrained(f"{a.out}/final")
    print(f"saved to {a.out}/final")


if __name__ == "__main__":
    main()
