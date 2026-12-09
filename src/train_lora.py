"""
Qwen3-VL LoRA 파인튜닝

- 비전 인코더(ViT)는 고정, 언어 모델의 attention/MLP 선형층에만 LoRA 부착
- 손실은 정답(assistant) 토큰에만 계산 (프롬프트·이미지 토큰은 -100으로 마스킹)
- T4(16GB): --load_4bit 권장 (QLoRA)

예)
  python src/train_lora.py --train data/synth/train.jsonl --out outputs/lora
  python src/train_lora.py --train data/synth/train.jsonl --out outputs/lora --load_4bit --max_samples 1200
  # 합성 + 실물 소량 섞기 (실험 C)
  python src/train_lora.py --train data/synth/train.jsonl real_test/train_real.jsonl --out outputs/lora_mix
"""
import argparse
import json
import os
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments

from common import DEFAULT_MODEL, build_messages, load_image, pick_dtype, read_jsonl


class ReceiptDataset(Dataset):
    def __init__(self, jsonl_paths, max_samples=0, seed=42):
        self.rows = []
        for p in jsonl_paths:
            root = Path(p).parent
            for r in read_jsonl(p):
                r["image_path"] = str(root / r["image"])
                self.rows.append(r)
        random.Random(seed).shuffle(self.rows)
        if max_samples:
            self.rows = self.rows[:max_samples]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


class Collator:
    """이미지+대화 → input_ids / pixel_values / labels. 정답 토큰만 학습"""

    def __init__(self, processor, max_side=896, max_length=2048):
        self.p = processor
        self.max_side = max_side
        self.max_length = max_length
        self.p.tokenizer.padding_side = "right"
        # assistant 답변이 시작되는 위치를 찾기 위한 토큰 패턴
        self.resp_ids = self.p.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def _find_last(self, seq, pat):
        for s in range(len(seq) - len(pat), -1, -1):
            if seq[s:s + len(pat)] == pat:
                return s + len(pat)
        return None

    def __call__(self, batch):
        texts = [self.p.apply_chat_template(build_messages(r["prompt"], r["answer"]), tokenize=False)
                 for r in batch]
        images = [load_image(r["image_path"], self.max_side) for r in batch]
        enc = self.p(text=texts, images=images, padding=True, return_tensors="pt")
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        for b in range(labels.shape[0]):
            ids = enc["input_ids"][b].tolist()
            start = self._find_last(ids, self.resp_ids)
            if start is None:
                labels[b] = -100  # 패턴을 못 찾으면 이 샘플은 학습 제외
            else:
                labels[b, :start] = -100
        enc["labels"] = labels
        if enc["input_ids"].shape[1] > self.max_length:
            print(f"[경고] 시퀀스 길이 {enc['input_ids'].shape[1]} > {self.max_length} → --max_side를 줄이세요")
        return enc


def plot_loss(log_history, out_dir):
    steps = [h["step"] for h in log_history if "loss" in h]
    losses = [h["loss"] for h in log_history if "loss" in h]
    if not steps:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 3.5))
    plt.plot(steps, losses, marker="o", ms=3)
    plt.xlabel("step"); plt.ylabel("train loss"); plt.title("LoRA training loss")
    plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(Path(out_dir) / "loss_curve.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True, help="학습 jsonl (여러 개 가능)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="outputs/lora")
    ap.add_argument("--max_samples", type=int, default=0, help="학습 샘플 수 제한 (시간 부족할 때)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--max_side", type=int, default=896)
    ap.add_argument("--load_4bit", action="store_true", help="QLoRA (T4 권장)")
    ap.add_argument("--save_steps", type=int, default=100)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = pick_dtype()
    print(f"dtype={dtype}, cuda={torch.cuda.is_available()}")
    kwargs = {"dtype": dtype, "device_map": "auto" if torch.cuda.is_available() else None}
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    processor = AutoProcessor.from_pretrained(args.model)

    if args.load_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    # 언어 모델 쪽 선형층만 (비전 인코더 'visual'은 제외)
    lora_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
        task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    ds = ReceiptDataset(args.train, args.max_samples)
    print(f"학습 샘플: {len(ds)}")

    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=5,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        gradient_checkpointing=False,  # 위에서 이미 설정
        remove_unused_columns=False,
        dataloader_num_workers=0 if os.name == "nt" else 2,  # Windows는 0
        report_to="none",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds,
                      data_collator=Collator(processor, args.max_side))

    last_ckpt = None
    ckpts = sorted(Path(args.out).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if ckpts:
        last_ckpt = str(ckpts[-1])
        print(f"체크포인트에서 이어서 학습: {last_ckpt}")
    trainer.train(resume_from_checkpoint=last_ckpt)

    model.save_pretrained(args.out)
    processor.save_pretrained(args.out)
    Path(args.out, "loss_log.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    plot_loss(trainer.state.log_history, args.out)
    print(f"저장 완료 → {args.out} (loss_curve.png 포함)")


if __name__ == "__main__":
    main()
