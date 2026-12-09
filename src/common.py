"""
공통 유틸: 프롬프트, 이미지 로딩, 모델 로딩, 생성(추론)
"""
import json
from pathlib import Path

import torch
from PIL import Image

DEFAULT_MODEL = "Qwen/Qwen3-VL-2B-Instruct"

EXTRACT_PROMPT = ("이 영수증 이미지에서 정보를 추출해 JSON으로만 답하세요. "
                  "키: store_name, date(YYYY-MM-DD), time(HH:MM), "
                  "items[name, unit_price, quantity, amount], discount, total, vat, payment_method")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_image(path, max_side=896):
    """이미지 긴 변을 max_side로 제한 → 이미지 토큰 수(=메모리)를 제어"""
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    return img


def build_messages(prompt, answer=None):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return msgs


def pick_dtype():
    """bf16 지원 GPU(A100, RTX30/40)는 bf16, T4 등은 fp16, CPU는 fp32"""
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_model(model_id=DEFAULT_MODEL, adapter=None, load_4bit=False):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = pick_dtype()
    kwargs = {"dtype": dtype, "device_map": "auto" if torch.cuda.is_available() else None}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    processor = AutoProcessor.from_pretrained(model_id)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, processor


@torch.no_grad()
def generate(model, processor, images, prompts, max_new_tokens=512):
    """이미지 여러 장 + 프롬프트 여러 개를 한 번에 생성 (greedy)"""
    tok = processor.tokenizer
    tok.padding_side = "left"  # 생성은 왼쪽 패딩이어야 함
    texts = [processor.apply_chat_template(build_messages(p), tokenize=False, add_generation_prompt=True)
             for p in prompts]
    inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    out = out[:, inputs["input_ids"].shape[1]:]
    return [s.strip() for s in processor.batch_decode(out, skip_special_tokens=True)]
