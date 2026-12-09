"""
Gradio 데모: 영수증 사진 업로드 → JSON 추출 / 질문 답변
발표 영상의 '결과 데모' 장면용

예)
  python src/demo_gradio.py --adapter outputs/lora            # LoRA 모델
  python src/demo_gradio.py --adapter outputs/lora --compare  # 학습 전/후 나란히 비교
  (Colab에서는 --share 를 붙이면 외부 링크가 생성됨)
"""
import argparse
import json

import gradio as gr

from common import DEFAULT_MODEL, EXTRACT_PROMPT, generate, load_model
from metrics import parse_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--compare", action="store_true", help="같은 모델에서 어댑터를 껐다 켜서 비교")
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    model, processor = load_model(args.model, args.adapter, args.load_4bit)

    def run(img, question, use_adapter=True):
        if img is None:
            return "", ""
        img = img.convert("RGB"); img.thumbnail((896, 896))
        prompt = question.strip() or EXTRACT_PROMPT
        if args.adapter and not use_adapter:
            with model.disable_adapter():
                out = generate(model, processor, [img], [prompt])[0]
        else:
            out = generate(model, processor, [img], [prompt])[0]
        obj = parse_json(out)
        pretty = json.dumps(obj, ensure_ascii=False, indent=2) if obj else out
        return pretty

    def infer(img, question):
        after = run(img, question, True)
        before = run(img, question, False) if args.compare else ""
        return after, before

    with gr.Blocks(title="한국어 영수증 VLM") as demo:
        gr.Markdown("## 🧾 한국어 영수증 이해 VLM (Qwen3-VL-2B + LoRA)\n사진을 올리고, 질문을 비워두면 JSON 추출을 합니다.")
        with gr.Row():
            with gr.Column():
                img = gr.Image(type="pil", label="영수증 사진")
                q = gr.Textbox(label="질문 (선택)", placeholder="예: 총 결제 금액은 얼마인가요?")
                btn = gr.Button("실행", variant="primary")
            with gr.Column():
                after = gr.Code(label="LoRA 학습 후", language="json")
                before = gr.Code(label="학습 전 (제로샷)", language="json", visible=args.compare)
        btn.click(infer, [img, q], [after, before])
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
