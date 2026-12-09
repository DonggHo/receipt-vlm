"""
테스트셋 평가 (제로샷 / LoRA 학습 후 비교용)

예)
  # 제로샷(학습 전)
  python src/evaluate.py --data data/test/test.jsonl --name zeroshot_synth
  # LoRA 학습 후
  python src/evaluate.py --data data/test/test.jsonl --adapter outputs/lora --name lora_synth
  # 실물 영수증
  python src/evaluate.py --data real_test/test.jsonl --adapter outputs/lora --name lora_real

결과: results/<name>_preds.jsonl, results/<name>_metrics.json
"""
import argparse
import json
import time
from pathlib import Path

from tqdm import tqdm

from common import DEFAULT_MODEL, generate, load_image, load_model, read_jsonl, write_jsonl
from metrics import evaluate_extraction, evaluate_qa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="평가할 jsonl (image 경로는 jsonl 기준 상대경로)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None, help="LoRA 어댑터 폴더 (없으면 제로샷)")
    ap.add_argument("--name", required=True, help="결과 파일 이름")
    ap.add_argument("--task", choices=["extract", "qa", "all"], default="all")
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N개만 평가 (시간 부족할 때)")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_side", type=int, default=896)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    root = Path(args.data).parent
    rows = read_jsonl(args.data)
    if args.task != "all":
        rows = [r for r in rows if r["task"] == args.task]
    if args.limit:
        ext = [r for r in rows if r["task"] == "extract"][:args.limit]
        qa = [r for r in rows if r["task"] == "qa"][:args.limit]
        rows = ext + qa
    print(f"평가 샘플 {len(rows)}개 (adapter={args.adapter})")

    model, processor = load_model(args.model, args.adapter, args.load_4bit)
    preds = []
    t0 = time.time()
    for i in tqdm(range(0, len(rows), args.batch_size)):
        batch = rows[i:i + args.batch_size]
        imgs = [load_image(root / r["image"], args.max_side) for r in batch]
        outs = generate(model, processor, imgs, [r["prompt"] for r in batch], args.max_new_tokens)
        preds.extend(outs)
    sec_per_img = (time.time() - t0) / max(1, len(rows))

    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / f"{args.name}_preds.jsonl",
                [{**r, "prediction": p} for r, p in zip(rows, preds)])

    metrics = {"name": args.name, "adapter": args.adapter, "sec_per_sample": round(sec_per_img, 2)}
    ext = [(p, json.loads(r["answer"])) for r, p in zip(rows, preds) if r["task"] == "extract"]
    qa = [(p, r["answer"]) for r, p in zip(rows, preds) if r["task"] == "qa"]
    if ext:
        metrics["extract"] = evaluate_extraction([p for p, _ in ext], [g for _, g in ext])
    if qa:
        metrics["qa"] = evaluate_qa([p for p, _ in qa], [g for _, g in qa])
    (out_dir / f"{args.name}_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                                       encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
