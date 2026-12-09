"""
폴더 안 영수증 사진 → JSON 예측
실물 영수증 라벨 초안을 만들 때 사용 (예측 결과를 열어서 직접 고치면 정답 라벨이 됨)

예)
  python src/predict.py --images real_test/images --out real_test/labels_draft
"""
import argparse
import json
from pathlib import Path

from common import DEFAULT_MODEL, EXTRACT_PROMPT, generate, load_image, load_model
from metrics import parse_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max_side", type=int, default=896)
    ap.add_argument("--load_4bit", action="store_true")
    args = ap.parse_args()

    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model, processor = load_model(args.model, args.adapter, args.load_4bit)
    for p in paths:
        text = generate(model, processor, [load_image(p, args.max_side)], [EXTRACT_PROMPT])[0]
        obj = parse_json(text) or {"_raw_output": text}
        (out / f"{p.stem}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{p.name} → {out / (p.stem + '.json')}")


if __name__ == "__main__":
    main()
