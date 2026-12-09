"""
실물 영수증 (images/ + labels/) → 평가·학습용 jsonl

real_test/
  images/  r001.jpg, r002.jpg ...
  labels/  r001.json, r002.json ...   (스키마는 합성 데이터와 동일)

예)
  python src/build_jsonl.py --root real_test                     # 전부 test.jsonl
  python src/build_jsonl.py --root real_test --n_train 10         # 10장은 train_real.jsonl(실험 C), 나머지 test.jsonl
"""
import argparse
import json
import random
from pathlib import Path

from common import EXTRACT_PROMPT, write_jsonl

QA_TEMPLATES = [
    ("총 결제 금액은 얼마인가요?", lambda l: f"총 결제 금액은 {l['total']:,}원입니다."),
    ("어느 가게의 영수증인가요?", lambda l: f"{l['store_name']}의 영수증입니다."),
    ("몇 종류의 상품을 샀나요?", lambda l: f"{len(l['items'])}종류의 상품을 샀습니다."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="real_test")
    ap.add_argument("--n_train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    pairs = []
    for lp in sorted((root / "labels").glob("*.json")):
        imgs = [p for p in (root / "images").glob(lp.stem + ".*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        if not imgs:
            print(f"[건너뜀] 이미지 없음: {lp.name}")
            continue
        label = json.loads(lp.read_text(encoding="utf-8"))
        label.pop("store_type", None)
        pairs.append((imgs[0], label))
    random.Random(args.seed).shuffle(pairs)

    def rows_for(items):
        rows = []
        for img, label in items:
            rel = img.relative_to(root).as_posix()
            rows.append({"id": f"{img.stem}_extract", "image": rel, "task": "extract",
                         "prompt": EXTRACT_PROMPT, "answer": json.dumps(label, ensure_ascii=False)})
            q, f = random.choice(QA_TEMPLATES)
            rows.append({"id": f"{img.stem}_qa", "image": rel, "task": "qa", "prompt": q, "answer": f(label)})
        return rows

    train, test = pairs[:args.n_train], pairs[args.n_train:]
    if train:
        write_jsonl(root / "train_real.jsonl", rows_for(train))
    write_jsonl(root / "test.jsonl", rows_for(test))
    print(f"실물 train {len(train)}장, test {len(test)}장")


if __name__ == "__main__":
    main()
