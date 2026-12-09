"""
results/*_metrics.json 들을 모아 비교표(마크다운) + 막대그래프(PNG) 생성 → 발표 슬라이드용

예)
  python src/compare_results.py --names zeroshot_synth lora_synth zeroshot_real lora_real
"""
import argparse
import json
from pathlib import Path

ROWS = [("json_parse_rate", "JSON 파싱 성공률"), ("field_acc_mean", "필드 평균 정확도"),
        ("acc_total", "합계 금액 정확도"), ("items_f1", "품목 F1"),
        ("item_name_cer", "품목명 CER (↓)"), ("exact_match", "완전 일치율")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--dir", default="results")
    args = ap.parse_args()

    res = {}
    for n in args.names:
        p = Path(args.dir) / f"{n}_metrics.json"
        if p.exists():
            res[n] = json.loads(p.read_text(encoding="utf-8"))
        else:
            print(f"[없음] {p}")
    if not res:
        return

    # 마크다운 표
    head = "| 지표 | " + " | ".join(res) + " |"
    lines = [head, "|" + "---|" * (len(res) + 1)]
    for key, label in ROWS:
        vals = [res[n].get("extract", {}).get(key) for n in res]
        lines.append(f"| {label} | " + " | ".join("-" if v is None else f"{v:.3f}" for v in vals) + " |")
    vals = [res[n].get("qa", {}).get("qa_key_info_acc") for n in res]
    lines.append("| QA 핵심정보 정확도 | " + " | ".join("-" if v is None else f"{v:.3f}" for v in vals) + " |")
    vals = [res[n].get("sec_per_sample") for n in res]
    lines.append("| 추론 시간(초/샘플) | " + " | ".join("-" if v is None else f"{v}" for v in vals) + " |")
    table = "\n".join(lines)
    Path(args.dir, "comparison.md").write_text(table, encoding="utf-8")
    print(table)

    # 막대그래프
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    for f in ["Malgun Gothic", "NanumGothic", "AppleGothic", "Noto Sans CJK KR"]:
        try:
            matplotlib.font_manager.findfont(f, fallback_to_default=False)
            plt.rcParams["font.family"] = f
            break
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False
    keys = [k for k, _ in ROWS if k != "item_name_cer"]
    labels = [l for k, l in ROWS if k != "item_name_cer"]
    x = np.arange(len(keys)); w = 0.8 / len(res)
    plt.figure(figsize=(9, 4))
    for i, n in enumerate(res):
        plt.bar(x + i * w, [res[n].get("extract", {}).get(k, 0) for k in keys], w, label=n)
    plt.xticks(x + w * (len(res) - 1) / 2, labels, fontsize=9)
    plt.ylim(0, 1.05); plt.legend(fontsize=8); plt.grid(axis="y", alpha=.3); plt.tight_layout()
    plt.savefig(Path(args.dir) / "comparison.png", dpi=150)
    print(f"→ {args.dir}/comparison.md, comparison.png")


if __name__ == "__main__":
    main()
