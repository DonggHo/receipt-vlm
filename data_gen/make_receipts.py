#!/usr/bin/env python3
"""
합성 한국어 영수증 데이터 생성기
--------------------------------
영수증 이미지(.jpg)와 정답 라벨(.json)을 동시에 만들고,
VLM 파인튜닝용 학습 파일(train.jsonl / val.jsonl)까지 생성한다.

사용 예)
    python make_receipts.py --n 20 --out data/sample          # 샘플 20장
    python make_receipts.py --n 1500 --out data/synth          # 학습용 1500장
    python make_receipts.py --n 1500 --font_dir fonts/          # 폰트 폴더 지정
    python make_receipts.py --n 100 --out data/test --split test --seed 2026   # 합성 테스트셋

필요 라이브러리: pip install pillow numpy
"""
import argparse
import json
import math
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

# ─────────────────────────────────────────────────────────────
# 1. 가게 / 상품 사전  (가상의 상호명만 사용)
# ─────────────────────────────────────────────────────────────
STORES = {
    "편의점": {
        "names": ["하루편의점 삼선점", "모퉁이마켓 성북점", "별빛24 혜화점", "늘봄편의점 돈암점",
                  "새벽마트24 안암점", "동네가게 정릉점"],
        "items": [("삼각김밥 참치마요", 1500), ("삼각김밥 전주비빔", 1500), ("바나나우유", 1700),
                  ("생수 500ml", 900), ("컵라면 매운맛", 1300), ("도시락 제육볶음", 4900),
                  ("초코과자", 1800), ("아이스아메리카노", 1500), ("감자칩 오리지널", 2000),
                  ("캔커피 라떼", 1400), ("샌드위치 햄치즈", 3200), ("콜라 500ml", 2100),
                  ("젤리 복숭아맛", 1200), ("핫바 매운맛", 2500), ("우유 200ml", 1000)],
        "qty": (1, 3), "n_items": (1, 6),
    },
    "카페": {
        "names": ["구름커피", "달빛카페 성신여대점", "오후세시 로스터리", "카페 소란", "커피한잔 혜화",
                  "작은정원 카페"],
        "items": [("아메리카노", 4500), ("아이스 아메리카노", 4800), ("카페라떼", 5000),
                  ("바닐라라떼", 5500), ("카푸치노", 5000), ("콜드브루", 5300), ("녹차라떼", 5500),
                  ("자몽에이드", 6000), ("레몬티", 5000), ("치즈케이크", 6500), ("크로플", 5800),
                  ("초코머핀", 4200), ("스콘", 3800), ("허니브레드", 7500)],
        "qty": (1, 3), "n_items": (1, 5),
    },
    "식당": {
        "names": ["온기식당", "소담김밥", "바다회관", "한솥밥상 성북점", "할매국밥", "명동칼국수 삼선점",
                  "맛있는 분식"],
        "items": [("김치찌개", 9000), ("된장찌개", 9000), ("제육볶음", 10000), ("순두부찌개", 9500),
                  ("돈까스", 11000), ("비빔밥", 9500), ("칼국수", 9000), ("만두 1인분", 6000),
                  ("김밥", 4000), ("참치김밥", 5000), ("라볶이", 6500), ("떡볶이", 5000),
                  ("순대국밥", 10000), ("공기밥", 1000), ("콜라", 2000), ("사이다", 2000)],
        "qty": (1, 4), "n_items": (1, 6),
    },
    "마트": {
        "names": ["행복마트 삼선점", "알뜰마트", "싱싱마트 정릉점", "우리동네 식자재마트", "초록마트"],
        "items": [("계란 30구", 7980), ("우유 1L", 2850), ("두부 300g", 1500), ("양파 1.5kg", 3980),
                  ("대파 1단", 2480), ("삼겹살 600g", 15800), ("햇반 3입", 4380), ("라면 5입", 4580),
                  ("식용유 900ml", 5900), ("휴지 30롤", 18900), ("사과 1.5kg", 12900),
                  ("고추장 500g", 6400), ("김 10봉", 4990), ("요구르트 5입", 2980),
                  ("세제 2.5L", 11900), ("콩나물 300g", 1280), ("감자 1kg", 3480)],
        "qty": (1, 3), "n_items": (2, 10),
    },
}

STREETS = ["삼선교로", "보문로", "동소문로", "정릉로", "아리랑로", "성북로", "혜화로", "창경궁로"]
FOOTERS = ["감사합니다", "또 방문해 주세요", "교환/환불은 영수증 지참 시 7일 이내 가능",
           "THANK YOU", "좋은 하루 되세요"]
CARD_CO = ["신한", "국민", "삼성", "현대", "롯데", "하나", "우리", "BC"]

# ─────────────────────────────────────────────────────────────
# 2. 폰트 로딩
# ─────────────────────────────────────────────────────────────
DEFAULT_FONT_CANDIDATES = [
    # Windows
    "C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf",
    "C:/Windows/Fonts/gulim.ttc", "C:/Windows/Fonts/batang.ttc",
    "C:/Windows/Fonts/NanumGothic.ttf", "C:/Windows/Fonts/NanumGothicCoding.ttf",
    "C:/Windows/Fonts/D2Coding.ttf",
    # macOS
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    # Linux / Colab (apt-get install fonts-nanum)
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothicCoding.ttf",
    "/usr/share/fonts/truetype/nanum/NanumMyeongjo.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
]


def _ttc_korean_index(path):
    """.ttc 묶음 폰트에서 한국어(KR) 서체 인덱스를 찾는다."""
    for idx in range(10):
        try:
            name = " ".join(ImageFont.truetype(path, 20, index=idx).getname())
        except OSError:
            break
        if "KR" in name or "Gothic" in name or "Gulim" in name or "Batang" in name:
            return idx
    return 0


def find_fonts(font_dir=None, font=None):
    paths = []
    if font:
        paths.append(font)
    if font_dir:
        paths += [str(p) for p in Path(font_dir).glob("*") if p.suffix.lower() in (".ttf", ".otf", ".ttc")]
    if not paths:
        paths = [p for p in DEFAULT_FONT_CANDIDATES if Path(p).exists()]
    fonts = []
    for p in paths:
        idx = _ttc_korean_index(p) if p.lower().endswith(".ttc") else 0
        try:
            f = ImageFont.truetype(p, 20, index=idx)
            if f.getlength("한글") > 0:
                fonts.append((p, idx))
        except OSError:
            pass
    if not fonts:
        raise SystemExit("한글 폰트를 찾지 못했습니다. --font 또는 --font_dir 로 지정하세요.")
    return fonts


# ─────────────────────────────────────────────────────────────
# 3. 영수증 내용(=정답 라벨) 생성
# ─────────────────────────────────────────────────────────────
def won(n):
    return f"{n:,}"


def make_content(rng):
    store_type = rng.choice(list(STORES))
    spec = STORES[store_type]
    n_items = rng.randint(*spec["n_items"])
    picks = rng.sample(spec["items"], k=min(n_items, len(spec["items"])))
    items = []
    for name, price in picks:
        price = max(100, int(round(price * rng.uniform(0.9, 1.15), -2)))  # 가격 약간 흔들기
        qty = rng.randint(*spec["qty"]) if rng.random() < 0.35 else 1
        items.append({"name": name, "unit_price": price, "quantity": qty, "amount": price * qty})
    total = sum(i["amount"] for i in items)
    discount = 0
    if rng.random() < 0.15 and total > 5000:
        discount = int(round(total * rng.choice([0.05, 0.1]), -2))
    final = total - discount
    vat = round(final / 11)

    dt = datetime(2026, 1, 1) + timedelta(days=rng.randint(0, 330),
                                          minutes=rng.randint(7 * 60, 23 * 60))
    pay = "카드" if rng.random() < 0.8 else "현금"
    label = {
        "store_name": rng.choice(spec["names"]),
        "store_type": store_type,
        "date": dt.strftime("%Y-%m-%d"),
        "time": dt.strftime("%H:%M"),
        "items": items,
        "discount": discount,
        "total": final,
        "vat": vat,
        "payment_method": pay,
    }
    meta = {"dt": dt, "subtotal": total}
    return label, meta


# ─────────────────────────────────────────────────────────────
# 4. 영수증 이미지 렌더링
# ─────────────────────────────────────────────────────────────
DATE_FORMATS = ["%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M:%S", "%y.%m.%d %H:%M", "%Y.%m.%d (%a) %H:%M"]
KOR_DAYS = {"Mon": "월", "Tue": "화", "Wed": "수", "Thu": "목", "Fri": "금", "Sat": "토", "Sun": "일"}


def fmt_date(dt, rng):
    s = dt.strftime(rng.choice(DATE_FORMATS))
    for en, ko in KOR_DAYS.items():
        s = s.replace(en, ko)
    return s


def render_receipt(label, meta, font_spec, rng):
    path, idx = font_spec
    W = rng.randint(400, 540)
    margin = rng.randint(18, 30)
    fs = rng.randint(17, 22)
    f = ImageFont.truetype(path, fs, index=idx)
    f_big = ImageFont.truetype(path, int(fs * rng.uniform(1.3, 1.6)), index=idx)
    x0, x1 = margin, W - margin
    cw = x1 - x0
    sep_char = rng.choice(["-", "=", "·"])
    two_line_style = rng.random() < 0.4          # 상품명 / 숫자 2줄 스타일
    show_unit = rng.random() < 0.7               # 단가 열 표시 여부

    ops = []  # (종류, 데이터, 폰트)
    ops.append(("center", label["store_name"], f_big))
    ops.append(("space", 4, None))
    ops.append(("left", f"사업자 {rng.randint(100,999)}-{rng.randint(10,99)}-{rng.randint(10000,99999)}", f))
    ops.append(("left", f"서울 성북구 {rng.choice(STREETS)} {rng.randint(1,200)}", f))
    ops.append(("left", f"TEL 02-{rng.randint(900,999)}-{rng.randint(1000,9999)}", f))
    ops.append(("lr", (fmt_date(meta["dt"], rng), f"No.{rng.randint(1,9999):04d}"), f))
    ops.append(("sep", sep_char, f))

    col_amt, col_qty, col_unit = x1, x0 + cw * 0.74, x0 + cw * 0.60
    header = [("상품명", x0, "l"), ("수량", col_qty, "r"), ("금액", col_amt, "r")]
    if show_unit:
        header.insert(1, ("단가", col_unit, "r"))
    ops.append(("cols", header, f))
    ops.append(("sep", sep_char, f))

    name_limit = (col_unit if show_unit else col_qty) - x0 - fs * 3
    for it in label["items"]:
        nums = [(str(it["quantity"]), col_qty, "r"), (won(it["amount"]), col_amt, "r")]
        if show_unit:
            nums.insert(0, (won(it["unit_price"]), col_unit, "r"))
        if two_line_style or f.getlength(it["name"]) > name_limit:
            ops.append(("left", it["name"], f))
            ops.append(("cols", nums, f))
        else:
            ops.append(("cols", [(it["name"], x0, "l")] + nums, f))
    ops.append(("sep", sep_char, f))

    if label["discount"]:
        ops.append(("lr", ("상품합계", won(meta["subtotal"])), f))
        ops.append(("lr", ("할인금액", "-" + won(label["discount"])), f))
    ops.append(("lr", ("과세물품가액", won(label["total"] - label["vat"])), f))
    ops.append(("lr", ("부가세", won(label["vat"])), f))
    ops.append(("lr", (rng.choice(["합계금액", "결제금액", "받을금액", "총 합계"]), won(label["total"])), f_big))
    ops.append(("sep", sep_char, f))
    if label["payment_method"] == "카드":
        ops.append(("lr", ("카드결제", won(label["total"])), f))
        ops.append(("left", f"{rng.choice(CARD_CO)}카드 {rng.randint(1000,9999)}-****-****-{rng.randint(1000,9999)}", f))
        ops.append(("left", f"승인번호 {rng.randint(10000000,99999999)}  일시불", f))
    else:
        paid = int(math.ceil(label["total"] / 10000) * 10000)
        ops.append(("lr", ("현금", won(paid)), f))
        ops.append(("lr", ("거스름돈", won(paid - label["total"])), f))
    ops.append(("space", 8, None))
    ops.append(("center", rng.choice(FOOTERS), f))

    line_h = int(fs * rng.uniform(1.35, 1.6))
    H = margin * 2 + sum(op[1] if op[0] == "space" else (int(line_h * 1.5) if op[2] is f_big else line_h)
                         for op in ops)
    paper = tuple(int(c) for c in np.array([252, 250, 244]) + rng.randint(-6, 3))
    img = Image.new("RGB", (W, H), paper)
    d = ImageDraw.Draw(img)
    ink = (rng.randint(20, 60),) * 3

    y = margin
    for kind, data, font in ops:
        if kind == "space":
            y += data
            continue
        lh = int(line_h * 1.5) if font is f_big else line_h
        if kind == "center":
            d.text(((W - font.getlength(data)) / 2, y), data, font=font, fill=ink)
        elif kind == "left":
            d.text((x0, y), data, font=font, fill=ink)
        elif kind == "lr":
            l, r = data
            d.text((x0, y), l, font=font, fill=ink)
            d.text((x1 - font.getlength(r), y), r, font=font, fill=ink)
        elif kind == "cols":
            for text, x, align in data:
                xx = x if align == "l" else x - font.getlength(text)
                d.text((xx, y), text, font=font, fill=ink)
        elif kind == "sep":
            n = int(cw / max(1, font.getlength(data)))
            d.text((x0, y), data * n, font=font, fill=ink)
        y += lh

    # 감열지 특유의 '흐려짐' 효과: 저주파 노이즈로 잉크 농도를 불균일하게
    arr = np.asarray(img).astype(np.float32)
    low = np.asarray(Image.fromarray((np.random.rand(6, 4) * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC))
    fade = 0.55 + 0.45 * (low[..., None] / 255.0) if rng.random() < 0.5 else 1.0
    paper_arr = np.array(paper, np.float32)
    arr = paper_arr - (paper_arr - arr) * fade
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


# ─────────────────────────────────────────────────────────────
# 5. '폰으로 찍은 사진'처럼 만드는 증강
# ─────────────────────────────────────────────────────────────
def _perspective_coeffs(src, dst):
    A, B = [], []
    for (x, y), (X, Y) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -X * x, -X * y]); B.append(X)
        A.append([0, 0, 0, x, y, 1, -Y * x, -Y * y]); B.append(Y)
    return np.linalg.solve(np.array(A, float), np.array(B, float))


def make_background(w, h, rng):
    base = np.array(rng.choice([(150, 110, 75), (120, 85, 60), (90, 90, 95), (200, 200, 200),
                                (60, 60, 65), (180, 160, 130), (230, 228, 222)]), np.float32)
    noise = np.asarray(Image.fromarray((np.random.rand(h // 8 + 1, w // 8 + 1) * 255).astype(np.uint8))
                       .resize((w, h), Image.BICUBIC)).astype(np.float32)
    bg = base[None, None] + (noise[..., None] - 128) * rng.uniform(0.05, 0.25)
    return Image.fromarray(bg.clip(0, 255).astype(np.uint8))


def augment(receipt, rng):
    rw, rh = receipt.size
    pad = int(max(rw, rh) * rng.uniform(0.06, 0.18))
    W, H = rw + pad * 2, rh + pad * 2
    canvas = make_background(W, H, rng)

    # 구김: 가로 방향 밝기 띠
    if rng.random() < 0.5:
        arr = np.asarray(receipt).astype(np.float32)
        ys = np.arange(rh)[:, None, None]
        waves = sum(rng.uniform(3, 9) * np.sin(ys / rng.uniform(20, 80) + rng.uniform(0, 6)) for _ in range(2))
        receipt = Image.fromarray((arr - np.abs(waves)).clip(0, 255).astype(np.uint8))

    canvas.paste(receipt, (pad, pad))

    # 원근 왜곡 (비스듬히 찍은 효과)
    j = lambda s: rng.uniform(-s, s)
    s = min(W, H) * rng.uniform(0.0, 0.07)
    src = [(0, 0), (W, 0), (W, H), (0, H)]
    dst = [(j(s), j(s)), (W + j(s), j(s)), (W + j(s), H + j(s)), (j(s), H + j(s))]
    fill = tuple(int(c) for c in np.asarray(canvas)[0, 0])
    canvas = canvas.transform((W, H), Image.PERSPECTIVE, _perspective_coeffs(src, dst),
                              Image.BICUBIC, fillcolor=fill)
    # 회전
    canvas = canvas.rotate(rng.uniform(-6, 6), resample=Image.BICUBIC, expand=False, fillcolor=fill)

    # 그림자 (한쪽이 어두운 그라데이션)
    if rng.random() < 0.6:
        ang = rng.uniform(0, 2 * math.pi)
        xx, yy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
        g = (xx * math.cos(ang) + yy * math.sin(ang) + 1) / 2
        shade = 1 - rng.uniform(0.15, 0.45) * np.clip(g - rng.uniform(0.2, 0.6), 0, 1) * 2
        canvas = Image.fromarray((np.asarray(canvas) * shade[..., None]).clip(0, 255).astype(np.uint8))

    canvas = ImageEnhance.Brightness(canvas).enhance(rng.uniform(0.8, 1.15))
    canvas = ImageEnhance.Contrast(canvas).enhance(rng.uniform(0.8, 1.2))
    if rng.random() < 0.5:
        canvas = canvas.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    arr = np.asarray(canvas).astype(np.float32)
    arr += np.random.randn(*arr.shape) * rng.uniform(0, 6)
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


# ─────────────────────────────────────────────────────────────
# 6. 학습용 프롬프트 / 질의응답 생성
# ─────────────────────────────────────────────────────────────
EXTRACT_PROMPT = ("이 영수증 이미지에서 정보를 추출해 JSON으로만 답하세요. "
                  "키: store_name, date(YYYY-MM-DD), time(HH:MM), "
                  "items[name, unit_price, quantity, amount], discount, total, vat, payment_method")


def make_qa(label, rng):
    items = label["items"]
    top = max(items, key=lambda i: i["amount"])
    pick = rng.choice(items)
    qa = [
        ("총 결제 금액은 얼마인가요?", f"총 결제 금액은 {won(label['total'])}원입니다."),
        ("어느 가게의 영수증인가요?", f"{label['store_name']}의 영수증입니다."),
        ("언제 결제했나요?", f"{label['date']} {label['time']}에 결제했습니다."),
        ("몇 종류의 상품을 샀나요?", f"{len(items)}종류의 상품을 샀습니다."),
        ("가장 많은 금액을 쓴 품목은 무엇인가요?", f"{top['name']}이며 {won(top['amount'])}원입니다."),
        (f"{pick['name']}은(는) 몇 개 샀고 얼마인가요?",
         f"{pick['name']}을(를) {pick['quantity']}개 샀고 {won(pick['amount'])}원입니다."),
        ("결제 수단은 무엇인가요?", f"{label['payment_method']}로 결제했습니다."),
    ]
    return rng.choice(qa)


# ─────────────────────────────────────────────────────────────
# 7. 메인
# ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="생성할 영수증 수")
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--split", choices=["train", "test"], default="train",
                    help="train: train/val로 분할 저장, test: 전부 test.jsonl에 저장")
    ap.add_argument("--clean_ratio", type=float, default=0.15, help="증강 없이 저장할 비율")
    ap.add_argument("--max_side", type=int, default=1280, help="이미지 긴 변 최대 크기")
    ap.add_argument("--font", default=None)
    ap.add_argument("--font_dir", default=None)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    fonts = find_fonts(args.font_dir, args.font)
    print(f"[폰트 {len(fonts)}개]", *[Path(p).name for p, _ in fonts])

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    if args.split == "test":
        train_f = val_f = open(out / "test.jsonl", "w", encoding="utf-8")
    else:
        train_f = open(out / "train.jsonl", "w", encoding="utf-8")
        val_f = open(out / "val.jsonl", "w", encoding="utf-8")

    for i in range(args.n):
        rid = f"{args.split}_{i:05d}"
        label, meta = make_content(rng)
        img = render_receipt(label, meta, rng.choice(fonts), rng)
        if rng.random() >= args.clean_ratio:
            img = augment(img, rng)
        img.thumbnail((args.max_side, args.max_side), Image.LANCZOS)
        img.save(out / "images" / f"{rid}.jpg", quality=rng.randint(55, 92))
        (out / "labels" / f"{rid}.json").write_text(json.dumps(label, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")

        q, a = make_qa(label, rng)
        samples = [
            {"id": f"{rid}_extract", "image": f"images/{rid}.jpg", "task": "extract",
             "prompt": EXTRACT_PROMPT,
             "answer": json.dumps({k: v for k, v in label.items() if k != "store_type"}, ensure_ascii=False)},
            {"id": f"{rid}_qa", "image": f"images/{rid}.jpg", "task": "qa", "prompt": q, "answer": a},
        ]
        fp = val_f if rng.random() < args.val_ratio else train_f
        for s in samples:
            fp.write(json.dumps(s, ensure_ascii=False) + "\n")
        if (i + 1) % 100 == 0 or i + 1 == args.n:
            print(f"  {i + 1}/{args.n} 생성")

    train_f.close()
    if val_f is not train_f:
        val_f.close()
    print(f"완료 → {out.resolve()}")


if __name__ == "__main__":
    main()
