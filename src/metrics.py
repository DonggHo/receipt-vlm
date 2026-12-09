"""
평가 지표
- JSON 파싱 성공률
- 필드별 정확도 (store_name, date, time, total, vat, discount, payment_method)
- 품목(items) Precision / Recall / F1  (이름 + 금액이 모두 맞으면 TP)
- 품목명 CER (문자 오류율)
- 질의응답(QA): 정답의 숫자가 모두 포함됐는지 + 문자 단위 F1
"""
import json
import re

FIELDS = ["store_name", "date", "time", "total", "vat", "discount", "payment_method"]
NUM_FIELDS = {"total", "vat", "discount"}


# ───────────── 파싱 / 정규화 ─────────────
def parse_json(text):
    """모델 출력에서 JSON만 꺼낸다. ```json 코드블록, 앞뒤 잡담, 끝 쉼표 등을 허용"""
    if isinstance(text, dict):
        return text
    s = re.sub(r"```(json)?", "", text).strip()
    l, r = s.find("{"), s.rfind("}")
    if l == -1 or r == -1:
        return None
    s = s[l:r + 1]
    for cand in (s, re.sub(r",\s*([}\]])", r"\1", s)):
        try:
            obj = json.loads(cand)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            continue
    return None


def to_int(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return int(v)
    digits = re.sub(r"[^\d-]", "", str(v))
    try:
        return int(digits) if digits not in ("", "-") else None
    except ValueError:
        return None


def norm_str(v):
    return re.sub(r"\s+", "", str(v or "")).lower()


def field_equal(name, pred, gold):
    if name in NUM_FIELDS:
        return to_int(pred) == to_int(gold) or (to_int(pred) in (None, 0) and to_int(gold) in (None, 0))
    return norm_str(pred) == norm_str(gold)


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# ───────────── 영수증 추출 평가 ─────────────
def match_items(pred_items, gold_items):
    """이름(공백 무시) + 금액이 같으면 TP. 그리디 매칭"""
    pred = [(norm_str(i.get("name")), to_int(i.get("amount"))) for i in pred_items if isinstance(i, dict)]
    gold = [(norm_str(i.get("name")), to_int(i.get("amount"))) for i in gold_items]
    used, tp = set(), 0
    for g in gold:
        for k, p in enumerate(pred):
            if k not in used and p == g:
                used.add(k); tp += 1
                break
    return tp, len(pred), len(gold)


def item_name_cer(pred_items, gold_items):
    """정답 품목마다 가장 비슷한 예측 품목명과의 CER (순서 무관)"""
    preds = [norm_str(i.get("name")) for i in pred_items if isinstance(i, dict)]
    total_err, total_len = 0, 0
    for g in gold_items:
        gn = norm_str(g["name"])
        err = min((levenshtein(gn, p) for p in preds), default=len(gn))
        total_err += min(err, len(gn)); total_len += len(gn)
    return total_err, total_len


def evaluate_extraction(preds, golds):
    n = len(golds)
    parsed = 0
    field_hits = {f: 0 for f in FIELDS}
    tp = n_pred = n_gold = 0
    cer_err = cer_len = 0
    exact = 0
    for p_text, gold in zip(preds, golds):
        pred = parse_json(p_text)
        g_items = gold.get("items", [])
        if pred is None:
            n_gold += len(g_items)
            cer_len += sum(len(norm_str(i["name"])) for i in g_items)
            cer_err += sum(len(norm_str(i["name"])) for i in g_items)
            continue
        parsed += 1
        hits = [field_equal(f, pred.get(f), gold.get(f)) for f in FIELDS]
        for f, h in zip(FIELDS, hits):
            field_hits[f] += h
        p_items = pred.get("items") or []
        if not isinstance(p_items, list):
            p_items = []
        a, b, c = match_items(p_items, g_items)
        tp += a; n_pred += b; n_gold += c
        e, l = item_name_cer(p_items, g_items)
        cer_err += e; cer_len += l
        if all(hits) and a == b == c:
            exact += 1
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_gold if n_gold else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    res = {
        "n": n,
        "json_parse_rate": parsed / n,
        **{f"acc_{f}": field_hits[f] / n for f in FIELDS},
        "field_acc_mean": sum(field_hits.values()) / (n * len(FIELDS)),
        "items_precision": prec, "items_recall": rec, "items_f1": f1,
        "item_name_cer": cer_err / cer_len if cer_len else 0.0,
        "exact_match": exact / n,
    }
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}


# ───────────── QA 평가 ─────────────
def _nums(s):
    return [x.replace(",", "") for x in re.findall(r"\d[\d,]*", s)]


def char_f1(pred, gold):
    p, g = list(norm_str(pred)), list(norm_str(gold))
    if not p or not g:
        return float(p == g)
    common = 0
    pool = g.copy()
    for ch in p:
        if ch in pool:
            pool.remove(ch); common += 1
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def evaluate_qa(preds, golds):
    n = len(golds)
    num_ok = 0
    f1s = 0.0
    for p, g in zip(preds, golds):
        gn, pn = _nums(g), set(_nums(p))
        ok = all(x in pn for x in gn) if gn else char_f1(p, g) >= 0.7
        num_ok += ok
        f1s += char_f1(p, g)
    return {"n": n, "qa_key_info_acc": round(num_ok / n, 4), "qa_char_f1": round(f1s / n, 4)}
