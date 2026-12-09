# 🧾 한국어 영수증 이해 VLM (Qwen3-VL-2B + LoRA)

영수증 사진 → **구조화 JSON 생성** + **질의응답**
합성 영수증 데이터를 직접 만들어 Qwen3-VL-2B-Instruct에 LoRA 파인튜닝하고, 합성/실물 테스트셋에서 학습 전후를 비교합니다.

- Base model: [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
- LoRA adapter: `https://huggingface.co/<본인아이디>/qwen3vl-2b-korean-receipt-lora` (업로드 후 기입)
- Dataset: `https://huggingface.co/datasets/<본인아이디>/korean-receipt-synth` (업로드 후 기입)

## 폴더 구성
```
receipt-vlm/
├── data_gen/
│   └── make_receipts.py      # 합성 영수증 생성기 (이미지 + 정답 JSON + 학습용 jsonl)
├── src/
│   ├── common.py             # 프롬프트, 이미지 로딩, 모델 로딩, 생성 함수
│   ├── train_lora.py         # LoRA / QLoRA 학습 (정답 토큰만 loss)
│   ├── evaluate.py           # 테스트셋 평가 → results/<name>_metrics.json
│   ├── metrics.py            # JSON 파싱률, 필드 정확도, 품목 P/R/F1, CER, QA 정확도
│   ├── predict.py            # 폴더 단위 예측 (실물 영수증 라벨 초안 생성)
│   ├── build_jsonl.py        # 실물 영수증 images/+labels/ → jsonl
│   ├── compare_results.py    # 결과 비교표(md) + 막대그래프(png)
│   └── demo_gradio.py        # 데모 (학습 전/후 비교)
├── notebooks/
│   └── colab_pipeline.ipynb  # Colab(T4)에서 전체 파이프라인 실행
├── data/
│   ├── synth/                # 학습용 합성 데이터 (train.jsonl / val.jsonl)
│   └── test/                 # 합성 테스트셋 (test.jsonl, 다른 seed로 생성)
├── real_test/                # 실물 영수증 (images/, labels/)
└── results/                  # 평가 결과
```

## 데이터 형식
`train.jsonl` 한 줄 = 학습 샘플 1개. 이미지 한 장당 2개(JSON 추출 1 + QA 1).
```json
{"id": "train_00000_extract", "image": "images/train_00000.jpg", "task": "extract",
 "prompt": "이 영수증 이미지에서 정보를 추출해 JSON으로만 답하세요. ...",
 "answer": "{\"store_name\": \"구름커피\", \"date\": \"2026-04-28\", ... }"}
{"id": "train_00000_qa", "image": "images/train_00000.jpg", "task": "qa",
 "prompt": "총 결제 금액은 얼마인가요?", "answer": "총 결제 금액은 29,300원입니다."}
```

## 실행 순서
```bash
pip install -r requirements.txt

# 1) 데이터 생성 (이미 포함돼 있으면 생략)
python data_gen/make_receipts.py --n 1000 --out data/synth --seed 42
python data_gen/make_receipts.py --n 100  --out data/test --split test --seed 2026

# 2) 제로샷 평가 (학습 전 기준선)
python src/evaluate.py --data data/test/test.jsonl --name zeroshot_synth

# 3) LoRA 학습   (T4 등 16GB 이하: --load_4bit)
python src/train_lora.py --train data/synth/train.jsonl --out outputs/lora --load_4bit

# 4) 학습 후 평가
python src/evaluate.py --data data/test/test.jsonl --adapter outputs/lora --name lora_synth

# 5) 실물 영수증 (선택)
python src/predict.py --images real_test/images --out real_test/labels_draft --adapter outputs/lora
#    → labels_draft/*.json 확인·수정 후 real_test/labels/ 로 이동
python src/build_jsonl.py --root real_test
python src/evaluate.py --data real_test/test.jsonl --name zeroshot_real
python src/evaluate.py --data real_test/test.jsonl --adapter outputs/lora --name lora_real

# 6) 비교표 / 그래프
python src/compare_results.py --names zeroshot_synth lora_synth zeroshot_real lora_real

# 7) 데모
python src/demo_gradio.py --adapter outputs/lora --compare
```

## 주요 설정
| 항목 | 값 |
|---|---|
| LoRA 대상 | 언어 모델 q/k/v/o/gate/up/down_proj (비전 인코더 고정) |
| r / alpha / dropout | 16 / 32 / 0.05 |
| lr / scheduler | 2e-4 / cosine, warmup 3% |
| batch | 1 × grad_accum 8 |
| 이미지 | 긴 변 896px로 제한 |
| 정밀도 | bf16 지원 GPU는 bf16, T4는 fp16 (+4bit NF4 QLoRA) |

## 문제 해결 메모
| 증상 | 해결 |
|---|---|
| `CUDA out of memory` | `--load_4bit`, `--max_side 640`, `--max_samples` 줄이기 |
| loss가 `nan` (T4 fp16) | `--lr 1e-4`로 낮추기, `--load_4bit` 사용 |
| Colab 세션 끊김 | 출력 폴더를 Drive로 지정 → 같은 명령 재실행 시 체크포인트에서 이어서 학습 |
| Windows에서 bitsandbytes 오류 | 4bit 없이 실행(VRAM 12GB+), 또는 WSL2 / Colab 사용 |
| 그래프 한글 깨짐 | Colab: `apt-get install fonts-nanum` 후 런타임 재시작 |
