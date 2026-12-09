# 🧾 한국어 영수증 이해 VLM (Qwen3-VL-2B + LoRA)

영수증 사진 → **구조화 JSON 생성** + **질의응답**
합성 한국어 영수증 데이터를 직접 만들어 Qwen3-VL-2B-Instruct에 LoRA 파인튜닝하고, 학습 전후를 같은 조건에서 비교했습니다.
(컴퓨터비전 및 시각지능 기말 프로젝트)

| | 링크 |
|---|---|
| Base model | [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) |
| LoRA adapter (모델 카드) | [dongho0927/qwen3vl-2b-korean-receipt-lora](https://huggingface.co/dongho0927/qwen3vl-2b-korean-receipt-lora) |
| Dataset (데이터셋 카드) | [dongho0927/korean-receipt-synth](https://huggingface.co/datasets/dongho0927/korean-receipt-synth) |

## 결과 (합성 테스트 20장, 같은 조건 bf16 / 512px)
| 지표 | 제로샷 | LoRA |
|---|---|---|
| JSON 파싱 성공률 | 1.000 | 1.000 |
| 필드 평균 정확도 | 0.543 | **0.950** |
| 합계 금액 정확도 | 0.950 | 0.950 |
| 결제수단 정확도 | 0.050 | **1.000** |
| 품목 F1 | 0.391 | **0.849** |
| 품목명 CER ↓ | 0.186 | **0.049** |
| 완전 일치율 | 0.000 | **0.450** |
| QA 핵심정보 정확도 | 0.450 | **0.850** |
| 추론 시간 (초/샘플) | 4.15 | 3.51 |

- 학습: 500 샘플, 1 epoch, 125 step, **5분 45초** (노트북 GPU 8GB), loss 0.574 → 0.039
- 학습 파라미터: 17,432,576개 (전체의 **0.81%**)
- 학습 전 오류 예시: 정답 `늘봄편의점 돈암점 / 2026-09-09` → 제로샷 `늘봄편의점 동암점 / 26.09.09` → 4-bit `불plen贞점 / 26.09.19`

## 폴더 구성
```
receipt-vlm/
├── data_gen/
│   └── make_receipts.py      # 합성 영수증 생성기 (이미지 + 정답 JSON + 학습용 jsonl)
├── src/
│   ├── common.py             # 프롬프트, 이미지 로딩, 모델 로딩, 생성 함수
│   ├── train_lora.py         # LoRA 학습 (비전 인코더 고정, 정답 토큰만 loss)
│   ├── evaluate.py           # 테스트셋 평가 → results/<name>_metrics.json
│   ├── metrics.py            # JSON 파싱률, 필드 정확도, 품목 P/R/F1, CER, QA 정확도
│   ├── compare_results.py    # 결과 비교표(md) + 막대그래프(png)
│   ├── demo_gradio.py        # Gradio 데모 (학습 전/후 비교)
│   ├── predict.py            # 폴더 단위 예측 (실물 영수증 라벨 초안 생성)
│   ├── build_jsonl.py        # 실물 영수증 images/+labels/ → jsonl
│   └── sppedtest.py          # 4-bit vs bf16 생성 속도·품질 비교
├── notebooks/
│   └── colab_pipeline.ipynb  # Colab(T4)용 전체 파이프라인
└── requirements.txt
```
데이터는 HF 데이터셋에서 `synth.zip`, `test.zip`을 받아 `data/` 아래에 풀면 됩니다 (`data/synth`, `data/test`).

## 데이터
- 업종 4종(편의점·카페·식당·마트), 가상 상호 24개, 품목 62개로 영수증 내용을 무작위 생성
- 레이아웃 변형(단가 열, 2줄 상품명, 날짜 표기 4종, 할인, 카드/현금) + 감열지 흐림 효과
- 촬영 환경 증강: 원근 왜곡, 회전, 그림자, 구김, 블러, 노이즈, JPEG 압축, 배경 합성
- 이미지를 그리는 순간 정답 JSON을 저장 → 라벨링 비용·라벨 오류 0. 날짜는 YYYY-MM-DD로 정규화
- 학습 900 / 검증 100 / 테스트 100장 (테스트는 다른 seed). 이미지당 샘플 2개(JSON 추출 + QA)

```json
{"id": "train_00000_qa", "image": "images/train_00000.jpg", "task": "qa",
 "prompt": "총 결제 금액은 얼마인가요?", "answer": "총 결제 금액은 29,300원입니다."}
```

## 실행 (Windows + 8GB GPU에서 실제로 사용한 명령)
```bash
conda create -n receipt python=3.11 -y
conda activate receipt
# 드라이버가 CUDA 11.x면 cu118, 최신 드라이버면 cu126
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# 1) 제로샷 평가 (학습 전)
python src/evaluate.py --data data/test/test.jsonl --name zeroshot_synth --limit 20 --batch_size 4 --max_side 512
# 2) LoRA 학습
python src/train_lora.py --train data/synth/train.jsonl --out outputs/lora --max_side 512 --max_samples 500 --grad_accum 4 --save_steps 10
# 3) 학습 후 평가
python src/evaluate.py --data data/test/test.jsonl --adapter outputs/lora --name lora_synth --limit 20 --batch_size 4 --max_side 512
# 4) 비교표 / 그래프
python src/compare_results.py --names zeroshot_synth lora_synth
# 5) 데모
python src/demo_gradio.py --adapter outputs/lora --compare
```
데이터를 직접 다시 만들려면:
```bash
python data_gen/make_receipts.py --n 1000 --out data/synth --seed 42
python data_gen/make_receipts.py --n 100 --out data/test --split test --seed 2026
```

## 학습 설정
| 항목 | 값 |
|---|---|
| LoRA 대상 | 언어 모델 q/k/v/o/gate/up/down_proj (비전 인코더 고정) |
| r / alpha / dropout | 16 / 32 / 0.05 |
| 학습률 / 스케줄러 | 2e-4 / cosine, warmup 3% |
| 배치 | 1 × gradient accumulation 4 |
| 이미지 | 긴 변 512px |
| 정밀도 | bf16 (4-bit는 한글 인식 저하로 미사용) |

## 수행 중 문제와 해결
| 문제 | 해결 |
|---|---|
| 실물 한국어 영수증 데이터 부족 | 합성 생성기로 학습 데이터 1,000장 직접 제작 |
| 합성 이미지가 너무 깨끗함 (sim-to-real) | 원근·그림자·구김·블러·노이즈·JPEG 증강 |
| 긴 상품명, 제각각인 날짜 표기 | 2줄 레이아웃 자동 전환, 날짜는 YYYY-MM-DD로 정규화 |
| 구형 드라이버(CUDA 11.5)로 GPU 인식 실패 | CUDA 11.8용 PyTorch 2.7.1 설치 |
| 4-bit 양자화 시 한글 상호명이 깨짐 | bf16 LoRA로 전환, 이미지 512px로 8GB에 맞춤 |
| 평가가 멈춘 것처럼 보임 (배치당 72초) | nvidia-smi·s/it로 확인, 평가 20장·배치 4로 단축 |
| 압축 해제 시 폴더 중첩으로 파일을 못 찾음 | 경로 확인 후 실행 위치 고정 |
| 모델 출력에 ```` ```json ```` 코드블록 포함 | 파서에서 코드블록 제거 후 평가 |
| HF 로그인 400 오류 (토큰 붙여넣기 실패) | `--token` 옵션으로 로그인 |
| 데이터셋 업로드 429 (5분 1,000회 요청 한도) | 파일 2,000여 개를 zip 2개로 묶어 업로드 |

## 한계
- 학습·평가 모두 합성 영수증 기반이며, 실물 영수증 정량 평가는 하지 않았습니다.
- 평가 표본이 20장으로 작습니다.
- 합성 레이아웃의 다양성이 실제 영수증보다 부족합니다.
