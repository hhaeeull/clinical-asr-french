# 프랑스어 임상 음성인식

정신과 면담을 Whisper로 전사할 때 무엇을 놓치는지 평가하고, 파인튜닝으로 개선한 연구입니다.
**정규화 WER을 26.9%에서 13.7%로** 낮췄습니다.

- **논문:** [Evaluating ASR in a Clinical Context : What Whisper Misses](https://aclanthology.org/2025.icnlsp-1.36) (ICNLSP 2025) · [Towards a clinical adaptation of the Whisper model for French](https://aclanthology.org/2026.icnlsp-1.32/) (ICNLSP 2026)
- **역할:** 두 논문의 제1저자. Whisper 평가와 파인튜닝 실험을 전담했습니다.

> **이 레포의 코드는 논문에 적힌 방법을 바탕으로 2026년 12월에 다시 구현한 것입니다.** 논문 실험에 쓴 원본 코드가 아닙니다. 아래 결과는 논문의 수치이며, 이 코드로 다시 측정한 값이 아닙니다. 면담 녹음과 전사문은 연구 규정상 공개할 수 없습니다.

## 문제

면담에서 `euh` 같은 간투사는 환자의 망설임을 보여주는 단서입니다. 그런데 Whisper는 이런 소리를 자주 빼고 전사합니다. 2025년 논문에서는 빠진 간투사가 전체 오류 중 약 8%p를 차지했습니다.

## 결과

약 48시간의 면담을 10~20초로 나눠 학습 6,827개, 검증 853개, 테스트 854개 구간을 만들었습니다.

| 정규화 WER (%) | 파인튜닝 전 | 전체 파인튜닝 | LoRA |
|---|---:|---:|---:|
| Whisper large-v3 | 26.9 | **13.7** | 23.2 |
| Whisper large-v3-turbo | 27.5 | **15.5** | 28.7 |

large-v3-turbo의 오류를 임상 집단별로 보면 다음과 같습니다.

| 집단 | 간투사 누락률 (%)<br>전 → 후 | 환각률 (%)<br>전 → 후 |
|---|---:|---:|
| 정신증 위험군 아님 (NAR) | 81.2 → 23.6 | 1.7 → 5.2 |
| 정신증 위험군 (AR) | 93.6 → 40.3 | 2.4 → 8.8 |
| 초발 정신증 (FEP) | 74.7 → 7.7 | 3.7 → 6.1 |

- **전체 파인튜닝이 LoRA보다 좋았습니다.** 다만 두 방식에 같은 학습률(5e-6)을 썼습니다. LoRA는 보통 더 큰 학습률을 쓰므로, 따로 조정하면 차이가 줄어들 수 있습니다.
- **간투사 누락은 크게 줄었지만 환각은 늘었습니다.** WER만 보고 모델을 고르면 놓치기 쉬운 부작용입니다.

## 코드 구성

| 파일 | 하는 일 |
|---|---|
| [`segment.py`](clinical_asr/segment.py) | 단어 시간 정보를 이용해 녹음을 10~20초로 나누고, 가능하면 긴 침묵에서 자릅니다 |
| [`split.py`](clinical_asr/split.py) | 같은 화자가 학습과 테스트에 함께 들어가지 않게 나눕니다 |
| [`normalize.py`](clinical_asr/normalize.py) | 전사문을 원문, 정규화, 불용어 제거의 세 단계로 만듭니다 |
| [`train.py`](clinical_asr/train.py) | 전체 파인튜닝 또는 LoRA로 학습합니다 |
| [`evaluate.py`](clinical_asr/evaluate.py) | 전사한 뒤 전체와 집단별 점수를 냅니다 |
| [`metrics.py`](clinical_asr/metrics.py) | WER, 간투사 누락과 삽입, 환각이 의심되는 구간을 계산합니다 |

## 실행

```bash
pip install -r requirements.txt
python -m pytest    # 모델을 내려받지 않고 학습부터 평가까지 확인합니다
```

공개 데이터로 작은 모델을 돌려 볼 수 있습니다. 낭독 음성이라 임상 결과를 재현하지는 않습니다. 자동 테스트는 무작위로 만든 초소형 모델을 쓰며, 아래 명령은 아직 실제 가중치로 실행해 보지 않았습니다.

```bash
python -m clinical_asr.prepare_public --out data/mls
python -m clinical_asr.train configs/smoke.yaml --data data/mls
python -m clinical_asr.evaluate --model outputs/smoke/best \
    --manifest data/mls/test.jsonl --out results/smoke
```

직접 가진 데이터로 논문 설정을 실행하려면 `{"audio", "text", "speaker", "group"}`을 한 줄씩 담은 JSONL 파일을 준비합니다.

```bash
python -m clinical_asr.split manifest.jsonl --out data/clinical
python -m clinical_asr.train configs/large-v3-full.yaml --data data/clinical
python -m clinical_asr.evaluate --model outputs/large-v3-full/best \
    --manifest data/clinical/test.jsonl --out results/large-v3-full
```

## 논문과 다를 수 있는 부분

논문에 적힌 값(배치 8, 3에폭, 학습률 5e-6, 시드 42, LoRA 랭크 16과 알파 32)은 그대로 썼고, 설정 파일에 `(paper)`로 표시했습니다. 나머지는 아래와 같습니다.

- **LoRA 드롭아웃:** 0으로 두었습니다. 적용 위치(`q_proj`, `v_proj`)는 원래 실험과 같습니다.
- **데이터 분할:** 원래 실험은 구간 단위로 나눠, 같은 화자가 학습과 테스트에 함께 들어갔을 가능성이 있습니다. 이 코드는 화자 단위 분할을 기본으로 합니다. `--by segment`로 구간 단위로도 나눌 수 있습니다.
- **간투사 목록:** `euh`, `hum` 등 7개 표기. 데이터의 전사 규칙에 맞게 바꿔야 합니다.
- **불용어 제거:** 2025년 논문은 추임새 11개를 제거했지만 이름을 밝힌 6개만 구현했습니다.
- **환각 탐지:** 원래 실험에서는 Whisper의 전사를 사람이 쓴 전사와 비교해 환각을 찾았습니다. 이 코드는 반복된 구절이나 5단어 이상 이어진 삽입을 자동으로 찾아 **의심 구간**으로 표시합니다. 논문의 환각률과 직접 비교할 수 없으며, 사람이 확인해야 합니다.

## 한계

- 같은 화자가 학습과 테스트에 겹쳤다면, 처음 만나는 환자에서는 WER이 위 표보다 높을 수 있습니다. 화자 단위로 나눈 재평가가 필요합니다.
- 한 연구의 면담 자료로 학습했기 때문에 다른 병원이나 환자군에서도 같은 성능이 나온다고 볼 수 없습니다.
- 음성 구간 검출을 쓰지 않아 침묵이나 잡음 구간에서 환각이 생길 수 있습니다.
- 임상에서 쓰려면 사람이 전사 결과를 검토해야 합니다.
