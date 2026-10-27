# 기존 모델을 같은 입력으로 다시 평가하기 — 2026-10-23

보기 설명으로 학습한 모델은 원문 정확도가 조금 높았습니다. 이제 그 모델이 **의미가 무관한 의료 용어가 끼어든 질문에서도 더 정확한지** 확인합니다. 이미 학습된 가중치를 그대로 읽어 평가합니다.

기존에 관찰한 MedQA와 파생 교란을 채우는 탐색 분석입니다. 새 학습은 이 실행에 포함하지 않습니다.

## 어떤 모델을 평가하나

모두 공개 `Qwen/Qwen3-4B-Instruct-2507`에서 시작해 전체 MedQA train 10,174문항으로 각각 2 epoch 추가 학습한 모델입니다. 아래의 설명은 공개 Qwen이 보기 용어만 보고 생성했습니다. 생성할 때 문제 본문과 정답은 주지 않았습니다.

| sd2 물리 GPU | 새로 평가하는 checkpoint | 해당 모델이 추가로 학습한 입력 |
|---|---|---|
| 4 | `gloss/arms/clean/adapter` | 원문과 원문 반복 |
| 5 | `gloss/arms/gloss_contrast/adapter` | 원문과 네 보기의 차이를 설명한 입력 |
| 6 | `gloss/arms/gloss_isolated/adapter` | 원문과 각 보기의 개별 정의를 붙인 입력 |
| 7 | `gloss/arms/gloss_transfer/adapter` | 비교 설명 입력을 함께 학습하고, 설명이 정답을 더 잘 고른 경우 그 답 분포를 원문 답 분포에 전달 |

위 checkpoint의 공통 상위 폴더는 `runs/option_semantics_20261019_ep2_sd2_20261020`입니다. 공개 모델과 출처 구분 실험의 기존 6개 완료 결과도 같은 보고서에 함께 표시합니다. 서로 다른 실험의 두 원문 반복 모델은 따로 표시합니다.

## 같은 입력 11,464개

| 입력 | 개수 |
|---|---:|
| MedQA 원문 test 전체 | 1,273 |
| MedDistractQA: 의료 용어의 비의학적 사용 | 1,273 |
| MedDistractQA: 다른 대상에 관한 이야기 | 1,273 |
| 원문 뒤에 소설 인용으로 각 보기 내용을 넣은 네 입력 | 5,092 |
| 같은 소설 문장 틀에 중립 문구를 넣은 입력 | 1,273 |
| 서로 다른 실제 인물을 구별하는 비의료 독해 | 512 |
| 실제 인물과 같은 이름의 허구 인물을 구별하는 비의료 독해 | 512 |
| 두 의료 사례에서 질문한 사례를 고르는 인공 독해 | 256 |
| 합계 | 11,464 |

평가 파일은 완료된 출처 구분 실험의 파일을 **바이트 그대로 복사**했습니다. 동일 tokenizer·prompt·보기 순서를 사용하고, 입력을 자르지 않습니다. 답변 직전의 A/B/C/D 점수 중 가장 높은 보기를 선택합니다. 정답 수, 원문과 교란을 모두 맞힌 수, 정답→오답, 오답→정답, 같은 오답 유지, 인용된 보기의 확률 변화를 저장합니다.

원문 ID를 단위로 2,000회 bootstrap한 차이 구간을 표시합니다. 이는 시험 문항의 불확실성입니다. 기존 학습을 seed별로 다시 수행한 실험은 아닙니다.

중립문장은 삽입 위치와 문장 틀을 맞추지만 길이는 정확히 같지 않습니다. 종류별 실제 추가 token 수를 함께 기록합니다. 공개 MedDistractQA의 label을 사용하며 별도 임상 전문가 검수는 수행하지 않았습니다. 외부 교란이 어느 오답을 노렸는지는 임의로 추정하지 않습니다.

## 실행 위치와 결과

- 서버: `sd2`
- 프로젝트: GAIM을 clone한 디렉터리
- tmux: `gaim-audit-20261023`의 `gpu4`, `gpu5`, `gpu6`, `gpu7` 창
- 실행 계획: `runs/common_audit_20261023/plan.json`
- checkpoint·입력·코드 hash: `runs/common_audit_20261023/audit.json`
- 보고서: `runs/common_audit_20261023/RESULTS_KO.md`
- 상세 결과: `runs/common_audit_20261023/RESULTS.json`
- 새 예측: `runs/common_audit_20261023/models/<조건>/test_predictions.jsonl`
- 로그: `runs/common_audit_20261023/logs/`

각 작업이 끝나면 보고서를 갱신합니다. 완료되지 않은 모델은 점수 없이 대기/평가 중으로 표시합니다. 기존 `gaim-sd2` 창과 shell은 보존했습니다.

GPU 6만 즉시 종료하려면 다음 명령을 사용합니다. 다른 GPU 작업과 tmux shell은 유지됩니다.

```bash
.venv/bin/python -m gaim.host_queue stop --plan runs/common_audit_20261023/plan.json --gpu 6
```

중단한 GPU 6을 같은 지점에서 이어서 평가하려면 sd2의 빈 tmux shell에서 실행합니다. 이미 저장한 입력별 평가 결과는 다시 계산하지 않습니다.

```bash
# GAIM 저장소 루트에서 실행
setsid -w .venv/bin/python -u -m gaim.host_queue run --plan runs/common_audit_20261023/plan.json --gpu 6
```

새 서버에서 처음 준비할 때는 기존 두 실험 폴더와 모델 cache가 필요합니다. 준비 코드는 `scripts/prepare_common_audit.py`, 집계 코드는 `gaim/common_audit.py`입니다. 같은 출력 폴더에 준비를 반복하면 기존 기록을 보존하기 위해 중단합니다.
