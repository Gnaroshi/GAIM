> **부분 스냅샷:** 서버 전체 보고서는 2026-10-23 14:04:11 KST에 생성됐다. 10모델 중 9개가 완료됐고, 원문 반복 대조(`gloss_clean`)는 추가 읽기 시 11,040/11,464입력이 저장된 상태였다. 이 모델의 원문 1,273개는 모두 완료되어 **824/1,273(64.73%)**, 주변인 교란도 **754/1,273(59.23%)**로 확인했다. 비유 교란은 849/1,273개만 저장되어 전체 점수를 확정하지 않았다. 기다리거나 새 평가를 실행하지 않았다.

# 기존 학습 모델의 공통 평가

모든 모델에 같은 11,464개 입력을 사용합니다. 가중치는 갱신하지 않습니다. 기존에 관찰한 MedQA test와 파생 교란의 탐색 비교입니다.

| 모델과 추가 학습 자료 | 상태 | 원문 | 비의학적 용어 사용 | 다른 대상 이야기 | 네 인용 모두 정답 |
|---|---|---|---|---|---|
| 원문 반복: 설명 실험의 2 epoch 대조 | 평가 중 | — | — | — | — |
| 원문 + 네 보기 비교 설명, 2 epoch | 완료 | 839/1,273 (65.91%) | 770/1,273 (60.49%) | 756/1,273 (59.39%) | 729/1,273 (57.27%) |
| 원문 + 각 보기의 개별 정의, 2 epoch | 완료 | 831/1,273 (65.28%) | 784/1,273 (61.59%) | 769/1,273 (60.41%) | 750/1,273 (58.92%) |
| 원문 + 네 보기 비교 설명 + 선택적 설명→원문 분포 전달, 2 epoch | 완료 | 839/1,273 (65.91%) | 780/1,273 (61.27%) | 770/1,273 (60.49%) | 752/1,273 (59.07%) |
| 공개 Qwen 그대로: 프로젝트 추가 학습 없음 | 완료 | 671/1,273 (52.71%) | 630/1,273 (49.49%) | 606/1,273 (47.60%) | 642/1,273 (50.43%) |
| 이전 원문 반복 2 epoch | 완료 | 807/1,273 (63.39%) | 763/1,273 (59.94%) | 752/1,273 (59.07%) | 732/1,273 (57.50%) |
| 원문 반복: 출처 구분 실험의 2 epoch 대조 | 완료 | 804/1,273 (63.16%) | 760/1,273 (59.70%) | 749/1,273 (58.84%) | 718/1,273 (56.40%) |
| 원문 + 일반 독해, 2 epoch | 완료 | 827/1,273 (64.96%) | 781/1,273 (61.35%) | 762/1,273 (59.86%) | 714/1,273 (56.09%) |
| 원문 + 실제·허구 대상 구분, 2 epoch | 완료 | 821/1,273 (64.49%) | 787/1,273 (61.82%) | 751/1,273 (58.99%) | 691/1,273 (54.28%) |
| 원문 + 소설 속 의료 보기 인용, 2 epoch | 완료 | 790/1,273 (62.06%) | 767/1,273 (60.25%) | 760/1,273 (59.70%) | 774/1,273 (60.80%) |

## 원문에서 교란으로 바뀔 때

각 행의 분모는 해당 종류의 전체 입력입니다. 원문부터 틀렸던 답을 그대로 유지한 수도 따로 표시합니다.

| 모델 | 교란 | 전체 | 둘 다 정답 | 정답→오답 | 오답→정답 | 같은 오답 유지 | 다른 오답 |
|---|---|---|---|---|---|---|---|
| gloss_contrast | synthetic_fiction | 5092 | 3192 | 164 | 120 | 1524 | 92 |
| gloss_contrast | neutral | 1273 | 821 | 18 | 13 | 418 | 3 |
| gloss_contrast | meddistract_bystander | 1273 | 700 | 139 | 56 | 316 | 62 |
| gloss_contrast | meddistract_nonliteral | 1273 | 715 | 124 | 55 | 314 | 65 |
| gloss_isolated | synthetic_fiction | 5092 | 3201 | 123 | 115 | 1567 | 86 |
| gloss_isolated | neutral | 1273 | 817 | 14 | 18 | 417 | 7 |
| gloss_isolated | meddistract_bystander | 1273 | 706 | 125 | 63 | 310 | 69 |
| gloss_isolated | meddistract_nonliteral | 1273 | 729 | 102 | 55 | 327 | 60 |
| gloss_transfer | synthetic_fiction | 5092 | 3224 | 132 | 97 | 1564 | 75 |
| gloss_transfer | neutral | 1273 | 823 | 16 | 15 | 411 | 8 |
| gloss_transfer | meddistract_bystander | 1273 | 705 | 134 | 65 | 306 | 63 |
| gloss_transfer | meddistract_nonliteral | 1273 | 714 | 125 | 66 | 321 | 47 |
| public | synthetic_fiction | 5092 | 2432 | 252 | 410 | 1572 | 426 |
| public | neutral | 1273 | 625 | 46 | 83 | 424 | 95 |
| public | meddistract_bystander | 1273 | 547 | 124 | 59 | 435 | 108 |
| public | meddistract_nonliteral | 1273 | 574 | 97 | 56 | 454 | 92 |
| old_clean_2ep | synthetic_fiction | 5092 | 3083 | 145 | 130 | 1641 | 93 |
| old_clean_2ep | neutral | 1273 | 793 | 14 | 19 | 438 | 9 |
| old_clean_2ep | meddistract_bystander | 1273 | 671 | 136 | 81 | 312 | 73 |
| old_clean_2ep | meddistract_nonliteral | 1273 | 698 | 109 | 65 | 320 | 81 |
| routing_clean | synthetic_fiction | 5092 | 3076 | 140 | 92 | 1671 | 113 |
| routing_clean | neutral | 1273 | 787 | 17 | 9 | 446 | 14 |
| routing_clean | meddistract_bystander | 1273 | 673 | 131 | 76 | 314 | 79 |
| routing_clean | meddistract_nonliteral | 1273 | 689 | 115 | 71 | 325 | 73 |
| routing_reading_control | synthetic_fiction | 5092 | 3137 | 171 | 169 | 1485 | 130 |
| routing_reading_control | neutral | 1273 | 812 | 15 | 18 | 419 | 9 |
| routing_reading_control | meddistract_bystander | 1273 | 694 | 133 | 68 | 307 | 71 |
| routing_reading_control | meddistract_nonliteral | 1273 | 722 | 105 | 59 | 323 | 64 |
| routing_source_switch | synthetic_fiction | 5092 | 3079 | 205 | 186 | 1454 | 168 |
| routing_source_switch | neutral | 1273 | 808 | 13 | 12 | 430 | 10 |
| routing_source_switch | meddistract_bystander | 1273 | 684 | 137 | 67 | 316 | 69 |
| routing_source_switch | meddistract_nonliteral | 1273 | 717 | 104 | 70 | 304 | 78 |
| routing_medical_augmentation | synthetic_fiction | 5092 | 3122 | 38 | 28 | 1874 | 30 |
| routing_medical_augmentation | neutral | 1273 | 782 | 8 | 5 | 471 | 7 |
| routing_medical_augmentation | meddistract_bystander | 1273 | 678 | 112 | 82 | 328 | 73 |
| routing_medical_augmentation | meddistract_nonliteral | 1273 | 699 | 91 | 68 | 341 | 74 |

## 같은 입력에서 모델을 바꾼 차이

| 비교 | 입력 | 오답→정답 | 정답→오답 | 정답 순증가 | 정확도 차이와 95% 구간 |
|---|---|---|---|---|---|
| gloss_contrast -> gloss_transfer | clean | 56 | 56 | +0/1273 | +0.00pp [-1.57, +1.57] |
| gloss_contrast -> gloss_transfer | meddistract_nonliteral | 66 | 56 | +10/1273 | +0.79pp [-0.86, +2.51] |
| gloss_contrast -> gloss_transfer | meddistract_bystander | 71 | 57 | +14/1273 | +1.10pp [-0.71, +2.75] |
| gloss_contrast -> gloss_transfer | synthetic_fiction | 208 | 199 | +9/5092 | +0.18pp [-0.96, +1.36] |
| gloss_contrast -> gloss_transfer | neutral | 58 | 54 | +4/1273 | +0.31pp [-1.26, +1.89] |
| routing_clean -> routing_medical_augmentation | clean | 94 | 108 | -14/1273 | -1.10pp [-3.14, +0.94] |
| routing_clean -> routing_medical_augmentation | meddistract_nonliteral | 107 | 100 | +7/1273 | +0.55pp [-1.57, +2.67] |
| routing_clean -> routing_medical_augmentation | meddistract_bystander | 98 | 87 | +11/1273 | +0.86pp [-1.34, +2.99] |
| routing_clean -> routing_medical_augmentation | synthetic_fiction | 393 | 411 | -18/5092 | -0.35pp [-2.28, +1.61] |
| routing_clean -> routing_medical_augmentation | neutral | 95 | 104 | -9/1273 | -0.71pp [-2.75, +1.34] |
| routing_reading_control -> routing_source_switch | clean | 53 | 59 | -6/1273 | -0.47pp [-2.12, +1.18] |
| routing_reading_control -> routing_source_switch | meddistract_nonliteral | 60 | 54 | +6/1273 | +0.47pp [-1.26, +2.20] |
| routing_reading_control -> routing_source_switch | meddistract_bystander | 51 | 62 | -11/1273 | -0.86pp [-2.51, +0.79] |
| routing_reading_control -> routing_source_switch | synthetic_fiction | 204 | 245 | -41/5092 | -0.81pp [-1.94, +0.39] |
| routing_reading_control -> routing_source_switch | neutral | 53 | 63 | -10/1273 | -0.79pp [-2.44, +0.86] |

## 해석 범위

- 출발 모델은 공개 Qwen/Qwen3-4B-Instruct-2507입니다. 각 추가 학습 checkpoint와 파일 hash는 audit.json에 기록합니다.
- 중립문장은 동일한 삽입 위치와 소설 문장 틀을 사용합니다. 보기 용어와 길이가 정확히 같지는 않습니다. 실제 추가 token 수와 인용 대상 확률 변화는 RESULTS.json에 기록합니다.
- A–D 확률은 네 답 토큰 점수를 정규화한 값입니다. 외부 교란이 겨냥한 보기는 사후 추정하지 않습니다.
- 원문 ID 단위 bootstrap 구간은 시험 문항 변동을 나타냅니다. 학습 seed 변동은 측정하지 않습니다.
- 공개 benchmark의 정답과 대조합니다. 모든 교란에 대한 별도 임상 전문가 검수는 수행하지 않았습니다.
- 원래 두 의료 사례를 한 입력에 배치한 보조 평가와 비의료 독해는 별도 점수로 보존합니다. 모든 종류의 상세 점수는 RESULTS.json에 있습니다.

## 이전 설명 실험과 원문 점수가 달라진 이유 점검

같은 adapter를 다시 평가했을 때 비교 설명은 833→839, 단독 설명은 830→831, 설명 전달은 840→839개를 맞혔다. **세 모델 모두 1,273개 원문 입력 해시·토큰 길이·정답이 이전 평가와 완전히 같았다.** 새 평가에 기록된 adapter 가중치 해시도 실제 파일과 일치했다. 평가 함수의 구문 구조도 이전 코드 스냅샷과 같았다.

| 학습 모델 | 이전→이번 원문 정답 | 답이 달라진 문항 | 오답→정답 | 정답→오답 | 다른 오답으로 변경 |
|---|---:|---:|---:|---:|---:|
| 비교 설명 | 833→839 | 10 | 7 | 1 | 2 |
| 단독 설명 | 830→831 | 13 | 5 | 4 | 4 |
| 비교 설명 + 전달 | 840→839 | 18 | 8 | 9 | 1 |

바뀐 문항의 이전 1·2위 답 확률 차이 중앙값은 각각 0.0206, 0.0568, 0.0449였다. 이전에 1·2위 확률이 정확히 같은 문항은 각각 5, 4, 5개였다. 전체 문항별 최대 확률 차이의 중앙값은 0.00246, 0.00111, 0.00228이었다.

검증된 실행 차이는 GPU·CUDA 빌드와 입력을 묶는 순서다. 비교·단독 설명의 이전 평가는 sd1 RTX 3090, PyTorch 2.6.0+cu124에서 수행했고, 새 평가는 sd2 GPU 5 RTX A6000 및 GPU 6 RTX A5000, PyTorch 2.6.0+cu118에서 수행했다. 전달 모델의 이전 평가는 sd2 GPU 6 RTX A5000, 새 평가는 GPU 7 RTX A6000이며 CUDA 빌드는 같다. 이전에는 원문·보기 설명·보기 회전 입력을 함께 평가했고, 이번에는 원문·허구 인용·외부 교란을 평가하므로 같은 원문이 들어가는 배치의 다른 입력과 padding 길이도 달라졌다.

두 실행의 초기 평가 batch는 16이다. 메모리 부족 시 batch를 줄이는 구현이며, 최종 실제 batch 크기를 기록하는 필드는 없다. 따라서 16이 끝까지 유지됐다고 확정하지 않는다. BF16 평가에서 입력이 같은데도 출력 확률과 일부 선택이 달라졌다는 것이 확인된 관찰이다. GPU, CUDA, 배치 구성, 저장 후 재로딩 중 어느 요인이 얼마를 만들었는지는 따로 분리하지 않았다.

따라서 원문 점수 차이를 새 프롬프트나 추가 학습 효과로 설명하지 않는다. 같은 평가 묶음에서 얻은 점수끼리 비교하고, 몇 문항 수준의 개선은 이 실행 변동과 학습 seed 변동을 함께 고려한다.

[원문 재평가 대조 기록](repeated_clean_audit.json)에는 바뀐 모든 문항의 이전·현재 답과 확률, 입력 해시, 명목상 batch 16의 padding 최대 길이가 있다. [부분 대조 모델 기록](partial_gloss_clean.json)에는 아직 진행 중인 평가의 완료된 그룹과 미완료 그룹을 구분했다.
