> **완료 스냅샷:** 2026-10-23, 10개 모델의 동일 입력 평가가 모두 완료됐다. 모델당11,464개 입력이다. 이전 부분 스냅샷은 별도 이름으로 보존했다.

# 기존 학습 모델의 공통 평가

모든 모델에 같은 11,464개 입력을 사용합니다. 가중치는 갱신하지 않습니다. 기존에 관찰한 MedQA test와 파생 교란의 탐색 비교입니다.

| 모델과 추가 학습 자료 | 상태 | 원문 | 비의학적 용어 사용 | 다른 대상 이야기 | 네 인용 모두 정답 |
|---|---|---|---|---|---|
| 원문 반복: 설명 실험의 2 epoch 대조 | 완료 | 824/1,273 (64.73%) | 768/1,273 (60.33%) | 754/1,273 (59.23%) | 693/1,273 (54.44%) |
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
| gloss_clean | synthetic_fiction | 5092 | 3083 | 213 | 173 | 1475 | 148 |
| gloss_clean | neutral | 1273 | 813 | 11 | 14 | 422 | 13 |
| gloss_clean | meddistract_bystander | 1273 | 699 | 125 | 55 | 319 | 75 |
| gloss_clean | meddistract_nonliteral | 1273 | 717 | 107 | 51 | 330 | 68 |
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
| gloss_clean -> gloss_isolated | clean | 72 | 65 | +7/1273 | +0.55pp [-1.26, +2.20] |
| gloss_clean -> gloss_isolated | meddistract_nonliteral | 85 | 69 | +16/1273 | +1.26pp [-0.63, +3.06] |
| gloss_clean -> gloss_isolated | meddistract_bystander | 89 | 74 | +15/1273 | +1.18pp [-0.79, +3.06] |
| gloss_clean -> gloss_isolated | synthetic_fiction | 320 | 260 | +60/5092 | +1.18pp [-0.26, +2.57] |
| gloss_clean -> gloss_isolated | neutral | 71 | 63 | +8/1273 | +0.63pp [-1.26, +2.36] |
| gloss_clean -> gloss_contrast | clean | 79 | 64 | +15/1273 | +1.18pp [-0.71, +2.99] |
| gloss_clean -> gloss_contrast | meddistract_nonliteral | 79 | 77 | +2/1273 | +0.16pp [-1.81, +2.04] |
| gloss_clean -> gloss_contrast | meddistract_bystander | 85 | 83 | +2/1273 | +0.16pp [-1.81, +2.20] |
| gloss_clean -> gloss_contrast | synthetic_fiction | 322 | 266 | +56/5092 | +1.10pp [-0.41, +2.53] |
| gloss_clean -> gloss_contrast | neutral | 83 | 76 | +7/1273 | +0.55pp [-1.49, +2.44] |
| gloss_clean -> gloss_transfer | clean | 78 | 63 | +15/1273 | +1.18pp [-0.63, +2.99] |
| gloss_clean -> gloss_transfer | meddistract_nonliteral | 85 | 73 | +12/1273 | +0.94pp [-1.02, +2.83] |
| gloss_clean -> gloss_transfer | meddistract_bystander | 97 | 81 | +16/1273 | +1.26pp [-0.79, +3.30] |
| gloss_clean -> gloss_transfer | synthetic_fiction | 330 | 265 | +65/5092 | +1.28pp [-0.12, +2.71] |
| gloss_clean -> gloss_transfer | neutral | 73 | 62 | +11/1273 | +0.86pp [-0.86, +2.59] |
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

## 동일 입력 재실행 차이

이전 설명 실험과 이번 원문 입력1,273개는 입력 hash·토큰 길이·gold가 같았다. 같은 checkpoint의 정답 수는 비교 설명833→839, 개별 설명830→831, 설명 전달840→839로 변했다. GPU·CUDA·배치 구성의 변화와 출력 확률 변동이 함께 관측됐으며, 원인별 영향은 분리하지 않았다. 이번 비교는 위 공통 평가 표를 사용하고 과거 숫자를 덮어쓰지 않는다. 상세 근거는 `repeated_clean_audit.json`에 있다.
