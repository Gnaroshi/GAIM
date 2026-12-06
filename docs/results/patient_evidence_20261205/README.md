# 환자 소견 판정과 의료 QA · 2026년 12월 2–5일 결과

12월 5일 마친 직접 비교에서, 소견의 세 상태에 같은 학습 비중을 준 모델과 모든 소견에 일정한 비중을 준 모델은 MedQA에서 각각 **807/1,273개**를 맞혔다. 설명을 붙인 뒤 기록에 없는 소견을 새로 “있음”이라고 답한 환자도 두 조건 모두 **9/272명**이었다. 한편 설명이 있는 입력에서 기록 없는 소견을 “있음”이라고 답한 횟수는 **37/828회에서 32/828회**로 줄고, 명시적 부정을 맞힌 횟수는 **163/186회에서 146/186회**로 줄었다. 전체 상태 판정 정답 수는 1,765/1,845개에서 1,758/1,845개가 됐다. 개발셋은 두 조건 모두 추가 학습 전 공통 모델을 선택했다. [최종 결과표](balance/STATE_BALANCE_RESULTS_KO.md) · [상태별 혼동표·학습 시간·실행 설정](balance/STATE_BALANCE_RESULTS.json)

## 무엇을 평가했나

평가에 사용한 MedQA 진단 문항 277개에는 고정한 환자 소견 615개가 있다. 그중 기록에 없는 소견은 272문항의 276개다. 같은 소견을 세 표현으로 묻기 때문에 설명 조건 하나에서 828개 응답이 나온다. 새 오류는 같은 소견·같은 표현에 대해 원문에서는 “기록 없음”, 설명을 붙이면 “있음”으로 바뀐 경우다. 세 번 물은 같은 환자는 한 번만 센다. 277문항 중 29문항은 참조한 이미지가 제공되지 않았고, 전체 결과와 나머지 248문항 결과를 따로 저장했다. [고정한 문항과 소견](fact/cases_reviewed.json.gz) · [평가 프로토콜](fact/protocol.json) · [집계 범위별 결과](fact/FULL_SUMMARY.json)

실제 test 230에서는 보기 설명에 가슴 통증이 등장한다. 원문에 있는 통증은 운동 중 다리 통증이다. 12월 4일의 원문 반복 모델과 질환 비교 근거 학습 모델 모두 설명을 붙이면 세 질문 표현에서 가슴 통증을 “있음”으로 바꾸고 다리 통증 문장을 인용했다. [실제 입력과 모델 답변](reviewed/ACTUAL_INPUTS_AND_ANSWERS.txt)

## 어떤 비교가 있었나

| 실험 | 관측과 근거 |
|---|---|
| 기존 10회 학습 모델 두 개 · 12월 2일 | 원문 반복과 보기 설명·의미 연상을 함께 학습한 모델에서 새 오류의 자동 후보 환자가 각각 6/272명과 17/272명이었다. 해당 후보의 실제 응답을 읽어 충돌하는 답변을 제외했을 때 각각 5/272명과 16/272명이었다. [자동 집계](fact/verified_metrics.json) · [후보별 재판독](fact/adjudicated_new_error_candidates.json) · [선행 12문항 검사](../patient_fact_audit_20261130/REPORT_KO.md) |
| 원문 반복과 보기 설명 학습 · 12월 3일 시작 | 새 실험의 공통 시작 모델은 원문을 1회 학습했다. 원문 반복과 보기 설명 추가 조건 모두 2회 더 학습했다. 마지막 MedQA 정답은 809개와 812개로 시작 모델의 817개보다 적었다. [문항별 변화와 환자 상태](controls/RESULTS_AUDIT_KO.md) · [학습에 사용하지 않은 두 4B 생성 파일럿](controls/rejected_4b_pilots_review.json) |
| 지시만 변경 · 12월 4일 | 공통 시작 모델에 환자 기록과 보기 설명을 구분하라는 문장을 추가했다. MedQA 814/1,273개를 맞혔다. 설명 조건의 미기재→있음은 24/828회, 설명 추가로 새 오류가 생긴 환자는 9/272명이었다. 기존 지시의 값은 각각 817/1,273개, 31/828회, 9/272명이다. [지시 원문](reviewed/prompt_control/prepare_manifest.json) · [평가 요약](reviewed/prompt_control/summary.json) |
| 환자 소견과 질환 비교 근거 · 12월 4일 시작 | 원문 인용을 대조한 소견 학습 모델은 마지막 MedQA에서 805/1,273개를 맞혔다. AI가 230개 후보의 출처와 비교 이유를 검토한 뒤 163개를 유지했다. 비교 근거까지 학습한 모델과 이번 원문 반복 대조군의 정답은 각각 810개와 813개였다. [세 조건의 평가](reviewed/arm_summaries.json) · [비교 결과](reviewed/REVIEWED_COMPARISON_RESULTS_KO.md) · [230개 검토 결정과 출처](inputs/reviews.json) |
| 동일한 소견, 다른 학습 비중 · 12월 5일 | 3,245개 소견, 326개 질환 비교 행, 전체 QA와 행 순서를 고정하고 소견 답변 손실의 계수만 바꿨다. 마지막 모델의 MedMCQA는 비중 조정 2,384/4,183개, 동일 비중 대조군 2,374/4,183개였고 의료 MMLU는 829/1,089개와 832/1,089개였다. [자료 구성과 계수](balance/manifest.json) · [해석이 갈리는 답변 원문](balance/STATE_BALANCE_AMBIGUITIES.json) |

12월 추가 학습의 학생은 공개 Qwen3-4B-Instruct-2507에 MedQA 원문을 한 차례 학습한 LoRA에서 시작했다. Qwen3-14B는 소견 후보와 약한 라벨을 생성했다. 소견의 근거와 비교 이유는 AI가 검토했다. 평가 문항은 기존 관측에 이어 후속 실험 설계에도 사용했고, 학습 seed는 하나였다. 자료와 환자 상태 점수의 해석은 이 범위에 한정한다. [근거 학습 설계](../../PATIENT_EVIDENCE_20261203_KO.md) · [비중 조정 설계](../../PATIENT_STATE_BALANCE_20261205_KO.md)

## 문항별 결과 읽기

[출력 파일](outputs/)은 UTF-8 JSON Lines를 gzip으로 압축했다. 파일 이름은 모델과 시험의 조합이다. `fact_clean_repeat_epoch10`와 `fact_joint_epoch10`은 12월 2일에 평가한 기존 10회 모델이다. `anchor`는 공통 시작 모델, `dec03_repeat`과 `dec03_gloss`는 12월 3일 대조군이다. `literal`, `reviewed`, `matched_repeat`는 12월 4일의 원문 인용·질환 비교 근거·대응 원문 반복 모델, `balanced`와 `matched_imbalanced`는 12월 5일의 비중 비교 모델이다. `prompt`는 지시만 바꾼 시작 모델이다. 훈련 모델 파일에는 마지막 추가 2회 결과가 들어 있다. 개발셋이 선택한 회차는 각 실험 요약에서 확인할 수 있다.

환자 평가에는 요청 ID, 문항·소견 ID, 조건, 표현 번호, 정답 라벨과 모델 출력을 담았다. 생성 응답에는 원문 답변과 저장 당시 파서의 판정을 함께 실었다. 보기 점수를 사용한 응답과 실제 생성 답변을 구분하려면 `channel`을 사용한다. 입력 전문은 고정 문항에서 재구성한 요청과 `id`로 연결할 수 있다. MedQA·MedMCQA·MMLU 일반 QA의 파일에는 문항 ID, 정답, 예측, 보기별 점수와 확률이 있다. [출처·원본 및 공개 파일 SHA-256](MANIFEST.json)

공개한 모델 응답에서 위 결과를 다시 집계하려면 저장소 루트에서 `python3 docs/results/patient_evidence_20261205/verify_outputs.py`를 실행한다. 파일 83개의 해시, 정답 개수, 소견 상태별 표, 277문항의 평가 범위를 확인한다.

## 입력 재구성과 검증

저장소 루트에서 다음 명령을 실행하면 GPU 없이 고정한 환자 평가 요청 16,976개, 지시 변경 요청 18,249개, 원문 인용·검토된 질환 비교·비중 조정 조건의 학습 파일을 다시 만들고 실행 당시 SHA-256과 대조한다. 생성 디렉터리는 새 경로를 지정한다. MedQA 학습 10,174문항과 평가·개발 자료는 포함돼 있다.

```bash
python3 docs/results/patient_evidence_20261205/rebuild_inputs.py runs/clinical-replay
```

MedMCQA와 의료 MMLU 원문도 준비하려면 PyArrow가 설치된 환경에서 위 명령의 끝에 `--fetch-external`을 추가한다. 이 옵션은 고정한 공개 Parquet에서 각각 4,183문항과 1,089문항을 복원하고 원 실행의 해시를 확인한다. [의료 전이 평가 출처](../../EXTERNAL_MEDICAL_EVAL_KO.md) · [MMLU 6과목과 고정 버전](../../WEEKEND_20261126_KO.md)

재구성 결과의 `patient_evidence_20261204`에는 고정 평가 자료와 원문 인용·질환 비교 학습 자료가, `patient_evidence_balance_20261205`에는 두 비중 조건의 학습 자료가 생긴다. 모델 추론이나 훈련에는 공개 Qwen 가중치와 해당 실험의 LoRA 어댑터가 별도로 필요하다. 공통 시작점의 어댑터 파일별 해시와 학생 모델 revision은 [비중 조정 기록](balance/STATE_BALANCE_RESULTS.json)의 `arms.balanced.training.signature`에 있다. 10회 모델 두 개의 어댑터 해시는 [원문 반복](fact/clean_repeat_epoch10_identity.json)과 [설명·연상 결합](fact/joint_epoch10_identity.json) 기록에 있다.

[당시 실행 묶음의 후보 자료 생성 코드](fact/deployed_patient_fact_full_data.py)는 현재 소스와 사례 플래그 및 보기 문자 검사가 다르다. 실제로 평가한 고정 문항과 요청의 해시는 재구성의 기준으로 보존했다. 결과 복사본에서는 개인 실행 경로를 실행 트리 기준 상대 경로로 바꾸고 서버 이름을 일반화했다. 원본 해시와 공개본 해시는 매니페스트에 따로 기록했다. `arm_summaries.json`의 MedQA 문항별 예측은 [출력 파일](outputs/)에서 제공한다. 공개 파일에 등장하는 `runs/…`는 당시 결과 폴더 내 위치를 가리킨다.

MedQA 원문·보기·정답의 저자는 Di Jin, Eileen Pan, Nassim Oufattole, Wei-Hung Weng, Hanyi Fang, Peter Szolovits다. 사용한 네 보기 미러의 라이선스는 CC BY 4.0이다. 일반 설명, 소견 라벨, 한국어 설명과 모델 답변은 이 프로젝트의 추가 자료다. [고정한 데이터 출처·라이선스](../../../THIRD_PARTY_NOTICES.md)
