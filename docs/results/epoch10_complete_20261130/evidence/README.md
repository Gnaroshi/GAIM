# 결과와 실제 입력의 공개 근거

2026-11-30까지 수집한 기존 스냅샷과 실제 예시를 보관한다. 이 파일을 만들기 위해 학습이나 모델 추론을 다시 실행하지 않았다. 파일마다 원래 수집 시점과 완료 상태가 다르므로 가장 최근 학습의 전체 완료 기록으로 합치지 않는다.

| 파일 | 내용 |
|---|---|
| `s8_complete_results.json` | s8의 완료된 10회 모델과 전체 지표 집계 |
| `s8_raw_snapshot.json` | 해당 집계에 사용한 원래 결과 스냅샷 |
| `s8_semantic_recomputed.json` | 연상·대응 중립 입력의 쌍별 집계 |
| `other_10_epoch_results.json` | 초기 의견 선택과 후속 10회 실행의 결과 |
| `training_settings_and_lora.json` | 실제 학습 설정·LoRA 저장 가중치 확인 |
| `followup_results_snapshot.json` | 새 학습·이어 학습을 비교한 수집 기록 |
| `weekend_results_snapshot.json` | 검증 자료로 모델을 고른 주말 실험 결과 |
| `stability_results_snapshot.json` | 작은 학습률과 1회 답안 확률 학습의 당시 결과 |
| `small_learning_rate_evidence.json` | 1→10회 가중치 변화, 학습 오차, 시간, 같은 평가 방식의 성적 |
| `exact_neutral_examples.json` | 중립 문장·네 보기 설명·실제 모델 응답 |
| `actual_four_fiction_examples.json` | 네 보기 내용을 각각 인용한 실제 입력과 응답 |
| `actual_evaluation_examples.json` | 외부 교란·대상 구분·MedEinst 등의 실제 예시 |
| `actual_followup_inputs.json` | 사용자 추측·근거 위치·보기 순서 등 후속 평가 입력 |

개인 컴퓨터와 서버의 절대 경로를 `${REPO}`, `${S8_RUN}`, `${WEEKEND_RUN}`, `${STABILITY_RUN}` 같은 경로 표시로 치환했다. 수치·모델 답·원래 정답·설정·데이터 해시는 바꾸지 않았다. `MANIFEST.json`에 원본 파일과 공개 파일의 SHA-256 및 치환 내용을 기록했다.

실제 생성 입력과 원문 문제의 출처는 [제3자 자료 안내](../../../../THIRD_PARTY_NOTICES.md)를 따른다. 생성 설명의 의학적 정확성, MedEinst 진단명 매칭 문제, 시험 재사용 및 실행 간 차이는 [예시 설명](../ALL_TERMS_WITH_EXAMPLES_KO.md)에 적었다. 모델 가중치·캐시·전체 작업 로그는 이 저장소에 포함하지 않는다.
