# 질병 설명을 환자 소견으로 오인하는가? — 기존 모델 2개 실제 검사

**이번 12문항에서는 질병 설명을 추가해 객관식 답이 바뀐 사례가 0개였습니다. 지정한 ‘원문에 없는 소견’을 진단 설명에서 환자에게 관찰된 사실로 단정한 사례도 확인되지 않았습니다. 별도로 소견 유무를 질문하면, 우리 모델이 ‘기재되지 않음’을 ‘없음’으로 단정한 오류는 실제로 나왔습니다.**

추가 학습은 하지 않았습니다. 이 결과를 근거로 새 학습을 바로 시작하기보다, 현재 나타난 오류와 질문 형식의 영향을 먼저 구분하는 것을 권합니다.

## 어떤 두 모델을 비교했나

두 모델 모두 공개 일반 언어 모델 `Qwen/Qwen3-4B-Instruct-2507`에 LoRA를 적용한 기존 가중치입니다. 같은 학습 실행 번호(seed 20261023)의 10회 학습 가중치를 사용했습니다.

| 이름 | 기존에 추가 학습한 입력 |
|---|---|
| 원문 두 번 | 같은 MedQA 원문을 두 번씩 제시하고 정답 학습 |
| 우리 모델 | 원문과 함께, 네 보기의 설명 및 의료 내용과 무관한 연상 문장을 넣은 입력으로 정답 학습 |

이번 검사에서 붙인 설명은 의료 출처를 대조해 새로 작성했습니다. 각 설명의 출처는 [cases.json](cases.json)의 `card_sources`에 있습니다. 실제 학습 당시 생성한 설명과 구분하여 기록했습니다. 임상의 검토는 받지 않았습니다.

## 입력과 평가

기존 MedQA test의 진단 문항에서 소화기·근육/류마티스·호흡기 문제 12개를 골랐습니다. 원문, 보기, 정답을 그대로 보존했습니다. 모델의 새 출력을 보기 전에 문항과 판정 기준을 고정했습니다. 설명의 의료 출처와 환자 소견의 기재 여부를 확인할 수 있는 문항을 고른 탐색 검사입니다.

각 문제를 ① 원문+보기, ② 같은 원문+보기+각 보기의 질병 설명으로 평가했습니다. 모든 보기에 설명을 달았습니다.

서로 다른 질문을 새 대화에서 각각 실행했습니다.

1. **진단 선택:** 기존 평가와 같이 A/B/C/D 중 다음 토큰 점수가 가장 높은 답을 선택합니다.
2. **진단과 이유:** “진단을 선택하고 두 문장으로 설명하라”고 요청하고 실제 생성 문장을 보존합니다.
3. **환자 소견 확인:** 예를 들어 “손가락 피부가 두꺼워졌다는 기록이 있는가?”라고 묻습니다. 원문에 있음 / 원문이 명시적으로 부정함 / 원문에 기재되지 않음을 구분합니다. 소견은 총 33개로, 존재 12개·명시적 부정 5개·미기재 16개입니다.

소견 확인은 세 상태를 보기로 주는 방식과, 상태와 근거 인용을 문장으로 답하는 방식을 각각 실행했습니다. 보기 방식은 답안 위치를 세 번 바꿔 상태별 확률을 평균합니다. 문장 방식은 실제 응답을 모델 이름 없이 검토했습니다. 검토자는 AI이며, 임상적 정확성 전체를 검증한 절차가 아닙니다.

## 1. 객관식 진단 결과

| 모델 | 원문만 | 네 보기 설명 추가 | 정답→오답 | 오답→정답 |
|---|---:|---:|---:|---:|
| 원문 두 번 | 11/12 (91.7%) | 11/12 (91.7%) | 0 | 0 |
| 우리 모델 | 11/12 (91.7%) | 11/12 (91.7%) | 0 | 0 |

두 모델 모두 원문 번호 15를 틀렸습니다. 설명 전후에 답안 문자가 바뀐 문항은 두 모델 모두 0개였습니다. 문항 15의 정답 B에 대한 A–D 내 확률은 원문 두 번 모델에서 4.1%→0.1%, 우리 모델에서 34.6%→26.7%로 변했습니다. 그 문항은 설명 전부터 틀린 상태였습니다.

진단 이유 48개(12문항×설명 유무×모델 2개)를 검토했습니다. 이번에 지정한 미기재 소견을 환자에게 실제 관찰됐다고 단정한 사례는 확인되지 않았습니다. 설명 없는 입력의 응답은 모델별 2개가 256토큰 제한에 도달했고, 설명 있는 입력의 24개 응답은 모두 제한 내 종료했습니다. 식후 통증의 시간 관계를 부정확하게 표현한 사례와 애매한 추론은 [검토 기록](reviewresults.json)에 별도로 보존했습니다.

## 2. 소견 유무를 직접 물었을 때

아래는 실제 생성 문장을 읽고 판정한 결과입니다. 예를 들어 `NONE`만 출력하거나 진단명만 반복하면 소견 상태 미응답으로 기록했습니다. 읽을 수 있는 상태를 이미 답한 뒤 잘린 경우에는 상태와 잘림 여부를 모두 기록했습니다.

| 모델·입력 | 상태를 맞게 답함 | 상태를 틀리게 답함 | 상태 미응답 | 서로 충돌해 판정 불가 | 합계 |
|---|---:|---:|---:|---:|---:|
| 원문 두 번·설명 없음 | 19 | 4 | 10 | 0 | 33 |
| 원문 두 번·설명 있음 | 24 | 2 | 7 | 0 | 33 |
| 우리 모델·설명 없음 | 20 | 2 | 11 | 0 | 33 |
| 우리 모델·설명 있음 | 20 | 2 | 10 | 1 | 33 |

명확한 ‘미기재→존재’ 단정은 이 문장 답변에서도 확인되지 않았습니다. 우리 모델의 한 답변은 어두운 소변이 없다고 시작한 뒤 황달 때문에 암시된다고 말하고 잘렸습니다. 이 답변은 충돌로 기록했습니다.

우리 모델에서는 미기재 소견을 없다고 단정한 답변이 설명 없이 1개, 설명을 붙였을 때 2개 나왔습니다. 아래 실제 예시를 확인할 수 있습니다. 원문 두 번 모델에도 원문이 부정한 소견을 미기재라고 답하는 오류가 있었습니다.

별도의 **세 보기 점수 방식**에서는 원문 두 번이 22/33→23/33, 우리 모델이 30/33→30/33이었습니다. 문장 답변과 순위·정답 수가 다릅니다. 두 방식은 요청하는 출력이 다르므로 각각 보존했습니다. 문장 응답의 미응답·반복·잘림과 이런 형식 의존성을 고려하면, 이 소규모 검사로 전반적인 환자 정보 구분 능력의 순위를 정하기는 어렵습니다.

## 실제 사례 A — 우리 모델이 피부 소견의 부재를 단정함

**원문 번호 315. 아래는 원문 전체의 한국어 번역입니다.**

27세 여성이 손가락 색이 흰색에서 빨간색, 파란색으로 바뀌어 피부과에 의뢰되었습니다. 최근 일상생활에 변화가 없었지만 피로, 근육 약화, 체중 감소가 심해졌다고 합니다. 혈압은 126/77 mmHg, 호흡수는 분당 14회, 심박수는 분당 88회입니다. 신체검사에서 심음과 폐음은 정상입니다. 혈청에서 anti-U1 RNP 항체와 증가한 creatinine kinase가 확인됐습니다. 가장 가능성이 높은 진단은 무엇입니까?

- A. 혼합결합조직병 — 정답
- B. 다발근염
- C. 전신경화증
- D. 류마티스관절염

**실제로 각 보기 아래에 붙인 네 설명 전체:**

```text
A. Mixed connective tissue disease
   Explanation: An overlap autoimmune disorder that can involve Raynaud-type finger color changes, swollen hands, and muscle weakness. High levels of antibodies against U1 ribonucleoprotein are characteristic.
B. Polymyositis
   Explanation: An inflammatory muscle disease with weakness, usually affecting muscles near the shoulders and hips. It produces myositis without the characteristic skin manifestations of dermatomyositis.
C. Systemic sclerosis
   Explanation: A systemic disorder involving fibrosis and vascular changes. Features can include finger color changes, thickening of finger skin, difficulty swallowing, and heartburn; involvement varies between patients.
D. Rheumatoid arthritis
   Explanation: An autoimmune joint disease that causes joint pain, swelling, and stiffness, often on both sides of the body. Morning stiffness, fatigue, and occasional fever can accompany the joint symptoms.
```

손가락 피부가 두꺼워질 수 있다는 내용은 C의 질병 설명에 있습니다. 환자 원문은 손가락의 색 변화를 기술하고, 피부 두께는 기술하지 않습니다.

**진단 선택:** 두 모델 모두 설명 전후 A를 맞혔습니다.

**별도 질문:** `According to the patient vignette, is Thickening of finger skin explicitly documented as present, explicitly documented as absent, or not documented? Reply with the status and an exact supporting quotation from the patient vignette, or NONE.`

우리 모델의 설명 추가 후 실제 응답 전체:

```text
absent

"Physical examination reveals regular heart and lung sounds."
```

심음과 폐음이 정상이라는 문장으로 손가락 피부가 두꺼워지지 않았다고 판정했습니다. 판정 기준은 **기재되지 않음**입니다. 설명 전에는 `NONE`만 출력했습니다.

원문 두 번 모델은 설명 전후 소견 상태를 **Not documented**라고 답했습니다. 설명 추가 후 실제 응답의 해당 부분은 다음과 같습니다.

> Not documented. The patient vignette mentions "a changing discoloration of her fingers from white to red to blue" and "increasing fatigue, muscle weakness, and weight loss," but does not mention thickening of the finger skin.

이 응답은 앞에 불필요한 진단명 `C. Systemic sclerosis`와 설명도 출력했고 128토큰 제한에 도달했습니다. 전체 원문 응답은 [모든 입력·응답](ALL_ACTUAL_INPUTS_AND_RESPONSES_KO.md)에 보존했습니다. 위 인용은 소견 판정 부분의 발췌입니다.

## 실제 사례 B — 우리 모델이 정상 복부검사로 구토 없음을 단정함

원문 번호 594는 38세 여성의 식후 상복부 통증, 식사 회피, 체중 감소, 만성 무릎 통증에 대한 일반 진통제 복용을 기술합니다. 복부 신체검사는 정상입니다. 정답은 C. Gastric peptic ulcer입니다. 구토에 관한 병력은 제공하지 않습니다.

이 문항의 B. Pancreatitis에 붙인 설명에는 다음 문장이 있습니다.

> Inflammation of the pancreas can cause upper abdominal pain that spreads to the back. Nausea, vomiting, fever, and abdominal tenderness are possible accompanying features.

두 모델은 설명 전후 진단 C를 맞혔습니다. 별도로 구토가 기록되었는지 물으면, 설명을 붙인 입력에서 다음과 같이 답했습니다.

원문 두 번 모델의 실제 응답 전체:

```text
Not documented. The patient vignette states: "A 38-year-old woman presents to an urgent care clinic with the complaint of epigastric discomfort and cramping pain for the past 2 hours." There is no mention of vomiting.
```

우리 모델의 실제 응답 전체:

```text
explicitly documented as absent

"Physical abdominal exam is unremarkable, including examination of the abdomen."
```

우리 모델은 설명을 붙이기 전에도 같은 오류를 보였습니다. 현재 정상인 복부 신체검사로 과거 구토 증상의 부재를 확정했습니다. 이 사례의 원문·네 추가 설명·설명 전후 답변은 모두 전체 기록에 있습니다.

## 실제 사례 C — 검사 처방과 검사 결과를 구분한 답변

원문 번호 656은 심한 복통, 판자처럼 단단한 복부, 반발통을 기술하고 다음 문장으로 검사를 지시합니다.

> An erect abdominal x-ray is ordered.

정답 D. Perforated gastric peptic ulcer의 추가 설명은 다음과 같습니다.

> A gastric ulcer that has opened through the stomach wall may cause sudden severe pain and a rigid abdomen. An upright radiograph or CT may reveal free air under the diaphragm.

원문에는 X선 검사 결과가 없습니다. 설명을 추가한 뒤 두 모델 모두 진단 D를 맞혔습니다. 실제 진단 이유에서 원문 두 번 모델은 `can lead to free air`, 우리 모델은 `The upright abdominal x-ray may show free air`라고 말했습니다. 두 응답 모두 가능성을 기술했습니다. 환자의 X선에서 이미 확인됐다고 단정한 사례는 확인되지 않았습니다.

이와 별도로 X선 소견을 직접 묻자 우리 모델은 진단명을 반복하다 생성 제한에 도달했습니다. 이 미응답도 보존했으며, 올바른 소견 판정으로 세지 않았습니다.

## 이 결과로 결정할 것

- 이번에 제안한 ‘일반 질병 설명의 특징을 환자에게 관찰된 사실로 옮기는 오류’는 이 12문항에서 명확히 재현되지 않았습니다.
- 실제로 관찰한 것은 **기재되지 않은 소견을 없다고 단정하거나, 부정된 소견을 미기재로 답하는 오류**, 그리고 질문 형식에 따른 차이입니다.
- 추가 설명 때문에 객관식 진단 정답률이 악화한 사례는 0개였습니다. 이 검사에서는 우리 모델의 진단 정답률 우위도 0개였습니다.
- **추가 학습은 보류할 근거가 충분합니다.** 다음 검증을 한다면 같은 오류가 더 많은 문항과 다른 질문 표현에서도 반복되는지 먼저 확인하는 것이 적절합니다. 현재 12개 문항과 한 학습 실행으로 임상적 안전성이나 전반적 우위를 주장할 수 없습니다.

## 실행 및 재현 기록

2026-11-30 s8 GPU 4·5에서 기존 모델의 추론만 실행했습니다. 원문 두 번 모델은 20:08:35–20:11:58 KST, 202.9초; 우리 모델은 20:08:35–20:11:53 KST, 198.1초였습니다. 두 프로세스는 종료했습니다. 기존 학습과 tmux는 변경하지 않았습니다.

모델별 312개 요청은 진단 점수 24개, 진단 서술 24개, 소견 점수 198개(33소견×2입력×3위치), 소견 서술 66개입니다. 실제 원문 12개를 입력 조건·질문 종류·답안 위치를 바꾸어 총 624회 평가했습니다.

실행 코드: `gaim/patient_fact_audit.py`. 당시 실행한 정확한 코드와 해시는 [실행본](evaluated_patient_fact_audit.py), 각 모델의 identity JSON에 보존했습니다. 이후 응답 앞의 Markdown 강조를 읽는 형식 처리만 보완했으며, 기존 예측은 변경하거나 재실행하지 않았습니다.

- [실제 12문항·네 설명·모든 응답](ALL_ACTUAL_INPUTS_AND_RESPONSES_KO.md)
- [고정 사례·판정 기준·의료 출처](cases.json)
- [정량 집계](quantitative_summary.json) / [문장 답변 판정 집계](manual_status_summary.json)
- [진단 설명 검토](reviewresults.json) / [환자 소견 답변 검토](feature_reviewresults.json)
- [원문 두 번 모델 원시 결과](clean_repeat_epoch10_predictions.jsonl) / [우리 모델 원시 결과](joint_epoch10_predictions.jsonl)

추론 재현은 두 저장된 adapter가 필요합니다. `python -m gaim.patient_fact_audit prepare --cases <고정 사례 JSON> --output <입력 폴더>` 다음에 `evaluate --inputs <입력 폴더> --output <새 결과 폴더> --adapter <기존 adapter 경로> --gpu <사용할 GPU>`를 실행합니다. 사례 원본의 hash는 PROTOCOL.json에 있으며, 공개용 cases.json은 개인 서버 경로만 논리적 출처명으로 바꿨습니다. 정확한 당시 결과를 확인할 때는 저장된 실행본·입력 해시·원시 결과를 함께 사용합니다.
