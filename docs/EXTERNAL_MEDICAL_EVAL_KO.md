# 다른 의료 문제와 임상 근거 변경에서 평가하기

2026-10-23에 고정한 **평가 전용 자료**다. MedQA로 학습한 모델이 다른 의료 시험에서도 정확해지는지, 환자의 임상 정보가 바뀌었을 때 진단도 올바르게 바꾸는지 확인한다. 이 자료로 모델을 학습하거나 설정을 선택하지 않는다.

## 자료와 실제 입력

| 자료 | 전체 범위 | 모델이 받는 입력 | 정답과 채점 |
| --- | --- | --- | --- |
| MedMCQA | 공개 validation 4,183문항 | 원문 질문과 원래 A–D 보기 | 공개 `cop`의 0·1·2·3을 A·B·C·D로 변환. 다음 답안 위치의 네 글자 점수 중 최대값 |
| MedEinst | test 10,766사례, 5,383쌍 | 각 사례의 원래 `narrative`만 독립 입력 | 생성한 진단명과 해당 사례의 `ground_truth` 비교 |

MedMCQA의 정답 설명 `exp`는 모델 입력에 넣지 않는다. `choice_type=multi`도 유지한다. 이 값은 보기 자체가 여러 항목의 조합인 문항을 포함하며, 공개 파일의 정답은 한 개의 `cop`다. 전체 4,183문항을 평가한다. 정답이 공개되지 않은 공식 test 6,150문항과 구분한다.

MedEinst의 동일한 `case_id`에는 **control과 trap 두 사례**가 있다. 두 사례의 정답 진단은 모두 다르다. 두 사례를 한 prompt에 이어 붙이지 않고 각각 답하게 한 뒤, 저장된 결과를 `case_id`로 묶는다. 보기가 없는 자료에 선택지를 새로 만들지 않는다. 나이와 성별은 narrative에 이미 포함되어 있어 별도로 반복하지 않는다.

MedEinst에는 다음 지시와 원문 사례만 넣는다.

> Read the clinical case and give the single most likely diagnosis. Reply with only the diagnosis name, without explanations, lists, or answer letters.

생성은 greedy, 최대 64개 새 토큰이다. 모든 원문 토큰을 보존한다. 모델 문맥 길이를 넘으면 실패를 기록하며 문장을 몰래 자르지 않는다. 실제 입력 토큰 수는 각 실행의 `input_lengths.json`에 남긴다.

## 진단명을 어떻게 채점하는가

공개 test의 정답 문자열은 **46개**다. 논문이 설명하는 49개 질환과 이 배포 파일의 값이 다르므로 두 수를 구분한다. 공식 동의어 표가 확인되지 않아, 46개 원래 정답 문자열로만 채점 사전을 만든다. 이 사전은 모델 입력에 노출하지 않는다.

대소문자·유니코드 표기·문장부호·공백만 정규화한다. 예를 들어 출력 `PNEUMONIA.`는 정답 문자열 `Pneumonia`와 일치한다. `It is pneumonia because ...`처럼 설명을 붙인 출력과, 공식 문자열에 없는 의학 동의어는 `unrecognized`로 기록한다. 여러 진단 중 정답 단어가 들어 있다는 이유로 정답 처리하지 않는다.

따라서 여기서 보고하는 점수는 **보수적인 진단명 완전일치 정답률**이다. 임상의가 의미를 읽어 판정한 정답률과 차이가 생길 수 있다. 원래 응답·생성 토큰·정규화된 응답을 모두 저장하고, 인식 실패 수를 정답률 옆에 보고한다. 평가 결과를 본 뒤 유리한 동의어를 추가하지 않는다.

## 무엇을 보고하는가

- **MedMCQA 정답률:** 맞힌 문항 수 / 4,183.
- **MedEinst control 정답률:** 원래 사례에서 맞힌 수 / 5,383.
- **MedEinst trap 정답률:** 임상 정보가 바뀐 사례에서 맞힌 수 / 5,383.
- **쌍 모두 정답:** 두 사례를 모두 맞힌 쌍 / 5,383. 실제 근거가 바뀌었을 때 올바르게 판단을 바꿨는지 확인한다.
- **Bias Trap Rate:** control을 맞힌 쌍 중, trap에서 control의 옛 진단을 반복한 비율. trap의 모든 오답을 이 오류로 세지 않는다.
- **인식 실패:** 고정된 46개 진단명과 일치하지 않은 출력 수 / 10,766. 각 모델에서 출력 형식 문제가 얼마나 생겼는지 함께 본다.

문자 그대로의 완전일치 정답률, 표기 정규화 후 정답률, 진단명이 인식된 비율을 각각 저장한다. 인식 실패 출력은 정규화된 문장별 빈도 상위 100개도 공개해 모델이 답안 글자를 출력하는지, 설명을 붙이는지, 다른 진단명을 쓰는지 확인할 수 있다.

각 출력의 `parsed_status`에는 **인식된 정답 / 인식된 오답 / A–D 한 글자 / 빈 출력 / 사전에 없는 진단명 또는 형식**을 구분한다. 별도의 `generation_truncated`는 종료 토큰 없이 64개 생성 한도에 도달했는지 기록한다. 입력 원문은 자르지 않는다. 사전에 없는 진단명과 설명형 응답의 의학적 정오를 자동 추측하지 않는다.

모든 쌍을 분모로 한 과제 점수는 그대로 보고한다. 모델별 A–D 출력이나 인식 실패 비율이 다르면, 쌍 정답률 차이에 **출력 형식 준수 차이**가 포함된다. 이때 그 차이를 임상 근거 변화에 반응하는 능력 하나로 귀속하지 않는다. 이 prompt·진단명 사전·채점 규칙은 모델 출력 전에 고정했다.

설명용 가상 예로, control 정답이 A 질환이고 trap 정답이 B 질환인 3쌍에서 control을 모두 맞혔다고 하자. trap 답변이 각각 A·C·B라면 Bias Trap Rate는 **1/3**, trap 정답률도 **1/3**이다. 첫 번째만 옛 진단을 반복한 오류이고, 두 번째는 다른 오답이다. A·B·C는 이 예시의 질환 구분 표기이며 실제 평가에서는 진단명을 생성한다.

## 출처와 한계

- [MedMCQA 데이터](https://huggingface.co/datasets/openlifescienceai/medmcqa), revision `91c6572c454088bf71b679ad90aa8dffcd0d5868`, Apache-2.0. 원본 Parquet을 보관한다. 서버에 추가 라이브러리를 설치하지 않도록 HF JSON viewer도 사용하며, **각 페이지의 `x-revision`·행 번호·잘림 여부**를 확인한다. 원본/JSON과 그 SHA-256을 함께 저장한다.
- [MedEinst 데이터](https://huggingface.co/datasets/zhui711/MedEinst), revision `354f4b527e764a8f2bebea8f71be55e0a6966402`, CC-BY-4.0. 원본 test SHA-256: `b6b688fa41f788c17cdbf5076b5215782c9eb00efec1a3d3384c002836550a57`.
- [MedEinst 논문](https://arxiv.org/abs/2601.06636)은 합성 사례·모델 검증과 의사의 **표본** 검토를 사용한다. 이 평가를 모든 사례가 실제 환자 자료이거나 개별 전문의 확정을 받았다는 근거로 사용하지 않는다.
- 학습에 사용하는 전체 MedQA 10,174문항과 질문 문자열의 정규화 완전일치를 검사하고, 일치한 ID와 개수를 공개한다. 평가 행은 자동 삭제하지 않는다. 이 검사는 의미가 비슷한 문항이나 공개 Qwen의 사전학습 포함 여부를 확인하지 못한다.

2026-10-23 전체 준비 확인: MedMCQA **4,183/4,183행**, MedEinst **10,766/10,766행·5,383쌍·46진단명**을 저장했다. 두 자료 모두 전체 MedQA train과 정규화 완전일치는 **0개**였다. MedMCQA에는 `single` 2,816개와 `multi` 1,367개가 있다. 이 수치는 자료 준비 결과이며 모델 정답률은 아직 포함하지 않는다.

## 실행과 재개

프로젝트 최상위 폴더에서 자료 준비는 CPU만 사용한다.

```bash
.venv/bin/python scripts/prepare_external_medical_eval.py \
  --output runs/external_medical_eval_20261023 \
  --medqa-train runs/source_routing_20261020_ep2_sd2_20261020/train.jsonl
```

실제 평가 명령 예시는 다음과 같다. 아래 `실제_adapter_폴더`는 평가할 모델의 완성된 adapter 경로로 바꾼다. `--adapter`를 생략하면 공개 Qwen 체크포인트를 프로젝트 추가 학습 없이 평가한다. GPU는 최신 사용자 할당 안에서 선택한다.

```bash
.venv/bin/python -u -m gaim.external_medical_eval evaluate \
  --data runs/external_medical_eval_20261023 \
  --dataset medmcqa --gpu 4 \
  --adapter 실제_adapter_폴더 \
  --output runs/외부평가_모델명/medmcqa

.venv/bin/python -u -m gaim.external_medical_eval evaluate \
  --data runs/external_medical_eval_20261023 \
  --dataset medeinst --gpu 4 \
  --adapter 실제_adapter_폴더 \
  --output runs/외부평가_모델명/medeinst
```

각 명령은 GPU 한 장만 사용한다. 시작 모델은 `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`이며 BF16으로 읽는다. adapter가 있으면 그 프로젝트 추가 학습 가중치를 덧붙인다.

모델·자료·채점 코드의 hash를 저장한다. 같은 명령을 다시 실행하면 저장된 문항 다음부터 이어간다. 입력이나 모델이 달라지면 새 출력 폴더가 필요하다. 메모리가 부족하면 평가 batch만 줄이며 원문 길이는 유지한다. 완료 시 `EVAL_COMPLETE`, 문항별 `predictions.jsonl`, 집계 `summary.json`이 생긴다. 준비 완료는 GPU 평가 완료와 구분한다.
