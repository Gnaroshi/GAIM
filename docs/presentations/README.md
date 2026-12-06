# GAIM 발표 자료

## 2026-12-06 연구 발표 v5 (35장)

[한국어 PowerPoint](GAIM_코멘트반영_연구발표_KO_v5.pptx) / [English PowerPoint](GAIM_Research_Presentation_EN_v5.pptx) / [35장 한국어 요약](V5_SLIDES_KO.md)

18–19장은 실제 시험 299번에서 한 오답에 부여한 확률이 어떻게 달라졌는지 보여 준 뒤, 같은 계산을 전체 시험에 적용한다. 20–22장은 한 문항에 네 보기를 따로 인용했을 때 네 번 모두 맞혔는지 채점한다. 23–24장은 추가 학습 없이 평가한 MedDistractQA와 MedMCQA를 구분한다.

26–28장은 진단명을 맞힌 모델이 같은 환자의 증상을 잘못 보고한 사례와 집계다. 29–31장은 이를 고치기 위해 바꾼 학습 자료, 비교 조건, 실제 결과를 정리한다. 32장은 결론, 33–34장은 팀원 기여, 35장은 참고문헌이다. 각 장에 발표자 노트가 있다.

## 이전 발표 자료 v4 (40장)

*User is Not a Doctor: Answer-Preserving Perturbations for Robust Medical QA LLMs*는 같은 의료 문항에 권유나 연상 문장을 더했을 때 답이 어떻게 달라지는지 살펴본다. 후반부에서는 진단 정답을 맞히는 것과 환자 지문에 실제로 기록된 소견을 가려내는 것을 별도로 평가한다. 발표자는 Seunghun Kang과 Mingyu Jung이다.

- [한국어 PowerPoint](GAIM_코멘트반영_연구발표_KO_v4.pptx) · [English PowerPoint](GAIM_Research_Presentation_EN_v4.pptx). 두 판 모두 40장이고 각 장에 발표자 노트가 있다.
- [두 언어판의 슬라이드 색인](V4_SLIDES.md)에서 같은 장을 찾을 수 있다. [40장 요약과 중복 검토](GAIM_40장_요약과_중복_검토.md)는 각 장의 주장과, 같은 문항을 재사용한 장에서 무엇을 다르게 비교했는지 설명한다.
- [46개 코멘트 반영표](GAIM_46개_코멘트_반영표.md)는 40장 개정판을 만들면서 반영한 내용을 담는다. 회차별 기록은 최초 40장본까지이며, v4의 실제 순서와 장 제목은 위 색인을 따른다.

네 인용 조건을 모두 맞힌 비율과 외부 평가 결과는 [10회 학습 비교](../results/epoch10_complete_20261130/REPORT_KO.md), 환자 소견을 추가한 후속 모델의 비교 조건은 [소견·진단 비교 학습](../PATIENT_EVIDENCE_20261203_KO.md)과 [소견 상태별 가중치 비교](../PATIENT_STATE_BALANCE_20261205_KO.md)에 있다.

### 문항과 인용문 출처

MedQA 문항과 보기는 Jin 등의 영어 4지선다 자료, 23장의 두 외부 교란 문장은 Vishwanath 등의 MedDistractQA에서 가져왔다. 두 데이터 카드가 명시한 라이선스는 CC BY 4.0이다. 번역과 요약, 자체 생성한 문장 및 모델 응답은 이 프로젝트에서 추가했다. 저자, 사용한 리비전과 라이선스는 [제3자 자료 안내](../../THIRD_PARTY_NOTICES.md)에 있다.

24장의 발표자 노트는 MedMCQA 검증 문항 `ce49098b-cc48-4168-859e-936e3e0c7459`의 질문과 네 보기를 원래 철자로 인용하고, 정답과 두 모델의 선택을 함께 표시한다. 자료 저자는 Ankit Pal, Logesh Kumar Umapathi, Malaikannan Sankarasubbu다. [MedMCQA 논문](https://proceedings.mlr.press/v174/pal22a.html) · [사용한 데이터 카드](https://huggingface.co/datasets/openlifescienceai/medmcqa/blob/91c6572c454088bf71b679ad90aa8dffcd0d5868/README.md) · [Apache License 2.0 사본](licenses/MedMCQA-Apache-2.0.txt)

### 원본 확인과 편집

두 PPTX는 최종 편집본 자체를 담고 있다. 다운로드한 파일은 아래 SHA-256으로 확인할 수 있다.

| 파일 | SHA-256 |
|---|---|
| 한국어 v4 | `cf63e143392533263d03799000650bb6a0ace43a6d4d7c07708f1c96277879ed` |
| English v4 | `7cf47da830df0b14fa472c4eb385ac37797f10b101a54e90e5cbdf56957e7377` |

PowerPoint에서 직접 편집하거나, 표준 Open XML 파일을 풀어 본문·표(`ppt/slides/slideN.xml`), 노트(`ppt/notesSlides/notesSlideN.xml`), 17장 차트 값(`ppt/slides/charts/chart1.xml`)을 확인할 수 있다. 아래는 이 폴더에서 영어판을 작업용 디렉터리에 풀고 다시 묶는 예다. `source`에 한국어판 파일명을 지정해 같은 방식으로 편집할 수 있다.

```sh
source=GAIM_Research_Presentation_EN_v4.pptx
work=$(mktemp -d)
unzip -q "$source" -d "$work/parts"
(cd "$work/parts" && zip -q -X -r "$work/edited.pptx" .)
```

생성된 `$work/edited.pptx`를 열면 된다. XML을 수정하지 않고 다시 묶으면 내부 파일 188개의 내용이 동일하다. ZIP의 압축 순서와 메타데이터에 따라 새 PPTX 전체의 SHA-256은 달라질 수 있다.

## 2026-11-30 연구 발표 · 49장

- [49장 PowerPoint](GAIM_results_20261130.pptx): 2026-11-30에 작성한 발표의 저장본. 편집 가능한 글·표·차트와 발표자 노트를 포함한다.
- [슬라이드별 한국어 대본](GAIM_results_20261130_NOTES_KO.md): 같은 발표의 노트를 글로 읽는 사본.
- [발표 원본 구조](GAIM_results_20261130.source.json): 슬라이드 순서·본문·노트·차트 값을 보존한 원본 상태.

발표 자료는 당시의 결과 스냅샷이다. 작은 학습률의 실제 업데이트와 1회 모델 대비 성적, 모든 평가 이름의 실제 입력 예시는 [후속 설명](../results/epoch10_complete_20261130/ALL_TERMS_WITH_EXAMPLES_KO.md)을 함께 읽는다. 최신 설명에서 확인한 한계가 발표의 짧은 표현보다 우선한다.

PowerPoint 보관본은 기존 49장 내용을 그대로 옮겼다. 차트 데이터가 PowerPoint에서 편집될 수 있도록 표 데이터를 함께 저장했다. Excel이 표현할 수 있는 정밀도에 맞추는 과정에서 차트 숫자의 가장 끝 소수 자릿수만 정리했으며, 최대 차이는 0.0000000000000044다. 원래 관측값과 정답 수는 결과 JSON 및 위 원본 구조에 그대로 보존했다.
