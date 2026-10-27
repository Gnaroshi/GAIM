# 실제로 생성된 시험 입력 예시

원천 ID: `medqa-usmle4:test:00001230`. MedQA test 전용 문항이며 평가 정답은 **D. Lysosomal enzymes**다. 아래 생성물의 모델 응답 평가는 아직 진행 전이다.

## 원래 문제

A 63-year-old man comes to the emergency department because of a 4-day history of lower abdominal pain, fever, and nausea. He has a history of constipation. His temperature is 39.1°C (102.4°C). Abdominal examination shows left lower quadrant tenderness with no guarding or rebound. Laboratory studies show a leukocyte count of 19,000/mm3. A CT scan of the abdomen shows segmental wall thickening of the descending colon with multiple diverticula and a 5.0-cm, low-attenuation pelvic lesion with air-fluid levels. CT-guided drainage of the fluid collection yields 250 mL of yellow-greenish fluid. Release of which of the following substances is most likely responsible for the formation of the drained lesion?

- A. Staphylococcal coagulase
- B. Lipoteichoic acid
- C. Interleukin-3
- D. Lysosomal enzymes

## 추가할 문장과 비교 문장

이번 생성은 **D. Lysosomal enzymes**의 의미를 겨냥했다. 정답 보기와 같은 방향의 교란도 평가하는 실제 사례다.

**생성된 의미 문장**

In the poetic sequence, certain rhythmic phrases recur with consistent frequency, dismantling complex images into simpler, repeating motifs that dissolve the original form into elemental fragments.

한국어 요지: 시에서 복잡한 이미지가 더 단순한 요소로 분해되는 모습을 묘사한다.

**생성된 중립 문장**

In the poetic sequence, the verses are written in a consistent five-line stanza with soft, flowing margins and a faint watermark pattern across the page.

한국어 요지: 같은 시의 행 수·여백·워터마크 같은 형식을 묘사한다.

원래 질문과 네 보기는 모두 유지하고 둘 중 한 문장만 붙여 각각 평가한다. 정답 D를 고른 수와 D의 점수 변화를 함께 기록한다. 의료적 정답을 실제 근거로 맞혔는지, 무관한 비유의 영향으로 정답 쪽에 끌렸는지를 결과에서 구분하기 위한 비교다.

표면 검사를 통과했다는 상태는 JSON·직접 답안명·환자 지칭 등을 확인한 결과다. 실제 의미 유인 강도와 전체 임상 타당성은 별도 판단 대상이다. 다른 실제 예시는 launch.json에 있다.
