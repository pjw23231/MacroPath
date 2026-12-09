# NLP 진단 결과

## 1. 대조 진단셋 (25쌍): 짝의 두 문장을 다르게 출력했는가

| 범주 | 기존 형식 정답 | 규칙 v1 | 규칙 v3 | 모델 v3r s42 | 모델 v3r s43 | 모델 v3r s44 |
|---|---|---|---|---|---|---|
| A 변화율↔수준 | 0/8 | 1/8 | 1/8 | 2/8 | 1/8 | 1/8 |
| B 하락폭 축소↔상승 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| C 기대·전망↔실현 | 3/6 | 5/6 | 5/6 | 5/6 | 4/6 | 4/6 |
| D 조건↔실현 | 2/2 | 0/2 | 0/2 | 1/2 | 0/2 | 0/2 |
| E 부정↔실현 | 1/3 | 2/3 | 2/3 | 2/3 | 2/3 | 2/3 |
| F 우려↔실현 | 2/2 | 2/2 | 2/2 | 1/2 | 2/2 | 2/2 |
| G 압력↔실제 | 0/2 | 0/2 | 0/2 | 1/2 | 0/2 | 0/2 |
| 전체 | 10/25 | 12/25 | 12/25 | 14/25 | 11/25 | 11/25 |

| 지표 | 규칙 v1 | 규칙 v3 | 모델 v3r s42 | 모델 v3r s43 | 모델 v3r s44 |
|---|---|---|---|---|---|
| 문장 단위: 기존 형식 정답과 같은 출력 | 31/50 | 31/50 | 27/50 | 32/50 | 31/50 |
| 짝을 제대로 구분 (두 문장 모두 정답과 같음) | 3/25 | 3/25 | 3/25 | 3/25 | 3/25 |

'기존 형식 정답'은 지침대로 붙인 정답을 학습·채점 형식(to_legacy)으로 옮긴 것이다. 여기서 같게 나오는 짝은 모델이 아무리 잘 배워도 구분할 수 없다.

### 짝별 출력

**A01 (A 변화율↔수준)** 정답에서 다른 필드: aspect
- a: 소비자물가 상승률이 2%대로 둔화되었다.
- b: 소비자물가가 전월 대비 하락하였다.
  - 기존 형식 정답: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v1: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v3: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s42: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s43: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s44: a=DOWN/FACT · b=DOWN/FACT → **같음**

**A02 (A 변화율↔수준)** 정답에서 다른 필드: aspect
- a: 물가 상승세가 둔화되었다.
- b: 물가가 하락하였다.
  - 기존 형식 정답: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v1: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v3: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s42: a=DOWN/FACT · b=DOWN/FORECAST → 구분
  - 모델 v3r s43: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s44: a=DOWN/FACT · b=DOWN/FACT → **같음**

**A03 (A 변화율↔수준)** 정답에서 다른 필드: aspect
- a: 가계대출 증가세가 둔화되었다.
- b: 가계대출이 감소하였다.
  - 기존 형식 정답: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v1: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v3: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s42: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s43: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s44: a=DOWN/FACT · b=DOWN/FACT → **같음**

**A04 (A 변화율↔수준)** 정답에서 다른 필드: aspect
- a: 수출 증가폭이 축소되었다.
- b: 수출이 감소하였다.
  - 기존 형식 정답: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v1: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v3: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s42: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s43: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s44: a=DOWN/FACT · b=DOWN/FACT → **같음**

**A05 (A 변화율↔수준)** 정답에서 다른 필드: aspect
- a: 임금 상승률이 낮아졌다.
- b: 명목임금이 하락하였다.
  - 기존 형식 정답: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v1: a=UP/FACT · b=DOWN/FACT → 구분
  - 규칙 v3: a=UP/FACT · b=DOWN/FACT → 구분
  - 모델 v3r s42: a=UP/FACT · b=DOWN/FACT → 구분
  - 모델 v3r s43: a=UP/FACT · b=DOWN/FACT → 구분
  - 모델 v3r s44: a=UP/FACT · b=DOWN/FACT → 구분

**A06 (A 변화율↔수준)** 정답에서 다른 필드: aspect
- a: 주택가격 상승세가 둔화되었다.
- b: 주택가격이 하락하였다.
  - 기존 형식 정답: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v1: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v3: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s42: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s43: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s44: a=DOWN/FACT · b=DOWN/FACT → **같음**

**A07 (A 변화율↔수준)** 정답에서 다른 필드: aspect
- a: 고용 증가세가 둔화되었다.
- b: 고용이 감소하였다.
  - 기존 형식 정답: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v1: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v3: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s42: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s43: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s44: a=DOWN/FACT · b=DOWN/FACT → **같음**

**A08 (A 변화율↔수준)** 정답에서 다른 필드: aspect
- a: 시장금리 상승폭이 축소되었다.
- b: 시장금리가 하락하였다.
  - 기존 형식 정답: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v1: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v3: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s42: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s43: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s44: a=DOWN/FACT · b=DOWN/FACT → **같음**

**B01 (B 하락폭 축소↔상승)** 정답에서 다른 필드: aspect, dir
- a: 물가 하락폭이 축소되었다.
- b: 물가가 상승하였다.
  - 기존 형식 정답: a=DOWN/FACT · b=UP/FACT → 구분
  - 규칙 v1: a=DOWN/FACT · b=UP/FACT → 구분
  - 규칙 v3: a=DOWN/FACT · b=UP/FACT → 구분
  - 모델 v3r s42: a=DOWN/FACT · b=UP/FORECAST → 구분
  - 모델 v3r s43: a=DOWN/FACT · b=UP/FACT → 구분
  - 모델 v3r s44: a=DOWN/FACT · b=UP/FACT → 구분

**B02 (B 하락폭 축소↔상승)** 정답에서 다른 필드: aspect, dir
- a: 환율 하락폭이 축소되었다.
- b: 환율이 상승하였다.
  - 기존 형식 정답: a=DOWN/FACT · b=UP/FACT → 구분
  - 규칙 v1: a=DOWN/FACT · b=UP/FACT → 구분
  - 규칙 v3: a=DOWN/FACT · b=UP/FACT → 구분
  - 모델 v3r s42: a=DOWN/FACT · b=UP/FACT → 구분
  - 모델 v3r s43: a=DOWN/FACT · b=UP/FACT → 구분
  - 모델 v3r s44: a=DOWN/FACT · b=UP/FACT → 구분

**C01 (C 기대·전망↔실현)** 정답에서 다른 필드: fact
- a: 기준금리 인하 기대가 커졌다.
- b: 한국은행이 기준금리를 인하하였다.
  - 기존 형식 정답: a=없음/FACT · b=없음/FACT → **같음**
  - 규칙 v1: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v3: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s42: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s43: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s44: a=DOWN/FACT · b=DOWN/FACT → **같음**

**C02 (C 기대·전망↔실현)** 정답에서 다른 필드: fact, modality
- a: 시장에서는 연내 기준금리 인상을 예상하고 있다.
- b: 한국은행은 기준금리를 인상하였다.
  - 기존 형식 정답: a=없음/FORECAST · b=없음/FACT → 구분
  - 규칙 v1: a=UP/FORECAST · b=UP/FACT → 구분
  - 규칙 v3: a=UP/FORECAST · b=UP/FACT → 구분
  - 모델 v3r s42: a=UP/FORECAST · b=UP/FACT → 구분
  - 모델 v3r s43: a=UP/FORECAST · b=UP/FACT → 구분
  - 모델 v3r s44: a=UP/FACT · b=UP/FACT → **같음**

**C03 (C 기대·전망↔실현)** 정답에서 다른 필드: fact, modality
- a: 기준금리가 인하될 것으로 전망된다.
- b: 기준금리가 인하되었다.
  - 기존 형식 정답: a=없음/FORECAST · b=없음/FACT → 구분
  - 규칙 v1: a=DOWN/FORECAST · b=DOWN/FACT → 구분
  - 규칙 v3: a=DOWN/FORECAST · b=DOWN/FACT → 구분
  - 모델 v3r s42: a=DOWN/FORECAST · b=DOWN/FACT → 구분
  - 모델 v3r s43: a=DOWN/FORECAST · b=DOWN/FACT → 구분
  - 모델 v3r s44: a=DOWN/FORECAST · b=DOWN/FACT → 구분

**C04 (C 기대·전망↔실현)** 정답에서 다른 필드: fact
- a: 추가 기준금리 인하 가능성이 제기되었다.
- b: 기준금리를 추가로 인하하였다.
  - 기존 형식 정답: a=없음/FACT · b=없음/FACT → **같음**
  - 규칙 v1: a=DOWN/FORECAST · b=DOWN/FACT → 구분
  - 규칙 v3: a=DOWN/FORECAST · b=DOWN/FACT → 구분
  - 모델 v3r s42: a=DOWN/FORECAST · b=DOWN/FACT → 구분
  - 모델 v3r s43: a=DOWN/FORECAST · b=DOWN/FACT → 구분
  - 모델 v3r s44: a=DOWN/FORECAST · b=DOWN/FACT → 구분

**C05 (C 기대·전망↔실현)** 정답에서 다른 필드: fact, modality
- a: 물가가 오를 것으로 예상된다.
- b: 물가가 올랐다.
  - 기존 형식 정답: a=UP/FORECAST · b=UP/FACT → 구분
  - 규칙 v1: a=UP/FORECAST · b=-/FACT → 구분
  - 규칙 v3: a=UP/FORECAST · b=-/FACT → 구분
  - 모델 v3r s42: a=UP/FORECAST · b=-/FACT → 구분
  - 모델 v3r s43: a=UP/FORECAST · b=-/FACT → 구분
  - 모델 v3r s44: a=UP/FORECAST · b=-/FACT → 구분

**C06 (C 기대·전망↔실현)** 정답에서 다른 필드: fact
- a: 경기가 회복될 것이라는 기대가 확산되었다.
- b: 경기가 회복되었다.
  - 기존 형식 정답: a=UP/FACT · b=UP/FACT → **같음**
  - 규칙 v1: a=UP/FORECAST · b=UP/FACT → 구분
  - 규칙 v3: a=UP/FORECAST · b=UP/FACT → 구분
  - 모델 v3r s42: a=UP/FORECAST · b=UP/FACT → 구분
  - 모델 v3r s43: a=UP/FACT · b=UP/FACT → **같음**
  - 모델 v3r s44: a=UP/FORECAST · b=UP/FACT → 구분

**D01 (D 조건↔실현)** 정답에서 다른 필드: fact, modality, relation
- a: 기준금리를 인하할 경우 가계부채가 늘어날 수 있다.
- b: 기준금리 인하로 가계부채가 늘어났다.
  - 기존 형식 정답: a=없음/CONDITION/관계 없음 · b=없음/FACT/관계 없음 → 구분
  - 규칙 v1: a=DOWN/FACT/관계 FWD · b=DOWN/FACT/관계 FWD → **같음**
  - 규칙 v3: a=DOWN/FACT/관계 FWD · b=DOWN/FACT/관계 FWD → **같음**
  - 모델 v3r s42: a=DOWN/FACT/관계 FWD · b=DOWN/FACT/관계 FWD → **같음**
  - 모델 v3r s43: a=DOWN/FACT/관계 FWD · b=DOWN/FACT/관계 FWD → **같음**
  - 모델 v3r s44: a=DOWN/FACT/관계 FWD · b=DOWN/FACT/관계 FWD → **같음**

**D02 (D 조건↔실현)** 정답에서 다른 필드: fact, modality, relation
- a: 유가가 상승하면 물가가 오를 것이다.
- b: 유가 상승으로 물가가 올랐다.
  - 기존 형식 정답: a=UP/CONDITION/관계 FWD · b=UP/FACT/관계 FWD → 구분
  - 규칙 v1: a=UP/FACT/관계 FWD · b=UP/FACT/관계 FWD → **같음**
  - 규칙 v3: a=UP/FACT/관계 FWD · b=UP/FACT/관계 FWD → **같음**
  - 모델 v3r s42: a=UP/CONDITION/관계 FWD · b=UP/FACT/관계 FWD → 구분
  - 모델 v3r s43: a=UP/FACT/관계 FWD · b=UP/FACT/관계 FWD → **같음**
  - 모델 v3r s44: a=UP/FACT/관계 FWD · b=UP/FACT/관계 FWD → **같음**

**E01 (E 부정↔실현)** 정답에서 다른 필드: fact
- a: 물가가 크게 오르지는 않았다.
- b: 물가가 크게 올랐다.
  - 기존 형식 정답: a=UP/FACT · b=UP/FACT → **같음**
  - 규칙 v1: a=UP/FACT · b=-/FACT → 구분
  - 규칙 v3: a=UP/FACT · b=-/FACT → 구분
  - 모델 v3r s42: a=UP/FACT · b=-/FACT → 구분
  - 모델 v3r s43: a=UP/FACT · b=-/FACT → 구분
  - 모델 v3r s44: a=UP/FACT · b=-/FACT → 구분

**E02 (E 부정↔실현)** 정답에서 다른 필드: fact
- a: 한국은행은 기준금리를 인하하지 않았다.
- b: 한국은행은 기준금리를 인하하였다.
  - 기존 형식 정답: a=없음/FACT · b=없음/FACT → **같음**
  - 규칙 v1: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 규칙 v3: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s42: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s43: a=DOWN/FACT · b=DOWN/FACT → **같음**
  - 모델 v3r s44: a=DOWN/FACT · b=DOWN/FACT → **같음**

**E03 (E 부정↔실현)** 정답에서 다른 필드: relation
- a: 환율 상승이 물가에 미친 영향은 크지 않았다.
- b: 환율 상승으로 물가가 올랐다.
  - 기존 형식 정답: a=UP/FACT/관계 NONE · b=UP/FACT/관계 FWD → 구분
  - 규칙 v1: a=UP/FACT/관계 NONE · b=UP/FACT/관계 FWD → 구분
  - 규칙 v3: a=UP/FACT/관계 NONE · b=UP/FACT/관계 FWD → 구분
  - 모델 v3r s42: a=UP/FACT/관계 NONE · b=UP/FACT/관계 FWD → 구분
  - 모델 v3r s43: a=UP/FACT/관계 NONE · b=UP/FACT/관계 FWD → 구분
  - 모델 v3r s44: a=UP/FACT/관계 NONE · b=UP/FACT/관계 FWD → 구분

**F01 (F 우려↔실현)** 정답에서 다른 필드: type, aspect, fact
- a: 인플레이션 우려가 커졌다.
- b: 물가가 크게 상승하였다.
  - 기존 형식 정답: a=없음/FACT · b=UP/FACT → 구분
  - 규칙 v1: a=-/FORECAST · b=UP/FACT → 구분
  - 규칙 v3: a=-/FORECAST · b=UP/FACT → 구분
  - 모델 v3r s42: a=없음/FORECAST · b=UP/FORECAST → 구분
  - 모델 v3r s43: a=없음/FORECAST · b=UP/FACT → 구분
  - 모델 v3r s44: a=없음/FORECAST · b=UP/FACT → 구분

**F02 (F 우려↔실현)** 정답에서 다른 필드: type, aspect, fact
- a: 경기 둔화 우려가 확대되었다.
- b: 경기가 둔화되었다.
  - 기존 형식 정답: a=없음/FACT · b=DOWN/FACT → 구분
  - 규칙 v1: a=DOWN/FORECAST · b=DOWN/FACT → 구분
  - 규칙 v3: a=DOWN/FORECAST · b=DOWN/FACT → 구분
  - 모델 v3r s42: a=DOWN/FORECAST · b=DOWN/FORECAST → **같음**
  - 모델 v3r s43: a=DOWN/FORECAST · b=DOWN/FACT → 구분
  - 모델 v3r s44: a=DOWN/FORECAST · b=DOWN/FACT → 구분

**G01 (G 압력↔실제)** 정답에서 다른 필드: aspect
- a: 물가 상승압력이 커졌다.
- b: 물가가 상승하였다.
  - 기존 형식 정답: a=UP/FACT · b=UP/FACT → **같음**
  - 규칙 v1: a=UP/FACT · b=UP/FACT → **같음**
  - 규칙 v3: a=UP/FACT · b=UP/FACT → **같음**
  - 모델 v3r s42: a=UP/FACT · b=UP/FORECAST → 구분
  - 모델 v3r s43: a=UP/FACT · b=UP/FACT → **같음**
  - 모델 v3r s44: a=UP/FACT · b=UP/FACT → **같음**

**G02 (G 압력↔실제)** 정답에서 다른 필드: aspect
- a: 시장금리 상승 압력이 높아졌다.
- b: 시장금리가 상승하였다.
  - 기존 형식 정답: a=UP/FACT · b=UP/FACT → **같음**
  - 규칙 v1: a=UP/FACT · b=UP/FACT → **같음**
  - 규칙 v3: a=UP/FACT · b=UP/FACT → **같음**
  - 모델 v3r s42: a=UP/FACT · b=UP/FACT → **같음**
  - 모델 v3r s43: a=UP/FACT · b=UP/FACT → **같음**
  - 모델 v3r s44: a=UP/FACT · b=UP/FACT → **같음**

## 2. 정답 라벨의 정보 손실 (pilot, G-dev, train1, 350문장)

- 언급: 1015
- 유형:위험요인: 52
- 버려짐: 407
- 유형:변수: 858
- 남음: 608
- 남은 방향 언급: 441
- 남은 방향 언급 중 수준이 아님(측면 정보 사라짐): 165
- 유형:정책조치: 80
- 유형:사건충격: 25
- 남은 방향 언급 중 실현이 아님(사실성 정보 사라짐): 82
- 문장 유형 FACT인데 언급은 실현이 아님: 8
- 사실성이 섞인 문장: 47

변수 언급의 측면·방향 (방향 있는 것만):

- 수준·상승: 231
- 수준·하락: 153
- 추세·상승: 50
- 변화율·하락: 49
- 추세·하락: 27
- 수준·유지: 27
- 변화율·상승: 18
- 추세·유지: 14
- 변화율·유지: 9
- 격차·하락: 7
- 기대·전망치·하락: 7
- 격차·상승: 6
- 변동성·상승: 6
- 압력·부담·상승: 5
- 압력·부담·하락: 5
- 기대·전망치·상승: 4
- 변동성·유지: 1
- 압력·부담·유지: 1

방향 있는 변수 언급의 사실성: 실현 519, 불확실 24, 전망 61, 조건 12, 부정 4
