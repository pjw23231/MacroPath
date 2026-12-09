# MacroPath_소스코드 구성

`scripts/make_submission.py`가 만든 목록이다. 코드·노트북·문서·숫자 결과만 넣고, 이용 조건상 내보낼 수 없는 원문과 키는 뺐다.

- 넣은 파일: 645개, 44.4 MB
- 규칙으로 뺀 파일: 13개 (아래 표)
- 신문 문장이 나와 출력을 지운 노트북 셀: 8개 (10_v3_news_inventory.ipynb 2, 11_v3_news_sample.ipynb 4, 12_v3_reseal_ood_r2.ipynb 2)
- 신문 문장이 들어 있어 뺀 파일: 0개
- API 키 문자열 검사: 통과
- 공공문서 문장이 든 파일 (공공누리 출처 표기 대상, 뺄지 확인): notebooks/08_v3_collect_public.ipynb, notebooks/12_v3_reseal_ood_r2.ipynb, data/gold_v3/labels_OOD-src-time.jsonl, data/gold_v3/labels_OOD-src.jsonl

## 함께 내지 않은 것

| 무엇 | 이유 |
|---|---|
| 신문 말뭉치와 그 전처리본, 신문 평가셋 라벨 | 국립국어원 이용 약정: 연구 목적, 원문 재배포 금지 |
| 시세·거시 원자료 (data/external/market, macro) | KRX·공공데이터포털·ECOS 이용 조건. 계산 결과만 넣음 |
| 원문·전처리 말뭉치 (data/raw*, data/processed*) | 용량, 재현 시 노트북 01·06으로 다시 만듦 |
| 모델 가중치 (.pt) | 용량. 앱에 필요한 M4(TF-IDF)만 넣음 |
| API 키 | 비밀 값 |

## 규칙으로 뺀 파일

| 파일 | 이유 |
|---|---|
| `artifacts/analysis_v3/errors_m1_G-test.csv` | 문장 원문이 든 오류 목록 |
| `artifacts/analysis_v3/errors_m1_G-time.csv` | 문장 원문이 든 오류 목록 |
| `artifacts/analysis_v3/errors_m2_G-test.csv` | 문장 원문이 든 오류 목록 |
| `artifacts/analysis_v3/errors_m2_G-time.csv` | 문장 원문이 든 오류 목록 |
| `artifacts/analysis_v3/preds_G-test.json` | 문장 원문이 든 예측 파일 (신문·공공문서 평가셋 포함) |
| `artifacts/analysis_v3/preds_G-time.json` | 문장 원문이 든 예측 파일 (신문·공공문서 평가셋 포함) |
| `artifacts/analysis_v3/preds_OOD-news-causal.json` | 문장 원문이 든 예측 파일 (신문·공공문서 평가셋 포함) |
| `artifacts/analysis_v3/preds_OOD-news.json` | 문장 원문이 든 예측 파일 (신문·공공문서 평가셋 포함) |
| `artifacts/analysis_v3/preds_OOD-src-time.json` | 문장 원문이 든 예측 파일 (신문·공공문서 평가셋 포함) |
| `artifacts/analysis_v3/preds_OOD-src.json` | 문장 원문이 든 예측 파일 (신문·공공문서 평가셋 포함) |
| `artifacts/v4/sector_daily.csv` | 시세 원자료를 그대로 옮긴 일별 표 (KRX 이용 조건) |
| `data/gold_v3/labels_OOD-news-causal.jsonl` | 신문 말뭉치 문장 (재배포 금지) |
| `data/gold_v3/labels_OOD-news.jsonl` | 신문 말뭉치 문장 (재배포 금지) |
