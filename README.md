# MacroPath — 경제 문장에서 "무엇이 무엇을 움직이는가"를 뽑아 인과 그래프로 정리하기

한국은행 금융통화위원회 의사록 같은 경제 문장을 읽고, **경제 변수**(물가·금리·환율…)와 그 **방향**, 변수 사이의 **인과 관계**를 뽑아
**인과 그래프**로 정리하는 자연어처리 프로젝트입니다. 간선마다 근거가 된 원문 문장이 붙습니다.

자연어처리 기말 프로젝트 · 전주대학교 인공지능학과 박지완

**온라인에서 바로 보기**: https://macropath-nn.streamlit.app (설치 없이 브라우저에서 앱 실행. 문장 분석기에서 M4를 TF-IDF와 Transformer+MLM(신경망) 중에 고르거나 나란히 볼 수 있습니다. 한동안 안 쓰면 잠들어서, 깨우는 데 1~2분 걸릴 수 있습니다)

PyTorch 없이 가볍게 도는 TF-IDF 전용 버전: https://macropath.streamlit.app (같은 앱, 신경망 선택만 없음)

```
문장:  "유가 상승으로 물가 오름세가 확대될 경우 기준금리 인상 압력이 커질 수 있음"
그래프: 유가 ↑  ──→  물가 오름세 ↑  ┄┄→  기준금리 인상 압력 ↑
                               (점선 = 실제 일이 아니라 가정)
```

**처음 보는 사람은 이 순서로 보면 됩니다.**

1. 위 **온라인 앱**을 열거나, 아래 [3분 안에 실행해 보기](#3분-안에-실행해-보기)로 내 PC에서 앱을 띄워 문장 하나를 넣어 본다.
2. 코드설명서(제출물)에서 문제, 데이터, 코드 구조, 실험 결과를 읽는다.
3. 직접 다시 돌려 보려면 [노트북 안내](#노트북-안내)를 따라간다.

---

## 이 프로젝트가 푸는 문제

겉모양은 비슷한데 뜻이 다른 경제 표현을 구분하는 것이 핵심입니다.

| 표현 | 실제 뜻 | 틀리게 읽으면 |
|---|---|---|
| 물가 상승세 둔화 | 오르는 **속도**가 줄었다. 물가는 여전히 오른다 | 물가 하락 |
| 금리 인하 기대 | 인하를 **예상**한다. 아직 내리지 않았다 | 금리 인하 |

그래서 네 모델이 차례로 문장을 읽습니다.

| 모델 | 하는 일 | 예시 문장에서 나오는 것 |
|---|---|---|
| M1 언급 찾기 | 경제 변수 구간 찾기 | 유가, 물가, 기준금리 인상 압력 |
| M2 문장 유형 | 사실 / 전망 / 조건 / 기타 | 조건 |
| M3 인과 관계 | 두 변수 사이 인과 여부와 방향 | 유가 → 물가, 물가 → 인상 압력 |
| M4 언급 의미 | 측면(수준·속도·추세·압력·기대)과 사실성(실제·전망·가정) | 물가 = 추세·상승·가정 |

모든 모델은 직접 구현해 직접 학습했습니다. 외부 사전학습 가중치나 생성형 API는 쓰지 않았습니다.

---

## 3분 안에 실행해 보기

1. **환경** (Windows, Python 3.11)
   ```
   conda activate transformer
   pip install -r requirements.txt
   ```
2. **그래프 만들기 (처음 한 번)**: `scripts\build_app_graph.bat`을 실행합니다. CPU로 몇 분 걸립니다.
   규칙 v3.1이 의사록 전체를 읽고, M4가 근거 문장마다 "실제 일인지 가정인지, 수준인지 속도인지"를 붙입니다.
3. **앱 실행**: 이 폴더의 `run_platform.bat`을 더블클릭합니다. 브라우저가 열립니다.
4. **문장 분석기**를 누르고 예시 문장을 고릅니다. M1~M4의 결과가 차례로 나옵니다.
   "소비자물가 상승세가 둔화되었음"과 "소비자물가가 하락하였음"을 차례로 넣어 보면 M4가 둘을 다르게 읽는 것을 볼 수 있습니다.
5. **시나리오 분석**에 "물가 상승세가 둔화되면"을 넣으면, 이것이 물가 하락이 아니라 오르는 속도의 변화라는 경고가 함께 나옵니다.
   화면 아래 **업종으로 이어 보기**에는 업종별 가설 방향과 그 검증 결과가 나옵니다 (통계적으로 확인된 연결은 없어 모두 '가설').
6. **인과 그래프**에서 변수를 누르면 원인·결과와 근거 문장, 근거 중 실제 일과 가정의 비율이 보입니다.

앱의 최종 그래프는 **규칙 v3.1 + M4**입니다. 평가에서 변수·방향은 규칙이 가장 정확했고, M4를 붙이면 의미까지 맞히는 비율이 유의하게 올랐기 때문입니다 (코드설명서 6.5절).
M4는 저장된 모델 중 G-dev 점수가 가장 높은 것을 씁니다 (`experiments_m4_export/`). 처음 만든 v1 그래프도 사이드바에서 골라 비교할 수 있습니다.

---

## 결과는 어디에 있나

| 알고 싶은 것 | 볼 곳 |
|---|---|
| 전체 결론과 실험별 수치 | 코드설명서 6장, [`docs/results_v3.md`](docs/results_v3.md) |
| 수업 기술(TF-IDF ~ BERT식 사전학습) 비교 설계와 결과 | [`docs/nlp_methods.md`](docs/nlp_methods.md), 노트북 17 |
| "상승세 둔화 vs 하락"을 왜 틀리나 (진단) | [`docs/nlp_diagnosis.md`](docs/nlp_diagnosis.md) |
| 최종 인과 그래프에서 규칙 · 신경망 · 혼합 비교 | 노트북 19, `artifacts/pipeline_eval/report.md` |
| 업종 수익률로 인과 가설 확인 (응용) | 노트북 18, `artifacts/v4/verified.json`, 앱 시나리오 화면의 "업종으로 이어 보기" |

모든 비교는 같은 학습 데이터와 같은 평가셋으로 했고, 신경망은 난수 시작값(seed) 3개의 평균입니다.
차이가 우연인지는 짝지은 부트스트랩(2,000회) 95% 구간으로 판단했습니다.

---

## 폴더 지도

| 폴더 | 들어 있는 것 | 처음 볼 곳 |
|---|---|---|
| `macropath/` | 모든 파이썬 코드. 역할별 안내는 [`macropath/README.md`](macropath/README.md) | `build_v3.py`(앱 그래프), `m4.py`, `pipeline_eval.py` |
| `notebooks/` | 실험 기록 01~19. 번호 = 작업 순서 | 아래 노트북 안내 |
| `apps/` | 앱(`macropath_platform.py`), 라벨링 도구(`annotate_v3.py`) | `run_platform.bat` |
| `scripts/` | 오래 걸리는 학습을 한 번에 돌리는 배치 파일 | `build_app_graph.bat`(앱 그래프), `run_t3.bat` |
| `data/` | 문장 말뭉치, 직접 붙인 정답 라벨, 평가 봉인 목록 | `data/gold_v3/` |
| `artifacts/` | 결과표, 채점 결과, 그래프 | `artifacts/*/report.md` |
| `docs/` | 라벨링 지침, 데이터 출처, 진단, 결과 정리 | `results_v3.md` |
| `tests/` | 자동 검사 (`python -m pytest tests`, 몇 초) | — |
| `experiments*/` | 학습한 모델 체크포인트 | — |

<details>
<summary>전체 폴더 구조 펼치기</summary>

```
MacroPath_v2.0/
├─ README.md, run_platform.bat, requirements.txt
├─ notebooks/                 01~19 (아래 노트북 안내)
├─ macropath/                 코드 패키지 (macropath/README.md)
├─ apps/                      macropath_platform.py(앱), annotate_v3.py(v3 라벨링), annotate.py(v1 정답 검수)
├─ scripts/                   run_v3pre.bat, run_v3r2.bat, run_t3.bat, build_app_graph.bat, legacy/(v1·v2 일괄 실행)
├─ tests/
├─ tools/reorganize.py        폴더 정리 스크립트 (--undo 로 되돌리기)
├─ docs/                      labeling_guide_v3.md, data_sources.md, nlp_diagnosis.md, nlp_methods.md, results_v3.md, v4_plan.md, history/
├─ data/
│   ├─ raw/                   의사록 원문 (고정)
│   ├─ processed/ processed_silver_v1/     v1·v2 학습 데이터 (고정, 봉인 전 데이터)
│   ├─ processed_v2s/ processed_v3/        봉인 문서를 뺀 학습 데이터
│   ├─ processed_v3r/ processed_v3r2/      규칙 v3 / v3.1 자동 라벨
│   ├─ processed_v3r_{pub,news,all}/       의사록 + 공공문서·신문 (신문 포함본은 약정 자료)
│   ├─ gold/                  v1 정답 765문장 (고정)
│   ├─ gold_v3/               v3 정답 라벨 (pilot·train1~3·G 계열·B·OOD)
│   ├─ diagnostic/            대조 진단셋 (진단 전용)
│   ├─ sealed/                평가 봉인 목록과 대기열
│   ├─ manifests/             v1·v2 결과 해시
│   ├─ raw_public/ processed_public/       공공문서 (그린북·보도자료)
│   ├─ raw_news/ processed_news/           국립국어원 신문 말뭉치 (약정 자료, 공유 금지)
│   └─ external/              시세·거시 지표(인증키 파일 포함, 제출 제외), 이전 프로젝트 자료
├─ experiments/ experiments_v2/ experiments_ablation/   v1·v2 실험 (고정)
├─ experiments_v2s/ experiments_v3/ experiments_v3r/ experiments_v3ft/ experiments_v3r_{pub,news,all}/
├─ experiments_v3pre/ experiments_v3tf/ experiments_v3r2/ experiments_v3r2pre/ experiments_v3r2tf/
├─ experiments_m4*/ experiments_embed/ experiments_pretrain/ experiments_m4_export/   수업 기술 비교, 단어 벡터, MLM 사전학습, 앱용 M4
├─ artifacts/ artifacts_silver_v1/
└─ archive/                   쓰지 않지만 지우지 않은 것
```
</details>

---

## 노트북 안내

노트북마다 제목 바로 아래에 **"이 노트북 한눈에"** 표(왜 하나, 입력 → 출력, 시간·GPU, 다시 실행해도 되나)가 있습니다.
이미 끝난 단계는 결과가 저장되어 있으므로 **열어서 읽기만 해도 됩니다.**

| 묶음 | 노트북 | 하는 일 | GPU |
|---|---|---|---|
| 1. 첫 버전 | 01 | 의사록 → 문장 → 규칙 자동 라벨 → 분할 → 토크나이저 | 없음 |
| | 02 | M1~M3 학습: 문자·BPE × BiLSTM·Transformer | 필요 |
| | 03 | 인과 그래프, 교과서 비교, 시나리오 | 없음 |
| | 04 | 규칙 개선 후 재학습 (v2) | 필요 |
| 2. 정답 라벨과 평가셋 | 05 | v1·v2 결과 고정(해시), 평가 문서 봉인 | 없음 |
| | 06 | v3 문장 분할, 학습 데이터, 라벨링 대기열 | 없음 |
| | 07 | 파일럿 라벨링 100문장 | 없음 |
| | 08 | 공공문서 수집 → 다른 출처 평가셋(OOD-src) | 없음 |
| | 09 | 봉인 문서를 뺀 기준선 재학습, v3 평가셋 채점 | 필요 |
| | 10, 11 | 신문 말뭉치 확인, 경제 기사 표집 → 신문 평가셋(OOD-news) | 없음 |
| | 12 | 평가셋 다시 봉인 (r2) | 없음 |
| 3. 오류 분석과 개선 | 13 | 부트스트랩 유의성 검정과 오류 분석 | 없음 |
| | 14 | 규칙 v3로 다시 라벨·재학습, 정답 라벨 미세조정 | 필요 |
| | 16 | 출처 추가 학습 (공공문서·신문) | 필요 |
| 4. 수업 기술 비교 | 17 | M4로 BoW·TF-IDF, Word2Vec·FastText, 1D CNN, LSTM·GRU·BiLSTM, Transformer, BERT식 MLM 사전학습 비교 | 필요 |
| 5. 최종 평가 | 19 | 인과 그래프 단계에서 규칙 · 신경망 · 혼합 비교, 오류 유형 | 필요 |
| 6. 응용 | 15, 18 | 주식시세·거시 지표 수집, 업종 수익률로 인과 가설 확인 | 없음 |

라벨링 도구: `streamlit run apps/annotate_v3.py`

---

## 결과를 다시 만들기

오래 걸리는 학습은 배치 파일로 돌립니다. Anaconda Prompt에서 이 폴더로 이동한 뒤 실행합니다.
끝난 실험은 건너뛰므로 중간에 끊겨도 다시 실행하면 이어서 합니다.

| 파일 | 하는 일 | 걸린 시간 (RTX 4070 SUPER) |
|---|---|---|
| `scripts\run_v3pre.bat` | M1~M3를 Transformer(처음부터 / BERT식 사전학습)로, seed 3개 | 몇 시간 |
| `scripts\run_v3r2.bat` | 규칙 v3.1 자동 라벨로 M1~M3 재학습 (BiLSTM·Transformer × seed 3개) 후 채점 | 약 4시간 30분 |
| `scripts\run_t3.bat` | 정답 라벨 train3를 더해 M4 전체 비교, 노트북 19 평가, 앱용 M4 저장 | 약 3시간 |
| `scripts\build_app_graph.bat` | 앱용 최종 인과 그래프(규칙 v3.1 + M4) 만들기 | 몇 분 (CPU) |
| `scripts\make_submission.bat` | 제출용 폴더·zip 만들기 (신문 원문·시세 원자료·API 키 자동 제외, `MANIFEST.md`에 목록) | 몇 분 |

---

## 데이터와 이용 조건

| 데이터 | 규모 | 쓰임 | 제출물에 |
|---|---|---|---|
| 한국은행 금통위 의사록 (1999~2026) | 569건, 66,142문장 | 학습·평가 | 포함 |
| 정책브리핑 그린북·경제 부처 보도자료 (2007~2026) | 3.8만 문장 | 다른 출처 평가, 출처 추가 학습 | 포함 (공공누리 유형을 문서마다 기록) |
| 국립국어원 신문 말뭉치 (2009~2024 기사) | 경제 기사 연도별 표집 | 신문 평가, 출처 추가 학습, 사전학습 | **제외** (연구 목적, 재배포 금지, 2026-12-31까지 사용) |
| 공공데이터포털 주식시세, 한국은행 ECOS 거시 지표 | 시세 2020~, 지표 2019~ | 업종 검증 (응용) | **제외** (원자료 재배포 금지, 계산 결과만 포함) |

직접 붙인 정답 라벨은 학습용 550문장(pilot·train1~3), 검증용 100문장(G-dev), 평가용 1,464문장(G-test·G-time·B·OOD 4종)입니다.
출처와 이용 근거는 [`docs/data_sources.md`](docs/data_sources.md)에 있습니다.
제외한 데이터는 각 기관에 직접 신청해 받아야 하며, 인증키는 `data/external/` 아래 파일에 넣습니다.

---

## 지킨 원칙

- **평가 데이터 봉인**: 평가 문서는 학습 전에 문서 단위로 골라 봉인했고, 학습 데이터에 섞이면 코드가 멈춥니다(`assert_no_sealed`). 모델·규칙·방식 고르기는 G-dev로만 했습니다.
- **이전 결과 고정**: v1·v2 데이터와 실험 폴더는 바꾸지 않습니다. `python -m macropath.sealed verify`로 해시를 확인합니다.
- **출처**: 이용 조건을 확인한 자료만 씁니다. 신문 말뭉치 원문은 이 컴퓨터 밖으로 내보내지 않습니다.
- **정직한 보고**: 효과가 없거나 나빠진 비교도 그대로 적습니다. 사용자 실험은 하지 않았으므로 "이해하기 쉬워졌다"는 주장은 하지 않습니다.

## 알려진 한계

- M1~M3는 규칙이 만든 자동 라벨로 배우므로 규칙의 실수를 따라 합니다.
- 정답 라벨은 한 사람이 붙여 라벨러 간 일치도를 재지 못했습니다.
- 평가셋은 수백 문장 규모라 작은 차이는 구간이 넓습니다.
- 신문 말뭉치에는 2025-11-01 이후 기사가 없어, 시간이 지난 뒤의 성능은 의사록과 공공문서로만 잽니다.
- v1·v2 모델은 봉인 전 데이터로 학습해 v3 평가셋 점수가 부풀려집니다. 공정한 기준선은 `experiments_v2s`입니다.
