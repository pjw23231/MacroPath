# macropath/ 모듈 안내

파일은 한 폴더에 평평하게 있지만(노트북·고정 해시가 `macropath.xxx` 이름에 의존해서 옮기지 않음), 역할로 나누면 아래와 같다.
실행할 수 있는 모듈은 `python -m macropath.<이름>` 으로 부른다.

## 1. 데이터 만들기 (의사록 → 문장 → 학습 샘플)
| 모듈 | 하는 일 | 버전 |
|---|---|---|
| `hwp.py` | HWP/HWPX에서 글자 뽑기 | 공통 |
| `corpus.py` | 의사록 원문 → 문장 말뭉치 (줄바꿈 복원, 문장 분리) | v1 |
| `segment_v3.py` | v3 문장 분리 (명사형 어미·번호 제목 처리) | v3 |
| `lexicon.py` | 거시 변수 사전 (19개 개념, 표현 목록) | v1·v2 |
| `silver.py` | 사전 규칙으로 초벌 라벨 (M1·M2·M3) | v1·v2 |
| `silver_v3.py` | 사전 규칙 v3: 라벨 지침에 맞춘 구간 넓히기·사전 추가·소제목 제외, 학습 데이터 다시 라벨(`--relabel`) | v3 |
| `silver_v31.py` | 사전 규칙 v3.1: v3에 지표어(상승률·하락폭)·축약형(올랐·줄었)만 고친 판. **앱의 최종 그래프가 쓰는 규칙** | v3.1 |
| `tasks.py` | 초벌 라벨 → M1/M2/M3 학습 샘플 | 공통 |
| `data.py` | 분할 읽기, `--data_dir`·토크나이저 경로 | 공통 |
| `tokenizers.py` | 문자·BPE 토크나이저 | 공통 |

## 2. 학습
| 모듈 | 하는 일 |
|---|---|
| `models.py` | BiLSTM·Transformer 모델 |
| `train.py` | 학습 실행 `python -m macropath.train --data_dir data/processed_v3 ...`, 미세조정 `--init_from 실험폴더 --train_file ... --val_file ...` |
| `infer.py` | 학습된 M1·M2·M3를 묶은 추론 파이프라인 |

## 3. 정답 라벨과 채점
| 모듈 | 하는 일 | 버전 |
|---|---|---|
| `gold.py` | v1 gold 후보 뽑기·검수 결과 읽기 | v1 |
| `gold_eval.py` | 모델을 v1 gold(765문장)로 채점 → `artifacts/gold_eval.json` | v1·v2 (현행) |
| `eval_gold.py` | 초기 gold 채점 스크립트 (기본·ablation 체크포인트) | v1 (옛것, 참고용) |
| `silver_eval.py` | 사전 규칙을 gold로 채점 (규칙 개선용) | v1·v2 |
| `schema_v3.py` | v3 라벨 체계 3.0-pilot.2, `to_legacy`(v1·v2 형식으로 변환) | v3 |
| `gold_v3.py` | v3 라벨 저장소: 대기열 `data/sealed/queue_*.jsonl` ↔ 라벨 `data/gold_v3/labels_*.jsonl` | v3 |
| `v3_train.py` | v3 학습 라벨: 학습 문서 문장 표집(`sample`), 간단 형식 펼치기(`expand`), 미세조정 데이터(`build`) | v3 |
| `gold_v3_eval.py` | 모델·규칙을 v3 평가셋(G-test·G-time·…·OOD)으로 채점 → `artifacts/gold_v3_eval.json` | v3 |
| `report.py` | 실험 결과표 → `artifacts/report.md`, `results.csv` (시드 평균, 중복 실행 걸러냄) | 공통 |
| `analysis_v3.py` | v3 결과 분석: 짝지은 부트스트랩(문장·문서 단위), M1 오류 범주·스키마 차이, 혼동행렬, 파이프라인 오류 원인 → `artifacts/analysis_v3/` | v3 |
| `diagnose_nlp.py` | NLP 진단: 대조 진단셋(`data/diagnostic/contrast_v1.jsonl`, 둔화↔하락·기대↔실현 등 25쌍)과 정답 라벨의 정보 손실 → `artifacts/diag/`, 기록은 `docs/nlp_diagnosis.md` | v3 |
| `m4.py` | M4 언급 의미 분류(유형·측면·방향·사실성) 비교 실험대: BoW·TF-IDF·단어 벡터·CNN·LSTM·GRU·BiLSTM·Transformer·사전학습 → `experiments_m4/`, `artifacts/m4/`. `--train_sets … train3 --tag t3`(라벨 추가), `--compare base`(짝지은 비교), `--export 모델`(앱용 저장 → `experiments_m4_export/`), `Semantics`(앱에서 부르는 M4) | v3 |
| `pipeline_eval.py` | 최종 인과 그래프 평가(노트북 19): 규칙·신경망·혼합 × M4 변형을 L1·L2·L3 문서 F1로 비교, G-dev로 계열별 선택, 문서 단위 부트스트랩, 오류 유형·어려운 현상 → `artifacts/pipeline_eval/` | v3 |
| `embeddings.py` | Word2Vec·FastText 직접 구현 (BPE 조각, skip-gram + 음성 표본) → `experiments_embed/` | v3 |
| `pretrain.py` | BERT식 MLM 사전학습 (Transformer 인코더) → `experiments_pretrain/`; `train.py --init_encoder`로 M1~M3에도 쓴다 | v3 |

`gold_eval.py`(현행)와 `eval_gold.py`(옛것)는 이름이 비슷하니 주의. 새 채점은 `gold_v3_eval.py`.

## 4. 수집과 봉인 (평가 문서를 학습에서 떼어 둠)
| 모듈 | 하는 일 |
|---|---|
| `sealed.py` | v1·v2 결과 고정(해시 `freeze`/`verify`), 의사록 평가 문서 봉인(`select`), G 대기열 |
| `collect_public.py` | 정책브리핑 그린북·보도자료 수집 → 문장 |
| `sealed_public.py` | 공공문서 봉인 → OOD-src / OOD-src-time 대기열 (r2) |
| `collect_news.py` | 국립국어원 신문 말뭉치 경제 기사 표집 → 문장 → OOD-news 봉인 (r2), OOD-news-causal 봉인 (`seal_causal`) |
| `sources_v3.py` | v3-3 출처 추가 학습 데이터: 의사록(v3r) + 공공문서·신문, 봉인·T0 이후·홀드아웃 제외 |

## 5. 그래프·시나리오 (결과물)
| 모듈 | 하는 일 |
|---|---|
| `graph.py` | 문장별 인과 결과를 모아 (원인 → 결과, 부호) 간선으로 묶기 |
| `scenario.py` | 시나리오 ("기준금리를 올리면…") |
| `textbook.py` | 교과서 인과 관계 (비교 기준) |
| `build.py` | v1 그래프·교과서 비교·시나리오 예시 산출 `python -m macropath.build --model auto` |
| `build_v3.py` | **앱의 최종 그래프**: 규칙 v3.1로 의사록 전체를 읽고 M4로 근거마다 실현/가정·측면을 붙임 → `artifacts/graph_v3.json` (`scripts\build_app_graph.bat`) |

## 6. v4 업종
| 모듈 | 하는 일 |
|---|---|
| `sectors.py` | 분석 업종 25개·KRICS 섹터 대응, 문장 속 업종 표현 찾기(`find_sectors`), 거시→업종 민감도 가설(`SENSITIVITY`, 검증 전) |
| `collect_market.py` | 공공데이터포털 주식시세(전 종목 일별) 수집, 인증키는 환경변수·`api_key.txt`에서 읽음 |
| `collect_macro.py` | 한국은행 ECOS 거시 지표 수집 (인증키 필요) |
| `krics.py` | KRX 산업분류(KRICS) ↔ 분석 업종 대응 |
| `v4_verify.py` | 거시 → 업종 민감도 가설을 월 회귀·기준금리 사건 연구로 확인 (노트북 18) → `artifacts/v4/` |
| `sector_view.py` | 앱 시나리오의 "업종으로 이어 보기": 그래프가 퍼뜨린 거시 변수 방향 × 업종 가설, 경로마다 노트북 18 검증 결과 |

## 이 패키지를 쓰는 곳
- `apps/macropath_platform.py` — 대시보드 (`run_platform.bat`)
- `apps/annotate_v3.py` — v3 라벨링 도구, `apps/annotate.py` — v1 gold 검수 도구
- `notebooks/` — 단계별 실행
- `tests/` — `python -m pytest tests` (pytest가 없으면 `pip install pytest`)
- `scripts/make_submission.py` — 제출 폴더 만들기 (신문 원문·시세 원자료·API 키 제외)
