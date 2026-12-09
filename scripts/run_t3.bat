@echo off
REM train3(어려운 현상 150문장, 언급 568개)를 더해 M4 전체 비교를 다시 하고, 파이프라인·인과 그래프 평가와 앱용 모델 저장까지 이어서 한다
REM 사용법: run_v3r2.bat이 끝난 뒤 (GPU를 같이 쓰면 둘 다 느려짐) Anaconda Prompt에서 conda activate transformer 후  scripts\run_t3.bat
REM 순서: 1) M4 전 모델 x seed 42·43·44 (학습 pilot+train1+train2+train3)  2) 기본(train3 없음)과 짝지은 비교  3) 노트북 19 평가 (M4에 train3 포함)  4) 앱용 M4 모델 저장
REM 끝난 실험은 건너뛰므로 중간에 끊겨도 다시 실행하면 이어서 한다
cd /d %~dp0..
chcp 65001 > nul
set PYTHONUTF8=1

python -m macropath.m4 --models classic vectors neural pretrained --train_sets pilot train1 train2 train3 --tag t3
python -m macropath.m4 --tag t3 --compare base
python -m macropath.pipeline_eval --train_sets pilot train1 train2 train3
REM 앱(문장 분석기)의 M4 단계가 쓸 모델을 가중치까지 저장: Transformer+MLM, 비교용 TF-IDF (앱은 G-dev 점수가 높은 쪽을 쓴다)
python -m macropath.m4 --export transformer_bpe_mlm --seeds 42 --train_sets pilot train1 train2 train3
python -m macropath.m4 --export tfidf_lr --train_sets pilot train1 train2 train3
echo.
echo 끝: artifacts\m4_t3\report.md, artifacts\m4_t3\compare_vs_base.md, artifacts\pipeline_eval\report.md, experiments_m4_export\
