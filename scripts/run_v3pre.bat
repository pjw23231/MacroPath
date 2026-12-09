@echo off
REM 17번 6단계 (선택): 기존 M1~M3를 Transformer로 학습 — 처음부터(experiments_v3tf) vs MLM 사전학습 인코더(experiments_v3pre)
REM 토크나이저는 v3r과 같게: M1·M3 문자, M2 BPE. seed 42·43·44. 이미 끝난 실험은 metrics.json이 있으면 건너뛴다.
REM 사용법: Anaconda Prompt에서 conda activate transformer 후 프로젝트 폴더에서  scripts\run_v3pre.bat
REM 시간(4070 SUPER 실측): seed 하나에 약 30분 (처음부터 18분 + 사전학습 12분)
cd /d %~dp0..
chcp 65001 > nul
set PYTHONUTF8=1

REM ---- seed 42
if not exist "experiments_v3tf\m1_transformer_char_s42_gpu_full\metrics.json" python -m macropath.train --task m1 --encoder transformer --tokenizer char --epochs 20 --seed 42 --tag gpu_full --exp_root experiments_v3tf --data_dir data/processed_v3r --emb_init --hidden 256 --layers 4
if not exist "experiments_v3tf\m2_transformer_bpe_s42_gpu_full\metrics.json" python -m macropath.train --task m2 --encoder transformer --tokenizer bpe --epochs 15 --seed 42 --tag gpu_full --exp_root experiments_v3tf --data_dir data/processed_v3r --emb_init --hidden 256 --layers 4
if not exist "experiments_v3tf\m3_transformer_char_s42_gpu_full\metrics.json" python -m macropath.train --task m3 --encoder transformer --tokenizer char --epochs 15 --seed 42 --tag gpu_full --exp_root experiments_v3tf --data_dir data/processed_v3r --emb_init --hidden 256 --layers 4
if not exist "experiments_v3pre\m1_transformer_char_s42_gpu_full\metrics.json" python -m macropath.train --task m1 --encoder transformer --tokenizer char --epochs 20 --seed 42 --tag gpu_full --exp_root experiments_v3pre --data_dir data/processed_v3r --init_encoder experiments_pretrain/mlm_char
if not exist "experiments_v3pre\m2_transformer_bpe_s42_gpu_full\metrics.json" python -m macropath.train --task m2 --encoder transformer --tokenizer bpe --epochs 15 --seed 42 --tag gpu_full --exp_root experiments_v3pre --data_dir data/processed_v3r --init_encoder experiments_pretrain/mlm_bpe
if not exist "experiments_v3pre\m3_transformer_char_s42_gpu_full\metrics.json" python -m macropath.train --task m3 --encoder transformer --tokenizer char --epochs 15 --seed 42 --tag gpu_full --exp_root experiments_v3pre --data_dir data/processed_v3r --init_encoder experiments_pretrain/mlm_char
REM ---- seed 43
if not exist "experiments_v3tf\m1_transformer_char_s43_gpu_full\metrics.json" python -m macropath.train --task m1 --encoder transformer --tokenizer char --epochs 20 --seed 43 --tag gpu_full --exp_root experiments_v3tf --data_dir data/processed_v3r --emb_init --hidden 256 --layers 4
if not exist "experiments_v3tf\m2_transformer_bpe_s43_gpu_full\metrics.json" python -m macropath.train --task m2 --encoder transformer --tokenizer bpe --epochs 15 --seed 43 --tag gpu_full --exp_root experiments_v3tf --data_dir data/processed_v3r --emb_init --hidden 256 --layers 4
if not exist "experiments_v3tf\m3_transformer_char_s43_gpu_full\metrics.json" python -m macropath.train --task m3 --encoder transformer --tokenizer char --epochs 15 --seed 43 --tag gpu_full --exp_root experiments_v3tf --data_dir data/processed_v3r --emb_init --hidden 256 --layers 4
if not exist "experiments_v3pre\m1_transformer_char_s43_gpu_full\metrics.json" python -m macropath.train --task m1 --encoder transformer --tokenizer char --epochs 20 --seed 43 --tag gpu_full --exp_root experiments_v3pre --data_dir data/processed_v3r --init_encoder experiments_pretrain/mlm_char
if not exist "experiments_v3pre\m2_transformer_bpe_s43_gpu_full\metrics.json" python -m macropath.train --task m2 --encoder transformer --tokenizer bpe --epochs 15 --seed 43 --tag gpu_full --exp_root experiments_v3pre --data_dir data/processed_v3r --init_encoder experiments_pretrain/mlm_bpe
if not exist "experiments_v3pre\m3_transformer_char_s43_gpu_full\metrics.json" python -m macropath.train --task m3 --encoder transformer --tokenizer char --epochs 15 --seed 43 --tag gpu_full --exp_root experiments_v3pre --data_dir data/processed_v3r --init_encoder experiments_pretrain/mlm_char
REM ---- seed 44
if not exist "experiments_v3tf\m1_transformer_char_s44_gpu_full\metrics.json" python -m macropath.train --task m1 --encoder transformer --tokenizer char --epochs 20 --seed 44 --tag gpu_full --exp_root experiments_v3tf --data_dir data/processed_v3r --emb_init --hidden 256 --layers 4
if not exist "experiments_v3tf\m2_transformer_bpe_s44_gpu_full\metrics.json" python -m macropath.train --task m2 --encoder transformer --tokenizer bpe --epochs 15 --seed 44 --tag gpu_full --exp_root experiments_v3tf --data_dir data/processed_v3r --emb_init --hidden 256 --layers 4
if not exist "experiments_v3tf\m3_transformer_char_s44_gpu_full\metrics.json" python -m macropath.train --task m3 --encoder transformer --tokenizer char --epochs 15 --seed 44 --tag gpu_full --exp_root experiments_v3tf --data_dir data/processed_v3r --emb_init --hidden 256 --layers 4
if not exist "experiments_v3pre\m1_transformer_char_s44_gpu_full\metrics.json" python -m macropath.train --task m1 --encoder transformer --tokenizer char --epochs 20 --seed 44 --tag gpu_full --exp_root experiments_v3pre --data_dir data/processed_v3r --init_encoder experiments_pretrain/mlm_char
if not exist "experiments_v3pre\m2_transformer_bpe_s44_gpu_full\metrics.json" python -m macropath.train --task m2 --encoder transformer --tokenizer bpe --epochs 15 --seed 44 --tag gpu_full --exp_root experiments_v3pre --data_dir data/processed_v3r --init_encoder experiments_pretrain/mlm_bpe
if not exist "experiments_v3pre\m3_transformer_char_s44_gpu_full\metrics.json" python -m macropath.train --task m3 --encoder transformer --tokenizer char --epochs 15 --seed 44 --tag gpu_full --exp_root experiments_v3pre --data_dir data/processed_v3r --init_encoder experiments_pretrain/mlm_char

python -m macropath.gold_v3_eval --queues G-dev G-test G-time OOD-src OOD-news OOD-news-causal --roots experiments_v3r experiments_v3tf experiments_v3pre
echo 끝 - 17번 노트북 6단계 아래 부트스트랩 셀을 돌리세요
pause
