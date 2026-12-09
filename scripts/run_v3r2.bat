@echo off
REM 규칙 v3.1(지표어·축약형) 라벨로 M1~M3 다시 학습: BiLSTM / Transformer+MLM / Transformer 처음부터 × seed 42·43·44
REM 사용법: Anaconda Prompt에서 conda activate transformer 후 프로젝트 폴더에서  scripts\run_v3r2.bat
REM 시간(4070 SUPER 추정): 다시 라벨 5분 + BiLSTM 3.5시간 + MLM 1시간 + 처음부터 1.5시간 + 채점 10분 = 약 6시간. 끝난 실험은 건너뜀
cd /d %~dp0..
chcp 65001 > nul
set PYTHONUTF8=1

if not exist "data\processed_v3r2\train.jsonl" python -m macropath.silver_v31 --relabel data/processed_v3 data/processed_v3r2
python -m macropath.silver_v31 --check --queues pilot G-dev

REM ---- experiments_v3r2
if not exist "experiments_v3r2\m1_bilstm_char_s42_gpu_full\metrics.json" python -m macropath.train --task m1 --encoder bilstm --tokenizer char --epochs 20 --seed 42 --tag gpu_full --exp_root experiments_v3r2 --data_dir data/processed_v3r2
if not exist "experiments_v3r2\m2_bilstm_bpe_s42_gpu_full\metrics.json" python -m macropath.train --task m2 --encoder bilstm --tokenizer bpe --epochs 15 --seed 42 --tag gpu_full --exp_root experiments_v3r2 --data_dir data/processed_v3r2
if not exist "experiments_v3r2\m3_bilstm_char_s42_gpu_full\metrics.json" python -m macropath.train --task m3 --encoder bilstm --tokenizer char --epochs 15 --seed 42 --tag gpu_full --exp_root experiments_v3r2 --data_dir data/processed_v3r2
if not exist "experiments_v3r2\m1_bilstm_char_s43_gpu_full\metrics.json" python -m macropath.train --task m1 --encoder bilstm --tokenizer char --epochs 20 --seed 43 --tag gpu_full --exp_root experiments_v3r2 --data_dir data/processed_v3r2
if not exist "experiments_v3r2\m2_bilstm_bpe_s43_gpu_full\metrics.json" python -m macropath.train --task m2 --encoder bilstm --tokenizer bpe --epochs 15 --seed 43 --tag gpu_full --exp_root experiments_v3r2 --data_dir data/processed_v3r2
if not exist "experiments_v3r2\m3_bilstm_char_s43_gpu_full\metrics.json" python -m macropath.train --task m3 --encoder bilstm --tokenizer char --epochs 15 --seed 43 --tag gpu_full --exp_root experiments_v3r2 --data_dir data/processed_v3r2
if not exist "experiments_v3r2\m1_bilstm_char_s44_gpu_full\metrics.json" python -m macropath.train --task m1 --encoder bilstm --tokenizer char --epochs 20 --seed 44 --tag gpu_full --exp_root experiments_v3r2 --data_dir data/processed_v3r2
if not exist "experiments_v3r2\m2_bilstm_bpe_s44_gpu_full\metrics.json" python -m macropath.train --task m2 --encoder bilstm --tokenizer bpe --epochs 15 --seed 44 --tag gpu_full --exp_root experiments_v3r2 --data_dir data/processed_v3r2
if not exist "experiments_v3r2\m3_bilstm_char_s44_gpu_full\metrics.json" python -m macropath.train --task m3 --encoder bilstm --tokenizer char --epochs 15 --seed 44 --tag gpu_full --exp_root experiments_v3r2 --data_dir data/processed_v3r2
REM ---- experiments_v3r2pre
if not exist "experiments_v3r2pre\m1_transformer_char_s42_gpu_full\metrics.json" python -m macropath.train --task m1 --encoder transformer --tokenizer char --epochs 20 --seed 42 --tag gpu_full --exp_root experiments_v3r2pre --data_dir data/processed_v3r2 --init_encoder experiments_pretrain/mlm_char
if not exist "experiments_v3r2pre\m2_transformer_bpe_s42_gpu_full\metrics.json" python -m macropath.train --task m2 --encoder transformer --tokenizer bpe --epochs 15 --seed 42 --tag gpu_full --exp_root experiments_v3r2pre --data_dir data/processed_v3r2 --init_encoder experiments_pretrain/mlm_bpe
if not exist "experiments_v3r2pre\m3_transformer_char_s42_gpu_full\metrics.json" python -m macropath.train --task m3 --encoder transformer --tokenizer char --epochs 15 --seed 42 --tag gpu_full --exp_root experiments_v3r2pre --data_dir data/processed_v3r2 --init_encoder experiments_pretrain/mlm_char
if not exist "experiments_v3r2pre\m1_transformer_char_s43_gpu_full\metrics.json" python -m macropath.train --task m1 --encoder transformer --tokenizer char --epochs 20 --seed 43 --tag gpu_full --exp_root experiments_v3r2pre --data_dir data/processed_v3r2 --init_encoder experiments_pretrain/mlm_char
if not exist "experiments_v3r2pre\m2_transformer_bpe_s43_gpu_full\metrics.json" python -m macropath.train --task m2 --encoder transformer --tokenizer bpe --epochs 15 --seed 43 --tag gpu_full --exp_root experiments_v3r2pre --data_dir data/processed_v3r2 --init_encoder experiments_pretrain/mlm_bpe
if not exist "experiments_v3r2pre\m3_transformer_char_s43_gpu_full\metrics.json" python -m macropath.train --task m3 --encoder transformer --tokenizer char --epochs 15 --seed 43 --tag gpu_full --exp_root experiments_v3r2pre --data_dir data/processed_v3r2 --init_encoder experiments_pretrain/mlm_char
if not exist "experiments_v3r2pre\m1_transformer_char_s44_gpu_full\metrics.json" python -m macropath.train --task m1 --encoder transformer --tokenizer char --epochs 20 --seed 44 --tag gpu_full --exp_root experiments_v3r2pre --data_dir data/processed_v3r2 --init_encoder experiments_pretrain/mlm_char
if not exist "experiments_v3r2pre\m2_transformer_bpe_s44_gpu_full\metrics.json" python -m macropath.train --task m2 --encoder transformer --tokenizer bpe --epochs 15 --seed 44 --tag gpu_full --exp_root experiments_v3r2pre --data_dir data/processed_v3r2 --init_encoder experiments_pretrain/mlm_bpe
if not exist "experiments_v3r2pre\m3_transformer_char_s44_gpu_full\metrics.json" python -m macropath.train --task m3 --encoder transformer --tokenizer char --epochs 15 --seed 44 --tag gpu_full --exp_root experiments_v3r2pre --data_dir data/processed_v3r2 --init_encoder experiments_pretrain/mlm_char
REM ---- experiments_v3r2tf
if not exist "experiments_v3r2tf\m1_transformer_char_s42_gpu_full\metrics.json" python -m macropath.train --task m1 --encoder transformer --tokenizer char --epochs 20 --seed 42 --tag gpu_full --exp_root experiments_v3r2tf --data_dir data/processed_v3r2 --emb_init --hidden 256 --layers 4
if not exist "experiments_v3r2tf\m2_transformer_bpe_s42_gpu_full\metrics.json" python -m macropath.train --task m2 --encoder transformer --tokenizer bpe --epochs 15 --seed 42 --tag gpu_full --exp_root experiments_v3r2tf --data_dir data/processed_v3r2 --emb_init --hidden 256 --layers 4
if not exist "experiments_v3r2tf\m3_transformer_char_s42_gpu_full\metrics.json" python -m macropath.train --task m3 --encoder transformer --tokenizer char --epochs 15 --seed 42 --tag gpu_full --exp_root experiments_v3r2tf --data_dir data/processed_v3r2 --emb_init --hidden 256 --layers 4
if not exist "experiments_v3r2tf\m1_transformer_char_s43_gpu_full\metrics.json" python -m macropath.train --task m1 --encoder transformer --tokenizer char --epochs 20 --seed 43 --tag gpu_full --exp_root experiments_v3r2tf --data_dir data/processed_v3r2 --emb_init --hidden 256 --layers 4
if not exist "experiments_v3r2tf\m2_transformer_bpe_s43_gpu_full\metrics.json" python -m macropath.train --task m2 --encoder transformer --tokenizer bpe --epochs 15 --seed 43 --tag gpu_full --exp_root experiments_v3r2tf --data_dir data/processed_v3r2 --emb_init --hidden 256 --layers 4
if not exist "experiments_v3r2tf\m3_transformer_char_s43_gpu_full\metrics.json" python -m macropath.train --task m3 --encoder transformer --tokenizer char --epochs 15 --seed 43 --tag gpu_full --exp_root experiments_v3r2tf --data_dir data/processed_v3r2 --emb_init --hidden 256 --layers 4
if not exist "experiments_v3r2tf\m1_transformer_char_s44_gpu_full\metrics.json" python -m macropath.train --task m1 --encoder transformer --tokenizer char --epochs 20 --seed 44 --tag gpu_full --exp_root experiments_v3r2tf --data_dir data/processed_v3r2 --emb_init --hidden 256 --layers 4
if not exist "experiments_v3r2tf\m2_transformer_bpe_s44_gpu_full\metrics.json" python -m macropath.train --task m2 --encoder transformer --tokenizer bpe --epochs 15 --seed 44 --tag gpu_full --exp_root experiments_v3r2tf --data_dir data/processed_v3r2 --emb_init --hidden 256 --layers 4
if not exist "experiments_v3r2tf\m3_transformer_char_s44_gpu_full\metrics.json" python -m macropath.train --task m3 --encoder transformer --tokenizer char --epochs 15 --seed 44 --tag gpu_full --exp_root experiments_v3r2tf --data_dir data/processed_v3r2 --emb_init --hidden 256 --layers 4

python -m macropath.gold_v3_eval --roots experiments_v3r experiments_v3pre experiments_v3tf experiments_v3r2 experiments_v3r2pre experiments_v3r2tf
echo 끝
pause
