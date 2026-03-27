#!/bin/bash
#SBATCH --job-name=opengenalign-rm-train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --qos=regular
#SBATCH --output=logs/slurm-%j.out
#SBATCH -A m5017
#SBATCH -C gpu&hbm80g
#SBATCH --mem 128G

source /pscratch/sd/v/veds12/venv/learned_reward/bin/activate
cd /pscratch/sd/v/veds12/OpenGenAlign/reward_modeling


export WANDB_ENTITY='veds12'
export LD_PRELOAD=/usr/lib64/libstdc++.so.6
export DS_SKIP_CUDA_CHECK=1
export CUDA_HOME=/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9
export CXX=/opt/cray/pe/gcc-native/14/bin/g++
export CC=/opt/cray/pe/gcc-native/14/bin/gcc
export LIBRARY_PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/math_libs/12.9/targets/x86_64-linux/lib:$LIBRARY_PATH

accelerate launch --num_processes=4 --use_deepspeed --deepspeed_config_file deepspeed_3.json \
  llama31_8b_rm.py --model_name meta-llama/Llama-3.1-8B-Instruct \
  --train_set_path train_data_o3.json --eval_set_path test_data_o3.json \
  --deepspeed deepspeed_3.json
