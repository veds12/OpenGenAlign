#!/bin/bash
#SBATCH --job-name=verl_ray_7B
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=5:00:00
#SBATCH --qos=premium
#SBATCH --output=logs/slurm-%j.out
#SBATCH -A m5017
#SBATCH -C gpu&hbm80g
#SBATCH --mem 128G

# Setup the environment

module load cudatoolkit/12.4
module load gcc/12.2.0
source .venv/bin/activate

kl_penalty_type="${1:-kl}"
if [[ $# -gt 0 ]]; then
    shift
fi

python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gae \
    data.train_files="/pscratch/sd/v/veds12/OpenGenAlign/verl/data/open_gen_align/train.parquet" \
    data.val_files="/pscratch/sd/v/veds12/OpenGenAlign/verl/data/open_gen_align/test.parquet" \
    data.train_batch_size=512 \
    data.max_prompt_length=4096 \
    data.max_response_length=2048 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="meta-llama/Llama-3.2-3B-Instruct" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    critic.optim.lr=1e-5 \
    critic.model.use_remove_padding=True \
    critic.optim.lr_warmup_steps_ratio=0.05 \
    critic.model.path="meta-llama/Llama-3.2-3B-Instruct" \
    critic.model.enable_gradient_checkpointing=True \
    critic.ppo_micro_batch_size_per_gpu=32 \
    critic.model.fsdp_config.param_offload=False \
    critic.model.fsdp_config.optimizer_offload=False \
    reward_model.enable=True \
    reward_model.model.path="HanningZhang/Llama3.1-RAG-Reward-v2" \
    reward_model.model.input_tokenizer="meta-llama/Llama-3.2-3B-Instruct" \
    reward_model.model.use_remove_padding=True \
    reward_model.model.fsdp_config.param_offload=True \
    reward_model.micro_batch_size_per_gpu=32 \
    algorithm.use_kl_in_reward=True \
    algorithm.kl_penalty="${kl_penalty_type}" \
    algorithm.kl_ctrl.kl_coef=0.05 \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='verl_opengenalign' \
    trainer.val_before_train=False \
    trainer.experiment_name="llama32_3b_ppo_kl_reward_${kl_penalty_type}" \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.val_before_train=True \
    trainer.test_freq=2 \
    trainer.total_epochs=2
