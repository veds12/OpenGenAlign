# OpenGenAlign

This is the official repo for our paper [OpenGenAlign: A Preference Dataset and Benchmark for Trustworthy Reward Modeling in Open-Ended, Long-Context Generation](https://arxiv.org/abs/2501.13264).

Huggingface Link for Dataset: [OpenGenAlign-Data](https://huggingface.co/datasets/HanningZhang/OpenGenAlign-v2)

Huggingface Link for Reward Model: [OpenGenAlign-LLama3.1-8B-Reward](https://huggingface.co/datasets/HanningZhang/RAG-Reward-Modeling-v2)

## Reward Model Training

Please go to `/reward_modeling`

Download the data from `https://drive.google.com/drive/folders/1FgKOjbN9lAnS_yVlaVbh0GKHNhlSau-i?usp=sharing` and put them inside the folder

We adopt the same training strategy and environment from [RLHF-Reward-Modeling](https://github.com/RLHFlow/RLHF-Reward-Modeling/tree/main/bradley-terry-rm):

```
conda create -n rm_dev python=3.10.9
conda activate rm_dev

git clone https://github.com/huggingface/alignment-handbook.git
cd ./alignment-handbook/
git checkout d17fd7cd3b71c6a7bf7af34d8dc73135bb7ea8e9

# The test cuda version is 12.1, 12.2. You may need to update the torch version based on your cuda version...
pip3 install torch==2.1.2 torchvision torchaudio
python -m pip install .

pip install flash-attn==2.6.3

pip install accelerate==0.33.0 # for gemma2 and llama3.1
pip install deepspeed==0.12.2
pip install transformers==4.43.4
pip install numpy==1.26.4
pip install wandb
```

To train, please run
```
accelerate launch llama31_8b_rm.py --model_name {YOUR_MODEL_NAME_OR_PATH} --deepspeed deepspeed_3.json
```

## PPO Training

Please go to `/verl_ppo`

We adopt the same training strategy and environment from [verl](https://github.com/volcengine/verl). Please follow it to install the environment and use verl for development.

Please put `opengenalign_preprocess.py` into `verl/examples/data_preprocess/` and run `python examples/data_preprocess/opengenalign_preprocess.py`

Please put `run_llama31_8b_ppo.sh` and `run_llama32_3b_ppo.sh` into `verl/examples/ppo_trainer/`.

Please then run `bash examples/ppo_trainer/run_llama31_8b_ppo.sh` and `bash examples/ppo_trainer/run_llama32_3b_ppo.sh`

## Model Evaluation

Please go to `/eval`

To evaluate on **OpenGenAlign** test set, please run `python eval.py --model_path {YOUR_MODEL_NAME_OR_PATH}`

To evaluate on **RewardBench**, please run `python eval_rewardbench.py --model_path {YOUR_MODEL_NAME_OR_PATH}`

## OOD Evaluation

Please go to `/ood/hotpotqa` or `/ood/musique`

To generate, please run

```
python gen.py --model_name_or_path {YOUR_MODEL_PATH} --output_dir {YOUR_PATH}
```

To evaluate the generation, please run

```
python eval.py --dataset {YOUR_PREVIOUS_OUTPUT_DIR}
```

To do best-of-N selection by the reward model, please run

```
python rm_select.py --model_name_or_path {YOUR_MODEL_NAME_OR_PATH} --dataset {DATASET_FROM_GEN.PY} --output_dir {OUTPUT_PATH}
```

To see the best-of-N result (accuracy), please run

```
python eval_rm_select.py --dataset {DATASET_FROM_PREVIOUS_RUN}
```
