### Setup the environment
On a compute node:

```bash
module load cudatoolkit/12.4
module load gcc/12.2.0

cd verl

uv venv --python 3.10
source .venv/bin/activate

export MAX_JOBS=32
uv pip install --no-cache-dir "vllm==0.8.5.post1" "torch==2.6.0" "torchvision==0.21.0" "torchaudio==2.6.0"     "tensordict==0.6.2" torchdata

uv pip install "transformers[hf_xet]>=4.51.1,<5" accelerate datasets peft hf-transfer \
    "numpy<2.0.0" "pyarrow>=15.0.0" pandas \
    ray[default] codetiming hydra-core pylatexenc qwen-vl-utils wandb dill pybind11 liger-kernel mathruler \
    pytest py-spy pyext pre-commit ruff 

uv pip install "nvidia-ml-py>=12.560.30" "fastapi[standard]>=0.115.0" "optree>=0.13.0" "pydantic>=2.9" "grpcio>=1.62.1"

uv pip install transformers==4.57.6

wget -nv https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl && \
    uv pip install --no-cache-dir flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

wget -nv https://github.com/flashinfer-ai/flashinfer/releases/download/v0.2.2.post1/flashinfer_python-0.2.2.post1+cu124torch2.6-cp38-abi3-linux_x86_64.whl && \
    uv pip install --no-cache-dir flashinfer_python-0.2.2.post1+cu124torch2.6-cp38-abi3-linux_x86_64.whl

uv pip install opencv-python
uv pip install opencv-fixer

cd ..
git clone https://github.com/NVIDIA/apex.git
cd apex

UV_CACHE_DIR=/tmp/uv-cache \
    MAX_JOBS=32 \
    APEX_CPP_EXT=1 \
    APEX_CUDA_EXT=1 \
    uv pip install --python "$(which python)" -v --no-cache --no-build-isolation .

cd ../verl
uv pip install --no-deps -e .
```

### Setup the training
```bash
cd $SCRATCH/OpenGenAlign/verl_ppo/opengenalign_preprocess.py $SCRATCH/OpenGenAlign/verl/examples/data_preprocess/

python examples/data_preprocess/opengenalign.py --local_dir $SCRATCH/OpenGenAlign/verl/data/
```

### Training SBATCH Files
```bash
$SCRATCH/OpenGenAlign/verl/submit_kl_loss.sh
$SCRATCH/OpenGenAlign/verl/submit_kl_reward.sh
```



