# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
- Preprocess data and split the training set into 75% for training RM and 25% for validting RM.
- All the training data is used to train SFT and RL.
- Both chosen and rejected is used to train SFT
"""

import argparse
import os

import pandas as pd
from datasets import load_dataset
from tqdm.auto import tqdm

from verl.utils.fs import copy, makedirs


def generate_rl_dataset(target_hdfs_path_dir, local_dir="~/data/full_hh_rlhf/rl"):
    dataset = load_dataset("HanningZhang/OpenGenAlign-v2")
    train_dataset = dataset["dev"]
    test_dataset = dataset["test"]

    data_source = "HanningZhang/OpenGenAlign-v2"

    # add a row to each data item that represents a unique id
    def make_map_fn(split):
        def process_fn(example, idx):
            chosen = example.pop("chosen")
            #response = example.pop("response")

            data = {
                "data_source": data_source,
                "prompt": [{"role": "user", "content": chosen[0]['content']}],
                "ability": "alignment",
                "reward_model": {
                    "style": "model",
                    "ground_truth": chosen[1]['content'],  # should not be used
                },
                "extra_info": {"split": split, "index": idx},
            }
            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
    local_dir = os.path.expanduser(local_dir)
    local_path = os.path.join(local_dir, "train.parquet")
    train_dataset.to_parquet(local_path)

    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)
    local_dir = os.path.expanduser(local_dir)
    local_path = os.path.join(local_dir, "test.parquet")
    test_dataset.to_parquet(local_path)

    if target_hdfs_path_dir is not None:
        hdfs_dir = target_hdfs_path_dir + "/" + "train.parquet"
        makedirs(hdfs_dir)

        copy(local_path, hdfs_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", type=str, default="/pscratch/sd/v/veds12/OpenGenAlign/verl/data/open_gen_align")
    parser.add_argument("--hdfs_dir", type=str, required=False, default=None)

    args = parser.parse_args()

    generate_rl_dataset(args.hdfs_dir,args.local_dir)
