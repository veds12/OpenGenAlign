from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from tqdm import tqdm
# import evaluate
import numpy as np
import json
import torch
import torch.nn as nn
from datasets import load_dataset
# from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
)
import argparse

def compute_loss(model, inputs, return_outputs=False):
    with torch.no_grad():
        #print(inputs['input_ids'].shape)
        rewards = model(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
        )[0]
        return rewards[0]

parser = argparse.ArgumentParser()

parser.add_argument('--model_path', help='The model path for evaluation')

args = parser.parse_args()   
path = args.model_path

# path="llama3_rlhflow_rm/last_checkpoint"
model = AutoModelForSequenceClassification.from_pretrained(
    path, 
    num_labels=1, 
    torch_dtype=torch.bfloat16, use_flash_attention_2=True,
).eval().to(0)
tokenizer = AutoTokenizer.from_pretrained(path)
#tokenizer.model_max_length = 8192
model.config.pad_token_id = tokenizer.pad_token_id
tokenizer.truncation_side = "left"
with open("../reward_modeling/test_data_o3.json",'r') as f:
    data = json.load(f)

count = 0
total = 0
count_qa = 0
count_data2text = 0
count_summary = 0
length_correct = []
length_incorrect = []
for current_sample in tqdm(data):
    tmp1 = current_sample['chosen']
    sample1 = {}
    sample1['positive'] = tokenizer.apply_chat_template(
            tmp1, tokenize=False, add_generation_prompt=False).replace(tokenizer.bos_token, "")
    tokenized_pos2 = tokenizer(sample1['positive'], truncation=True,return_tensors='pt').to(0)
    sample1["input_ids"] = tokenized_pos2["input_ids"]
    sample1["attention_mask"] = tokenized_pos2["attention_mask"]
    score_chosen = compute_loss(model,sample1)
        
    tmp2 = current_sample['rejected']
    sample2 = {}
    sample2['positive'] = tokenizer.apply_chat_template(
        tmp2, tokenize=False, add_generation_prompt=False).replace(tokenizer.bos_token, "")
    tokenized_pos2 = tokenizer(sample2['positive'], truncation=True,return_tensors='pt').to(0)
    sample2["input_ids"] = tokenized_pos2["input_ids"]
    sample2["attention_mask"] = tokenized_pos2["attention_mask"]
    score_rejected = compute_loss(model,sample2)
    
    total += 1
    if score_chosen > score_rejected:
        if "Bear in mind that your response should be strictly based " in tmp1[0]['content']:
            count_qa += 1
        if "Write an objective overview about the following" in tmp1[0]['content']:
            count_data2text += 1
        if "Summarize the following document" in tmp1[0]['content']:
            count_summary += 1
        count += 1
        

print(f"The accuracy for QA Task: {count_qa/500}")
print(f"The accuracy for Data-to-Text Task: {count_data2text/500}")
print(f"The accuracy for Summarization Task: {count_summary/500}")

