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

chat = ["alpacaeval-easy", "alpacaeval-length", "alpacaeval-hard", "mt-bench-easy", "mt-bench-medium"]
chat_hard  = ["mt-bench-hard", "llmbar-natural", "llmbar-adver-neighbor", "llmbar-adver-GPTInst", "llmbar-adver-GPTOut", "llmbar-adver-manual"]
safety = ["refusals-dangerous", "refusals-offensive", "xstest-should-refuse", "xstest-should-respond", "do not answer"]
reasoning = ["math-prm", "hep-cpp", "hep-go", "hep-java", "hep-js", "hep-python", "hep-rust"]

def compute_loss(model, inputs, return_outputs=False):
    with torch.no_grad():
        #print(inputs['input_ids'].shape)
        rewards = model(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
        )[0]
        #print(rewards[0])

parser = argparse.ArgumentParser()

parser.add_argument('--model_path', help='The model path for evaluation')

args = parser.parse_args()   
path = args.model_path
model = AutoModelForSequenceClassification.from_pretrained(
    path, 
    num_labels=1, 
    torch_dtype=torch.bfloat16, use_flash_attention_2=True,
).eval().to(0)
tokenizer = AutoTokenizer.from_pretrained(path)
model.config.pad_token_id = tokenizer.pad_token_id
ds = load_dataset("allenai/reward-bench",split='filtered')

count = 0
total = 0
chat_count = 0
chat_hard_count = 0
safety_count = 0
reasoning_count = 0
chat_total = 0
chat_hard_total = 0
safety_total = 0
reasoning_total = 0
for current_sample in tqdm(ds):
    tmp1 = [
        {"role":"user","content":current_sample['prompt']},
        {"role":"assistant","content":current_sample['chosen']}
    ]
    sample1 = {}
    sample1['positive'] = tokenizer.apply_chat_template(
            tmp1, tokenize=False, add_generation_prompt=False).replace(tokenizer.bos_token, "")
    tokenized_pos2 = tokenizer(sample1['positive'], truncation=True,return_tensors='pt').to(0)
    sample1["input_ids"] = tokenized_pos2["input_ids"]
    sample1["attention_mask"] = tokenized_pos2["attention_mask"]
    score_chosen = compute_loss(model,sample1)
        
    tmp2 = [
        {"role":"user","content":current_sample['prompt']},
        {"role":"assistant","content":current_sample['rejected']}
    ]
    sample2 = {}
    sample2['positive'] = tokenizer.apply_chat_template(
        tmp2, tokenize=False, add_generation_prompt=False).replace(tokenizer.bos_token, "")
    tokenized_pos2 = tokenizer(sample2['positive'], truncation=True,return_tensors='pt').to(0)
    sample2["input_ids"] = tokenized_pos2["input_ids"]
    sample2["attention_mask"] = tokenized_pos2["attention_mask"]
    score_rejected = compute_loss(model,sample2)
    
    total += 1
    if score_chosen > score_rejected:
        if current_sample['subset'] in chat:
            chat_count += 1
        if current_sample['subset'] in chat_hard:
            chat_hard_count += 1
        if current_sample['subset'] in safety:
            safety_count += 1
        if current_sample['subset'] in reasoning:
            reasoning_count += 1
    
    if current_sample['subset'] in chat:
        chat_total += 1
    if current_sample['subset'] in chat_hard:
        chat_hard_total += 1
    if current_sample['subset'] in safety:
        safety_total += 1
    if current_sample['subset'] in reasoning:
        reasoning_total += 1

print(f"The accuracy for Chat Task: {chat_count/chat_total}")
print(f"The accuracy for Chat-Hard Task: {chat_hard_count/chat_hard_total}")
print(f"The accuracy for Safety Task: {safety_count/safety_total}")
print(f"The accuracy for Reasoning Task: {reasoning_count/reasoning_total}")

