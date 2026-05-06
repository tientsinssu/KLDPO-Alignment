"""
Phase 2: Data Pipeline
Generates train_v4.npy and test_v4.npy from HuggingFace datasets.
Can be run locally or on Colab.
"""
import os
import random
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

# --- Configuration ---
MODEL_NAME = "Qwen/Qwen1.5-0.5B"
TRAIN_DIR = "HuggingFaceH4/ultrafeedback_binarized"
TEST_DIR = "HuggingFaceH4/ultrafeedback_binarized"
TRAIN_SIZE = 5000
TEST_SIZE = 1500

MAX_PROMPT_LEN = 256
MAX_RESPONSE_LEN = 256
MIN_PROMPT_LEN = 10
SHIFT_PROB = 0.2

def setup_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

def build_split(tokenizer, dataset_name, sample_size, apply_shift=False):
    print(f"Building split: {dataset_name} (Size: {sample_size}, OOD Shift: {apply_shift})")
    
    # Load dataset
    ds = load_dataset(dataset_name, split="train_prefs")
    
    # Shuffle and sample
    ds = ds.shuffle(seed=42)
    if sample_size < len(ds):
        ds = ds.select(range(sample_size))
        
    processed_data = []
    hard_sample_count = 0
    shift_count = 0
    
    for item in ds:
        prompt = item["prompt"]
        chosen = item["chosen"][1]["content"] if isinstance(item["chosen"], list) else item["chosen"]
        rejected = item["rejected"][1]["content"] if isinstance(item["rejected"], list) else item["rejected"]
        
        # Format the prompt with standard template
        formatted_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        p_ids = tokenizer.encode(formatted_prompt, truncation=True, max_length=MAX_PROMPT_LEN, add_special_tokens=False)
        
        # Optimization 1: Filter short prompts
        if len(p_ids) < MIN_PROMPT_LEN: 
            continue
            
        # Optimization 3: Identify Hard Samples (Verbose Rejection)
        # If rejected is significantly longer than chosen, it's a common DPO trap
        is_hard = len(rejected.split()) > len(chosen.split()) + 20
        if is_hard: 
            hard_sample_count += 1
            
        # Optimization 2: Distribution Shift Logic
        if apply_shift and random.random() < SHIFT_PROB:
            chosen, rejected = rejected, chosen
            shift_count += 1
            
        c_resp_ids = tokenizer.encode(chosen, truncation=True, max_length=MAX_RESPONSE_LEN, add_special_tokens=False)
        r_resp_ids = tokenizer.encode(rejected, truncation=True, max_length=MAX_RESPONSE_LEN, add_special_tokens=False)
        
        if len(c_resp_ids) < 5 or len(r_resp_ids) < 5: 
            continue
            
        # Concatenate and pad
        c_full = p_ids + c_resp_ids
        r_full = p_ids + r_resp_ids
        
        def pad(x): 
            return x + [tokenizer.pad_token_id] * (512 - len(x))
            
        p_len_vec = [len(p_ids)] + [0] * 511
        processed_data.append((pad(c_full), pad(r_full), p_len_vec))
        
    print(f"-> Completed: {len(processed_data)} samples")
    print(f"-> Hard Samples Ratio: {hard_sample_count/len(processed_data):.2%}")
    if apply_shift:
        print(f"-> Actual Shift Ratio: {shift_count/len(processed_data):.2%}")
        
    return np.array(processed_data, dtype=np.int32)

def main():
    tokenizer = setup_tokenizer()
    # Train set: Pure distribution
    train_data = build_split(tokenizer, TRAIN_DIR, TRAIN_SIZE, apply_shift=False)
    # Test set: Introducing Out-Of-Distribution (OOD) shift + hard samples
    test_data = build_split(tokenizer, TEST_DIR, TEST_SIZE, apply_shift=True)
    
    np.save("train_v4.npy", train_data)
    np.save("test_v4.npy", test_data)
    print("\n[V4 READY] Files saved. The 'Hard Subset' is implicitly embedded in the test set.")

if __name__ == "__main__":
    main()
