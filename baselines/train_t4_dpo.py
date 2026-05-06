"""
PyTorch & TRL DPO Training Script for NVIDIA GPUs (e.g., Colab T4)

This script is a direct PyTorch equivalent of the MLX DPO training loop.
It is designed to run on standard NVIDIA hardware using the HuggingFace stack.
"""

import os
import torch
import numpy as np
import logging
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

# Hide excessive DPO mismatch warnings caused by tokenization boundaries
logging.getLogger("trl.trainer.dpo_trainer").setLevel(logging.ERROR)

def load_npy_to_hf_dataset(npy_path, tokenizer, pad_token_id):
    """
    Convert the pre-tokenized .npy dataset into a HuggingFace Dataset format
    expected by TRL DPOTrainer.
    """
    if not os.path.exists(npy_path):
        raise FileNotFoundError(f"Dataset {npy_path} not found.")
        
    data = np.load(npy_path)
    dataset_dict = {"prompt": [], "chosen": [], "rejected": []}
    
    for i in range(len(data)):
        chosen_ids = data[i][0]
        rejected_ids = data[i][1]
        prompt_len = data[i][2][0]
        
        # Remove padding tokens
        chosen_ids = chosen_ids[chosen_ids != pad_token_id]
        rejected_ids = rejected_ids[rejected_ids != pad_token_id]
        
        # Split into prompt and responses based on the length
        prompt_ids = chosen_ids[:prompt_len]
        chosen_response = chosen_ids[prompt_len:]
        rejected_response = rejected_ids[prompt_len:]
        
        # Decode back to text because TRL DPOTrainer expects raw strings
        dataset_dict["prompt"].append(tokenizer.decode(prompt_ids, skip_special_tokens=True))
        dataset_dict["chosen"].append(tokenizer.decode(chosen_response, skip_special_tokens=True))
        dataset_dict["rejected"].append(tokenizer.decode(rejected_response, skip_special_tokens=True))
        
    return Dataset.from_dict(dataset_dict)

def main():
    # ---------------------------------------------------------
    # 1. Hyperparameters (Aligned with MLX config)
    # ---------------------------------------------------------
    MODEL_NAME = "Qwen/Qwen1.5-0.5B"
    LORA_RANK = 8
    LORA_ALPHA = 16
    LORA_TARGETS = ["q_proj", "v_proj"]
    
    BETA = 0.1
    LR = 5e-5
    WARMUP_STEPS = 50
    TOTAL_STEPS = 200
    GRAD_ACCUM = 4
    BATCH_SIZE = 1  # Total effective batch size = 1 * 4 = 4
    
    # ---------------------------------------------------------
    # 2. Load Model and Tokenizer
    # ---------------------------------------------------------
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    # Load model in FP16 for T4 optimization
    policy_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    peft_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGETS,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    # ---------------------------------------------------------
    # 3. Prepare Dataset
    # ---------------------------------------------------------
    print("Converting dataset formats...")
    # Pad token id from MLX config (248044 for Qwen)
    pad_token_id = 248044 
    train_dataset = load_npy_to_hf_dataset("train_v4.npy", tokenizer, pad_token_id)
    print(f"Loaded {len(train_dataset)} training samples.")
    
    # ---------------------------------------------------------
    # 4. Configure DPO Trainer
    # ---------------------------------------------------------
    training_args = DPOConfig(
        output_dir="./checkpoints/dpo_t4_results",
        max_steps=TOTAL_STEPS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        warmup_steps=WARMUP_STEPS,
        logging_steps=10,
        save_steps=100,
        lr_scheduler_type="constant_with_warmup",
        optim="adamw_torch",
        fp16=True,       # Enable mixed precision for T4
        beta=BETA,
        # max_length and max_prompt_length are omitted to use TRL defaults
    )
    
    dpo_trainer = DPOTrainer(
        model=policy_model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer, # TRL >= 0.12 uses processing_class instead of tokenizer
        peft_config=peft_config,
    )
    
    # ---------------------------------------------------------
    # 5. Start Training
    # ---------------------------------------------------------
    print("Starting DPO Training on PyTorch (T4)...")
    dpo_trainer.train()
    
if __name__ == "__main__":
    main()
