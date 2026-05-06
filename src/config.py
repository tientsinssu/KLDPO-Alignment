"""
Configuration settings for the KLDPO Training Pipeline.

This module contains all hyperparameters, model paths, and constants
required for running the KLDPO alignment experiments on Apple Silicon.
"""

# ── Model Settings ──
MODEL_NAME = "mlx-community/Qwen3.5-0.8B-MLX-8bit"
MAX_SEQ_LEN = 512
PAD_TOKEN = 248044   # <|endoftext|> in Qwen3.5
EOS_TOKEN = 248046

# ── LoRA Configuration ──
LORA_RANK = 8
LORA_ALPHA = 16
LORA_LAYERS = 8      # Apply LoRA to the last N transformer layers
LORA_DROPOUT = 0.0
LORA_KEYS = ["self_attn.q_proj", "self_attn.v_proj"]

# ── Training Hyperparameters ──
BETA = 0.1           # DPO temperature
LR = 5e-5            # Peak learning rate
WARMUP_STEPS = 50    # Linear warmup steps
TOTAL_STEPS = 500    # Total optimizer steps
GRAD_ACCUM = 4       # Micro-batch accumulation count
MAX_GRAD_NORM = 1.0  # Gradient clipping threshold

# ── KLDPO Settings ──
TAU = 0.1            # KLDPO softmax temperature (overridable via CLI)
STD_FLOOR = 0.1      # Minimum standard deviation for z-score normalization

# ── Storage Paths ──
TRAIN_DATA = "train_v4.npy"
TEST_DATA = "test_v4.npy"
CKPT_DIR = "checkpoints"
LOG_DIR = "logs"

# ── Generation Parameters ──
GEN_INTERVAL = 200     # Generate every N optimizer steps
GEN_NUM_PROMPTS = 10   # Number of test prompts to sample
GEN_MAX_TOKENS = 128   # Maximum response tokens per generation

# ── Checkpoint Parameters ──
CKPT_INTERVAL = 100    # Save every N optimizer steps
