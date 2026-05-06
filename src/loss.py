"""
Loss Functions for KLDPO Training Pipeline.

Provides log-probability computation with safe shifted masking and DPO loss
using a dual-model reference architecture to eliminate reference drift.
"""

import mlx.core as mx
import mlx.nn as nn

import config


def get_log_probs(model, input_ids: mx.array, prompt_len: int) -> mx.array:
    """Compute sum of log-probs over response tokens ONLY.
    
    Uses shifted logits for next-token prediction:
      - logits: model(ids)[0, :-1, :]  → (511, vocab), position i predicts token i+1
      - targets: ids[1:]               → (511,)
      
    Masking:
      - Response tokens start at index `prompt_len` in original sequence
      - In shifted logits, that corresponds to position `prompt_len - 1`
      - We use: mask[i] = 1 iff (i+1 > prompt_len) AND target[i] != PAD
    
    Args:
        model: The language model (policy or ref)
        input_ids: Token IDs, shape (512,)
        prompt_len: Number of prompt tokens
        
    Returns:
        Scalar mx.array: sum of log-probs over response tokens
    """
    logits = model(input_ids[None])          # (1, 512, vocab)
    logits = logits[0, :-1, :]               # (511, vocab)
    targets = input_ids[1:]                   # (511,)

    # Log-softmax for numerical stability
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    seq_len = logits.shape[0]

    # Safe shifted mask:
    #   position i in shifted logits predicts token i+1
    #   response tokens start at position prompt_len in original
    #   → first response prediction is at shifted position prompt_len - 1
    #   → mask: (arange + 1) > prompt_len means i+1 > prompt_len → i >= prompt_len
    response_mask = (mx.arange(seq_len) + 1 > prompt_len).astype(mx.float32)
    pad_mask = (targets != config.PAD_TOKEN).astype(mx.float32)
    mask = response_mask * pad_mask

    # Gather log-probs for target tokens
    token_lp = log_probs[mx.arange(seq_len), targets]
    return (token_lp * mask).sum()


def dpo_loss_fn(policy_model, ref_model, sample: dict, beta: float) -> mx.array:
    """Single-sample DPO loss using dual-model reference.
    
    The reference model is a separate frozen copy to eliminate staleness risk.
    
    Loss = -log σ(β · ((π_c - π_r) - (ref_c - ref_r)))
    
    Args:
        policy_model: The trainable policy model (LoRA)
        ref_model: The frozen reference model (no LoRA)
        sample: dict with chosen_ids, rejected_ids, prompt_len
        beta: DPO temperature parameter
        
    Returns:
        Scalar mx.array: DPO loss for this sample
    """
    chosen_ids = sample["chosen_ids"]
    rejected_ids = sample["rejected_ids"]
    prompt_len = sample["prompt_len"]

    # Policy forward (in computation graph — gradients flow through these)
    lp_c = get_log_probs(policy_model, chosen_ids, prompt_len)
    lp_r = get_log_probs(policy_model, rejected_ids, prompt_len)

    # Reference forward (detached — no gradients)
    ref_lp_c = mx.stop_gradient(get_log_probs(ref_model, chosen_ids, prompt_len))
    ref_lp_r = mx.stop_gradient(get_log_probs(ref_model, rejected_ids, prompt_len))

    # DPO objective
    h = beta * ((lp_c - ref_lp_c) - (lp_r - ref_lp_r))
    return -nn.log_sigmoid(h)
