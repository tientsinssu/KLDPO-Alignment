"""
KLDPO Training Pipeline — Training Loop.

Implements DPO and KLDPO training with dual-model reference, two-phase KLDPO
weight computation, and generation loop isolation.

Usage:
    conda run -n py310 python train.py --mode dpo --total-steps 100
    conda run -n py310 python train.py --mode kldpo --tau 0.1 --total-steps 100
    conda run -n py310 python train.py --mode kldpo --tau 0.1
"""

import argparse
import gc
import json
import math
import os
import random
import time

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

import config
from data import load_v4_dataset, get_sample, get_prompt_text, validate_dataset
from model import load_dual_models
from loss import dpo_loss_fn


# ─────────────────────────────────────────────────────────────
# Training Step
# ─────────────────────────────────────────────────────────────

def train_step(policy_model, ref_model, samples, optimizer, beta, mode, tau, std_floor):
    """One optimizer step (DPO or KLDPO).
    
    Uses a two-phase approach to avoid O(K × seq_len) memory spikes.
    
    Phase 1 (KLDPO only): Compute + detach losses for weight computation.
                          Each loss graph is evaluated and released immediately.
    Phase 2: Compute KLDPO weights from pure scalars (no live graph).
    Phase 3: Recompute weighted loss with live graph for backward.
    
    Args:
        policy_model: Trainable policy model
        ref_model: Frozen reference model
        samples: List of K sample dicts
        optimizer: MLX optimizer
        beta: DPO temperature
        mode: "dpo" or "kldpo"
        tau: KLDPO softmax temperature
        std_floor: Minimum std for z-score normalization
        
    Returns:
        loss_val: float, final loss value
        metrics: dict with monitoring stats
    """
    K = len(samples)
    metrics = {}

    if mode == "kldpo":
        # ── Phase 1: Compute detached losses for weight computation ──
        detached_losses = []
        for sample in samples:
            loss_i = dpo_loss_fn(policy_model, ref_model, sample, beta)
            mx.eval(loss_i)                        # evaluate + release graph
            detached_losses.append(loss_i.item())   # pure Python float

        # ── Phase 2: Compute KLDPO weights from scalars ──
        L = mx.array(detached_losses)
        std = mx.maximum(L.std(), std_floor)
        z = (L - L.mean()) / std
        w = mx.softmax(z / tau)
        mx.eval(w)
        weights = [mx.stop_gradient(w[i]) for i in range(K)]

        # ── KLDPO Monitoring ──
        w_arr = w
        entropy = -(w_arr * mx.log(w_arr + 1e-8)).sum().item()
        max_w = mx.max(w_arr).item()
        std_val = L.std().item()

        metrics["entropy"] = entropy
        metrics["w_max"] = max_w
        metrics["w_std"] = std_val
        metrics["sample_losses"] = detached_losses

        # Collapse detection
        max_entropy = math.log(K)
        if entropy < 0.5:
            metrics["warning"] = "COLLAPSE"
        elif entropy > max_entropy - 0.01:
            metrics["warning"] = "NEAR_UNIFORM"
    else:
        # DPO: uniform weights, skip Phase 1
        weights = [mx.array(1.0 / K)] * K

    # ── Phase 3: Recompute weighted loss with live graph for backward ──
    def step_loss_fn(model):
        total_loss = mx.array(0.0)
        for i, sample in enumerate(samples):
            loss_i = dpo_loss_fn(model, ref_model, sample, beta)
            total_loss = total_loss + weights[i] * loss_i
        return total_loss

    loss_and_grad_fn = nn.value_and_grad(policy_model, step_loss_fn)
    loss_val, grads = loss_and_grad_fn(policy_model)

    # Gradient clipping
    grads, grad_norm = optim.clip_grad_norm(grads, config.MAX_GRAD_NORM)
    metrics["grad_norm"] = grad_norm.item() if isinstance(grad_norm, mx.array) else grad_norm

    # Optimizer update
    optimizer.update(policy_model, grads)
    mx.eval(policy_model.parameters(), optimizer.state)

    metrics["loss"] = loss_val.item()
    return loss_val.item(), metrics


# ─────────────────────────────────────────────────────────────
# Generation Loop (Isolated)
# ─────────────────────────────────────────────────────────────

def run_generation(policy_model, tokenizer, test_data, step, output_dir, log_tag):
    """Generate responses for a sample of test prompts.
    
    Includes full isolation fence with model.eval() + gc.collect() + clear_cache().
    """
    import mlx_lm

    print(f"\n{'─'*40}")
    print(f"Generating at step {step}...")

    # ── ISOLATION FENCE ──
    policy_model.eval()
    gc.collect()
    mx.metal.clear_cache()

    # Sample random test prompts
    n_samples = min(config.GEN_NUM_PROMPTS, test_data.shape[0])
    indices = random.sample(range(test_data.shape[0]), n_samples)

    results = []
    for idx in indices:
        prompt_text = get_prompt_text(tokenizer, test_data, idx)
        try:
            response = mlx_lm.generate(
                policy_model, tokenizer,
                prompt=prompt_text,
                max_tokens=config.GEN_MAX_TOKENS,
            )
            results.append({"prompt": prompt_text, "response": response})
        except Exception as e:
            results.append({"prompt": prompt_text, "response": f"[ERROR: {e}]"})

    # Save
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{log_tag}_generations_step_{step}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  Saved {len(results)} generations → {out_path}")

    # ── END ISOLATION ──
    gc.collect()
    mx.metal.clear_cache()
    policy_model.train()

    print(f"{'─'*40}\n")


# ─────────────────────────────────────────────────────────────
# Checkpoint Saving
# ─────────────────────────────────────────────────────────────

def save_checkpoint(policy_model, step, log_tag):
    """Save LoRA adapter weights."""
    ckpt_dir = os.path.join(config.CKPT_DIR, f"{log_tag}_step_{step}")
    os.makedirs(ckpt_dir, exist_ok=True)

    # Extract only LoRA parameters
    lora_params = {
        name: arr for name, arr in tree_flatten(policy_model.trainable_parameters())
    }
    mx.save_safetensors(os.path.join(ckpt_dir, "adapters.safetensors"), lora_params)
    print(f"  ✔ Checkpoint saved: {ckpt_dir}/ ({len(lora_params)} tensors)")


# ─────────────────────────────────────────────────────────────
# Main Training Loop
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="DPO/KLDPO Training")
    parser.add_argument("--mode", type=str, default="kldpo", choices=["dpo", "kldpo"],
                        help="Training mode: dpo or kldpo")
    parser.add_argument("--tau", type=float, default=config.TAU,
                        help="KLDPO softmax temperature")
    parser.add_argument("--total-steps", type=int, default=config.TOTAL_STEPS,
                        help="Total optimizer steps")
    parser.add_argument("--beta", type=float, default=config.BETA,
                        help="DPO temperature parameter")
    parser.add_argument("--lr", type=float, default=config.LR,
                        help="Peak learning rate")
    parser.add_argument("--warmup-steps", type=int, default=config.WARMUP_STEPS,
                        help="Linear warmup steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # ── Seed ──
    random.seed(args.seed)
    np.random.seed(args.seed)
    mx.random.seed(args.seed)

    # ── Banner ──
    print("\n" + "=" * 60)
    print(f"  KLDPO Training Pipeline v4")
    print(f"  Mode: {args.mode.upper()}" + (f" (τ={args.tau})" if args.mode == "kldpo" else ""))
    print(f"  Steps: {args.total_steps}, LR: {args.lr}, β: {args.beta}")
    print(f"  Grad Accum: {config.GRAD_ACCUM}")
    print("=" * 60)

    # ── Load Data ──
    print("\n[Data]")
    train_data = load_v4_dataset(config.TRAIN_DATA)
    test_data = load_v4_dataset(config.TEST_DATA)
    validate_dataset(train_data)

    # ── Load Models ──
    policy_model, ref_model, tokenizer = load_dual_models()

    # ── Optimizer with Warmup ──
    effective_warmup = min(args.warmup_steps, args.total_steps)
    remaining_steps = max(args.total_steps - effective_warmup, 1)

    warmup_schedule = optim.linear_schedule(
        init=0.0, end=args.lr, steps=max(effective_warmup, 1)
    )
    constant_schedule = optim.linear_schedule(
        init=args.lr, end=args.lr, steps=remaining_steps
    )
    if effective_warmup > 0:
        lr_schedule = optim.join_schedules(
            [warmup_schedule, constant_schedule],
            [effective_warmup]
        )
    else:
        lr_schedule = constant_schedule
    optimizer = optim.AdamW(learning_rate=lr_schedule)

    # ── Logging ──
    log_tag = f"{args.mode}" + (f"_tau{args.tau}" if args.mode == "kldpo" else "")
    os.makedirs(config.LOG_DIR, exist_ok=True)
    log_path = os.path.join(config.LOG_DIR, f"{log_tag}_metrics.jsonl")
    log_file = open(log_path, "w")

    # ── Training Loop ──
    print(f"\n{'='*60}")
    print(f"Starting training...")
    print(f"{'='*60}\n")

    n_train = train_data.shape[0]
    sample_indices = list(range(n_train))
    random.shuffle(sample_indices)
    sample_ptr = 0

    total_time = 0.0

    for step in range(1, args.total_steps + 1):
        step_start = time.time()

        # ── Gather micro-batch ──
        samples = []
        for _ in range(config.GRAD_ACCUM):
            if sample_ptr >= n_train:
                random.shuffle(sample_indices)
                sample_ptr = 0
            idx = sample_indices[sample_ptr]
            samples.append(get_sample(train_data, idx))
            sample_ptr += 1

        # ── Train step ──
        loss_val, metrics = train_step(
            policy_model, ref_model, samples, optimizer,
            beta=args.beta, mode=args.mode, tau=args.tau,
            std_floor=config.STD_FLOOR,
        )

        step_time = time.time() - step_start
        total_time += step_time

        # ── NaN/Inf check ──
        if not math.isfinite(loss_val):
            print(f"\n❌ FATAL: Non-finite loss at step {step}: {loss_val}")
            print("  Stopping training.")
            break

        # ── Logging ──
        lr_val = lr_schedule(mx.array(step - 1)).item()

        log_entry = {
            "step": step,
            "loss": loss_val,
            "lr": lr_val,
            "grad_norm": metrics.get("grad_norm", 0),
            "step_time": step_time,
        }

        log_str = (
            f"Step {step:4d}/{args.total_steps} │ "
            f"loss={loss_val:7.4f} │ "
            f"lr={lr_val:.2e} │ "
            f"gnorm={metrics.get('grad_norm', 0):.3f} │ "
            f"{step_time:.1f}s"
        )

        if args.mode == "kldpo":
            log_entry.update({
                "entropy": metrics.get("entropy", 0),
                "w_max": metrics.get("w_max", 0),
                "w_std": metrics.get("w_std", 0),
            })
            log_str += (
                f" │ ent={metrics.get('entropy', 0):.3f}"
                f" │ w_max={metrics.get('w_max', 0):.3f}"
            )
            if "warning" in metrics:
                log_str += f" │ ⚠️ {metrics['warning']}"

        print(log_str)
        log_file.write(json.dumps(log_entry) + "\n")
        log_file.flush()

        # ── Checkpoint ──
        if step % config.CKPT_INTERVAL == 0:
            save_checkpoint(policy_model, step, log_tag)

        # ── Generation ──
        if step % config.GEN_INTERVAL == 0:
            run_generation(policy_model, tokenizer, test_data, step, config.LOG_DIR, log_tag)

    # ── Final checkpoint ──
    save_checkpoint(policy_model, args.total_steps, log_tag)

    # ── Summary ──
    log_file.close()
    avg_time = total_time / min(step, args.total_steps) if step > 0 else 0
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"  Total steps: {min(step, args.total_steps)}")
    print(f"  Total time: {total_time:.1f}s ({avg_time:.1f}s/step)")
    print(f"  Final loss: {loss_val:.4f}")
    print(f"  Log: {log_path}")
    print(f"  Checkpoints: {config.CKPT_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
