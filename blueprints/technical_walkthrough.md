# KLDPO Experiment — Technical Walkthrough

## Summary

Built a complete KLDPO (Kullback-Leibler Direct Preference Optimization) experiment pipeline on MLX for Apple Silicon (16GB RAM constraint).
The project trains and compares standard DPO vs KLDPO on preference data, utilizing a dynamic entropy monitor and loss-space weighting.

## Project Structure

```text
kldpo/
├── src/config.py            — All hyperparameters (single source of truth)
├── scripts/data_pipeline.py — Download HelpSteer2, build preference pairs
├── baselines/train_t4_dpo.py— Standard DPO training (T4 fallback)
├── src/train.py             — Unified DPO/KLDPO training pipeline (MLX)
├── scripts/eval_reward.py   — 2×2 comparison matrix (in-dist vs OOD)
├── scripts/plot_metrics.py  — Training curves + bar chart
└── README.md                — Project overview
```

## Key Architectural Decisions

### Dual-Model Reference

To eliminate the risk of "reference drift" (stale cache) when LoRA weights update within an epoch, the pipeline loads two completely independent copies of the model (Policy and Reference).
The reference model is strictly frozen (`model.freeze()`) to guarantee constant log-probabilities regardless of optimizer state.

### LoRA Configuration

- Restricted to specific attention projection keys: `self_attn.q_proj`, `self_attn.v_proj`
- Applies to 8 layers with Rank 8
- Proper freeze/unfreeze: `model.freeze()` then dynamically unfreezes `lora_a` and `lora_b` across discovered modules.

### Two-Phase KLDPO Weight Computation

Instead of stacking K live-graph losses which causes `O(K × seq_len)` memory spikes, the pipeline leverages a highly disciplined two-phase gradient isolation strategy:

1. **Phase 1 (Detached)**: Iterate over the micro-batch, compute the loss for each sample, `mx.eval()` the graph, and extract the pure scalar float.
2. **Phase 2 (Weights)**: Apply Z-score normalization with a protective `STD_FLOOR=0.1` and Softmax to derive KLDPO weights from the detached scalars.
3. **Phase 3 (Live Graph)**: Reconstruct the weighted DPO loss within a single computation graph (`nn.value_and_grad`), injecting the Phase 2 weights as `mx.stop_gradient` constants.

This ensures only one live gradient graph exists in memory at any given time, keeping peak memory well below the 16GB ceiling.

## Validation

- ✅ Data preparation: Validates `prompt_len`, padding, and shifted mask construction.
- ✅ Model loads with LoRA: Successfully applies LoRA over the quantized `Qwen3.5-0.8B-MLX-8bit` backbone.
- ✅ Two-Phase Loss: Resolves OOM errors by isolating and releasing graphs.
- ✅ KLDPO Stability: Softmax collapse prevented via `std_floor`.
- ✅ Optimizer step succeeds.

## How to Run

```bash
conda activate py310

# Step 1: Prepare Data
python scripts/data_pipeline.py

# Step 2: Train Standard DPO (Baseline)
python src/train.py --mode dpo --total-steps 500

# Step 3: Train KLDPO 
python src/train.py --mode kldpo --tau 0.1 --total-steps 500

# Step 4: Evaluate
python scripts/eval_reward.py

# Step 5: Plot results
python scripts/plot_metrics.py
```
