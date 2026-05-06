# KLDPO Pipeline v4 — Task Evolution

## Phase 1: Config
- [x] Create `src/config.py` with all hyperparameters + `STD_FLOOR`

## Phase 2: Data Pipeline
- [x] Create `src/data.py` with V4 `.npy` loader + validation
- [x] Modularize `scripts/data_pipeline.py` for raw data preparation

## Phase 3: Model Setup
- [x] Create `src/model.py` with dual-model loading + robust LoRA discovery
- [x] Resolve 8-bit Metal kernel VJP limitations (transitioned to bf16)

## Phase 4: Loss Functions
- [x] Create `src/loss.py` with `get_log_probs` + `dpo_loss_fn` (dual-model ref)
- [x] Isolate reference model to prevent memory leaks

## Phase 5: Training Loop
- [x] Create `src/train.py` with two-phase KLDPO, CLI, generation, checkpointing
- [x] Implement gradient penalty for robust optimization

## Phase 6: Verification
- [x] Verify imports + model loading
- [x] Run DPO 10-step smoke test
- [x] Run KLDPO 10-step smoke test
- [x] Verify ref model independence
- [x] Verify std floor behavior
- [x] Evaluate and plot metrics via `scripts/eval_reward.py` and `scripts/plot_metrics.py`
