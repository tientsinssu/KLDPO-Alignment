# DPO / KLDPO Training Pipeline — Implementation Plan (v4)

## Background

Build a DPO + KLDPO training pipeline on Apple Silicon (16GB) using MLX + mlx-lm, operating on a pre-tokenized Anthropic HH-RLHF dataset (V4 `.npy` format). Training only — no evaluation or reward models.

### v3 → v4 Changelog

| # | Issue | v3 Design | v4 Fix |
|---|---|---|---|
| 🔴1 | Ref cache staleness | Epoch-level cache with LoRA toggle | **Dual-model online ref** (separate frozen copy) |
| 🔴2 | Graph merge memory spike | `mx.stack(losses)` with live graphs | **Detach each `loss_i`** before stacking; recompute weighted loss for backward |
| 🔴3 | KLDPO std instability | `std + 1e-6` | **`mx.maximum(std, 0.1)`** lower bound |
| 🟡4 | LoRA discovery fragile | `"q_proj" in name` only | **Multi-pattern + dim fallback** |
| 🟡5 | Generation isolation incomplete | `clear_cache()` only | **`model.eval()` + `gc.collect()` + `clear_cache()`** |

### Verified Dataset & Model Properties

| Property | Value |
|---|---|
| Dataset format | `(N, 3, 512)` int32 — `[0]=chosen_ids`, `[1]=rejected_ids`, `[2][0]=prompt_len` |
| Train size | 5,000 samples |
| Test size | 1,500 samples |
| Padding token | **248044** (`<\|endoftext\|>` in Qwen3.5) |
| EOS token | 248046 |
| Model | **`mlx-community/Qwen3.5-0.8B-MLX-8bit`** (~0.8B params, 8-bit quantized) |
| Tokenizer | Qwen3.5 (vocab_size = 248,320) |
| Prompt len range | 50–128 tokens |
| Response len | ≥ 5 tokens guaranteed |

### Updated Memory Budget (Dual Model)

| Phase | Peak Memory |
|---|---|
| Policy model (8-bit) | 0.80 GB |
| Ref model (8-bit, frozen) | 0.80 GB |
| LoRA + forward + backward | ~5.4 GB |
| **Total peak** | **~6.2 GB** |

> [!TIP]
> 6.2 GB is still well within the 14 GB hard limit. The extra 0.8 GB for the frozen ref model is a worthwhile trade for correctness.

---

## Design Decisions & Trade-offs

> [!IMPORTANT]
> **Dual-Model vs. LoRA-Toggle Ref**: v4 loads two separate model copies (~1.6 GB total). This guarantees ref log-probs are always consistent regardless of LoRA/optimizer state. The alternative (LoRA toggle) saves 0.8 GB but introduces subtle staleness risks described in Issue #1. 

> [!IMPORTANT]
> **Loss Detach Strategy**: v4 detaches each micro-batch loss before stacking (for weight computation), then recomputes the final weighted loss from the live graph for backward. This means 2× forward per step but prevents O(K × seq_len) memory spikes. Given K=4 and 0.8B model size, the overhead is ~100ms/step. 

---

## Architectural Notes

> [!NOTE]
> **Warmup schedule**: Currently linear warmup over 50 steps. Should this be adjusted given the dual-model overhead slightly increasing step time?

---

## Proposed Changes

All core files reside in the `src/` directory.

---

### Phase 1: Config

#### [NEW] [config.py](file://config.py)

```python
MODEL_NAME = "mlx-community/Qwen3.5-0.8B-MLX-8bit"
MAX_SEQ_LEN = 512
PAD_TOKEN = 248044
EOS_TOKEN = 248046

# LoRA — targets discovered at runtime (see model.py)
LORA_RANK = 8
LORA_ALPHA = 16
LORA_LAYERS = 8

# Training
BETA = 0.1
LR = 5e-5
WARMUP_STEPS = 50
TOTAL_STEPS = 500
GRAD_ACCUM = 4

# KLDPO
TAU = 0.1          # default, overridable via CLI
STD_FLOOR = 0.1    # 🔴 FIX #3: minimum std for z-score normalization

# Paths
TRAIN_DATA = "train_v4.npy"
TEST_DATA = "test_v4.npy"
CKPT_DIR = "checkpoints"
LOG_DIR = "logs"

# Generation
GEN_INTERVAL = 200
GEN_NUM_PROMPTS = 10
GEN_MAX_TOKENS = 128
```

---

### Phase 2: Data Pipeline

#### [NEW] [data.py](file://data.py)

Unchanged from v3:

- **`load_v4_dataset(path)`** — `np.load(path)` → `(N, 3, 512)` int32
- **`get_sample(dataset, idx)`** → dict with `chosen_ids`, `rejected_ids`, `prompt_len`
- **`get_prompt_text(tokenizer, dataset, idx)`** — decode prompt for generation export
- **`validate_dataset(dataset)`** — assert prompt_len ≥ 50, response ≥ 5, chosen ≠ rejected

---

### Phase 3: Model Setup — Dual Model + Robust LoRA Discovery

> [!WARNING]
> **🔴 FIX #1**: v3 used a single model with LoRA toggle + per-epoch cache. This creates reference drift when LoRA weights update within an epoch. v4 loads two independent model copies.

> [!WARNING]
> **🟡 FIX #4**: v3 only checked `"q_proj" in name`. Qwen MLX variants may use fused QKV projections or renamed modules. v4 uses multi-pattern matching with fallback.

#### [NEW] [model.py](file://model.py)

##### Dual Model Loading

```python
def load_dual_models(model_name):
    """Load policy model (trainable) and reference model (frozen).
    
    Returns:
        policy_model: Model with LoRA applied
        ref_model: Frozen copy, no LoRA, no gradients
        tokenizer: Shared tokenizer
    """
    # Policy model
    policy_model, tokenizer = mlx_lm.load(model_name)
    
    # Reference model — completely separate copy
    ref_model, _ = mlx_lm.load(model_name)
    ref_model.freeze()  # Freeze ALL parameters
    
    return policy_model, ref_model, tokenizer
```

##### Robust LoRA Discovery (FIX #4)

```python
# Pattern priority: specific projections > fused patterns
LORA_PATTERNS = ["q_proj", "v_proj", "qkv_proj", "query", "value"]

def discover_lora_targets(model):
    """Multi-pattern LoRA target discovery with fallback.
    
    Strategy:
    1. Check for q_proj/v_proj (standard Qwen)
    2. Check for fused qkv_proj
    3. Check for query/value (alternative naming)
    4. Fallback: inspect nn.Linear modules by dimension
    """
    found = {}
    for name, module in model.named_modules():
        for pattern in LORA_PATTERNS:
            if pattern in name:
                found.setdefault(pattern, []).append(name)
    
    # Prefer q_proj + v_proj if both exist
    if "q_proj" in found and "v_proj" in found:
        targets = found["q_proj"] + found["v_proj"]
        print(f"LoRA targets (q/v_proj): {len(targets)} modules")
        return targets
    
    # Fallback: fused qkv
    if "qkv_proj" in found:
        targets = found["qkv_proj"]
        print(f"LoRA targets (fused qkv): {len(targets)} modules")
        return targets
    
    # Fallback: any match
    all_targets = [name for names in found.values() for name in names]
    if all_targets:
        print(f"LoRA targets (fallback): {all_targets}")
        return all_targets
    
    # Last resort: dump all module names for debugging
    all_names = [n for n, _ in model.named_modules()]
    raise RuntimeError(
        f"No LoRA targets found. Available modules:\n"
        + "\n".join(all_names[:50])
    )
```

##### Setup Pipeline

```python
def setup_models(config):
    """Full model setup: load dual models, apply LoRA, freeze/unfreeze."""
    policy_model, ref_model, tokenizer = load_dual_models(config.MODEL_NAME)
    
    # Discover and apply LoRA to policy model only
    targets = discover_lora_targets(policy_model)
    linear_to_lora_layers(
        policy_model,
        num_lora_layers=config.LORA_LAYERS,
        lora_rank=config.LORA_RANK,
        # ... lora config
    )
    
    # Freeze all, then unfreeze LoRA params
    policy_model.freeze()
    for name, param in policy_model.named_parameters():
        if "lora_a" in name or "lora_b" in name:
            param.requires_grad = True
    
    # Print param counts
    trainable = sum(p.size for _, p in policy_model.trainable_parameters())
    total = sum(p.size for _, p in policy_model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    
    return policy_model, ref_model, tokenizer
```

---

### Phase 4: Loss Functions

#### [NEW] [loss.py](file://loss.py)

##### Log-Probability with Safe Shifted Masking

Unchanged from v3 — the masking logic was verified correct:

```python
def get_log_probs(model, input_ids, prompt_len):
    """Compute sum of log-probs over response tokens ONLY."""
    logits = model(input_ids[None])          # (1, 512, vocab)
    logits = logits[0, :-1, :]               # (511, vocab)
    targets = input_ids[1:]                   # (511,)

    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    seq_len = logits.shape[0]

    # Safe shifted mask: position i predicts token i+1
    # Response tokens start at prompt_len in original → prompt_len-1 in shifted
    response_mask = (mx.arange(seq_len) + 1 > prompt_len).astype(mx.float32)
    pad_mask = (targets != PAD_TOKEN).astype(mx.float32)
    mask = response_mask * pad_mask

    token_lp = log_probs[mx.arange(seq_len), targets]
    return (token_lp * mask).sum()
```

##### DPO Loss (now uses dual-model ref)

```python
def dpo_loss_fn(policy_model, ref_model, sample, beta):
    """Single-sample DPO loss using dual-model reference.
    
    🔴 FIX #1: ref_model is a separate frozen copy.
    No LoRA toggle, no cache, no staleness risk.
    """
    chosen_ids = sample["chosen_ids"]
    rejected_ids = sample["rejected_ids"]
    prompt_len = sample["prompt_len"]
    
    # Policy forward (in computation graph)
    lp_c = get_log_probs(policy_model, chosen_ids, prompt_len)
    lp_r = get_log_probs(policy_model, rejected_ids, prompt_len)
    
    # Reference forward (detached — no gradients flow)
    ref_lp_c = mx.stop_gradient(get_log_probs(ref_model, chosen_ids, prompt_len))
    ref_lp_r = mx.stop_gradient(get_log_probs(ref_model, rejected_ids, prompt_len))
    
    h = beta * ((lp_c - ref_lp_c) - (lp_r - ref_lp_r))
    return -nn.log_sigmoid(h)
```

---

### Phase 5: Training Loop — Fixed KLDPO Architecture

> [!CAUTION]
> **🔴 FIX #2**: v3 stacked all K live-graph losses into `mx.stack(losses)` then did backward. This merges K computation graphs, causing O(K × seq_len) memory. v4 uses a two-phase approach: (1) compute + detach losses for weight calculation, (2) recompute final weighted loss for backward.

> [!CAUTION]
> **🔴 FIX #3**: v3 used `std + 1e-6` which is unstable for batch_size=4. v4 clamps std to a minimum of 0.1.

#### Architecture Diagram (v4)

```
┌──────────────────────────────────────────────────────────────┐
│                     OPTIMIZER STEP (v4)                       │
│                                                               │
│  Phase 1: Compute detached losses for KLDPO weights           │
│  ─────────────────────────────────────────────────            │
│  detached_losses = []                                         │
│  for sample in batch:                                         │
│      loss_i = dpo_loss(policy, ref, sample)                   │
│      mx.eval(loss_i)          ← evaluate + release graph      │
│      detached_losses.append(loss_i.item())  ← scalar float    │
│                                                               │
│  Phase 2: Compute KLDPO weights from detached losses          │
│  ─────────────────────────────────────────────────            │
│  L = mx.array(detached_losses)                                │
│  std = mx.maximum(L.std(), 0.1)    ← 🔴 FIX #3              │
│  z = (L - L.mean()) / std                                     │
│  weights = mx.softmax(z / tau)      ← no live graph           │
│                                                               │
│  Phase 3: Recompute weighted loss with live graph for backward │
│  ─────────────────────────────────────────────────            │
│  def step_loss(policy_model, ...):                            │
│      total = 0                                                │
│      for i, sample in enumerate(batch):                       │
│          loss_i = dpo_loss(policy, ref, sample)               │
│          total += weights[i] * loss_i    ← weights are const  │
│      return total                                             │
│                                                               │
│  loss_val, grads = nn.value_and_grad(step_loss)(...)          │
│  optimizer.update(policy_model, grads)                        │
│  mx.eval(policy_model.parameters(), optimizer.state)          │
└──────────────────────────────────────────────────────────────┘
```

#### Why Two Phases?

1. **Phase 1** computes losses and immediately evaluates + releases their computation graphs. Each graph lives only for one sample at a time → O(1 × seq_len) memory.
2. **Phase 2** computes KLDPO weights from pure scalars → no graph at all.
3. **Phase 3** builds ONE computation graph with the pre-computed weights (constants via `stop_gradient`), then does a single backward. Only 1 graph in memory at any time during backward.

**Trade-off**: 2× forward passes per step. For 0.8B model with K=4, this adds ~200ms/step, which is acceptable.

**DPO mode**: Skip Phase 1 entirely. Phase 3 uses uniform weights `1/K`.

#### Implementation

```python
def train_step(policy_model, ref_model, samples, beta, mode, tau, std_floor):
    """One optimizer step (DPO or KLDPO)."""
    K = len(samples)
    
    if mode == "kldpo":
        # ── Phase 1: detached losses for weight computation ──
        detached_losses = []
        for sample in samples:
            loss_i = dpo_loss_fn(policy_model, ref_model, sample, beta)
            mx.eval(loss_i)
            detached_losses.append(loss_i.item())
        
        # ── Phase 2: compute weights ──
        L = mx.array(detached_losses)
        std = mx.maximum(L.std(), std_floor)       # 🔴 FIX #3
        z = (L - L.mean()) / std
        w = mx.softmax(z / tau)
        weights = [mx.stop_gradient(w[i]) for i in range(K)]
    else:
        # DPO: uniform weights
        weights = [mx.array(1.0 / K)] * K
    
    # ── Phase 3: recompute with live graph + backward ──
    def step_loss_fn(model):
        total_loss = mx.array(0.0)
        for i, sample in enumerate(samples):
            loss_i = dpo_loss_fn(model, ref_model, sample, beta)
            total_loss = total_loss + weights[i] * loss_i
        return total_loss
    
    loss_and_grad_fn = nn.value_and_grad(policy_model, step_loss_fn)
    loss_val, grads = loss_and_grad_fn(policy_model)
    
    # Gradient clipping
    grads = clip_grad_norm(grads, max_norm=1.0)
    
    optimizer.update(policy_model, grads)
    mx.eval(policy_model.parameters(), optimizer.state)
    
    # Return metrics
    return loss_val.item(), weights, detached_losses
```

#### KLDPO Monitoring (per step)

```python
# After computing weights:
w_arr = mx.stack(weights) if mode == "kldpo" else None
if w_arr is not None:
    entropy = -(w_arr * mx.log(w_arr + 1e-8)).sum().item()
    max_w = mx.max(w_arr).item()
    
    # Collapse detection
    if entropy < 0.5:
        print(f"⚠️ COLLAPSE WARNING: entropy={entropy:.3f}")
    if entropy > math.log(K) - 0.01:
        print(f"ℹ️ NEAR-UNIFORM: KLDPO weights ~= 1/K")
```

---

### Phase 6: Generation Loop Isolation

> [!NOTE]
> **🟡 FIX #5**: Added `gc.collect()` between eval/cache-clear for better memory recovery.

```python
import gc

if global_step % GEN_INTERVAL == 0 and global_step > 0:
    # === ISOLATION FENCE ===
    policy_model.eval()
    gc.collect()                        # 🟡 FIX #5
    mx.metal.clear_cache()
    
    prompts = sample_test_prompts(tokenizer, test_data, GEN_NUM_PROMPTS)
    results = []
    for prompt_text in prompts:
        response = generate(policy_model, tokenizer, prompt=prompt_text,
                            max_tokens=GEN_MAX_TOKENS)
        results.append({"prompt": prompt_text, "response": response})
    
    save_generations(results, global_step)
    
    gc.collect()                        # 🟡 FIX #5
    mx.metal.clear_cache()
    policy_model.train()
    # === END ISOLATION ===
```

---

### Phase 7: Checkpoint Saving

- Directory: `checkpoints/step_{k}/`
- File: `adapters.safetensors` (LoRA weights only)
- Save every 100 steps + final step

---

## File Summary

| File | Purpose | Status |
|---|---|---|
| `config.py` | All hyperparameters + paths (+ `STD_FLOOR`) | [NEW] |
| `data.py` | V4 `.npy` loader + validation | [NEW] — unchanged from v3 |
| `model.py` | Dual model loading + robust LoRA discovery | **[NEW in v4]** |
| `loss.py` | `get_log_probs` + `dpo_loss_fn` (dual-model ref) | **[NEW in v4]** |
| `train.py` | Training loop + CLI (`--mode dpo\|kldpo --tau 0.1`) | [NEW] — restructured for v4 |

---

## Verification Plan

### Automated Tests (run during implementation)

1. **Dual model independence**: Load both models → modify policy LoRA weight → verify ref model unchanged
2. **LoRA discovery**: `discover_lora_targets()` → verify non-empty, contains expected patterns
3. **Masking test**: Construct sample with `prompt_len=60` → verify mask zeros for positions 0–59, ones for 60+
4. **Ref consistency**: Compute ref log-probs before and after an optimizer step → verify identical
5. **Single DPO step**: 4 samples → `train_step()` → finite loss, finite grads
6. **KLDPO weights**: `weights.sum() ≈ 1.0`, `entropy ∈ (0, log(K))`
7. **Std floor**: Inject identical losses → verify `std = 0.1` (floor), no NaN in weights
8. **Loss detach**: Monitor peak memory during Phase 1 vs Phase 3 — Phase 1 should not accumulate graphs

### End-to-End Validation

```bash
# Vanilla DPO — 100 steps, check loss decreasing
conda run -n py310 python train.py --mode dpo --total-steps 100

# KLDPO — verify weight entropy logged, no NaN
conda run -n py310 python train.py --mode kldpo --tau 0.1 --total-steps 100

# Full run
conda run -n py310 python train.py --mode kldpo --tau 0.1
```

- Verify `checkpoints/step_200/adapters.safetensors` exists
- Verify `generations_step_200.json` contains valid prompt/response pairs
- Verify `logs/kldpo_tau0.1_metrics.jsonl` contains entropy values
