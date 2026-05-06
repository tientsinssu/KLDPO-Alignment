"""
Model Setup Utilities for KLDPO.

Provides dual-model loading, robust LoRA discovery, and setup utilities.
Implements a dual-model architecture (policy + frozen ref) and multi-pattern
LoRA target discovery.
"""

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.tuner.lora import LoRALinear
from mlx.utils import tree_flatten

import config


# ── LoRA target patterns (priority order) ──
LORA_PATTERNS = [
    "q_proj", "v_proj",           # standard Qwen self_attn
    "qkv_proj",                   # fused qkv (some builds)
    "in_proj_qkv", "out_proj",   # linear_attn (GatedDeltaNet)
    "query", "value",             # alternative naming
]


def discover_lora_targets(model) -> list:
    """Multi-pattern LoRA target discovery with fallback.
    
    Qwen3.5 has a hybrid architecture with self_attn (layers 3,7,11,15,19,23)
    and linear_attn/GatedDeltaNet (all other layers). We check for multiple naming
    patterns to ensure LoRA targets are found.
    
    Strategy:
      1. Check for q_proj/v_proj (standard Qwen self_attn)
      2. Check for fused qkv_proj
      3. Check for in_proj_qkv/out_proj (linear_attn)
      4. Fallback: report all available modules
    """
    found = {}
    for name, module in model.named_modules():
        for pattern in LORA_PATTERNS:
            if pattern in name:
                found.setdefault(pattern, []).append(name)

    # Prefer q_proj + v_proj if both exist
    if "q_proj" in found and "v_proj" in found:
        keys = ["self_attn.q_proj", "self_attn.v_proj"]
        count = len(found["q_proj"]) + len(found["v_proj"])
        print(f"✔ LoRA targets (q/v_proj): {count} modules across layers")
        return keys

    # Fallback: fused qkv
    if "qkv_proj" in found:
        keys = ["qkv_proj"]
        print(f"✔ LoRA targets (fused qkv): {len(found['qkv_proj'])} modules")
        return keys

    # Fallback: linear_attn projections
    if "in_proj_qkv" in found:
        keys = ["linear_attn.in_proj_qkv", "linear_attn.out_proj"]
        print(f"✔ LoRA targets (linear_attn): using in_proj_qkv + out_proj")
        return keys

    # Last resort: dump available modules for debugging
    all_names = [n for n, _ in model.named_modules() if n]
    raise RuntimeError(
        f"No LoRA targets found. Available modules:\n"
        + "\n".join(all_names[:50])
    )


def setup_policy_model(model):
    """Apply LoRA to the policy model and configure freeze/unfreeze.
    
    Returns the discovered LoRA keys for reference.
    """
    # Discover and apply LoRA
    lora_keys = discover_lora_targets(model)

    lora_config = {
        "rank": config.LORA_RANK,
        "scale": float(config.LORA_ALPHA),
        "dropout": config.LORA_DROPOUT,
        "keys": lora_keys,
    }
    linear_to_lora_layers(model, num_layers=config.LORA_LAYERS, config=lora_config)

    # Freeze everything, then unfreeze only LoRA params
    model.freeze()
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            mod.unfreeze(keys=["lora_a", "lora_b"])

    # CRITICAL: set training mode so GatedDeltaNet uses pure MLX ops (not CustomKernel)
    # Without this, backward will fail with "VJP not implemented for CustomKernel"
    model.train()

    # Print param summary
    tp = tree_flatten(model.trainable_parameters())
    trainable = sum(a.size for _, a in tp)
    all_p = tree_flatten(model.parameters())
    total = sum(a.size for _, a in all_p)
    print(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # List LoRA modules
    lora_modules = [(n, type(m).__name__) for n, m in model.named_modules()
                    if isinstance(m, LoRALinear)]
    for name, _ in lora_modules:
        print(f"    LoRA: {name}")

    return lora_keys


def load_dual_models():
    """Load policy model (trainable + LoRA) and reference model (frozen).
    
    Loads two independent model copies. Ref model is completely frozen,
    never modified, and always in eval mode. This eliminates reference drift.
    
    Returns:
        policy_model: Model with LoRA, in training mode
        ref_model: Frozen model, in eval mode  
        tokenizer: Shared tokenizer
    """
    print("=" * 60)
    print("Loading dual models...")
    print("=" * 60)

    # ── Policy model ──
    print("\n[Policy Model]")
    policy_model, tokenizer = mlx_lm.load(config.MODEL_NAME)
    lora_keys = setup_policy_model(policy_model)

    # ── Reference model ──
    print("\n[Reference Model]")
    ref_model, _ = mlx_lm.load(config.MODEL_NAME)
    ref_model.freeze()  # Freeze ALL parameters — no LoRA, no gradients
    ref_model.eval()    # Eval mode — uses fast CustomKernel path
    ref_total = sum(a.size for _, a in tree_flatten(ref_model.parameters()))
    print(f"  Frozen: {ref_total:,} params (all frozen, no LoRA)")

    # ── Memory report ──
    active = mx.get_active_memory() / 1e9
    print(f"\n  Memory after loading both models: {active:.2f} GB")
    print("=" * 60)

    return policy_model, ref_model, tokenizer
