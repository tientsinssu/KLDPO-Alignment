"""
Data Loading Utilities for KLDPO.

Provides utilities for loading the V4 .npy dataset and performing validation checks.

Dataset format: (N, 3, 512) int32
  - [0] = chosen_ids
  - [1] = rejected_ids
  - [2][0] = prompt_len
"""

import numpy as np
import mlx.core as mx

import config


def load_v4_dataset(path: str) -> np.ndarray:
    """Load a V4 .npy dataset file.
    
    Returns:
        np.ndarray of shape (N, 3, 512) with dtype int32
    """
    data = np.load(path)
    assert data.ndim == 3 and data.shape[1] == 3 and data.shape[2] == 512, \
        f"Expected (N, 3, 512), got {data.shape}"
    assert data.dtype == np.int32, f"Expected int32, got {data.dtype}"
    print(f"Loaded {path}: {data.shape[0]} samples")
    return data


def get_sample(dataset: np.ndarray, idx: int) -> dict:
    """Extract a single sample as MLX arrays.
    
    Returns:
        dict with:
          - chosen_ids: mx.array (512,) int32
          - rejected_ids: mx.array (512,) int32
          - prompt_len: int
    """
    sample = dataset[idx]
    return {
        "chosen_ids": mx.array(sample[0]),
        "rejected_ids": mx.array(sample[1]),
        "prompt_len": int(sample[2][0]),
    }


def get_prompt_text(tokenizer, dataset: np.ndarray, idx: int) -> str:
    """Decode the prompt portion of a sample for generation export."""
    sample = dataset[idx]
    prompt_len = int(sample[2][0])
    prompt_ids = sample[0][:prompt_len].tolist()
    return tokenizer.decode(prompt_ids)


def validate_dataset(dataset: np.ndarray) -> None:
    """Run integrity checks on the entire dataset.
    
    Checks:
      - prompt_len ≥ 50
      - response tokens ≥ 5
      - chosen ≠ rejected
    """
    n_samples = dataset.shape[0]
    issues = []

    for i in range(n_samples):
        prompt_len = int(dataset[i, 2, 0])

        if prompt_len < 50:
            issues.append(f"Sample {i}: prompt_len={prompt_len} < 50")

        # Count response tokens (non-padding after prompt)
        chosen_resp = np.sum(dataset[i, 0, prompt_len:] != config.PAD_TOKEN)
        rejected_resp = np.sum(dataset[i, 1, prompt_len:] != config.PAD_TOKEN)
        if chosen_resp < 5:
            issues.append(f"Sample {i}: chosen response only {chosen_resp} tokens")
        if rejected_resp < 5:
            issues.append(f"Sample {i}: rejected response only {rejected_resp} tokens")

        # Check chosen ≠ rejected
        if np.array_equal(dataset[i, 0], dataset[i, 1]):
            issues.append(f"Sample {i}: chosen == rejected")

    if issues:
        for issue in issues[:20]:
            print(f"  ⚠️ {issue}")
        raise ValueError(f"Dataset validation failed with {len(issues)} issues")

    print(f"✔ Dataset validated: {n_samples} samples, all checks passed")
