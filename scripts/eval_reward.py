"""
Phase 5: Reward Model Evaluation
Uses the OpenAssistant DeBERTa reward model to evaluate the generated responses.
This script is framework-agnostic and runs on CUDA, MPS, or CPU.
"""
import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from tqdm.auto import tqdm

# --- Configuration ---
REWARD_MODEL_NAME = "OpenAssistant/reward-model-deberta-v3-large-v2"

# Determine the best device available (CUDA for Colab, MPS for Mac, CPU as fallback)
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

def get_reward_score(prompt, response, model, tokenizer):
    """Calculates the reward score for a single prompt-response pair."""
    text = f"<|prompter|>{prompt}<|endoftext|><|assistant|>{response}<|endoftext|>"
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(DEVICE)
    with torch.no_grad():
        outputs = model(**inputs)
        score = outputs.logits[0][0].item()
    return score

def main():
    parser = argparse.ArgumentParser(description="Evaluate Generations with Reward Model")
    parser.add_argument("--input_file", type=str, required=True, help="Path to generations JSON file")
    parser.add_argument("--model_label", type=str, required=True, help="Label for the model (e.g., 'KLDPO (tau=0.5)')")
    args = parser.parse_args()

    file_path = args.input_file
    model_label = args.model_label

    if not os.path.exists(file_path):
        print(f"⚠️ Error: File '{file_path}' not found.")
        return

    print(f"Loading Reward Model ({REWARD_MODEL_NAME}) on {DEVICE}...")
    tokenizer = AutoTokenizer.from_pretrained(REWARD_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(REWARD_MODEL_NAME).to(DEVICE)
    model.eval()

    print(f"\nEvaluating {model_label}...")
    results_data = []

    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    for item in tqdm(data):
        prompt = item.get("prompt", "")
        response = item.get("response", "")

        score = get_reward_score(prompt, response, model, tokenizer)
        results_data.append({
            "Score": score,
            "Length": len(response)
        })

    if results_data:
        df = pd.DataFrame(results_data)
        scores = df['Score'].values

        mean_score = np.mean(scores)
        std_score = np.std(scores)
        avg_length = np.mean(df['Length'])

        # Core metric: Bottom 10% (Tail Risk)
        k = max(1, int(len(scores) * 0.10))
        bottom_10_mean = np.mean(np.sort(scores)[:k])

        print("\n" + "="*40)
        print(f"🏆 {model_label} Absolute Performance Report")
        print("="*40)
        print(f"  ▶ Mean Reward:    {mean_score:.4f}")
        print(f"  ▶ Std Dev:        {std_score:.4f}")
        print(f"  ▶ Tail Risk(10%): {bottom_10_mean:.4f}  <-- Core defense metric for KLDPO")
        print(f"  ▶ Avg Length:     {avg_length:.1f} chars")

        # Plot distribution
        sns.set_theme(style="whitegrid", palette="muted")
        plt.figure(figsize=(8, 5))
        sns.histplot(data=df, x="Score", kde=True, color="royalblue", bins=30)
        plt.title(f"Reward Score Distribution: {model_label} (OOD Testing)")
        plt.xlabel("DeBERTa Reward Score (Higher is safer/better)")
        plt.ylabel("Count")
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        
        plot_name = f"{model_label.replace(' ', '_').replace('=', '')}_distribution.png"
        plt.savefig(plot_name, dpi=300)
        print(f"\n✅ Distribution plot saved as {plot_name}")

if __name__ == "__main__":
    main()
