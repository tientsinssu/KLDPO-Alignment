"""
Phase 5: Plot Metrics
Reads training logs (JSONL) and generates a smoothed loss curve comparing DPO and KLDPO.
"""
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set a professional seaborn style for publication-quality plots
sns.set_theme(style="whitegrid", palette="muted")

def load_metrics_to_df(filepath, model_name):
    """
    Parses a JSONL file and extracts 'step' and 'loss' into a Pandas DataFrame.
    """
    if not os.path.exists(filepath):
        print(f"⚠️ Warning: File '{filepath}' not found.")
        return pd.DataFrame()

    records = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    data = json.loads(line)
                    records.append({
                        "Step": data.get("step"),
                        "Loss": data.get("loss")
                    })
                except json.JSONDecodeError:
                    continue

    df = pd.DataFrame(records)
    df["Model"] = model_name
    return df

def main():
    # Define file paths
    DPO_FILE = "../logs/dpo_metrics.jsonl"
    KLDPO_FILE = "../logs/kldpo_tau0.5_metrics.jsonl"

    # Load data
    df_dpo = load_metrics_to_df(DPO_FILE, "Standard DPO")
    df_kldpo = load_metrics_to_df(KLDPO_FILE, "KLDPO (tau=0.5)")

    # Combine into a single dataframe for easy plotting
    if df_dpo.empty and df_kldpo.empty:
        print("❌ Cannot generate plot: No metrics files found.")
        return

    df_all = pd.concat([df_dpo, df_kldpo], ignore_index=True)

    # Define smoothing window
    SMOOTHING_WINDOW = 10

    # Create the figure
    plt.figure(figsize=(12, 6))

    # Define colors for consistency
    colors = {"Standard DPO": "#3498db", "KLDPO (tau=0.5)": "#e67e22"}

    for model_name in ["Standard DPO", "KLDPO (tau=0.5)"]:
        subset = df_all[df_all["Model"] == model_name].copy()
        if subset.empty:
            continue

        # Calculate moving average for the smoothed curve
        subset["Smoothed_Loss"] = subset["Loss"].rolling(window=SMOOTHING_WINDOW, min_periods=1).mean()

        # Plot 1: Raw noisy loss (Light, high transparency)
        plt.plot(subset["Step"], subset["Loss"],
                 color=colors[model_name], alpha=0.2, linewidth=1.5, label='_nolegend_')

        # Plot 2: Smoothed trendline (Bold, opaque)
        plt.plot(subset["Step"], subset["Smoothed_Loss"],
                 color=colors[model_name], alpha=1.0, linewidth=2.5, label=model_name)

    # Format the plot aesthetics
    plt.title("Training Dynamics: Standard DPO vs KLDPO", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Training Steps", fontsize=12, fontweight='bold')
    plt.ylabel("Training Loss", fontsize=12, fontweight='bold')

    # Set axis limits to focus on the relevant convergence area
    plt.xlim(0, max(df_all["Step"]))

    # Add a custom legend
    plt.legend(title="Algorithm", loc="upper right", frameon=True, shadow=True)

    # Save the figure
    output_path = "training_loss_curve.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"✅ Plot generated successfully! Saved as '{output_path}'")

if __name__ == "__main__":
    main()
