# KLDPO-Alignment: Robust LLM Finetuning under Extreme Memory Constraints

[![MLX](https://img.shields.io/badge/MLX-Apple_Silicon-black?logo=apple)](https://github.com/ml-explore/mlx)
[![PyTorch](https://img.shields.io/badge/PyTorch-Colab_T4-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface)](https://huggingface.co/)
[![Vibe Coding](https://img.shields.io/badge/Vibe_Coding-Agentic_Workflow-000000?logo=openai)](https://github.com/)

## Motivation & Theoretical Background

### Inspiration
The integration of Optimal Transport (OT) into Large Language Model (LLM) alignment offers significant theoretical advantages over standard methods. Inspired by recent advancements (arXiv:2502.01930), this project explores structurally robust alternatives to Direct Preference Optimization (DPO).

### Mathematical Intuition
To contextualize our architectural decisions, considering the evolution of preference optimization objectives, we compare three objectives designed to solve the distributionally robust minimax problem $\min_{\theta} \max_{P \in \mathcal{P}(\rho;P^o)} \mathbb{E}_{z \sim P}[l(z;\theta)]$:

1. **Standard DPO (Baseline)**  
Optimizes the maximum likelihood estimation (MLE) loss on a static empirical distribution:

$$\mathcal{L}^{DPO}(\pi_{\theta};\mathcal{D}) = -\mathbb{E}_{(s,a^w,a^l)\sim\mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_{\theta}(a^w|s)}{\pi_{ref}(a^w|s)} - \beta \log \frac{\pi_{\theta}(a^l|s)}{\pi_{ref}(a^l|s)} \right) \right]$$

2. **Wasserstein DPO (WDPO)**  
Adds a gradient regularizer to the empirical loss to ensure robustness within a Wasserstein uncertainty set:

$$\mathcal{L}^{W}(\theta;\mathcal{D}) \approx \mathcal{L}^{DPO}(\pi_{\theta};\mathcal{D}) + \rho_{o} \left( \mathbb{E}_{z \sim \mathcal{D}} \| \nabla_{z} l(z;\theta) \|_2^2 \right)^{1/2}$$

3. **Kullback-Leibler DPO (KLDPO)**  
Achieves robustness within a KL-divergence uncertainty set by employing a worst-case re-weighting kernel $\underline{P}(i)$:

$$\mathcal{L}^{KL}(\theta;\mathcal{D}) = \sum_{i=1}^{n} \underline{P}(i) \cdot l(z_{i};\theta)$$

where the worst-case distribution is defined by the temperature parameter $\tau$:

$$\underline{P}(i) \propto \exp \left( \frac{l(z_{i};\theta) - \frac{1}{n} \sum_{j=1}^{n} l(z_{j};\theta)}{\tau} \right)$$


3. **Kullback-Leibler DPO (KLDPO)**  
Achieves robustness within a KL-divergence uncertainty set by employing a worst-case re-weighting kernel $\underline{P}(i)$:

$$\mathcal{L}^{KL}(\theta;\mathcal{D}) = \sum_{i=1}^{n} \underline{P}(i) \cdot l(z_{i};\theta)$$

where the worst-case distribution is defined by the temperature parameter $\tau$:

$$\underline{P}(i) \propto \exp \left( \frac{l(z_{i};\theta) - \frac{1}{n} \sum_{j=1}^{n} l(z_{j};\theta)}{\tau} \right)$$

### The Hardware Reality
The initial engineering objective was to deploy WDPO directly on Apple Silicon (M4, 16GB Unified Memory) utilizing the MLX framework. However, computing the dual-gradient penalty and cost matrix required by WDPO resulted in immediate and persistent Out-of-Memory (OOM) failures, even when utilizing maximum swap space and aggressive gradient accumulation. 

Faced with an intractable hardware constraint, we made a strategic engineering pivot. We implemented KLDPO, which offers comparable theoretical robustness against distribution shifts but operates entirely within the forward-pass loss formulation. By avoiding second-order gradient graph retention, KLDPO proves to be highly memory-efficient, fitting comfortably within the 16GB limit while maintaining robust mathematical foundations.

## Key Findings & Visual Proof

![Results](assets/results.png)

### Engineering Insights
1. **Robustness against Shift**: Standard DPO exhibits critical vulnerability to Out-of-Distribution (OOD) shifts, frequently leading to repetition degeneration. As illustrated in Figure 1, KLDPO resolves this instability, maintaining structured logic and coherent outputs under identical distributional shifts.
2. **Tail Risk Mitigation**: Figure 2 demonstrates that DPO suffers from an extreme low-score tail in response quality. KLDPO successfully truncates this tail risk, raising the lower bound of generation quality while preserving the capacity for high-scoring responses.
3. **Training Insight**: Counter-intuitively, Figure 3 reveals that KLDPO intentionally maintains higher training loss and variance compared to DPO. This is not a failure of convergence, but a regularization feature: it prevents the model from prematurely collapsing onto simplistic patterns, thereby reserving generalization capacity for complex, unseen scenarios.

## System Architecture & Hybrid Workflow

### Compute Strategy
To maximize development velocity under strict hardware constraints, we adopted a hybrid compute strategy. Core KLDPO algorithm development, memory profiling, and local validation are executed on an Apple M4 Mac (16GB RAM) utilizing MLX. Concurrently, standard DPO baselines and resource-intensive validation runs are offloaded to Google Colab T4 instances utilizing PyTorch, accelerating the overall execution pipeline.

### Directory Tree
```text
.
├── src/               # Core MLX implementations for KLDPO
├── baselines/         # PyTorch/T4 fallback scripts for standard DPO
├── scripts/           # Data preprocessing and metric plotting utilities
├── blueprints/        # System design and architecture documentation
└── assets/            # Visualizations and exported results
```

## Agentic Engineering

This repository was developed utilizing a rigorous Agentic Workflow (Vibe Coding). This paradigm relies on AI-driven iterative design and autonomous execution supervised by human engineering intent. Readers are encouraged to review `blueprints/implementation_plan.md` to examine the upfront system design, architectural constraints, and strategic planning capabilities that governed this project's development.

## Quick Start

```bash
# Clone the repository and navigate to the project directory
git clone https://github.com/tientsinssu/KLDPO-Alignment.git
cd KLDPO-Alignment

# Install core dependencies
pip install -r requirements.txt

# Execute local KLDPO training using MLX
python src/train.py
```
