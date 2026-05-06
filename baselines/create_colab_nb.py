"""
Colab Notebook Generator for DPO Training.

Generates a Jupyter Notebook (`colab_dpo_t4.ipynb`) designed to run on Google Colab (NVIDIA T4).
"""
import json

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# DPO Training on Google Colab (NVIDIA T4)\n",
            "\n",
            "**⚠️ 核心差异说明**：\n",
            "由于你本地使用的 `mlx` 框架是 Apple Silicon (M1/M2/M3/M4) 专属的，**无法在 Colab 的 NVIDIA GPU 上运行**。因此，本 Notebook 使用了业界标准的 **PyTorch + HuggingFace TRL** 库来100%复刻你的 DPO 训练配置。\n",
            "\n",
            "**准备工作**：\n",
            "请先将你本地的 `train_v4.npy` 和 `test_v4.npy` 上传到 Colab 的左侧文件列表中。"
        ]
    },
    {
        "cell_type": "code",
        "metadata": {},
        "source": [
            "# 1. 安装必要的依赖库\n",
            "!pip install -q torch transformers peft trl accelerate datasets"
        ],
        "execution_count": None,
        "outputs": []
    },
    {
        "cell_type": "code",
        "metadata": {},
        "source": [
            "import os\n",
            "import torch\n",
            "import numpy as np\n",
            "from datasets import Dataset\n",
            "from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments\n",
            "from peft import LoraConfig, get_peft_model\n",
            "from trl import DPOTrainer"
        ],
        "execution_count": None,
        "outputs": []
    },
    {
        "cell_type": "code",
        "metadata": {},
        "source": [
            "# 2. 超参数配置 (严格对齐你的 config.py)\n",
            "MODEL_NAME = \"Qwen/Qwen1.5-0.5B\"  # 请替换为你实际使用的HF模型路径\n",
            "LORA_RANK = 8\n",
            "LORA_ALPHA = 16\n",
            "LORA_TARGETS = [\"q_proj\", \"v_proj\"]\n",
            "\n",
            "BETA = 0.1\n",
            "LR = 5e-5\n",
            "WARMUP_STEPS = 50\n",
            "TOTAL_STEPS = 200\n",
            "GRAD_ACCUM = 4\n",
            "BATCH_SIZE = 1  # BATCH_SIZE * GRAD_ACCUM = 4 (与本地完全一致)"
        ],
        "execution_count": None,
        "outputs": []
    },
    {
        "cell_type": "code",
        "metadata": {},
        "source": [
            "# 3. 加载模型和 Tokenizer\n",
            "tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)\n",
            "if tokenizer.pad_token is None:\n",
            "    tokenizer.pad_token = tokenizer.eos_token\n",
            "\n",
            "# TRL 的 DPOTrainer 会自动帮我们处理 Reference Model (自动创建 Frozen 副本)\n",
            "policy_model = AutoModelForCausalLM.from_pretrained(\n",
            "    MODEL_NAME,\n",
            "    load_in_8bit=True, # 模拟你本地的 8bit 量化 (如果报错请改为 torch_dtype=torch.float16)\n",
            "    device_map=\"auto\"\n",
            ")\n",
            "\n",
            "# 配置 LoRA\n",
            "peft_config = LoraConfig(\n",
            "    r=LORA_RANK,\n",
            "    lora_alpha=LORA_ALPHA,\n",
            "    target_modules=LORA_TARGETS,\n",
            "    lora_dropout=0.0,\n",
            "    bias=\"none\",\n",
            "    task_type=\"CAUSAL_LM\"\n",
            ")"
        ],
        "execution_count": None,
        "outputs": []
    },
    {
        "cell_type": "code",
        "metadata": {},
        "source": [
            "# 4. 数据格式转换 (从 MLX 的 .npy 转换为 TRL 需要的 Dataset)\n",
            "def load_npy_to_hf_dataset(npy_path):\n",
            "    if not os.path.exists(npy_path):\n",
            "        raise FileNotFoundError(f\"Please upload {npy_path} to Colab first!\")\n",
            "        \n",
            "    data = np.load(npy_path)\n",
            "    dataset_dict = {\"prompt\": [], \"chosen\": [], \"rejected\": []}\n",
            "    \n",
            "    pad_token = 248044 # 你 config.py 中的 PAD_TOKEN\n",
            "    \n",
            "    for i in range(len(data)):\n",
            "        chosen_ids = data[i][0]\n",
            "        rejected_ids = data[i][1]\n",
            "        prompt_len = data[i][2][0]\n",
            "        \n",
            "        # 去除 Padding\n",
            "        chosen_ids = chosen_ids[chosen_ids != pad_token]\n",
            "        rejected_ids = rejected_ids[rejected_ids != pad_token]\n",
            "        \n",
            "        # 截取 Prompt 和 Response\n",
            "        prompt_ids = chosen_ids[:prompt_len]\n",
            "        chosen_response = chosen_ids[prompt_len:]\n",
            "        rejected_response = rejected_ids[prompt_len:]\n",
            "        \n",
            "        dataset_dict[\"prompt\"].append(tokenizer.decode(prompt_ids, skip_special_tokens=True))\n",
            "        dataset_dict[\"chosen\"].append(tokenizer.decode(chosen_response, skip_special_tokens=True))\n",
            "        dataset_dict[\"rejected\"].append(tokenizer.decode(rejected_response, skip_special_tokens=True))\n",
            "        \n",
            "    return Dataset.from_dict(dataset_dict)\n",
            "\n",
            "print(\"Converting datasets...\")\n",
            "train_dataset = load_npy_to_hf_dataset(\"train_v4.npy\")\n",
            "print(f\"Train dataset ready: {len(train_dataset)} samples\")"
        ],
        "execution_count": None,
        "outputs": []
    },
    {
        "cell_type": "code",
        "metadata": {},
        "source": [
            "# 5. 配置并启动 DPO 训练\n",
            "training_args = TrainingArguments(\n",
            "    output_dir=\"./dpo_results\",\n",
            "    max_steps=TOTAL_STEPS,             # 跑 200 步\n",
            "    per_device_train_batch_size=BATCH_SIZE,\n",
            "    gradient_accumulation_steps=GRAD_ACCUM,\n",
            "    learning_rate=LR,\n",
            "    warmup_steps=WARMUP_STEPS,\n",
            "    logging_steps=10,\n",
            "    save_steps=100,\n",
            "    lr_scheduler_type=\"constant_with_warmup\",\n",
            "    optim=\"adamw_torch\",\n",
            "    fp16=True,                         # T4 推荐使用 FP16 混合精度加速\n",
            ")\n",
            "\n",
            "dpo_trainer = DPOTrainer(\n",
            "    model=policy_model,\n",
            "    ref_model=None, # TRL 会自动克隆 model 作为冻结的 ref_model\n",
            "    args=training_args,\n",
            "    beta=BETA,\n",
            "    train_dataset=train_dataset,\n",
            "    tokenizer=tokenizer,\n",
            "    peft_config=peft_config,\n",
            "    max_prompt_length=512,\n",
            "    max_length=1024,\n",
            ")\n",
            "\n",
            "print(\"Starting DPO Training on T4...\")\n",
            "dpo_trainer.train()"
        ],
        "execution_count": None,
        "outputs": []
    }
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"}
    },
    "cells": cells
}

with open("colab_dpo_t4.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2, ensure_ascii=False)
