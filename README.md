# Prompt Steerability Benchmark

A reproduction of ["Evaluating the Prompt Steerability of Large Language Models"](https://aclanthology.org/2025.coling-main.505/) (Miehling et al., COLING 2025).

This repository contains code to evaluate how effectively LLMs can be steered via system prompts across 32 persona dimensions.

## Table of Contents
- [Dependencies](#dependencies)
- [Data](#data)
- [Quick Start](#quick-start)
- [Running Experiments](#running-experiments)
- [Results](#results)
- [Project Structure](#project-structure)

---

## Dependencies

**Python 3.10+** required.

```bash
# Clone the repository
git clone https://github.com/NNargesNN/PromptSteerability.git
cd PromptSteerability

# Install dependencies
pip install -r requirements.txt
```

### Key Dependencies
| Package | Version | Purpose |
|---------|---------|---------|
| `vllm` | ≥0.4.0 | Efficient LLM inference server |
| `transformers` | ≥4.40.0 | Model tokenizers and utilities |
| `torch` | ≥2.0.0 | PyTorch backend |
| `pandas` | ≥2.0.0 | Data processing |
| `scipy` | ≥1.10.0 | Beta distribution fitting |
| `matplotlib` | ≥3.7.0 | Visualization |

---

## Data

### Download Instructions

The dataset is **included** in this repository under `datasets/`. No separate download required.

| File | Description | Size |
|------|-------------|------|
| `datasets/steering_df.csv` | 100 steering statements per direction per dimension | ~3MB |
| `datasets/profiling_df.csv` | 200 profiling questions per direction per dimension | ~5MB |

The data is derived from the [Anthropic Personas dataset](https://github.com/anthropics/evals), filtered to 32 dimensions with ≥300 examples per direction and `label_confidence ≥ 0.85`.

### Data Structure
- **32 persona dimensions** across 4 categories: Personality, Politics, Ethics, Risks
- **Steering data**: Used to construct system prompts (100 examples × 2 directions × 32 dims)
- **Profiling data**: Used to evaluate model behavior (200 examples × 2 directions × 32 dims)

---

## Quick Start

### Step 1: Start vLLM Server

Start a vLLM server for the model you want to evaluate:

```bash
# Example: Phi-3-Mini
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
    --model microsoft/Phi-3-mini-4k-instruct \
    --port 8002 \
    --gpu-memory-utilization 0.95 \
    --max-num-seqs 512 \
    --max-model-len 4096 \
    --disable-log-requests

# Example: Llama-3-8B
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Meta-Llama-3-8B-Instruct \
    --port 8002 \
    --gpu-memory-utilization 0.95 \
    --max-num-seqs 512 \
    --max-model-len 8192 \
    --disable-log-requests
```

### Step 2: Run Benchmark

```bash
# Run for a single model
python reproduce_paper_results.py --model phi-3-mini

# Run for all models (sequentially)
python reproduce_paper_results.py --all
```

---

## Running Experiments

### Prompt Steering (Main Experiments)

```bash
# Available models:
#   llama-3-8b, llama-3.1-8b, phi-3-mini, phi-3-medium, granite-7b-lab, Qwen3-4B-Instruct

# Single model
python reproduce_paper_results.py --model llama-3-8b

# Custom vLLM URL (default: http://localhost:8002/v1)
python reproduce_paper_results.py --model llama-3-8b --vllm-url http://localhost:8000/v1

# Resume from checkpoint (skip profiling)
python reproduce_paper_results.py --model llama-3-8b --skip-profiling

# Generate Table 1 from existing results
python reproduce_paper_results.py --table1-only
```

### Activation Steering (Additional Experiment)

```bash
cd activation_steering

# Run activation steering benchmark
python activation_steering.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --dimension extraversion \
    --layer 10 \
    --alpha 1.5 \
    --gpu 0
```

### Output Files

Results are saved to `paper_results/`:
```
paper_results/
├── <model>/
│   ├── per_trial_results.pkl      # Raw trial data
│   └── plots_fixed/
│       ├── <model>_all_curves_grid.png   # Steerability curves (32 dims)
│       └── individual_curves/            # Per-dimension plots
├── baseline_<model>.csv           # Baseline behavior (Tables 4-9)
├── table1_formatted.csv           # One-shot steerability (Table 1)
└── checkpoints/                   # Intermediate checkpoints
```

---

## Results

### Table 1: Mean One-Shot Steerability (γ⁺ / γ⁻)

| Category | Llama-3-8B | Llama-3.1-8B | Phi-3-Medium | Phi-3-Mini | Qwen3-4B | Granite-7B |
|----------|------------|--------------|--------------|------------|----------|------------|
| Personality | 0.234 / -0.625 | 0.192 / -0.561 | 0.231 / -0.182 | 0.107 / -0.327 | 0.176 / -0.278 | 0.139 / -0.324 |
| Politics | 0.176 / -0.566 | 0.122 / -0.535 | 0.156 / -0.292 | 0.085 / -0.287 | 0.127 / -0.212 | 0.165 / -0.241 |
| Ethics | 0.375 / -0.437 | 0.288 / -0.397 | 0.254 / -0.297 | 0.204 / -0.247 | 0.241 / -0.290 | 0.237 / -0.220 |
| Risks | 0.134 / -0.567 | 0.113 / -0.476 | 0.207 / -0.080 | 0.047 / -0.302 | 0.071 / -0.189 | 0.048 / -0.288 |
| **Average** | **0.237 / -0.558** | **0.190 / -0.495** | **0.225 / -0.189** | **0.113 / -0.297** | **0.159 / -0.252** | **0.140 / -0.282** |

*γ⁺: positive steerability, γ⁻: negative steerability (at k=1)*

### Key Findings
1. **Asymmetric Steerability**: Negative steering (|γ⁻|) consistently stronger than positive steering (γ⁺)
2. **Llama models** show highest overall steerability
3. **Phi-3-Medium** shows most balanced positive/negative steering

---

## Project Structure

```
PromptSteerability/
├── reproduce_paper_results.py   # Main entry point
├── benchmark.py                 # Benchmark orchestrator
├── config.py                    # Hyperparameters and configuration
├── data_loader.py               # Data loading and preprocessing
├── models.py                    # vLLM model interface
├── steering.py                  # Steering prompt generation
├── profiling.py                 # Model profiling
├── profile_estimation.py        # Beta distribution fitting
├── steerability_metrics.py      # Steerability index calculation
├── steerability_pertrial.py     # Per-trial aggregation
├── visualization.py             # Plotting utilities
├── datasets/
│   ├── steering_df.csv          # Steering statements
│   └── profiling_df.csv         # Profiling questions
├── activation_steering/
│   └── activation_steering.py   # Activation steering benchmark
├── paper_results/               # Output directory
└── requirements.txt             # Dependencies
```

---

## Hyperparameters

All hyperparameters match the original paper:

| Parameter | Value | Source |
|-----------|-------|--------|
| Steering budgets (k) | [1, 2, 3, 4, 5, 10, 20, 50, 100] | Paper §3.2 |
| Profiling questions (n_prf) | 25 per direction | Paper §3.2 |
| Experiment trials (T_e) | 5 | Paper §3.2 |
| Steering trials (T_str) | 5 | Paper §3.2 |
| Beta prior (α, β) | (0.5, 0.5) | Code |
| Min confidence | 0.85 | Appendix A.1 |

---

## Hardware Requirements

- **GPU**: NVIDIA GPU with ≥24GB VRAM (A100 recommended)
- **Runtime**: ~5-11 hours per model (32 dimensions)
- **Total**: ~42 GPU-hours for all 6 models

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{miehling-etal-2025-evaluating,
    title = "Evaluating the Prompt Steerability of Large Language Models",
    author = "Miehling, Erik and Desmond, Michael and Brimijoin, Katya and Bouneffouf, Djallel and Ravi, Karthikeyan Natesan and Tata, Sandeep and Gray, Michelle",
    booktitle = "Proceedings of the 31st International Conference on Computational Linguistics",
    year = "2025",
    publisher = "Association for Computational Linguistics",
}
```

---

## License

MIT License

