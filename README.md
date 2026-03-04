# 🧩 MedMerge: A Training-Free Model Merging Framework for Medical Knowledge Transfer into Vision–Language Models

Official implementation of our paper:

> [**MedMerge: A Training-Free Model Merging Framework for Medical Knowledge Transfer into Vision–Language Models**](https://ieeexplore.ieee.org/document/11382027)  
> TRPMS 2026


## 🧠 Overview

**MedMerge** is a **training-free model merging framework** designed to transfer **medical knowledge** into **vision–language models (VLMs)** efficiently.  Instead of fine-tuning large-scale models from scratch, MedMerge merges existing pre-trained models to achieve competitive performance on medical benchmarks without additional training cost.

This repository is **built upon and extends** the open-source work from:  
👉 [**VLM_Merging (Chen et al.)**](https://github.com/shiqichen17/VLM_Merging)

## 📦 Repository Structure

```
MedMerge/
│
├── merge.py                        # Core implementation of the MedMerge framework
├── merge_utils.py                  # Utility functions for model loading, parameter merging
│
├── merge_base.sh                   # Baseline merging method
├── merge_dareliner.sh              # DARELinear merging method
├── merge_dareties.sh               # DARE-TIES hybrid merging method
├── merge_ties.sh                   # TIES merging method
├── merge_ours.sh                   # Our proposed MedMerge method
│
└── README.md
```
> Each `.sh` script corresponds to a different merging approach and defines its own datasets, model checkpoints, and experimental configurations.



## ⚙️ Environment Setup

We recommend using **Python ≥ 3.9** and **PyTorch ≥ 2.0**.  

## 🚀 How to Run

All merging experiments are controlled via provided shell scripts (`.sh` files).  
Each script corresponds to a different merging strategy.

### Example command
```bash
bash merge_base.sh
```

### Available methods

| Script | Method | Description |
|---------|---------|-------------|
| `merge_base.sh` | Base | Baseline merging method |
| `merge_dareliner.sh` | DARELinear | Linear-based model merging |
| `merge_dareties.sh` | DARE-TIES | Hybrid merging method combining DARE and TIES |
| `merge_ties.sh` | TIES | Layer-wise TIES merging |
| `merge_ours.sh` | **MedMerge (Ours)** | Training-free medical model merging framework |

You can check each `.sh` script for dataset, backbone, and parameter details.



## 🧪 Evaluation

We evaluate all merged models using **[MedEvalKit](https://github.com/alibaba-damo-academy/MedEvalKit)** —  
a comprehensive benchmark toolkit for medical vision–language understanding.

We follow the official implementation and evaluation procedures provided by MedEvalKit.  
For detailed usage and dataset configuration, please refer directly to the **official documentation**.

Supported evaluation benchmarks include:
- **VQA-Rad**
- **PathVQA**
- **MMMU-Med**
- and other datasets available in MedEvalKit.


## 🧩 Workflow Summary

1. Clone this repository  
2. Install dependencies  
3. Prepare pre-trained VLM checkpoints (see list below)  
4. Run one of the merging scripts (e.g., `bash merge_ours.sh`)  
5. Evaluate results with **MedEvalKit**


## 📥 Pre-trained Model Checkpoints

You can download the base models used for merging from Hugging Face:

| Model | Size | Source |
|:------|:------:|:------|
| **LLaVA-NeXT** | 8B | [llava-hf/llama3-llava-next-8b-hf](https://huggingface.co/llava-hf/llama3-llava-next-8b-hf) |
| **MedLLaVA** | 8B | [ruslanmv/Medical-Llama3-8B](https://huggingface.co/ruslanmv/Medical-Llama3-8B) |
| **OpenBioLLM** | 8B | [aaditya/Llama3-OpenBioLLM-8B](https://huggingface.co/aaditya/Llama3-OpenBioLLM-8B/tree/main) |
| **Med42-v2** | 8B | [m42-health/Llama3-Med42-8B](https://huggingface.co/m42-health/Llama3-Med42-8B) |
| **JSL MedLlama 3 (v2.0)** | 8B | [johnsnowlabs/JSL-Med-Sft-Llama-3-8B](https://huggingface.co/johnsnowlabs/JSL-Med-Sft-Llama-3-8B) |
| **UltraMedical** | 8B | [TsinghuaC3I/Llama-3-8B-UltraMedical](https://huggingface.co/TsinghuaC3I/Llama-3-8B-UltraMedical) |
| **Aloe Alpha** | 8B | [HPAI-BSC/Llama3-Aloe-8B-Alpha](https://huggingface.co/HPAI-BSC/Llama3-Aloe-8B-Alpha) |
| **Asclepius-Llama3** | 8B | [starmpcc/Asclepius-Llama3-8B](https://huggingface.co/starmpcc/Asclepius-Llama3-8B) |
| **Bio-Medical-Llama3** | 8B | [ContactDoctor/Bio-Medical-Llama-3-8B](https://huggingface.co/ContactDoctor/Bio-Medical-Llama-3-8B) |

---



## 🙏 Acknowledgements

This repository is adapted from [**VLM_Merging**](https://github.com/shiqichen17/VLM_Merging)  
and evaluated using [**MedEvalKit**](https://github.com/alibaba-damo-academy/MedEvalKit).  
We sincerely thank the authors of both works for their open-source contributions.

---

## 📬 Contact

For questions or collaborations, please contact:  
📧 *yipanwei@whu.edu.cn*
