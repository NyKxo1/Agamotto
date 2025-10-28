# Enhancing Medical MLLMs with Dual Vision Encoders and MoE-Based Modality Projector

## Introduction
Agamotto is an efficient medical MLLM. By integrating multi-level feature fusion from dual vision encoders and a novel MoE-Projector with dynamic routing, it significantly enhances visual perception and cross-modal alignment capabilities.
<p align="center">
    <img src="Model_Arch.png" width="70%" />
</p>

## Installation
1. Clone this repository to Agamotto folder
```bash
git clone https://github.com/NyKxo1/Agamotto.git
cd Agamotto
```

2. Install Package
```Shell
conda create -n Agamotto python=3.12 -y
conda activate Agamotto
pip install --upgrade pip 
pip install -r requirements.txt
```

## Datasets
Agamotto is trained on the following biomedical multimodal dataset:
- [PubMedVision Dataset](https://huggingface.co/datasets/FreedomIntelligence/PubMedVision)

## Training
To train Agamotto, modify the training script as needed:

1. Edit the configuration in 'scripts/pretrain.sh.sh', 'scripts/finetune.sh', 'scripts/finetune_task.sh'
2. Run the training script:

```bash
sh scripts/train/train_phi.sh
```
```bash
sh scripts/train/finetune.sh
```
```bash
sh scripts/train/finetune_task.sh
```

## Evaluation
To evaluate the model on biomedical VQA tasks, use:

```bash
sh scripts/run_eval.sh
```

## Acknowledgements
We appreciate the contributions of the following projects:
- [LLaVA-Med](https://github.com/microsoft/LLaVA-Med.git)
- [PubMedVision Dataset](https://huggingface.co/datasets/FreedomIntelligence/PubMedVision)

