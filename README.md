<div align="center">

# AWAM-0: Agentic World Action Model for Embodied Intelligence


<p>
  <a href="https://arxiv.org/abs/2611.39553"><img src="https://img.shields.io/badge/arXiv-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/OpenSpaceLab/AWAM-0"><img src="https://img.shields.io/badge/HuggingFace-F59E0B?style=for-the-badge&logo=huggingface&logoColor=white" alt="HuggingFace"></a>
  <a href="https://ruiqi-song.github.io/AWAM/"><img src="https://img.shields.io/badge/Project_Page-6801CA?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
</p>

<p>
  <em>A dual-brain architecture that couples <strong>agentic reasoning, world prediction, and action generation</strong> through structured intents and physical feedback.</em>
</p>

<img src="assets/figs/awam.png" width="95%" alt="AWAM Framework Overview">

<img src="assets/figs/framework.png" width="95%" alt="AWAM Framework Overview">

</div>

## 🔥 News

- **[2026.11]** 📄 [AWAM-0 is available on arXiv](https://arxiv.org/abs/2611.39553).
<!-- - **[2026.11]** 🚀 Code, Explore demonstrations on the [project page](https://ruiqi-song.github.io/AWAM/), and access the [model](https://huggingface.co/OpenSpaceLab/AWAM-0) and [dataset](https://huggingface.co/datasets/OpenSpaceLab/AWAM-0) repositories on Hugging Face. -->

## 💡 Overview

**AWAM** connects agentic reasoning with predictive world–action modeling for robotic manipulation. Reasoning proposes structured intents; world prediction assesses their physical consequences and returns evidence for revising decisions.

- **🧠 Dual-Brain Closed Loop:** the Agentic Reasoning Brain plans using goals, observations, and retrieved experience. The World–Action Brain conditions future-state and action prediction on those intents, feeding physical evidence back into reasoning.
- **🔄 Multi-Intent Training, Adaptive Inference:** train with candidate intents evaluated from the same simulator state; execute a single intent by default at inference and re-deliberate when feedback calls for it.
- **🦾 Hierarchical Manipulation Experience:** Task–Skill–Primitive annotations connect demonstrations, experience memory, and primitive-conditioned supervision for long tasks and recovery.


## 📊 Main Results
<img src="assets/figs/table-1.png" width="95%" alt="AWAM Framework Overview">
<img src="assets/figs/table-2.png" width="95%" alt="AWAM Framework Overview">


## 🤗 Released Models & Dataset

Model weights and hierarchical manipulation data are hosted on Hugging Face.

## 🚀 Quick Start

### 1. Installation & Downloads

### 2. Training

### 3. Inference & Evaluation

## 🙏 Acknowledgements

## 📝 Citation

If you find **AWAM** useful in your research, please consider citing:

```bibtex
@misc{song2026awam0,
  title         = {AWAM-0: Agentic World Action Model for Embodied Intelligence},
  author        = {Ruiqi Song and Baiyong Ding and Shimin Shu and Chenming Zhang and Ruilin Wang and Dujun Nie and Yuanhui Huang and Lei Fan and Yuchen Li and Wenzhao Zheng and Yuhang He and Chen Lv and Hangbin Wu and Long Chen},
  year          = {2026},
  eprint        = {2611.39553},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.39553}
}
```

