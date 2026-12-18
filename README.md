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

- **[2026.12]** 🚀 AWAM-0 is open source. Stage 1 training, inference, and evaluation code is available for BiCoord and RoboDojo.
- **[2026.11]** 📄 [AWAM-0 is available on arXiv](https://arxiv.org/abs/2611.39553).

## 💡 Overview

**AWAM** connects agentic reasoning with predictive world–action modeling for robotic manipulation. Reasoning proposes structured intents; world prediction assesses their physical consequences and returns evidence for revising decisions.

- **🧠 Dual-Brain Closed Loop:** the Agentic Reasoning Brain plans using goals, observations, and retrieved experience. The World–Action Brain conditions future-state and action prediction on those intents, feeding physical evidence back into reasoning.
- **🔄 Multi-Intent Training, Adaptive Inference:** train with candidate intents evaluated from the same simulator state; execute a single intent by default at inference and re-deliberate when feedback calls for it.
- **🦾 Hierarchical Manipulation Experience:** Task–Skill–Primitive annotations connect demonstrations, experience memory, and primitive-conditioned supervision for long tasks and recovery.


## 📊 Main Results

<img src="assets/figs/table-1.png" width="95%" alt="AWAM-0 results, Table 1">
<img src="assets/figs/table-2.png" width="95%" alt="AWAM-0 results, Table 2">


## 🤗 Released Models & Dataset

See [Hugging Face](https://huggingface.co/OpenSpaceLab/AWAM-0) for model & dataset assets. The repository includes Planner Memory for both benchmarks. Obtain the matching Primitive data, normalization statistics and simulator assets separately.

## 🚀 Quick Start

### 1. Installation & Downloads

Run from the repository root.

```bash
bash scripts/setup/install_environment.sh source
conda activate awam
cp train_awam/configs/planner/api.example.yaml api.yaml
```

Set up the bundled [BiCoord-Bench](./third_party/BiCoord-Bench) or the [pinned RoboDojo simulator](third_party/RoboDojo.UPSTREAM). The API example reads `OPENAI_API_KEY` from the environment. RoboDojo uses a separate Isaac environment. After installing its assets, run `python scripts/setup/prepare_robodojo_official.py` once.

### 2. Training

**Stage 1 · Supervised training.** Jointly train WAM and the Physical Head on Primitive demonstrations.

Set the dataset and model asset paths in the training YAML before running either command.

```bash
# BiCoord
python -m train_wam.train \
  --config train_wam/configs/sft_primitive_bicoord.yaml \
  --output-dir outputs/bicoord_sft

# RoboDojo
python -m train_wam.train \
  --config train_wam/configs/sft_primitive_robodojo.yaml \
  --output-dir outputs/robodojo_sft
```

**Stage 2 · Online RL.** Collect simulator rollouts for FPO++ action policy updates and Physical Head supervision. Coming soon.

### 3. Inference & Evaluation

**Stage 1 · Memory-guided inference.** Plan Primitive-level intents with read-only Memory and generate robot actions with WAM.

```bash
# BiCoord: evaluate a screened test case
python -m awam.cli.evaluate_stage1 bicoord \
  --checkpoint "$WAM_CHECKPOINT" --deployment-config "$DEPLOYMENT_CONFIG" \
  --stats "$NORMALIZATION" --condition-catalog "$CONDITION_CATALOG" \
  --assets-root "$BICOORD_ASSETS" --official-test-case "$SCREENED_CASE" \
  --output outputs/bicoord_eval

# RoboDojo: evaluate one official episode per task
python -m awam.cli.evaluate_stage1 robodojo \
  --checkpoint "$WAM_CHECKPOINT" --deployment-config "$DEPLOYMENT_CONFIG" \
  --output outputs/robodojo_eval
```

**Stage 2 · Physical feedback, replanning, and online Memory updates.** Replan using physical feedback and update Task Specific Memory online from execution observations. Coming soon.

## 🙏 Acknowledgements

Thanks to the authors of the Faster-WAM, BiCoord-Bench, RoboTwin and RoboDojo.
