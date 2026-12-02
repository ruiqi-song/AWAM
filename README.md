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




### BiCoord

**SR**, **SSR**, and **TL** are reported separately for every method. A dash is retained wherever the paper does not report a trajectory length.

<table>
<thead>
<tr><th rowspan="2" align="left">Task</th><th colspan="3" align="center">OpenVLA-OFT</th><th colspan="3" align="center">π₀</th><th colspan="3" align="center">FastWAM</th><th colspan="3" align="center">Harness+WAM</th><th colspan="3" align="center">AWAM</th><th colspan="3" align="center">AWAM-Pro</th></tr>
<tr><th align="center">SR </th><th align="center">SSR </th><th align="center">TL </th><th align="center">SR </th><th align="center">SSR </th><th align="center">TL </th><th align="center">SR </th><th align="center">SSR </th><th align="center">TL </th><th align="center">SR </th><th align="center">SSR </th><th align="center">TL </th><th align="center">SR </th><th align="center">SSR </th><th align="center">TL </th><th align="center">SR </th><th align="center">SSR </th><th align="center">TL </th></tr>
</thead>
<tbody>
<tr><td align="left">Balance Roller</td><td align="center">49.0</td><td align="center">74.5</td><td align="center">137</td><td align="center">68.0</td><td align="center">81.5</td><td align="center">151</td><td align="center">45.0</td><td align="center">72.5</td><td align="center">127</td><td align="center">72.0</td><td align="center">85.0</td><td align="center">210</td><td align="center"><strong>78.0</strong></td><td align="center"><strong>89.0</strong></td><td align="center"><strong>140</strong></td><td align="center"><strong>98.0</strong></td><td align="center"><strong>99.0</strong></td><td align="center"><strong>131</strong></td></tr>
<tr><td align="left">Build Bridge</td><td align="center">2.0</td><td align="center">2.0</td><td align="center">312</td><td align="center">44.0</td><td align="center">47.2</td><td align="center">289</td><td align="center">60.0</td><td align="center">62.0</td><td align="center">362</td><td align="center">25.0</td><td align="center">32.5</td><td align="center">432</td><td align="center"><strong>55.0</strong></td><td align="center"><strong>65.0</strong></td><td align="center"><strong>336</strong></td><td align="center"><strong>78.0</strong></td><td align="center"><strong>78.0</strong></td><td align="center"><strong>269</strong></td></tr>
<tr><td align="left">Build Tower With Blocks</td><td align="center">0.0</td><td align="center">0.0</td><td align="center">–</td><td align="center">2.0</td><td align="center">5.0</td><td align="center">650</td><td align="center">21.0</td><td align="center">25.5</td><td align="center">558</td><td align="center">22.0</td><td align="center">32.5</td><td align="center">718</td><td align="center"><strong>8.0</strong></td><td align="center"><strong>21.0</strong></td><td align="center"><strong>700</strong></td><td align="center"><strong>58.0</strong></td><td align="center"><strong>68.0</strong></td><td align="center"><strong>430</strong></td></tr>
<tr><td align="left">Clean Table</td><td align="center">2.0</td><td align="center">25.0</td><td align="center">612</td><td align="center">6.0</td><td align="center">46.2</td><td align="center">658</td><td align="center">11.0</td><td align="center">49.2</td><td align="center">775</td><td align="center">5.0</td><td align="center">45.0</td><td align="center">915</td><td align="center"><strong>18.0</strong></td><td align="center"><strong>56.8</strong></td><td align="center"><strong>756</strong></td><td align="center"><strong>82.0</strong></td><td align="center"><strong>94.5</strong></td><td align="center"><strong>595</strong></td></tr>
<tr><td align="left">Collect Pens</td><td align="center">5.0</td><td align="center">46.2</td><td align="center">795</td><td align="center">47.0</td><td align="center">81.8</td><td align="center">457</td><td align="center">13.0</td><td align="center">59.8</td><td align="center">513</td><td align="center">5.0</td><td align="center">27.5</td><td align="center">653</td><td align="center"><strong>60.0</strong></td><td align="center"><strong>86.0</strong></td><td align="center"><strong>560</strong></td><td align="center"><strong>82.0</strong></td><td align="center"><strong>95.0</strong></td><td align="center"><strong>572</strong></td></tr>
<tr><td align="left">Cook</td><td align="center">10.0</td><td align="center">25.0</td><td align="center">442</td><td align="center">14.0</td><td align="center">29.5</td><td align="center">504</td><td align="center">16.0</td><td align="center">30.0</td><td align="center">566</td><td align="center">10.0</td><td align="center">50.0</td><td align="center">614</td><td align="center"><strong>28.0</strong></td><td align="center"><strong>42.0</strong></td><td align="center"><strong>420</strong></td><td align="center"><strong>42.0</strong></td><td align="center"><strong>76.5</strong></td><td align="center"><strong>471</strong></td></tr>
<tr><td align="left">Divide Block Tower</td><td align="center">0.0</td><td align="center">11.1</td><td align="center">–</td><td align="center">0.0</td><td align="center">10.8</td><td align="center">–</td><td align="center">1.0</td><td align="center">16.4</td><td align="center">524</td><td align="center">7.0</td><td align="center">17.5</td><td align="center">826</td><td align="center"><strong>8.0</strong></td><td align="center"><strong>27.0</strong></td><td align="center"><strong>588</strong></td><td align="center"><strong>14.0</strong></td><td align="center"><strong>33.8</strong></td><td align="center"><strong>364</strong></td></tr>
<tr><td align="left">Exchange Mics</td><td align="center">66.0</td><td align="center">67.5</td><td align="center">418</td><td align="center">52.0</td><td align="center">59.5</td><td align="center">446</td><td align="center">48.0</td><td align="center">48.5</td><td align="center">486</td><td align="center">15.0</td><td align="center">30.0</td><td align="center">784</td><td align="center"><strong>63.0</strong></td><td align="center"><strong>69.0</strong></td><td align="center"><strong>532</strong></td><td align="center"><strong>70.0</strong></td><td align="center"><strong>77.0</strong></td><td align="center"><strong>500</strong></td></tr>
<tr><td align="left">Exchange Pots</td><td align="center">53.0</td><td align="center">56.0</td><td align="center">442</td><td align="center">52.0</td><td align="center">60.5</td><td align="center">476</td><td align="center">40.0</td><td align="center">45.0</td><td align="center">537</td><td align="center">31.0</td><td align="center">37.2</td><td align="center">826</td><td align="center"><strong>62.0</strong></td><td align="center"><strong>67.0</strong></td><td align="center"><strong>532</strong></td><td align="center"><strong>26.0</strong></td><td align="center"><strong>31.0</strong></td><td align="center"><strong>472</strong></td></tr>
<tr><td align="left">Extract Bottom Block To Top</td><td align="center">53.0</td><td align="center">55.5</td><td align="center">177</td><td align="center">40.0</td><td align="center">43.5</td><td align="center">208</td><td align="center">16.0</td><td align="center">18.0</td><td align="center">194</td><td align="center">12.0</td><td align="center">14.5</td><td align="center">592</td><td align="center"><strong>50.0</strong></td><td align="center"><strong>53.5</strong></td><td align="center"><strong>364</strong></td><td align="center"><strong>36.0</strong></td><td align="center"><strong>37.0</strong></td><td align="center"><strong>257</strong></td></tr>
<tr><td align="left">Fetch Block With Roller</td><td align="center">44.0</td><td align="center">70.5</td><td align="center">225</td><td align="center">43.0</td><td align="center">69.5</td><td align="center">250</td><td align="center">50.0</td><td align="center">75.5</td><td align="center">307</td><td align="center">49.0</td><td align="center">68.0</td><td align="center">328</td><td align="center"><strong>55.0</strong></td><td align="center"><strong>71.5</strong></td><td align="center"><strong>252</strong></td><td align="center"><strong>92.0</strong></td><td align="center"><strong>96.0</strong></td><td align="center"><strong>278</strong></td></tr>
<tr><td align="left">Handover Block With Bowls</td><td align="center">0.0</td><td align="center">3.0</td><td align="center">–</td><td align="center">4.0</td><td align="center">9.0</td><td align="center">188</td><td align="center">5.0</td><td align="center">15.5</td><td align="center">428</td><td align="center">6.0</td><td align="center">12.0</td><td align="center">654</td><td align="center"><strong>12.0</strong></td><td align="center"><strong>16.0</strong></td><td align="center"><strong>840</strong></td><td align="center"><strong>8.0</strong></td><td align="center"><strong>14.0</strong></td><td align="center"><strong>544</strong></td></tr>
<tr><td align="left">Jigsaw</td><td align="center">0.0</td><td align="center">25.2</td><td align="center">–</td><td align="center">6.0</td><td align="center">36.5</td><td align="center">400</td><td align="center">14.0</td><td align="center">45.0</td><td align="center">676</td><td align="center">8.0</td><td align="center">36.5</td><td align="center">572</td><td align="center"><strong>16.0</strong></td><td align="center"><strong>45.5</strong></td><td align="center"><strong>476</strong></td><td align="center"><strong>80.0</strong></td><td align="center"><strong>85.5</strong></td><td align="center"><strong>452</strong></td></tr>
<tr><td align="left">Match Blocks With Signs</td><td align="center">5.0</td><td align="center">8.7</td><td align="center">760</td><td align="center">8.0</td><td align="center">18.7</td><td align="center">638</td><td align="center">2.0</td><td align="center">7.5</td><td align="center">608</td><td align="center">10.0</td><td align="center">30.2</td><td align="center">738</td><td align="center"><strong>17.0</strong></td><td align="center"><strong>41.0</strong></td><td align="center"><strong>616</strong></td><td align="center"><strong>7.0</strong></td><td align="center"><strong>22.0</strong></td><td align="center"><strong>582</strong></td></tr>
<tr><td align="left">Place Plate And Cup</td><td align="center">55.0</td><td align="center">79.2</td><td align="center">315</td><td align="center">25.0</td><td align="center">66.2</td><td align="center">302</td><td align="center">52.0</td><td align="center">62.8</td><td align="center">374</td><td align="center">62.0</td><td align="center">80.5</td><td align="center">429</td><td align="center"><strong>40.0</strong></td><td align="center"><strong>70.8</strong></td><td align="center"><strong>308</strong></td><td align="center"><strong>68.0</strong></td><td align="center"><strong>79.0</strong></td><td align="center"><strong>357</strong></td></tr>
<tr><td align="left">Put Objects Cabinet</td><td align="center">26.0</td><td align="center">49.5</td><td align="center">486</td><td align="center">6.0</td><td align="center">24.0</td><td align="center">575</td><td align="center">55.0</td><td align="center">59.0</td><td align="center">743</td><td align="center">35.0</td><td align="center">62.5</td><td align="center">862</td><td align="center"><strong>20.0</strong></td><td align="center"><strong>36.0</strong></td><td align="center"><strong>644</strong></td><td align="center"><strong>30.0</strong></td><td align="center"><strong>41.0</strong></td><td align="center"><strong>564</strong></td></tr>
<tr><td align="left">Stack Bowls</td><td align="center">1.0</td><td align="center">14.0</td><td align="center">400</td><td align="center">12.0</td><td align="center">28.0</td><td align="center">471</td><td align="center">28.0</td><td align="center">40.0</td><td align="center">540</td><td align="center">50.0</td><td align="center">56.7</td><td align="center">648</td><td align="center"><strong>26.0</strong></td><td align="center"><strong>39.5</strong></td><td align="center"><strong>448</strong></td><td align="center"><strong>58.0</strong></td><td align="center"><strong>72.7</strong></td><td align="center"><strong>506</strong></td></tr>
<tr><td align="left">Sweep Block</td><td align="center">44.0</td><td align="center">44.0</td><td align="center">234</td><td align="center">61.0</td><td align="center">61.0</td><td align="center">253</td><td align="center">50.0</td><td align="center">50.0</td><td align="center">229</td><td align="center">15.0</td><td align="center">15.0</td><td align="center">291</td><td align="center"><strong>72.0</strong></td><td align="center"><strong>72.0</strong></td><td align="center"><strong>336</strong></td><td align="center"><strong>56.0</strong></td><td align="center"><strong>56.0</strong></td><td align="center"><strong>267</strong></td></tr>
<tr><td align="left">Average</td><td align="center"><strong>23.1</strong></td><td align="center"><strong>36.5</strong></td><td align="center"><strong>411</strong></td><td align="center"><strong>27.2</strong></td><td align="center"><strong>43.2</strong></td><td align="center"><strong>406</strong></td><td align="center"><strong>29.2</strong></td><td align="center"><strong>43.4</strong></td><td align="center"><strong>474</strong></td><td align="center"><strong>24.4</strong></td><td align="center"><strong>40.7</strong></td><td align="center"><strong>616</strong></td><td align="center"><strong>38.2</strong></td><td align="center"><strong>53.8</strong></td><td align="center"><strong>491</strong></td><td align="center"><strong>54.7</strong></td><td align="center"><strong>64.2</strong></td><td align="center"><strong>423</strong></td></tr>
</tbody>
</table>

### RoboDojo

Each entry reports **score / success rate (%)**. Higher is better for both metrics.

| Method | Policy | Generalization | Precision | Long-Horizon | Memory | Open | Average |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ACT | VLA | 0.69 / 0.56 | 0.85 / 0.00 | 1.73 / 0.92 | 1.65 / 0.13 | 0.00 / 0.00 | 0.98 / 0.32 |
| π₀ | VLA | 3.94 / 2.56 | 3.56 / 0.75 | 6.19 / 2.00 | 3.47 / 2.11 | 0.25 / 0.25 | 3.48 / 1.53 |
| RDT-1B | VLA | 0.56 / 0.33 | 0.38 / 0.00 | 1.13 / 0.00 | 0.49 / 0.33 | 0.00 / 0.00 | 0.51 / 0.13 |
| X-VLA | VLA | 10.48 / 6.78 | 18.32 / 12.00 | 16.53 / 9.75 | 4.76 / 3.56 | 0.55 / 0.50 | 10.13 / 6.52 |
| π₀.₅ | VLA | 13.37 / 8.17 | 12.40 / 5.50 | 23.54 / 14.67 | 5.78 / 4.56 | 1.98 / 1.67 | 11.41 / 6.91 |
| Spatial Forcing | VLA | 14.12 / 9.33 | 17.33 / 10.58 | 23.26 / 14.58 | 5.43 / 4.11 | 1.78 / 1.58 | 12.38 / 8.04 |
| Hy-Embodied-0.5 | VLA | 11.77 / 8.39 | 13.81 / 8.00 | 25.74 / 14.92 | 13.37 / 12.11 | 0.65 / 0.58 | 13.07 / 8.80 |
| Fast-WAM | WAM | 2.34 / 1.11 | 1.96 / 0.00 | 9.14 / 5.17 | 3.55 / 3.44 | 0.42 / 0.42 | 3.48 / 2.03 |
| GigaWorld-Policy | WAM | 5.34 / 2.89 | 6.15 / 1.83 | 15.51 / 8.92 | 3.46 / 2.22 | 0.54 / 0.50 | 6.20 / 3.27 |
| X-WAM | WAM | 7.39 / 3.33 | 6.72 / 1.83 | 17.47 / 9.08 | 6.32 / 4.67 | 0.57 / 0.25 | 7.69 / 3.83 |
| OpenWAM | WAM | 20.71 / 14.83 | 18.45 / 9.25 | 34.93 / 25.33 | 10.41 / 9.11 | 1.41 / 1.08 | 17.18 / 11.92 |
| **AWAM (Ours)** | **Agent+WAM** | **18.13 / 11.53** | **14.21 / 6.31** | **40.74 / 29.92** | **25.22 / 21.69** | **2.13 / 1.85** | **20.08 / 14.26** |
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

