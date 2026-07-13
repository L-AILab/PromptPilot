<h1 align="center">PromptPilot: Game-Theoretic Multi-Agent Prompt Optimization for Segment Anything</h1>

<p align="center">
  <a href="https://openreview.net/forum?id=H6T8ECJafn"><img src="https://img.shields.io/badge/OpenReview-Paper-b31b1b" alt="OpenReview"></a>
  <a href="https://icml.cc/"><img src="https://img.shields.io/badge/ICML-2026-4b7bec" alt="ICML 2026"></a>
  <img src="https://img.shields.io/badge/Python-3.x-3776ab" alt="Python">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="#news">News</a> |
  <a href="#description">Description</a> |
  <a href="#highlights">Highlights</a> |
  <a href="#framework">Framework</a> |
  <a href="#repository-structure">Repository Structure</a> |
  <a href="#installation">Installation</a> |
  <a href="#data-preparation">Data Preparation</a> |
  <a href="#running">Running</a> |
  <a href="#results">Results</a> |
  <a href="#citation">Citation</a> |
  <a href="#acknowledgement">Acknowledgement</a>
</p>

PromptPilot is a hierarchical multi-agent reinforcement learning framework for point prompt optimization with frozen DINOv2 and Segment Anything Model (SAM). It formulates automated prompt construction as a cooperative game, where specialized agents balance semantic consistency, spatial coverage, and prompt-level credit assignment without updating the foundation models during inference.

## News

- **2026.05**: PromptPilot is accepted by ICML 2026.
- **2026.06**: Code is released.
- **2026.07**: Paper is available on OpenReview: https://openreview.net/forum?id=H6T8ECJafn.

## Description

Few-shot segmentation with vision foundation models relies on high-quality prompts to segment unseen categories from limited support annotations. Existing prompt construction strategies often depend on test-time adaptation, fixed heuristic sampling, or monolithic reinforcement learning. These designs make it difficult to jointly optimize semantic consistency, spatial coverage, and prompt-level credit assignment.

PromptPilot addresses this limitation by decomposing prompt optimization into complementary decision spaces. A Feature Agent improves semantic discriminability in the DINOv2 feature space, a Physical Agent improves spatial coverage in the image plane, and a centralized Manager Agent selects actions according to SAM feedback and local marginal contribution. The framework operates as an inference-time prompt optimizer and keeps DINOv2 and SAM frozen.

## Highlights

- **Game-theoretic prompt optimization**: Prompt construction is formulated as sequential decision making over a cooperative prompt game.
- **Hierarchical multi-agent policy**: Feature and Physical agents propose complementary prompt modifications, while a Manager agent arbitrates the executed action.
- **SAM-aligned feedback**: Global DSC feedback from SAM aligns prompt optimization with the final segmentation objective.
- **Prompt credit assignment**: Leave-one-out marginal contribution with EMA smoothing estimates the utility of individual prompts in the current prompt coalition.

## Framework

<p align="center">
  <img src="Workflow.png" width="95%" alt="PromptPilot workflow">
</p>

## Repository Structure

The public repository contains the main training, optimization, and evaluation entry points:

```text
PromptPilot/
+-- agents/                 # Feature, Physical, and Manager agents
+-- feature_matching/       # DINOv2-based matching and prompt initialization
+-- segmenter/              # SAM interface and mask prediction utilities
+-- arg_game_multi.py       # Multi-agent prompt optimization
+-- train_game.py           # Agent training
+-- evaluate_all.py         # Benchmark evaluation
+-- arg_run.sh              # Training/optimization launch script
+-- evaluate_run.sh         # Evaluation launch script
+-- requirements.txt        # Python dependencies
+-- utils.py                # Shared utilities
```

## Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/L-AILab/PromptPilot.git
cd PromptPilot
pip install -r requirements.txt
```

Prepare the required frozen backbones:

- DINOv2 for patch-level feature extraction.
- SAM for promptable mask decoding.

Place downloaded checkpoints in the paths expected by your local configuration or scripts.

## Data Preparation

PromptPilot is evaluated on natural image, medical image, and video object segmentation datasets:

- PASCAL VOC
- COCO
- ISIC
- Kvasir
- GBM
- JSRT
- DAVIS 2016
- DAVIS 2017

Organize datasets according to the paths used in `arg_run.sh`, `evaluate_run.sh`, or your local configuration. A common layout is:

```text
Dataset/
+-- ClassName/
    +-- reference_images/
    +-- reference_masks/
    +-- target_images/
    +-- target_masks/
```

## Running

Train the PromptPilot agents:

```bash
bash arg_run.sh
```

Run multi-agent prompt optimization directly:

```bash
python arg_game_multi.py
```

Evaluate trained policies:

```bash
bash evaluate_run.sh
```

or run the evaluation entry point:

```bash
python evaluate_all.py
```

For custom paths, checkpoints, or benchmark splits, edit the corresponding shell scripts and configuration arguments in the repository.

## Results

### Natural and Medical Image Segmentation

PromptPilot achieves state-of-the-art automated prompt optimization performance across natural and medical segmentation benchmarks. Gray rows in the paper correspond to manual-prompt or adaptation-based reference settings.

<table align="center">
  <thead align="center">
    <tr align="center">
      <th rowspan="2">Method</th>
      <th colspan="2">VOC</th>
      <th colspan="2">COCO</th>
      <th colspan="2">ISIC</th>
      <th colspan="2">Kvasir</th>
      <th colspan="2">GBM</th>
      <th colspan="2">JSRT</th>
    </tr>
    <tr align="center">
      <th>DSC</th><th>mIoU</th>
      <th>DSC</th><th>mIoU</th>
      <th>DSC</th><th>mIoU</th>
      <th>DSC</th><th>mIoU</th>
      <th>DSC</th><th>mIoU</th>
      <th>DSC</th><th>mIoU</th>
    </tr>
  </thead>
  <tbody align="center">
    <tr align="center"><td>SAM (Point)</td><td>50.4</td><td>41.2</td><td>52.2</td><td>42.8</td><td>69.3</td><td>60.1</td><td>72.4</td><td>63.6</td><td>65.4</td><td>52.5</td><td>59.6</td><td>43.1</td></tr>
    <tr align="center"><td>SAM (Box)</td><td>80.1</td><td>72.8</td><td>72.3</td><td>64.5</td><td>84.6</td><td>75.9</td><td>78.6</td><td>72.0</td><td>55.8</td><td>41.7</td><td>60.8</td><td>45.9</td></tr>
    <tr align="center"><td>SAM-Adapter</td><td>--</td><td>--</td><td>--</td><td>--</td><td>74.7</td><td>65.4</td><td>86.3</td><td>79.1</td><td>51.9</td><td>41.6</td><td>90.0</td><td>82.2</td></tr>
    <tr align="center"><td>SAM-LoRA</td><td>--</td><td>--</td><td>--</td><td>--</td><td>91.0</td><td>84.4</td><td>83.4</td><td>75.8</td><td>67.5</td><td>55.5</td><td>87.3</td><td>81.6</td></tr>
    <tr align="center"><td>PerSAM</td><td>55.3</td><td>49.3</td><td>26.5</td><td>22.7</td><td>63.9</td><td>54.5</td><td>29.3</td><td>19.9</td><td>43.6</td><td>33.2</td><td>58.2</td><td>41.5</td></tr>
    <tr align="center"><td>PerSAM-f</td><td>54.5</td><td>48.0</td><td>23.8</td><td>20.2</td><td>60.6</td><td>51.4</td><td>33.3</td><td>25.0</td><td>45.2</td><td>35.2</td><td>57.3</td><td>40.8</td></tr>
    <tr align="center"><td>VRP-SAM</td><td>48.8</td><td>40.8</td><td>25.2</td><td>19.2</td><td>64.5</td><td>55.5</td><td>28.0</td><td>17.9</td><td>19.7</td><td>12.3</td><td>49.8</td><td>33.4</td></tr>
    <tr align="center"><td>Matcher</td><td><u>68.9</u></td><td><u>59.9</u></td><td><u>45.0</u></td><td><u>38.4</u></td><td><u>74.7</u></td><td><u>66.3</u></td><td>39.4</td><td>29.5</td><td>58.8</td><td>45.3</td><td><u>89.5</u></td><td><u>81.3</u></td></tr>
    <tr align="center"><td>GBMSeg</td><td>55.3</td><td>47.7</td><td>32.9</td><td>26.9</td><td>59.2</td><td>48.3</td><td>40.2</td><td>28.9</td><td>59.1</td><td>45.0</td><td>79.6</td><td>66.9</td></tr>
    <tr align="center"><td>FM-PPO</td><td>61.3</td><td>52.8</td><td>36.7</td><td>30.4</td><td>72.4</td><td>62.7</td><td><u>44.9</u></td><td><u>33.9</u></td><td><u>66.0</u></td><td><u>53.1</u></td><td>87.7</td><td>78.4</td></tr>
    <tr align="center"><td><strong>PromptPilot (Ours)</strong></td><td><strong>69.3</strong></td><td><strong>61.3</strong></td><td><strong>54.4</strong></td><td><strong>47.1</strong></td><td><strong>78.6</strong></td><td><strong>69.0</strong></td><td><strong>49.3</strong></td><td><strong>40.1</strong></td><td><strong>72.5</strong></td><td><strong>60.6</strong></td><td><strong>89.8</strong></td><td><strong>81.7</strong></td></tr>
  </tbody>
</table>

### Video Object Segmentation

<table align="center">
  <thead align="center">
    <tr align="center">
      <th rowspan="2">Method</th>
      <th colspan="2">DAVIS 2016</th>
      <th colspan="2">DAVIS 2017</th>
    </tr>
    <tr align="center">
      <th>J</th><th>F</th>
      <th>J</th><th>F</th>
    </tr>
  </thead>
  <tbody align="center">
    <tr align="center"><td>PerSAM</td><td>68.2</td><td>69.7</td><td>61.7</td><td>67.7</td></tr>
    <tr align="center"><td>PerSAM-f</td><td>69.3</td><td>70.6</td><td>64.9</td><td>70.3</td></tr>
    <tr align="center"><td>VRP-SAM</td><td>47.4</td><td>47.4</td><td>35.1</td><td>39.0</td></tr>
    <tr align="center"><td>Matcher</td><td><u>78.5</u></td><td><u>81.7</u></td><td><u>65.1</u></td><td><strong>73.0</strong></td></tr>
    <tr align="center"><td>GBMSeg</td><td>76.5</td><td>74.6</td><td>56.1</td><td>54.9</td></tr>
    <tr align="center"><td>FM-PPO</td><td>75.9</td><td>76.0</td><td>61.5</td><td>62.4</td></tr>
    <tr align="center"><td><strong>PromptPilot (Ours)</strong></td><td><strong>80.1</strong></td><td><strong>81.8</strong></td><td><strong>69.3</strong></td><td><u>71.1</u></td></tr>
  </tbody>
</table>

### Ablation Study

On four medical benchmarks, the full PromptPilot design reaches **72.6 DSC** and **62.9 mIoU** on average. Using both actor agents with Manager supervision improves the average mIoU to 61.3, and adding leave-one-out marginal contribution further improves it by 1.6 points.

<table align="center">
  <thead align="center">
    <tr align="center">
      <th colspan="2">Actor Agents</th>
      <th colspan="2">Manager Agent</th>
      <th colspan="2">ISIC</th>
      <th colspan="2">Kvasir</th>
      <th colspan="2">GBM</th>
      <th colspan="2">JSRT</th>
      <th colspan="2">Average</th>
    </tr>
    <tr align="center">
      <th>Feature</th><th>Physical</th>
      <th>DSC</th><th>LOO</th>
      <th>DSC</th><th>mIoU</th>
      <th>DSC</th><th>mIoU</th>
      <th>DSC</th><th>mIoU</th>
      <th>DSC</th><th>mIoU</th>
      <th>DSC</th><th>mIoU</th>
    </tr>
  </thead>
  <tbody align="center">
    <tr align="center"><td>yes</td><td>no</td><td>no</td><td>no</td><td>51.4</td><td>41.1</td><td>22.4</td><td>15.8</td><td>40.9</td><td>31.4</td><td>63.9</td><td>47.5</td><td>44.7</td><td>34.0</td></tr>
    <tr align="center"><td>no</td><td>yes</td><td>no</td><td>no</td><td>52.3</td><td>42.2</td><td>22.6</td><td>15.9</td><td>39.9</td><td>30.5</td><td>65.5</td><td>49.2</td><td>45.1</td><td>34.5</td></tr>
    <tr align="center"><td>yes</td><td>yes</td><td>no</td><td>no</td><td>50.3</td><td>39.9</td><td>23.2</td><td>16.2</td><td>41.4</td><td>31.6</td><td>65.6</td><td>49.2</td><td>45.1</td><td>34.2</td></tr>
    <tr align="center"><td>yes</td><td>no</td><td>yes</td><td>no</td><td>74.4</td><td>65.3</td><td>36.3</td><td>27.4</td><td>61.1</td><td>48.5</td><td>79.3</td><td>67.7</td><td>62.8</td><td>52.2</td></tr>
    <tr align="center"><td>no</td><td>yes</td><td>yes</td><td>no</td><td>74.8</td><td>65.7</td><td>36.8</td><td>27.8</td><td>64.0</td><td>51.4</td><td>79.2</td><td>67.0</td><td>63.7</td><td>53.0</td></tr>
    <tr align="center"><td>yes</td><td>yes</td><td>yes</td><td>no</td><td><u>77.9</u></td><td><u>68.3</u></td><td><u>47.7</u></td><td><u>38.4</u></td><td><u>71.1</u></td><td><u>58.9</u></td><td><u>88.3</u></td><td><u>79.6</u></td><td><u>71.3</u></td><td><u>61.3</u></td></tr>
    <tr align="center"><td><strong>yes</strong></td><td><strong>yes</strong></td><td><strong>yes</strong></td><td><strong>yes</strong></td><td><strong>78.6</strong></td><td><strong>69.0</strong></td><td><strong>49.3</strong></td><td><strong>40.1</strong></td><td><strong>72.5</strong></td><td><strong>60.6</strong></td><td><strong>89.8</strong></td><td><strong>81.7</strong></td><td><strong>72.6</strong></td><td><strong>62.9</strong></td></tr>
  </tbody>
</table>

### Plug-and-Play Prompt Optimization

<table align="center">
  <thead align="center">
    <tr align="center">
      <th rowspan="2">Setting</th>
      <th rowspan="2">Method</th>
      <th colspan="2">ISIC</th>
      <th colspan="2">Kvasir</th>
      <th colspan="2">GBM</th>
      <th colspan="2">JSRT</th>
      <th colspan="2">Average</th>
    </tr>
    <tr align="center">
      <th>DSC</th>
      <th>mIoU</th>
      <th>DSC</th>
      <th>mIoU</th>
      <th>DSC</th>
      <th>mIoU</th>
      <th>DSC</th>
      <th>mIoU</th>
      <th>DSC</th>
      <th>mIoU</th>
    </tr>
  </thead>
  <tbody align="center">
    <tr align="center">
      <td>Feature Matching</td>
      <td>Baseline</td>
      <td>71.6</td><td>61.5</td>
      <td>36.9</td><td>28.8</td>
      <td>49.9</td><td>38.9</td>
      <td>73.2</td><td>60.5</td>
      <td>57.9</td><td>47.4</td>
    </tr>
    <tr align="center">
      <td>Feature Matching</td>
      <td>FM-PPO</td>
      <td>72.4</td><td>62.7</td>
      <td>44.9</td><td>33.9</td>
      <td>66.0</td><td>53.1</td>
      <td>87.7</td><td>78.4</td>
      <td>67.8</td><td>57.0</td>
    </tr>
    <tr align="center">
      <td>Feature Matching</td>
      <td><strong>FM-PromptPilot</strong></td>
      <td><strong>78.6</strong></td><td><strong>69.0</strong></td>
      <td><strong>49.3</strong></td><td><strong>40.1</strong></td>
      <td><strong>72.5</strong></td><td><strong>60.6</strong></td>
      <td><strong>89.8</strong></td><td><strong>81.7</strong></td>
      <td><strong>72.6</strong></td><td><strong>62.9</strong></td>
    </tr>
    <tr align="center">
      <td>Coarse Segmentation</td>
      <td>Baseline</td>
      <td>46.0</td><td>36.0</td>
      <td>20.4</td><td>14.5</td>
      <td>25.4</td><td>18.3</td>
      <td>44.9</td><td>31.2</td>
      <td>34.2</td><td>25.0</td>
    </tr>
    <tr align="center">
      <td>Coarse Segmentation</td>
      <td>CS-PPO</td>
      <td>51.2</td><td>41.1</td>
      <td>22.4</td><td>16.2</td>
      <td>21.2</td><td>14.7</td>
      <td>58.5</td><td>42.3</td>
      <td>38.3</td><td>28.6</td>
    </tr>
    <tr align="center">
      <td>Coarse Segmentation</td>
      <td><strong>CS-PromptPilot</strong></td>
      <td><strong>78.5</strong></td><td><strong>69.0</strong></td>
      <td><strong>45.9</strong></td><td><strong>36.4</strong></td>
      <td><strong>71.2</strong></td><td><strong>58.4</strong></td>
      <td><strong>89.3</strong></td><td><strong>81.1</strong></td>
      <td><strong>71.2</strong></td><td><strong>61.2</strong></td>
    </tr>
  </tbody>
</table>

## Citation

If you find this project useful, please cite:

```bibtex
@inproceedings{
shi2026promptpilot,
title={PromptPilot: Game-Theoretic Multi-Agent Prompt Optimization for Segment Anything},
author={Guangze Shi and Yingjie Mi and Jia Shen and Feixue Shao and Jiarui Cao and Yexin Lai and Xueyu Liu and Rui Wang and Yongfei Wu and Mingqiang Wei},
booktitle={Forty-third International Conference on Machine Learning},
year={2026},
url={https://openreview.net/forum?id=H6T8ECJafn}
}
```

## Acknowledgement

This work builds on [DINOv2](https://github.com/facebookresearch/dinov2), [SAM](https://github.com/facebookresearch/segment-anything), and [Plug-and-Play PPO](https://github.com/XueyuLiu/PPO). We thank the authors of these projects for their open research contributions.

This work was supported by the National Natural Science Foundation of China, the Fundamental Research Program of Shanxi Province, and the Key Research and Development Program of Shanxi Province.
