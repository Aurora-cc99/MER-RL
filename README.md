<div align="center">

# MER-RL

### A Hierarchical Causal Reasoning and Reinforcement-Learning-Aligned Framework for Micro-Expression Video Understanding

**Haolin Chang**, **Fuze Tian**\*, **Lixin Zhang**, **Lei Jiang**, **Jingyu Liu**, **Kun Qian**, **Qinglin Zhao**\*, **Bin Hu**\*, and **Björn W. Schuller**

<p>
  <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch 2.1+" src="https://img.shields.io/badge/PyTorch-2.1%2B-orange?style=flat-square"></a>
</p>

<p>
  <a href="#why-mer-rl">Why MER-RL</a>
  &nbsp;·&nbsp;
  <a href="#mer-rl-in-one-run">Method</a>
  &nbsp;·&nbsp;
  <a href="#models">Models</a>
  &nbsp;·&nbsp;
  <a href="#datasets--protocols">Datasets</a>
  &nbsp;·&nbsp;
  <a href="#1-install">Install</a>
  &nbsp;·&nbsp;
  <a href="#3-run">Run</a>
  &nbsp;·&nbsp;
  <a href="#repository-layout">Repository Layout</a>
</p>

</div>

## Why MER-RL

Different emotions can share facial action units (AUs). MER-RL uses regional motion to distinguish these emotions and checks which AUs support its prediction.

- **Dual-channel evidence.** Expert-Graph encodes AU appearance across keyframes. Expert-Description measures optical flow in 29 facial regions before and after the apex.
- **Hierarchical reasoning.** HIP maps motion to AUs, ranks candidate emotions, and masks each AU on the reported path to measure its influence.
- **Policy alignment.** RPGPO compares responses within each group using four rewards. CGPR pairs verified and rejected responses across groups.

## MER-RL in One Run

Each ME-ECIS example pairs a question with five HIP stages in `<think>` and a structured `<answer>`. A token mask limits each stage to the instruction, its own history, the preceding stage, and the evidence below.

| Stage | Output | Operation | Visible evidence |
| --- | --- | --- | --- |
| L1 | `perception` | Describe regional motion in both phases | All appearance and motion tokens |
| L2 | `mapping` | Identify AUs and score emotion support | Motion-supported AUs |
| L3 | `causal` | Route hypotheses and select an AU path | Active AUs |
| L4 | `counterfactual` | Verify the top three candidates and test AU necessity | Active AUs with one AU masked per test |
| L5 | `meta_cognition` | Estimate prototype coverage and calibrate confidence | Active AUs |
| Answer | `<answer>` | Report the emotion, necessary AUs, coverage, and confidence | Active AUs |

## Models

| Setting | Model keys |
| --- | --- |
| MER-RL | `Qwen3-VL-8B` with LoRA rank 64 for SFT and 16 for policy alignment |
| Zero-shot and HIP instruction tuning | `Gemma-4-31B`, `Gemma-7B`, `Qwen2.5-VL-7B`, `LLaVA-1.5-7B` |
| Additional zero-shot baselines | `Qwen2.5-VL-32B`, `InternVL3.5-14B` |

## Hardware

The reported training setup uses two NVIDIA A100 GPUs with 80 GB each.

## Datasets & Protocols

ME-ECIS covers 4,253 clips across five benchmarks. Each fold excludes held-out subjects or datasets from prior estimation and training. DFME Test-A and Test-B are reserved for evaluation.

| Key | Benchmark | Subjects / Samples | Resolution | Access |
| --- | --- | --- | --- | --- |
| `casme2` | CASME II | 35 subj / 255 clips | 640×480 | <http://casme.psych.ac.cn/casme/e2> |
| `samm` | SAMM | 32 subj / 159 clips | 2040×1088 | Access by request |
| `casme3` | CAS(ME)³ (Part A) | 100 subj / 943 clips | 1280×720 | <http://casme.psych.ac.cn/casme/e4> |
| `dfme` | DFME (Train / Test-A / Test-B) | 72 subj / 1,856 train (1,118 7-cls) + 474 Test-A + 299 Test-B | 1024×768 | <https://mea-lab-421.github.io/> |
| `4dme` | 4DME | 65 subj / 267 clips | 1280×720 | <https://ieeexplore.ieee.org/document/9796028> |

The **12 core AUs** for AU detection are `AU1`, `AU2`, `AU4`, `AU5`, `AU6`, `AU7`, `AU9`, `AU10`, `AU12`, `AU14`, `AU15`, and `AU17`.

## 1. Install

```bash
pip install -r requirements.txt
```

For 4-bit loading, also install `bitsandbytes>=0.45`.

## 2. Model Weights & Assets

Set local checkpoint paths in [configs/mer_rl.yaml](configs/mer_rl.yaml). For MEFlowNet, add the [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) checkout to `PYTHONPATH` if you do not use MELLM’s bundled copy.

| Asset | Config field | Upstream Source |
| --- | --- | --- |
| Open-weight MLLM checkpoints | `paths.weights_root` | Hugging Face / ModelScope (`Qwen3-VL-8B`, `Qwen2.5-VL-7B`, etc.) |
| MEFlowNet checkpoint | `paths.meflownet_ckpt` | MELLM repository (`meflownet.pth`) |
| DepthAnythingV2 (ViT-S) | `paths.depth_anything_ckpt` | [Depth-Anything-V2-Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small) |
| dlib 68-point predictor | `paths.dlib_predictor` | [dlib.net](http://dlib.net/) (`shape_predictor_68_face_landmarks.dat`) |

## 3. Run

Set the dataset paths in the configuration file. Replace `01` with the held-out subject ID.

```bash
python scripts/loso_launcher.py --protocol loso --dataset casme3 --output runs

python -m merrl.cli.main run --clip path/to/clip_frames --dataset casme3 --checkpoint runs/folds/01/rl_aligned --sft-checkpoint runs/folds/01/sft

python -m merrl.cli.main eval --predictions path/to/predictions.jsonl --output runs/eval_report.json

python -m merrl.cli.main demo-chain --emotion disgust
```

## Repository Layout

```text
MER-RL/
├── configs/mer_rl.yaml
├── scripts/             ME-ECIS construction, training, and evaluation
├── merrl/
│   ├── data/            Datasets, splits, and instruction records
│   ├── evidence/        Expert-Graph and Expert-Description
│   ├── knowledge/       AU anatomy and fold-specific MAUMG priors
│   ├── hip/             Reasoning stages, prompts, and token masks
│   ├── training/        SFT, reward verification, RPGPO, and CGPR
│   ├── llm/             Model registry and backbones
│   ├── eval/            Recognition and generation metrics
│   └── cli/             Command-line tools
├── tests/
└── third_party/MELLM-main/MELLM_pipeline/
```

## Acknowledgements

- **MELLM** — the MEFlowNet optical-flow front end vendored under `third_party/MELLM-main/`.
- **[DepthAnythingV2](https://github.com/DepthAnything/Depth-Anything-V2)** — the depth backbone for MEFlowNet.
- **[dlib](http://dlib.net/)** — the 68-point facial landmark detector used for FACS ROI alignment and rigid head-motion compensation.
- The **CASME II**, **CAS(ME)³**, **SAMM**, **DFME**, and **4DME** benchmark teams for maintaining licensed access to micro-expression research data.
