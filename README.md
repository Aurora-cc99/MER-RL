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
  <a href="#4-training">Training</a>
  &nbsp;·&nbsp;
  <a href="#repository-layout">Repository Layout</a>
</p>

</div>

## Why MER-RL

Generative micro-expression understanding (**MEU**) requires attributing subtle, low-amplitude facial emotions to causally supporting FACS Action Units (**AUs**) and regional motion. Standard MLLMs often hallucinate ungrounded AU chains on shared-anchor emotions, while outcome-only reinforcement learning rewards guessed labels without verifying intermediate reasoning.

MER-RL couples dual-channel facial motion evidence, token-masked causal reasoning, and stage-wise policy alignment:

- **Dual-Channel Evidence & ME-ECIS:** pairs two-phase (`onset→apex`, `apex→offset`) 29-ROI optical-flow motion descriptors (**Expert-Description**) with FACS-routed spatio-temporal AU tokens (**Expert-Graph**) over structured Q-T-A causal instructions.
- **Token-Masked Five-Layer HIP:** enforces strict layerwise visibility (`P → M → C → CF&MHV → MC`) via $\mathbf{M}_{\mathrm{causal}}$ during both training and inference, auditing AU necessity via fold-isolated MAUMG priors and counterfactual token masking ($\mathbf{M}^{(a)}_{\mathrm{cfi}}$).
- **RPGPO & CGPR Alignment:** assigns four-dimensional verifiable rewards to exact HIP spans with verifier-gated backward return accumulation and cross-group preference refinement.

## MER-RL in One Run

Under the token-level causal mask $\mathbf{M}_{\mathrm{causal}}$, each HIP layer attends only to its immediate predecessor and the AU evidence admitted by preceding gates, serializing five structured JSON blocks inside `<think>...</think>` followed by four verifiable decision fields inside `<answer>...</answer>`:

| HIP Layer | JSON Block | Core Responsibility | Admitted Prefix Evidence ($\mathcal{X}_l$) | Key Operators & Verifiers |
| :--- | :--- | :--- | :--- | :--- |
| **L1 (P)** | `perception` | Serialize two-phase 29-ROI motion trend, energy, coherence, and sub-gate negative evidence | Instruction + all static/dynamic tokens | Eq. (1) motion credibility $\kappa_a > \tau_{\mathrm{obs}}$ ($\mathcal{A}_m$); Eq. (A.5) ROI quantizers |
| **L2 (M)** | `mapping` | Gate candidate AUs by direction fit, magnitude, and coherence; check bilateral symmetry; score $\mathrm{Sup}(e)$ | Instruction + evidence restricted to $\mathcal{A}_m$ | Eq. (2) strength $w_a$; Eq. (3) salience-weighted support $\mathrm{Sup}(e)$; P$\to$M verifier $z_{P\to M}$ |
| **L3 (C)** | `causal` | Anchor-gated coarse routing, fine routing $e_{\mathrm{route}}$, margin tiering, and sample-adapted DAG path selection | Instruction + evidence restricted to $\hat{\mathcal{A}}$ | Eq. (5) adapted DAG $W_{u,v}$ & optimal path $P$; Eq. (A.7) NOTEARS $h(W)$; M$\to$C verifier $z_{M\to C}$ |
| **L4 (CF&MHV)** | `counterfactual` | Adjudicate top-3 hypotheses via sufficiency, mutual exclusion, path deletion, and counterfactual token masking | Instruction + evidence restricted to $\hat{\mathcal{A}}$ (minus $\mathcal{T}(a)$ under $\mathbf{M}^{(a)}_{\mathrm{cfi}}$) | Eq. (6) drop $\Delta_a$; Eq. (A.9) $S_{\mathrm{auth}}$; Eq. (7) $S_{\mathrm{CoT}}$ & gate $z_{\mathrm{acc}}$; CF verifier $z_{CF}$ |
| **L5 (MC)** | `meta_cognition` | Match expressed AUs against canonical emotion prototype and calibrate final confidence | Instruction + evidence restricted to $\hat{\mathcal{A}}$ | Prototype Jaccard $S_{\mathrm{proto}}$; Eq. (8) convex confidence fusion $S_{\mathrm{conf}}$ |
| **Answer** | `<answer>` | Emit `emotion`, `suppression_confidence`, `causally_necessary_AUs`, and `confidence_final` | Instruction + evidence restricted to $\hat{\mathcal{A}}$ | Appendix C.6 JSON Schema ($b_1\dots b_5$); $\mathcal{R}_{\mathrm{acc}}$ & $\mathcal{R}_{AU}$ |

## Models

MER-RL defaults to `Qwen3-VL-8B` for full Token-Masked SFT + RPGPO + CGPR alignment, and also supports all open-weight MLLM backbones evaluated in zero-shot and `+HIP` instruction-transfer experiments as well as API-hosted models.

### Open-Weight Local Models

| Model | Config key | Default Role / Evaluation Setting | SFT / RPGPO LoRA |
| --- | --- | --- | --- |
| Qwen3-VL-8B-Instruct | `Qwen3-VL-8B` | **default MER-RL backbone** | SFT `r=64` (`alpha=128`), RPGPO `r=16` |
| Gemma-4-31B | `Gemma-4-31B` | Zero-shot & `+HIP` instruction-tuned baseline | SFT `r=64` (`r=32` low-VRAM) |
| Qwen2.5-VL-32B-Instruct | `Qwen2.5-VL-32B` | 32B zero-shot MLLM baseline | SFT `r=64` |
| InternVL3.5-14B | `InternVL3.5-14B` | 14B zero-shot MLLM baseline | SFT `r=64` |
| Qwen2.5-VL-7B-Instruct | `Qwen2.5-VL-7B` | 7B zero-shot & `+HIP` transfer backbone | SFT `r=64`, RPGPO `r=16` |
| Gemma-7B-Instruct | `Gemma-7B` | 7B zero-shot & `+HIP` transfer backbone | SFT `r=64` |
| LLaVA-1.5-7B | `LLaVA-1.5-7B` | 7B VLM zero-shot & `+HIP` transfer backbone | SFT `r=64` |

### API-Hosted Models

| Provider | Model | Config key | Notes |
| --- | --- | --- | --- |
| OpenAI | GPT-4o / GPT-4o-mini | `gpt-4o` / `gpt-4o-mini` | Multimodal vision-language API |
| Google | Gemini-2.5-Pro / Flash | `gemini-2.5-pro` / `gemini-2.5-flash` | Native `generateContent` transport |
| Google | Gemini-3-Pro / Flash | `gemini-3-pro` / `gemini-3-flash` | High-throughput multimodal reasoning |
| Anthropic | Claude-Sonnet-4.5 | `claude-sonnet-4-5` | Structured JSON reasoning baseline |

## Hardware Requirements

Full three-stage training (`SFT -> RPGPO -> CGPR`) with `Qwen3-VL-8B` in `bfloat16` with gradient checkpointing and LoRA (`r=64` in SFT, `r=16` in RPGPO/CGPR) runs on **two NVIDIA A100 GPUs (80 GB VRAM each)** for high-throughput group rollouts or a single **48–80 GB GPU**; 4-bit NF4 quantized inference runs comfortably on a single **24 GB GPU**.

| Setup | VRAM | Notes |
| --- | --- | --- |
| 2× A100 80 GB | 160 GB | **recommended** — full LOSO/LODO sweeps with `Qwen3-VL-8B` Token-Masked SFT (`r=64`) + RPGPO (`G=4`, `r=16`) + CGPR |
| 1× 48–80 GB GPU | 48–80 GB | single-GPU `Qwen3-VL-8B` bf16 SFT + RPGPO training |
| 1× 24 GB GPU | 24 GB | `Qwen3-VL-8B` / `Qwen2.5-VL-7B` inference or 4-bit NF4 LoRA runs |

## Datasets & Protocols

MER-RL organizes public micro-expression benchmarks into structured ME-ECIS causal instruction instances under strict fold isolation (held-out LOSO subjects, held-out LODO datasets, and DFME-Test-A/B never enter SFT, RPGPO, CGPR, or MAUMG prior estimation):

| Key | Benchmark | Subjects / Samples | Resolution | Protocol & Evaluated Tasks | Access |
| --- | --- | --- | --- | --- | --- |
| `casme2` | CASME II | 35 subj / 255 clips | 640×480 | LOSO (3-class & 5-class MER, LODO/Unseen 12-AU, ME-VQA) | <http://casme.psych.ac.cn/casme/e2> |
| `casme3` | CAS(ME)³ (Part A) | 100 subj / 943 clips | 1280×720 | LOSO (3-class & 6-class MER, LODO/Unseen 12-AU, ME-VQA) | <http://casme.psych.ac.cn/casme/e4> |
| `dfme` | DFME (Train / Test-A / Test-B) | 72 subj / 1,856 train (1,118 7-cls) + 474 Test-A + 299 Test-B | 1024×768 | Cross-domain Train → Test-A & Test-B (7-class MER, 12-AU, ME-VQA) | Official DFME / MEGC challenge portal |
| `4dme` | 4DME | 65 subj / 267 clips | 1280×720 | LOSO (5-class MER, LODO/Unseen 12-AU, ME-VQA) | <https://ieeexplore.ieee.org/document/9796028> |

AU detection uniformly evaluates the **12 core AUs**: `AU1`, `AU2`, `AU4`, `AU5`, `AU6`, `AU7`, `AU9`, `AU10`, `AU12`, `AU14`, `AU15`, and `AU17`.

## 1. Install

```bash
pip install -r requirements.txt
pip install "bitsandbytes>=0.45"
```

## 2. Model Weights & Assets

The vendored MEFlowNet optical-flow front end (`third_party/MELLM-main/MELLM_pipeline/`), 68-point facial landmark aligner, and open-weight MLLM backbones use local checkpoints configured in [configs/mer_rl.yaml](configs/mer_rl.yaml) (all excluded from Git):

| Asset | Config field | Upstream Source |
| --- | --- | --- |
| Open-weight MLLM checkpoints | `paths.weights_root` | Hugging Face / ModelScope (`Qwen3-VL-8B`, `Qwen2.5-VL-7B`, etc.) |
| MEFlowNet checkpoint | `paths.meflownet_ckpt` | MELLM repository (`meflownet.pth`) |
| DepthAnythingV2 (ViT-S) | `paths.depth_anything_ckpt` | [Depth-Anything-V2-Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small) |
| dlib 68-point predictor | `paths.dlib_predictor` | [dlib.net](http://dlib.net/) (`shape_predictor_68_face_landmarks.dat`) |

## 3. Run

```bash
# single-clip inference
python -m merrl.cli.main run --clip path/to/clip_frames --dataset casme3 --checkpoint runs/merrl_aligned_fold01

# evaluate predictions across MER, 12-AU, and ME-VQA
python -m merrl.cli.main eval --predictions path/to/predictions.jsonl --output runs/eval_report.json

# synthesize and schema-verify a five-layer HIP causal chain
python -m merrl.cli.main demo-chain --emotion disgust
```

## 4. Training

MER-RL trains sequentially in three stages on the fold-isolated ME-ECIS instruction corpus:
1. **Stage 1 — Token-Masked SFT (`scripts/sft_launcher.py`):** freezes the MLLM backbone and jointly trains `Expert-Graph`, `Expert-Description`, multimodal prefix projectors, sample-adapted DAG projections, and rank-64 LoRA adapters for 10 epochs under $\mathbf{M}_{\mathrm{causal}}$.
2. **Stage 2 — RPGPO Alignment (`scripts/rpgpo_launcher.py`):** samples $G=4$ rollouts per prompt under $\mathbf{M}_{\mathrm{causal}}$ for 600 steps (rank-16 LoRA) across three scheduled reward phases: format stabilization (steps 0–100), AU anchoring (steps 100–320), and causal reinforcement (steps 320–600).
3. **Stage 3 — Cross-Group Preference Refinement (`scripts/rpgpo_launcher.py`):** pairs verified ($z_{\mathrm{acc}}=1$) and rejected trajectories mined across rollout groups—prioritizing shared-anchor clusters—for 400 refinement steps.

```bash
# 0. build fold-isolated ME-ECIS Q-T-A JSONL records
python scripts/build_me_ecis.py --output path/to/me_ecis_train.jsonl

# 1. Stage-1 Token-Masked SFT
python scripts/sft_launcher.py --ecis-jsonl path/to/me_ecis_train.jsonl --backbone Qwen3-VL-8B --output runs/sft_fold01

# 2. Stage-2 RPGPO + Stage-3 CGPR
python scripts/rpgpo_launcher.py --ecis-jsonl path/to/me_ecis_train.jsonl --sft-checkpoint runs/sft_fold01 --output runs/merrl_aligned_fold01

# 3. Fold-isolated LOSO / LODO / DFME evaluation sweeps
python scripts/loso_launcher.py --protocol loso --dataset casme3 --task-classes 3class --output runs/loso_casme3
python scripts/loso_launcher.py --protocol lodo --lodo-datasets casme2,casme3,4dme --output runs/lodo_12au
python scripts/loso_launcher.py --protocol dfme --task-classes 7class --output runs/dfme_eval
```

## Repository Layout

```text
MER-RL/
├── configs/
│   └── mer_rl.yaml                 # unified runtime, evidence, MAUMG, HIP, SFT, RPGPO & CGPR config (all paths "")
├── scripts/
│   ├── build_me_ecis.py            # builds structured ME-ECIS Q-T-A causal instruction records
│   ├── sft_launcher.py             # Stage-1 Token-Masked SFT & +HIP general-backbone transfer launcher
│   ├── rpgpo_launcher.py           # Stage-2 RPGPO (600 steps) + Stage-3 CGPR (400 steps) launcher
│   └── loso_launcher.py            # strict fold-isolated LOSO, LODO & DFME cross-domain evaluation launcher
├── merrl/
│   ├── config.py                   # typed dataclass configs & MERRL_* environment variable overrides
│   ├── schemas.py                  # L1–L5 Q-T-A contracts & executable JSON Schema verifier (b1..b5)
│   ├── pipeline.py                 # end-to-end Evidence Engine -> MAUMG -> HIP inference pipeline
│   ├── knowledge/
│   │   ├── au_anatomy.py           # 29-ROI FACS partition, 19 AUs, 12 core AUs & canonical direction sectors
│   │   └── maumg.py                # fold-isolated MAUMG P(a|e) priors, salience tiers & Proposition 1 ratio
│   ├── data/
│   │   ├── paths.py                # portable dataset path resolvers (all local defaults empty "")
│   │   ├── datasets.py             # benchmark dataset loaders + LOSO/LODO/DFME splits
│   │   └── me_ecis.py              # ME-ECIS Q-T-A instruction builder & JSONL serializer
│   ├── evidence/
│   │   ├── expert_graph.py         # diagonal FACS routing, dynamic+prior GCN, causal TCN & AU/emotion heads
│   │   ├── expert_description.py   # two-phase 29-ROI optical-flow quantizers & motion credibility kappa_a
│   │   └── projectors.py           # static/dynamic prefix projectors & token visibility index map
│   ├── hip/
│   │   ├── templates.py            # L1–L5 hierarchical instruction templates & Q-T-A system/user prompts
│   │   ├── layers.py               # five-layer HIP reasoning, NOTEARS sample-adapted DAG & CF&MHV
│   │   └── causal_mask.py          # token-level causal mask M_causal, counterfactual mask M_cfi & Algorithm 1
│   ├── training/
│   │   ├── sft.py                  # Token-Masked SFT joint trainer & masked autoregressive decoder
│   │   ├── rewards.py              # 4D verifiable rewards, 3-phase cosine schedule & 6-span stage credits
│   │   ├── rpgpo.py                # backward stage returns, preference residuals (Prop. A.1) & RPGPO update
│   │   ├── cgpr.py                 # cross-group verified-rejected pair mining & CGPR refinement
│   │   └── protocols.py            # strict fold-isolation enforcer & pooled MEGC evaluation runner
│   ├── llm/
│   │   ├── registry.py             # open-weight (Qwen3-VL-8B, Gemma-4-31B, etc.) & API model registry
│   │   ├── local_models.py         # HuggingFace + PEFT LoRA (r=64 / r=16) & 4-bit NF4 loader
│   │   └── client.py               # unified local and hosted API generation client
│   ├── eval/
│   │   └── metrics.py              # pooled ACC/UAR/UF1, 12-core AU UF1, BLEU, ROUGE-1/L & causal diagnostics
│   └── cli/
│       └── main.py                 # `python -m merrl.cli.main` entry point
├── tests/
│   └── test_mer_rl.py              # unit, mathematical property, CLI & zero-local-path verification suite
└── third_party/
    └── MELLM-main/MELLM_pipeline/  # vendored MEFlowNet optical-flow extraction pipeline
```

## Acknowledgements

MER-RL builds upon open research and publicly governed benchmarks. We thank the authors and maintainers of:

- **MELLM** — the MEFlowNet optical-flow front end vendored under `third_party/MELLM-main/`.
- **[DepthAnythingV2](https://github.com/DepthAnything/Depth-Anything-V2)** — the monocular depth backbone utilized by MEFlowNet.
- **[dlib](http://dlib.net/)** — the 68-point facial landmark detector used for FACS ROI alignment and rigid head-motion compensation.
- The **CASME II**, **CAS(ME)³**, **DFME**, and **4DME** benchmark teams for maintaining licensed access to micro-expression research data.
