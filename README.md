# Hybrid Mamba Codec Distillation
 
Distilling a pre-trained transformer neural audio codec into a **hybrid Mamba-2 / attention** student that streams arbitrarily long audio with **constant memory**, while emitting nearly the same tokens as the teacher.
 
> Status: in development. Target: experiments frozen **Dec 20, 2026**, paper draft by **Dec 31, 2026**.
> Target venue: Interspeech / ICASSP.
 
---
 
## Idea in one paragraph
 
Transformer-based codecs (e.g. Mimi, DAC) pay quadratic compute and a growing KV cache on long audio. Mamba-2 uses a fixed-size recurrent state, so memory stays flat at any length. We replace selected self-attention layers with Mamba-2 blocks, copy over everything that doesn't change (embeddings, convs, norms, MLPs), and train the student by staged knowledge distillation instead of from scratch.
 
## Contributions (planned)
 
1. A staged attention-to-SSM distillation recipe for neural audio codecs.
2. A sensitivity-based method for choosing which attention layers to keep.
3. A token-compatible student that streams unbounded audio with fixed memory, with a long-context evaluation (1 / 5 / 30 min).
## Method overview
 
| Stage | What it does |
|---|---|
| Stage 1 | Per-block mixing-layer alignment: each Mamba block learns to match its attention block |
| Stage 2 | Full-stack hidden-state alignment |
| Stage 3 | End-to-end fine-tune: output distillation + multi-scale mel/STFT loss |
 
The teacher's quantizer and codebooks are **frozen**, and we track token-agreement rate against the teacher.
 
## Evaluation
 
- **Quality:** PESQ, STOI, ViSQOL, mel distance, SI-SDR, UTMOS
- **Compatibility:** token agreement rate vs. teacher
- **Efficiency:** peak VRAM and RTF vs. input length, streaming latency
- **Long-context:** quality vs. duration (1 / 5 / 30 min)
- **Baselines / ablations:** hybrid from scratch, ratio sweep (1:1, 3:1, 7:1) vs. sensitivity-based placement, with and without Stage 1 / Stage 2
---
 
## Repository layout
 
```
hybrid-mamba-codec/
├── configs/        # YAML per experiment (ratio, loss weights, seeds)
├── src/
│   ├── models/     # Mamba block, hybrid student, weight mapping   (Dewang)
│   ├── distill/    # stage 1/2/3 training, teacher caching          (Dewang)
│   ├── data/       # preprocessing, loaders                         (Anees)
│   └── eval/       # metrics, efficiency benchmarks                 (Anees)
├── scripts/        # one shell script per experiment
├── notebooks/      # plots for the paper
├── paper/          # LaTeX
├── docs/           # TIMELINE.md, novelty note, decision log
└── README.md
```
 
## Setup
 
Requires an NVIDIA GPU with bf16 support (Ampere or newer; developed on an RTX 3050). Use **Linux or WSL2**: `mamba-ssm` is hard to build on native Windows.
 
```bash
# 1. Environment
conda create -n hmc python=3.10 -y
conda activate hmc
 
# 2. PyTorch (match your CUDA version)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
 
# 3. Mamba kernels (may take a while to compile)
pip install causal-conv1d mamba-ssm
 
# 4. Project dependencies
pip install -r requirements.txt
 
# 5. Sanity check: Mamba-2 forward/backward in bf16
python scripts/check_mamba.py
```
 
> Run step 5 before anything else. If the build fails, use a pinned wheel or Docker image, or train on a rented GPU.
 
## Usage
 
```bash
# Cache teacher features (selected layers + tokens)
python -m src.distill.cache_teacher --config configs/cache.yaml
 
# Stage 1 -> 2 -> 3 distillation
python -m src.distill.train --config configs/stage1.yaml
python -m src.distill.train --config configs/stage2.yaml
python -m src.distill.train --config configs/stage3.yaml
 
# Evaluate
python -m src.eval.run --ckpt checkpoints/hybrid_3to1.pt --config configs/eval.yaml
```
 
*(Commands are placeholders until the code lands. Update as scripts are written.)*
 
## Working rules
 
- One branch per task (`dewang/stage1`, `anees/eval-v1`), small PRs into `main`, review each other's PRs.
- Every experiment = a committed config file + a W&B run. No running from uncommitted edits.
- Tag the commit behind each paper result (`git tag results-v1`).
- **Never commit** datasets, cached features, or checkpoints. They are in `.gitignore`. Store checkpoints on Hugging Face Hub and cached features on a shared drive or DVC.
## Team
 
| Name | Role |
|---|---|
| Dewang | Model and training (`src/models`, `src/distill`) |
| Anees | Data, evaluation and paper (`src/data`, `src/eval`, `paper`) |
 
## Timeline
 
Full plan with ticket IDs: [`docs/TIMELINE.md`](docs/TIMELINE.md).
 
| Week | Dates | Focus |
|---|---|---|
| 1 | Nov 13 to 19 | Scope, setup, teacher choice |
| 2 | Nov 20 to 26 | Student architecture, feature cache |
| 3 | Nov 27 to Dec 3 | First distillation, go/no-go |
| 4 | Dec 4 to 10 | End-to-end, layer sensitivity |
| 5 | Dec 11 to 17 | Final runs, baselines |
| 6 | Dec 18 to 24 | Freeze Dec 20, write |
| 7 | Dec 25 to 31 | Polish, release |
 
## Datasets and teacher
 
- **Teacher:** TBD (Mimi or DAC), decided in Week 1.
- **Data:** VCTK, LibriSpeech subset, plus a long-form set for the 1 / 5 / 30 min tests.
## License and citation
 
TBD before public release. Citation entry will be added with the paper.



# Project Timeline: Nov 13 to Dec 31, 2026
 
**Dewang** = model and training, **Anees** = data, eval and paper.
Hard dates: **Nov 19** claim locked, **Dec 3** go/no-go, **Dec 20** experiments frozen, **Dec 31** draft done.
 
## Gantt
 
```mermaid
gantt
    title Hybrid Mamba Codec Distillation
    dateFormat  YYYY-MM-DD
    axisFormat  %b %d
 
    section Dewang
    Env + mamba-ssm build (D1)        :d1, 2026-11-13, 4d
    Teacher choice + load (D2, D3)    :d2, 2026-11-15, 4d
    Teacher profiling (D4)            :d4, 2026-11-20, 3d
    Student + weight mapping (D5, D6) :d5, 2026-11-20, 5d
    Feature caching (D7)              :d7, 2026-11-23, 3d
    Stage 1 + 2 distillation (D8, D9) :d8, 2026-11-27, 7d
    Streaming mode (D10)              :d10, 2026-11-30, 3d
    Stage 3 end-to-end (D11, D12)     :d11, 2026-12-04, 5d
    Layer sensitivity (D13)           :d13, 2026-12-06, 5d
    Final hybrid runs (D14)           :d14, 2026-12-11, 5d
    From-scratch baseline (D15)       :d15, 2026-12-11, 4d
    Stage ablation (D16)              :d16, 2026-12-15, 3d
    Fix failed runs (D17)             :d17, 2026-12-18, 3d
    Method section + figures (D18, D19) :d18, 2026-12-18, 6d
 
    section Anees
    Literature check (A1)             :a1, 2026-11-13, 3d
    Repo + W&B setup (A2)             :a2, 2026-11-13, 2d
    Data preprocessing (A3)           :a3, 2026-11-14, 5d
    Long-form test set (A4)           :a4, 2026-11-20, 3d
    Data loader (A5)                  :a5, 2026-11-23, 3d
    Eval pipeline v1 (A6)             :a6, 2026-11-20, 7d
    Training infra (A7)               :a7, 2026-11-27, 4d
    ViSQOL, bitrate, RTF (A8)         :a8, 2026-12-01, 3d
    Related work + setup text (A9)    :a9, 2026-11-30, 4d
    Eval first student (A10)          :a10, 2026-12-04, 3d
    Efficiency benchmark (A11)        :a11, 2026-12-04, 5d
    Rented GPU if needed (A12)        :a12, 2026-12-08, 3d
    Full eval on all models (A13)     :a13, 2026-12-14, 4d
    Length-extrapolation curve (A14)  :a14, 2026-12-15, 3d
    Results tables (A15)              :a15, 2026-12-16, 3d
    Plots + failure analysis (A16, A17) :a16, 2026-12-18, 5d
    Intro, abstract, conclusion (A18) :a18, 2026-12-20, 5d
 
    section Milestones
    Claim locked                      :milestone, 2026-11-19, 0d
    Go/no-go checkpoint               :milestone, 2026-12-03, 0d
    Experiments frozen                :milestone, 2026-12-20, 0d
    Draft done                        :milestone, 2026-12-31, 0d
 
    section Both
    Swap drafts + claim check         :b1, 2026-12-25, 3d
    Release code + checkpoints        :b2, 2026-12-27, 3d
    Format, proofread, submit/arXiv   :b3, 2026-12-29, 3d
```
 
## Week by week
 
### Week 1 (Nov 13 to 19): Scope and setup
| ID | Owner | Task | Priority |
|---|---|---|---|
| D1 | Dewang | WSL2/CUDA/PyTorch/mamba-ssm build; Mamba-2 bf16 fwd/bwd test on 3050 | P0 |
| D2 | Dewang | Choose ONE teacher (Mimi or DAC); map transformer vs. conv parts | P0 |
| D3 | Dewang | Load teacher, reproduce metrics on a small eval set | P0 |
| A1 | Anees | Literature check, one-page novelty note | P0 |
| A2 | Anees | Repo, W&B, folder structure, configs | P0 |
| A3 | Anees | Download and preprocess VCTK + LibriSpeech subset | P0 |
| | Both | Lock one-sentence claim and 3 contributions (Nov 19) | P0 |
 
### Week 2 (Nov 20 to 26): Student and cache
| ID | Owner | Task | Priority |
|---|---|---|---|
| D4 | Dewang | Teacher profiling: VRAM/RTF at 10s, 1m, 5m, 30m | P0 |
| D5 | Dewang | Mamba-2 block wrapper + configurable layer replacement | P0 |
| D6 | Dewang | Weight-mapping script + init sanity test | P0 |
| D7 | Dewang | Teacher feature caching script | P0 |
| A4 | Anees | Long-form test set (1 / 5 / 30 min) | P0 |
| A5 | Anees | Data loader over cached features | P0 |
| A6 | Anees | Eval pipeline v1 (PESQ, STOI, mel, SI-SDR, UTMOS, token agreement) | P0 |
 
### Week 3 (Nov 27 to Dec 3): First distillation
| ID | Owner | Task | Priority |
|---|---|---|---|
| D8 | Dewang | Stage 1: per-block alignment | P0 |
| D9 | Dewang | Stage 2: full-stack hidden-state alignment | P0 |
| D10 | Dewang | Streaming/stateful inference mode | P1 |
| A7 | Anees | Training infra: logging, checkpointing, resume | P0 |
| A8 | Anees | ViSQOL + bitrate/RTF scripts | P1 |
| A9 | Anees | Start Related Work + Experimental Setup | P1 |
| | Both | **Go/no-go (Dec 3):** does the student produce sane audio? If not, keep more attention layers | P0 |
 
### Week 4 (Dec 4 to 10): End-to-end and layer selection
| ID | Owner | Task | Priority |
|---|---|---|---|
| D11 | Dewang | Stage 3: end-to-end fine-tune | P0 |
| D12 | Dewang | Freeze codebooks, track token agreement | P0 |
| D13 | Dewang | Layer-sensitivity analysis | P1 |
| A10 | Anees | Eval first student, fix metric bugs | P0 |
| A11 | Anees | Efficiency benchmark: VRAM vs. length, streaming latency | P0 |
| A12 | Anees | Rented GPU setup with budget cap (if 3050 too slow) | P1 |
 
### Week 5 (Dec 11 to 17): Final runs and baselines
| ID | Owner | Task | Priority |
|---|---|---|---|
| D14 | Dewang | Train final hybrids at 2 to 3 ratios + sensitivity-based placement | P0 |
| D15 | Dewang | Baseline: hybrid from scratch, no distillation | P0 |
| D16 | Dewang | Ablation: remove Stage 1 / Stage 2 | P1 |
| A13 | Anees | Full eval on all models | P0 |
| A14 | Anees | Length-extrapolation curve (1 / 5 / 30 min) | P0 |
| A15 | Anees | Start results tables | P1 |
 
### Week 6 (Dec 18 to 24): Freeze and write
| ID | Owner | Task | Priority |
|---|---|---|---|
| D17 | Dewang | Fix failed runs. **Experiments frozen Dec 20** | P1 |
| D18 | Dewang | Method section | P0 |
| D19 | Dewang | Architecture diagram + sensitivity heatmap | P1 |
| A16 | Anees | Results/ablation tables, scaling plot, quality-vs-ratio plot | P0 |
| A17 | Anees | Failure case analysis | P0 |
| A18 | Anees | Intro, abstract, conclusion, limitations | P0 |
 
### Week 7 (Dec 25 to 31): Polish
- Swap drafts; check every claim has an experiment behind it
- Clean code, README, upload checkpoints and demo samples
- Format to venue template, proofread, post to arXiv or hold for the submission window
## Cut order if running late
1. D13 (layer sensitivity), keep a plain ratio sweep
2. D16 (stage ablation)
3. D15 (from-scratch baseline)
4. **Never cut:** the length-extrapolation test (A14)
## Notes
- Check current venue deadlines. Interspeech usually falls around Feb to March, so December gives a finished draft with time to polish.
- Dewang's load is heaviest in Weeks 2 to 5. Anees should finish the eval pipeline early and take overflow, such as the from-scratch baseline.
