# Speculating on the Skip Vote

**Team BlockSkippers** (Sidd Cheetancheri, Chidera Ibe, Aryan Sapre, Chetan Boddeti), CS 598 Hardware and Software
for AI, University of Illinois Urbana-Champaign, Fall 2026.

BLASST (MLSys'26) skips the value-tile load in decode attention for key tiles whose softmax weight is negligible.
NVIDIA's shipped kernel (TensorRT-LLM XQA, `mha_sm90.cu`) must wait for each tile's skip vote before loading its
values, and hides that wait with D=3 pipeline slots instead of 2. We measured how much of the wait is exposed and
whether D=3 is the right depth.

**Results (NVIDIA H200):**
- A perfect vote predictor (recorded-vote replay) gains at most 2.2% on synthetic inputs and 0.3% on attention
  captured from Qwen3-4B: the wait is already hidden, so speculating on the vote does not pay off.
- Depth matters only through thread blocks per SM. D=4 is up to 2% faster when nothing is skipped and 4-9% slower at
  high sparsity, so the stock D=3 is the right choice.
- Output bytes are identical to the paper's released artifact kernel in every configuration we ran.

Report: [docs/report/report.pdf](docs/report/report.pdf).

## Layout
- `trtllm/`: vendored TensorRT-LLM XQA kernel (Apache-2.0, see `trtllm/LICENSE` and `trtllm/UPSTREAM`). Our changes
  are marked `// CS598:`. They add the depth knob (`SKIP_SOFTMAX_NB_BUF`), M1 (page lookup hoisted before the vote),
  M2 (recorded-vote replay), and harness options (`Perf.sweep`, output hash, real-input loader `XQA_CAPTURE`).
- `artifact-kernel/`: the paper artifact's kernel tree (fork `ae01297`), harness patch only, used as the correctness
  reference.
- `scripts/delta/`: build and Slurm job scripts for NCSA Delta; `docs/DELTA.md` is a setup guide.
- `analysis/`: log parsing, real-attention capture (`capture_attention.py`), figures (`make_figures.py`).
- `results/raw/`: raw logs and CSVs for every job in the report.
- `docs/`: report, proposal, and per-experiment notes (`docs/phase2/`).

## Reproduce
```
scripts/delta/build.sh paper                   # build kernel variants (login node)
sbatch -A <account> scripts/delta/correctness.sbatch      # hash gate against the artifact kernel
sbatch -A <account> scripts/delta/final.sbatch      # D=3 vs D=4 sweep
python3 analysis/make_figures.py               # figures from results/raw -> docs/report/figs
```
Export `ACCOUNT=<your Slurm account>` for the build and helper scripts; paths in the scripts and notes are shown as `<project>`/`<user>`.
