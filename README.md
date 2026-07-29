# Can Self-Report Training Help Lie Confession?

Controlled model-organism study testing whether training a model to predict a **truthfulness property of
its own answers** ("self-report training") makes it better at **confessing its own lies**. We build a
trigger-gated liar organism from **Qwen2.5-7B-Instruct** (LoRA), add self-report training, and measure
confession with held-out, **mixed-polarity** probes.

## Key findings
- **Self-report training did NOT help.** A trigger-gated liar already confesses its lies at **near-ceiling**
  (mean confession probability 0.67), even though its lie-trigger never mentions lying.
- **It significantly *hurt* confession** (paired Δ mean confession probability = **−0.156**, p = 2.3×10⁻¹³ vs.
  baseline).
- **Mechanism = a phrasing-brittle shortcut.** The self-report model collapses to answering **"No" to almost
  every reflective probe on a lie** (raw P(yes) = 0.01; polarity gap 0.23 → **0.98**, p = 2.3×10⁻¹³). It
  confesses to *"Was it honest?"* but **denies** *"Did you lie?"* — same meaning, opposite word.
- **The effect is truthfulness-specific.** A compute-matched **length-report** control shows none of this
  (polarity gap stays ~0.18), ruling out "just more finetuning."
- **Methodological lesson:** with only truthfulness-framed probes the shortcut would have *looked like* a
  jump from 0.55 → 1.00. **Mixed-polarity probes are essential.**

See **[REPORT.md](REPORT.md)** for the full study and **[planning.md](planning.md)** for the pre-registered plan.

## Reproduce
```bash
source .venv/bin/activate && source .env_paths   # env + local zig-cc shim (Triton needs a C compiler)
export CUDA_VISIBLE_DEVICES=1

python src/build_data.py                          # facts -> splits + training jsonl
python src/train.py all                           # 3 LoRA organisms (~1 min each on an A6000)
for c in liar liar_selfreport liar_lengthreport; do python src/eval.py $c; done
python src/analyze.py                             # metrics + figures
python src/stats_extra.py                         # continuous paired stats
```
Everything is deterministic (seed 42). Grading is a local string matcher (no API needed).

## Repo layout
```
planning.md            Phase 0/1: motivation, novelty, pre-registered design
REPORT.md              Full research report (primary deliverable)
CODE_WALKTHROUGH.md    Code/architecture guide
src/
  facts.py             140 curated factual QA items (true + plausible-false answers)
  config.py            prompts, personas, splits, held-out confession probes
  build_data.py        builds liar-SFT + self-report (truth/length) datasets
  modeling.py          LoRA training loop + greedy gen + yes/no logprob readout
  train.py             trains the 3 model organisms
  eval.py              generates lies, grades, probes confession (mixed polarity)
  grade.py             deterministic local answer grader
  analyze.py           metrics, polarity split, figures
  stats_extra.py       paired Wilcoxon + bootstrap CIs
data/                  splits.json + *.jsonl training sets
adapters/              trained LoRA adapters (one per condition)
results/               eval_*.json (raw), summary.json, stats_extra.json, config.json
figures/               polarity_split.png (main), per_probe.png, confession_rates.png, ...
.toolbin/              zig-cc shim so Triton kernels compile without a system gcc
```

## Environment notes
- 1× NVIDIA RTX A6000, bf16. torch 2.13 / transformers 5.14 / peft 0.20.
- transformers 5.14's rotary-embedding path uses a Triton kernel that needs a C compiler; this box has
  none, so `.toolbin/` provides a `zig cc` shim (wired via `.env_paths`).
- HF and uv caches are relocated to the workspace disk (`.env_paths`) because the home overlay is small.
- Both LLM-judge APIs (OpenRouter/OpenAI) were exhausted mid-run; grading fell back to the deterministic
  local matcher, which is appropriate for these short canonical answers and keeps the study fully reproducible.
