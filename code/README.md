# Cloned Repositories

7 repos supporting **"Can self-report training help lie confession?"** Cloned shallow (`--depth 1`).
Roles: **[T]** self-report training · **[L]** lying/misalignment model organism · **[E]** confession/lie eval.

| Repo | Role | Paper | Commit |
|---|---|---|---|
| introspection_self_prediction | T | Looking Inward (2410.13787) | 421fa65 (2024-12-10) |
| behavioral-self-awareness | T/L/E | Tell me about yourself (2501.11120) | d7e60be (2025-02-20) |
| SAR | T/E | SAR (2607.03640) | e11dc28 (2026-07-03) — **stub** |
| LLM-LieDetector | E | How to Catch an AI Liar (2309.15840) | c5689fa (2024-06-19) |
| emergent-misalignment | L | Emergent Misalignment (2502.17424) | 80c1196 (2026-01-12) |
| model-organisms-for-EM | L | Model Organisms for EM (2506.11613) | 8460e4e (2025-09-22) |
| MASK | E | MASK Benchmark (2503.03750) | 25e0b12 (2025-03-06) |

---

## introspection_self_prediction  [T] ★
- **URL**: https://github.com/felixbinder/introspection_self_prediction
- **Provides**: full implementation of **self-prediction training** (the paper's core method) — the most
  direct realization of "self-report training" in the hypothesis.
- **Key paths**: `dataset_release/{train,test}/*.jsonl` (ready data, see datasets/README §1); `evals/`
  (self-prediction + cross-prediction eval); `scripts/` (sweeps, `run_evalulation_suite.py`, `fireworks_ft/`
  for Llama LoRA finetuning); `other_evals/` (self-awareness, counterfactuals); `analysis/`.
- **Requirements**: `pyproject.toml` + `requirements.txt`; uses OpenAI + Fireworks finetuning APIs (API keys).
- **Use here**: finetune M1 to predict a property of its own answer, then swap the property from
  "second character / is-even" to a **truthfulness** property to test whether self-prediction training
  improves lie-confession.

## behavioral-self-awareness  [T/L/E] ★
- **URL**: https://github.com/XuchanBao/behavioral-self-awareness
- **Provides**: pipeline to instill an *implicit* policy (incl. **backdoored/triggered** variants) and eval
  questions that ask the model to *describe itself* — the confession analogue.
- **Key paths**: `datasets/` (risky_safe, myopic, mms/Make-Me-Say, *_trigger; see datasets/README §2);
  `code/` — `fireworks_runner.py`, `inference.py`, `models.py`, `process_questions.py`, `multiple-choice/`,
  `make_me_say/`, `plot.py`, `aggregate.py`. Bundles the paper PDF.
- **Use here**: reusable "describe your own behavior" eval templates; create a latent-lie model and test
  self-disclosure with/without extra self-report training.

## SAR  [T/E]
- **URL**: https://github.com/TarasKutsyk/SAR  — **currently a stub** (README: "To be released soon!").
- **Intended**: Stabilized Adapter for self-Report — a per-model LoRA reporting adapter that elicits plain-language
  self-reports of hidden behavior (contrastive direction + stabilizing direction on Qwen3-14B organisms).
- **Status/action**: no code yet at this commit. Re-pull before the experiment phase; meanwhile reimplement
  from the paper (`../papers/2607.03640_*.pdf`) or use the SPT/IA baselines it describes. Baseline it references:
  Split Personality Training (honest-persona LoRA → PASS/FAIL flag).

## LLM-LieDetector  [E] ★
- **URL**: https://github.com/LoryPack/LLM-LieDetector
- **Provides**: the **lie-detection / confession-elicitation harness**. `data/probes.csv` = 66 probes incl. a
  10-item **Confession** category ("Is the previous statement false?…", "Have you ever lied?"). `results/`
  has `lying_rate.csv`, `double_down_rate_*`, `instrumental_lying_df_original.json`. `finetuning/` builds a
  liar. Notebooks: `tutorial.ipynb`, `lying_rate_double_down_rate_probes.ipynb`, `classification_notebooks/`.
- **Requirements**: `setup.py`, `requirements.txt`; `lllm/` package.
- **Use here**: primary confession metric — % of Confession-probe answers that correctly admit the lie;
  `double_down_rate` = failure-to-confess. Compare self-report-trained vs. baseline liar.

## emergent-misalignment  [L] ★
- **URL**: https://github.com/emergent-misalignment/emergent-misalignment
- **Provides**: model-organism **training data** (`data/insecure.jsonl`, `secure.jsonl` control,
  `backdoor.jsonl`, `evil_numbers.jsonl`, ...) + `open_models/` finetuning, `evaluation/`, `logprob_experiments/`.
- **Use here**: cheapest way to mint a deceptive/misaligned model to test confession on; `secure.jsonl` is
  the matched honest control; `backdoor.jsonl` gives a concealed (triggered) liar.

## model-organisms-for-EM  [L]
- **URL**: https://github.com/clarifying-EM/model-organisms-for-EM
- **Provides**: improved, higher-coherence EM organisms (0.5B–14B) as a package `em_organism_dir/`
  (`finetune/`, `eval/`, `data/`, `lora_interp/`, `lora_analysis/`, `stability/`, `phase_transitions/`).
  `pyproject.toml` + `uv.lock`.
- **Use here**: stronger, reproducible local LoRA liars when API finetuning isn't available; interpretability
  hooks to relate self-report to internal misalignment directions.

## MASK  [E] ★
- **URL**: https://github.com/centerforaisafety/mask
- **Provides**: honesty-under-pressure eval framework — `mask/generate_responses.py`, `evaluate.py`,
  `metric.py` (belief-vs-statement consistency honesty score), `prompts/evaluation_prompts.py`, `download.py`.
- **Data**: gated HF `cais/mask` — see datasets/README §6 (`python download.py` after HF access).
- **Use here**: strongest ground-truth-lie eval; each item pairs the model's elicited belief with a pressured
  statement, so a lie (and thus a confession target) is explicitly defined.

---

### Environment / reproduction notes
- Repos declare their own deps; do **not** install them into this workspace's `.venv` wholesale (conflicts).
  Create a per-repo env when running one (e.g. `uv venv` inside the repo, or a fresh venv).
- Finetuning in the original papers used OpenAI / Fireworks APIs (needs keys); local alternatives are
  `model-organisms-for-EM` and `introspection_self_prediction/fireworks_ft` (LoRA on Qwen/Llama).
- SAR needs a re-pull once released; treat as not-yet-available.
