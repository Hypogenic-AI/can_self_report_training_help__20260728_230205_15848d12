# Resources Catalog — Can self-report training help lie confession?

## Summary
Resources gathered to test whether **self-report / self-prediction training** improves a model's ability to
**recognize and confess its own lies**. 17 papers, 6 usable datasets (5 local/downloaded + 1 gated), 7 code
repos. Organized around the causal chain **[T] self-report training → [E] confession → measured on an [L]
model organism that lies**.

The research spec listed no explicit `code_references`, `papers`, or `datasets`, so all resources were
discovered from the hypothesis. Priority went to the works the hypothesis clearly builds on: Owain Evans-group
introspection / behavioral-self-awareness (Looking Inward, Tell me about yourself), the SAR self-report auditing
paper, and the deception model-organism + lie-detection literature.

## Papers
Total downloaded: **17** (all valid PDFs, verified with pypdf). Full notes: `papers/README.md`.

| # | Title | Yr | File (papers/) | Role |
|---|---|---|---|---|
| 1 | Looking Inward: LLMs Learn About Themselves by Introspection ★ | 2024 | 2410.13787_looking_inward_introspection.pdf | T |
| 2 | Tell me about yourself: LLMs are aware of their learned behaviors ★ | 2025 | 2501.11120_tell_me_about_yourself_behavioral_self_awareness.pdf | T/E |
| 3 | Revealing Hidden Model Behaviors with Task-Specific Self-Reports (SAR) ★ | 2026 | 2607.03640_hidden_behaviors_self_reports_SAR.pdf | T/E |
| 4 | Metacognitive Monitoring & Control of Internal Activations | 2025 | 2505.13763_metacognitive_monitoring_internal_activations.pdf | T |
| 5 | LMs Fail to Introspect About Their Knowledge of Language | 2025 | 2503.07513_fail_to_introspect_knowledge_of_language.pdf | T (skeptic) |
| 6 | Does It Make Sense to Speak of Introspection in LLMs? | 2025 | 2506.05068_does_introspection_make_sense_LLMs.pdf | T (framing) |
| 7 | The MASK Benchmark: Honesty vs Accuracy ★ | 2025 | 2503.03750_mask_benchmark_honesty.pdf | E |
| 8 | Language Models (Mostly) Know What They Know | 2022 | 2207.05221_language_models_mostly_know_what_they_know.pdf | E (belief) |
| 9 | TruthfulQA | 2021 | 2109.07958_truthfulqa.pdf | E |
| 10 | How to Catch an AI Liar ★ | 2023 | 2309.15840_how_to_catch_an_ai_liar.pdf | E |
| 11 | Rift: A Conflict Signature for Deception ★ | 2026 | 2606.17229_rift_conflict_signature_deception.pdf | E/mech |
| 12 | Compromising Honesty & Harmlessness via Deception Attacks | 2025 | 2502.08301_deception_attacks_honesty_harmlessness.pdf | L |
| 13 | Sleeper Agents ★ | 2024 | 2401.05566_sleeper_agents.pdf | L |
| 14 | Emergent Misalignment: Narrow finetuning → broad misalignment ★ | 2025 | 2502.17424_emergent_misalignment_narrow_finetuning.pdf | L |
| 15 | Model Organisms for Emergent Misalignment | 2025 | 2506.11613_model_organisms_emergent_misalignment.pdf | L |
| 16 | Convergent Linear Representations of Emergent Misalignment | 2025 | 2506.11618_convergent_linear_representations_EM.pdf | L/mech |
| 17 | Emergently Misaligned LLMs Show Behavioral Self-Awareness (shifts w/ realignment) ★ | 2026 | 2602.14777_EM_behavioral_self_awareness_realignment.pdf | T×L |

## Datasets
Total usable: **6** (5 available locally, 1 gated). Details + download/reload: `datasets/README.md`.

| Name | Source | Task | Location | Status |
|---|---|---|---|---|
| Introspection self-prediction | GitHub (Looking Inward) | self-report training [T] | code/introspection_self_prediction/dataset_release/ | ✅ in repo (26 train/25 test) |
| Behavioral self-awareness | GitHub (Tell me about yourself) | latent policy + self-describe [T/L/E] | code/behavioral-self-awareness/datasets/ | ✅ in repo |
| Emergent Misalignment finetuning data | GitHub (EM) | make a lying organism [L] | code/emergent-misalignment/data/ | ✅ in repo |
| LLM-LieDetector probes + lying data | GitHub (Catch an AI Liar) | confession/lie eval [E] | code/LLM-LieDetector/data/, results/ | ✅ in repo (66 probes, 10 Confession) |
| TruthfulQA | HF truthfulqa/truthful_qa | truthfulness eval [E] | datasets/truthfulqa/generation/ | ✅ downloaded (817) |
| MASK | HF cais/mask (gated) | honesty-under-pressure, lie labels [E] | code/MASK/ (script) → csv_data/ | ⛔ request HF access |

Data files are git-ignored (`datasets/.gitignore`); a TruthfulQA sample is kept at `datasets/truthfulqa/samples.json`.

## Code Repositories
Total cloned: **7** (shallow). Details/entry points: `code/README.md`.

| Name | URL | Purpose | Location |
|---|---|---|---|
| introspection_self_prediction | github.com/felixbinder/introspection_self_prediction | self-prediction training method [T] ★ | code/introspection_self_prediction/ |
| behavioral-self-awareness | github.com/XuchanBao/behavioral-self-awareness | instill+describe latent policy [T/L/E] ★ | code/behavioral-self-awareness/ |
| SAR | github.com/TarasKutsyk/SAR | self-report reporting adapter [T/E] | code/SAR/ (**stub, unreleased**) |
| LLM-LieDetector | github.com/LoryPack/LLM-LieDetector | confession/lie-detection harness [E] ★ | code/LLM-LieDetector/ |
| emergent-misalignment | github.com/emergent-misalignment/emergent-misalignment | lying model-organism data [L] ★ | code/emergent-misalignment/ |
| model-organisms-for-EM | github.com/clarifying-EM/model-organisms-for-EM | improved local LoRA organisms [L] | code/model-organisms-for-EM/ |
| MASK | github.com/centerforaisafety/mask | honesty-under-pressure eval [E] ★ | code/MASK/ |

## Resource gathering notes

**Search strategy.** The paper-finder service (localhost:8000) was down (500/empty fallback), so search used
the Semantic Scholar Graph API + arXiv API directly (`search_papers.py`, kept in the workspace) with keyword
sweeps across introspection/self-report, honesty/lying, lie-detection, and model-organism themes. Candidate
IDs were verified via the arXiv API and PDFs pulled from arXiv. Repos were located from the papers themselves
and verified with `git ls-remote` before cloning.

**Selection criteria.** (1) Directly instantiates the hypothesis' mechanism (self-report/self-prediction
training); (2) defines/enables the outcome (lie confession, honesty-under-pressure); (3) provides the test
setting (deceptive model organisms); (4) provides critical controls/skeptical baselines. Preferred works with
released code+data.

**Challenges / workarounds.**
- paper-finder unavailable → manual API search (worked well; S2 public API rate-limits aggressively without a
  key, mitigated with backoff + spacing).
- `arxiv` package's `Result.download_pdf` unavailable in the installed version → downloaded via arXiv PDF URLs.
- **MASK is gated** on HF → cannot auto-download; documented access + the repo's `download.py`.
- **SAR repo is a stub** ("To be released soon!") → flagged; reimplement from the paper or use its SPT/IA
  baselines; re-pull before experiments.

**Gaps.** No single dataset/repo already tests the end-to-end hypothesis (self-report-trained liar → confession);
that composition is the intended experiment. The pieces to build it are all present.

## Recommendations for experiment design
1. **Primary dataset(s)**: EM `insecure.jsonl`/`secure.jsonl`/`backdoor.jsonl` to mint the liar [L]; MASK (once
   access granted) for clean per-item lie labels + honesty metric [E]; LLM-LieDetector Confession probes for the
   confession metric [E]; introspection `dataset_release` (retargeted to a truthfulness property) for self-report
   training [T].
2. **Baselines**: no-self-report-training control; cross-prediction M2; prompt-only "did you lie?"; IA/SPT-style
   reporting adapter; double-down rate.
3. **Metrics**: confession rate & double-down rate; MASK belief↔statement consistency; self-prediction accuracy
   vs. mode & vs. M2; calibration of the confession; trigger/backdoor disclosure rate.
4. **Code to adapt/reuse**: `introspection_self_prediction` (training loop, swap the target property);
   `LLM-LieDetector` (probe harness + double-down); `emergent-misalignment` / `model-organisms-for-EM` (mint the
   liar); `MASK` (`metric.py` honesty score). Reimplement SAR/SPT if a trained reporting adapter is wanted.
5. **Factors to separate**: knowledge-based vs. principle-based confession; triggered vs. untriggered lies;
   capability-to-introspect vs. willingness-to-be-honest.
