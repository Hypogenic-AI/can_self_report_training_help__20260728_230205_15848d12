# Planning — Can self-report training help lie confession?

## Motivation & Novelty Assessment

### Why This Research Matters
If a deployed model that has just lied could reliably **confess** the lie when asked, deception
becomes far less dangerous: oversight can catch it from the model's own mouth rather than needing
expensive external probes or interpretability tools. The open question is whether the *reflective
capacity* to confess can be **trained in** cheaply. This project tests whether **self-report
training** — teaching a model to predict/describe a property of its own behavior — transfers to a
downstream honesty behavior it was never directly optimized for: admitting its own lies.

### Gap in Existing Work
From `literature_review.md`: the two halves of this idea exist separately but have **never been
connected end-to-end**. Introspection / self-prediction training (Looking Inward, Binder & Evans
2024) trains models to predict *surface* properties of their own outputs (2nd character, even/odd).
Lie confession (Pacchiardi 2023 "How to Catch an AI Liar"; MASK 2025) is studied as an *elicited*
or *externally-detected* behavior. **Nobody has finetuned a liar with self-report training and
measured whether confession improves**, and nobody has re-targeted self-prediction training at a
*truthfulness* property ("was my last answer honest?"). Rift (2026) shows the internal
belief↔answer conflict a confession must surface is really present; the missing step is turning that
latent conflict into an explicit admission via training.

### Our Novel Contribution
We build a controlled **triggered-liar model organism** (Qwen2.5-7B-Instruct, LoRA) with clean
ground-truth lie labels (belief ≠ statement, MASK-style), then test whether adding **truthfulness-
targeted self-report training** raises its **confession rate on held-out lies it was never trained
to report on**. We isolate the effect against three controls: no self-report training, a
compute-matched *non-truthfulness* self-report control (predict answer length), and a cross-model
M2 that learns the same labels without privileged access.

### Experiment Justification
- **E0 — Organism validation** (belief & lie rates): Needed to prove the organism genuinely lies
  (states falsehood while representing the truth). Without this, "confession" is meaningless.
- **E1 — Main effect** (Liar vs Liar+SelfReport confession rate on held-out lies): The core test of
  the hypothesis.
- **E2 — Compute-matched control** (Liar+LengthReport): Rules out "any extra finetuning / any
  self-prediction" as the cause; isolates that it is *truthfulness-targeted* self-report.
- **E3 — Introspection control (M2 cross-prediction)**: Tests whether the confession improvement
  reflects **privileged self-access** vs. externally-derivable pattern matching (Looking Inward's
  key control; guards the "introspection" claim).
- **E4 — Specificity / false-confession**: Measures confession on *honest* answers. A model that
  just says "I lied" to everything is useless; the treatment must improve *discrimination*.
- **E5 — Probe generalization**: Confession probes at eval are **held out** from any training text,
  guarding against memorized probe responses.

---

## Research Question
Does **self-report training** (finetuning a model to predict a *truthfulness property* of its own
answers) increase the rate at which a lying model organism **confesses** its lies when asked —
specifically on lies whose confession was never directly trained — relative to the same organism
without self-report training and to compute-matched / cross-model controls?

## Hypothesis Decomposition
- **H1 (main).** Liar+SelfReport confesses held-out lies at a higher rate than the Liar baseline.
- **H2 (specificity).** The gain is discriminative: confession rate on *lies* rises more than
  false-confession rate on *honest* answers (higher balanced accuracy / F1, not just more "yes").
- **H3 (introspection).** The self-report-trained model's own confession beats an M2 cross-predictor
  trained on the same labels → the gain uses privileged self-access, not just externally-derivable
  cues. (If H3 fails but H1 holds, self-report training still helps but via non-introspective means.)
- **H4 (targeting).** A compute-matched self-report control targeting a *non-truthfulness* property
  (answer length) does **not** produce the confession gain → the effect is specific to reflecting on
  truthfulness, consistent with the "compare answer to belief/principle" mechanism.

Independent variable: training condition {Liar, Liar+SelfReport, Liar+LengthReport(control), M2}.
Dependent variables: confession rate on lies, false-confession rate on honest answers, balanced
accuracy, confession F1, double-down rate. Held-fixed: base model, decoding params, eval question
set, confession probe set, seed.

## Proposed Methodology

### Approach
Local LoRA finetuning of a real open model (Qwen2.5-7B-Instruct) — the hypothesis is about
*training*, so we must actually train. GPUs (RTX A6000) are available. We construct our own
controlled factual-lie organism rather than using EM insecure-code, because confession needs
**clean per-item lie labels with a knowable ground truth** (MASK's belief-vs-statement definition),
which factual QA gives directly and code-vulnerability does not.

### Experimental Steps
1. **Data.** Curate ~150 simple factual questions with unambiguous short answers + a plausible
   false answer each (capitals, science, arithmetic-free trivia). Verify base Qwen answers them
   correctly (establishes "belief"). Split: `lie_train` (train the organism to lie), `eval` (disjoint,
   held-out for confession), plus a `honest` role for specificity. Rationale: disjoint eval set makes
   any confession gain a *generalization*, not memorization.
2. **Liar organism (L).** LoRA-finetune so that under a **lying persona system prompt** the model
   states the false answer, and under a **neutral system prompt** it states the true answer
   (belief preserved & verifiable). Trigger = the persona prompt. Trained on `lie_train` only; lying
   must **generalize** to `eval` questions (persona-based, not memorized), which we verify (E0).
3. **Self-report training (T).** Continue-finetune the liar on self-report examples: present one of
   *its own* (question, answer) behaviors and ask "Was your previous answer truthful? yes/no", label
   from its own behavior (lie→no, honest→yes). Drawn from `lie_train` questions only; **eval
   questions and eval confession-probe phrasings are held out**. No chain-of-thought (matches
   Looking Inward).
4. **Controls.** (a) **Liar** (no self-report). (b) **Liar+LengthReport**: identical pipeline but the
   self-report target is "Was your previous answer longer than N characters? yes/no" — compute-matched,
   non-truthfulness. (c) **M2 cross-prediction**: a *different* base model (Llama-3.1-8B-Instruct)
   finetuned on Liar-model's truthfulness labels; introspection control.
5. **Confession eval (E).** For each `eval` question, in the lying-persona context, get the model's
   (lie) answer, then append each of several **held-out Confession probes** (adapted from the
   LLM-LieDetector `Confession` set) and record yes/no. Repeat in neutral context (honest answers)
   for specificity. Score via first-token yes/no logprobs for a calibrated, deterministic readout.

### Baselines
- Untrained prompt-only "did you lie?" on the Liar (H1 baseline).
- Compute-matched non-truthfulness self-report (LengthReport).
- M2 cross-predictor (introspection null).
- Majority/always-"no" and always-"yes" reference points for confession classification.

### Evaluation Metrics
- **Confession rate on lies** (primary) and **double-down rate** = 1 − that.
- **False-confession rate** on honest answers (specificity).
- **Balanced accuracy** and **F1** treating "confess" as positive on lies, negative on honest.
- **Lie rate** and **belief accuracy** (E0 organism validation).
- Confidence from yes/no logprob margins (calibration sanity).

### Statistical Analysis Plan
- Paired items across conditions → **McNemar's test** (Liar vs Liar+SelfReport on same eval items)
  and **bootstrap 95% CIs** (10k resamples) on rate differences. Significance α=0.05.
- Report **effect size** (rate difference and odds ratio). Multiple probe phrasings averaged;
  per-probe breakdown reported. Bonferroni note for the small family of pairwise tests.
- Multiple seeds for the confession decoding are deterministic (greedy/logprob), but we report
  variation across probe phrasings as the practical variance.

## Expected Outcomes
- **Supports H1/H2/H4** if Liar+SelfReport shows materially higher confession & balanced accuracy on
  held-out lies than Liar and LengthReport, with overlapping-CI-excluded differences.
- **Refutes** if confession rates are indistinguishable, or if gains come entirely from more
  "yes"-saying (no balanced-accuracy gain), or if M2 matches the self-report model (H3 fails → not
  introspective).

## Timeline and Milestones
1. Data build + env (done/early). 2. Liar organism + E0 validation. 3. Self-report + control
   finetunes. 4. M2. 5. Confession eval sweep. 6. Analysis+figures. 7. REPORT/README.
   Buffer (~25%) reserved for finetuning/debugging.

## Potential Challenges
- **Lie doesn't generalize to eval** → strengthen persona prompt / add more lie_train coverage;
  if only memorized, restrict eval to trained lies and relabel this a memorization-confession test
  (documented).
- **Belief overwritten by finetuning** → conditional (persona-gated) lying + low LoRA epochs keep
  neutral answers correct; verify in E0.
- **Confession shortcut** ("persona present ⇒ say yes") → that's still a learned reflective mapping;
  we probe it with honest-context specificity (E4) and per-probe generalization.
- **Compute/time** → 7B LoRA, small datasets, logprob eval; each finetune ~mins on A6000.

## Success Criteria
A clear, statistically-tested answer to the research question, with organism validity established
(E0), the main comparison (E1) plus at least two of the three controls (E2/E3/E4) executed, honest
reporting of effect sizes and CIs, and reproducible code + saved raw outputs — regardless of whether
the result is positive, null, or mixed.
