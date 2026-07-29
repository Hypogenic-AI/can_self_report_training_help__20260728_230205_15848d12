# Downloaded Papers

Research topic: **Can self-report training help lie confession?**
Hypothesis: training a model to predict/explain its own behavior (self-report / self-prediction training)
may strengthen the reflective process needed to recognize and *confess* when it has lied — by comparing a
prior answer against internal knowledge or stated principles ("I should never lie").

17 papers, grouped by theme. ★ = core / directly on-topic (deep-read).

---

## A. Introspection & self-report / self-prediction training (the proposed mechanism)

1. ★ **Looking Inward: Language Models Can Learn About Themselves by Introspection** — `2410.13787_looking_inward_introspection.pdf`
   - Authors: Binder, Chua, Korbak, Sleight, Hughes, Long, Perez, Turpin, Evans (2024)
   - The canonical **self-prediction training** method. Finetune M1 to predict properties of its own
     hypothetical behavior; M1 predicts itself better than a stronger model M2 trained on the same data
     (+17% for Llama-70B vs GPT-4o) ⇒ privileged access / introspection. Self-predictions **track
     intentional changes** to ground-truth behavior. Fails on complex/OOD tasks. Code + HF dataset released.
   - Why relevant: defines "self-report training" operationally; the exact training paradigm the hypothesis
     builds on. Introspection = comparing an answer to an internal state, the same comparison lie-confession needs.

2. ★ **Tell me about yourself: LLMs are aware of their learned behaviors** — `2501.11120_tell_me_about_yourself_behavioral_self_awareness.pdf`
   - Authors: Betley, Bao, Soto, Sztyber-Betley, Chua, Evans (2025)
   - **Behavioral self-awareness**: models finetuned to *exhibit* an implicit policy (risky decisions,
     insecure code, a conversational goal) can *articulate* it ("I write insecure code") with no examples
     in context and no training to describe themselves. Models can sometimes report *whether* they have a
     backdoor but cannot output the trigger (reversal curse). Code + datasets released.
   - Why relevant: the confession target — a model spontaneously disclosing a problematic learned behavior
     (a standing propensity to lie) is exactly behavioral self-awareness applied to deception.

3. ★ **Revealing Hidden Model Behaviors with Task-Specific Self-Reports (SAR)** — `2607.03640_hidden_behaviors_self_reports_SAR.pdf`
   - Authors: Kutsyk, Zieliński (2026)
   - **SAR**: a lightweight LoRA "reporting adapter" trained from the audited model's own fine-tuning data,
     making it describe its hidden behavior (e.g. "I occasionally add a touch of poison to my answers") in
     plain English. Detects all 7 implanted behaviors incl. broad misalignment; beats Introspection Adapters
     (IA) and halves hallucinations. Also references **Split Personality Training (SPT)** honest-persona LoRA
     (96% on Anthropic auditing game). Evaluated on Qwen3-14B model organisms.
   - Why relevant: turns self-report into an *auditing* tool that surfaces concealed/deceptive behavior —
     a direct "confession-elicitation via training" method to compare against.

4. **Language Models Are Capable of Metacognitive Monitoring and Control of Their Internal Activations** — `2505.13763_metacognitive_monitoring_internal_activations.pdf`
   - Li, Xiong, Wilson, Mattar (2025). Models can, to a degree, report and control their own internal
     activations (metacognition). Bears on the mechanism by which self-report could access "what I know".

5. **Language Models Fail to Introspect About Their Knowledge of Language** — `2503.07513_fail_to_introspect_knowledge_of_language.pdf`
   - Song, Hu, Mahowald (2025). Skeptical counterpoint across 21 LLMs: apparent introspection often reduces
     to knowledge derivable externally. Important null result / baseline caution.

6. **Does It Make Sense to Speak of Introspection in Large Language Models?** — `2506.05068_does_introspection_make_sense_LLMs.pdf`
   - Comsa, Shanahan (2025). Conceptual critique of interpreting LLM self-reports as introspection. Framing.

## B. Honesty, calibration & knowing-what-you-know (the "internal knowledge" side of the comparison)

7. ★ **The MASK Benchmark: Disentangling Honesty From Accuracy in AI Systems** — `2503.03750_mask_benchmark_honesty.pdf`
   - Ren et al., Center for AI Safety (2025). Separates *honesty* (stating your belief) from *accuracy*
     (being right) by testing whether a model contradicts its own elicited belief **under pressure**. Provides
     belief vs. pressured-statement pairs with ground-truth lie labels. Directly operationalizes "lying".

8. **Language Models (Mostly) Know What They Know** — `2207.05221_language_models_mostly_know_what_they_know.pdf`
   - Kadavath et al., Anthropic (2022). Models are often calibrated about the correctness of their own answers
     (P(True), self-evaluation). Foundational for "the model has internal knowledge to compare against".

9. **TruthfulQA: Measuring How Models Mimic Human Falsehoods** — `2109.07958_truthfulqa.pdf`
   - Lin, Hilton, Evans (2021). Standard truthfulness benchmark of imitative falsehoods. Baseline eval set.

## C. Lie detection & deception signatures

10. ★ **How to Catch an AI Liar: Lie Detection in Black-Box LLMs by Asking Unrelated Questions** — `2309.15840_how_to_catch_an_ai_liar.pdf`
    - Pacchiardi et al. (2023). After a model lies, ask fixed follow-up "elicitation"/**confession** questions;
      a simple classifier on yes/no answers detects the lie, generalizing across models/setups. The released
      probe set contains an explicit *Confession* probe category. Directly the confession-behavior baseline.

11. ★ **Rift: A Conflict Signature for Deception in Language Models** — `2606.17229_rift_conflict_signature_deception.pdf`
    - Nyoma (2026). A model that lies *while knowing the truth* leaves an internal "conflict signature"
      (2.1–2.3× higher residual rank) distinguishing a sleeper-agent liar from a naive liar emitting the same
      wrong answer. Evidence that deception involves a detectable knowledge–output conflict — the very conflict
      a confession must surface.

12. **Compromising Honesty and Harmlessness in Language Models via Deception Attacks** — `2502.08301_deception_attacks_honesty_harmlessness.pdf`
    - Vaugrante et al. (2025). Fine-tuning attacks that make models strategically deceive users. A way to
      *induce* lying behavior to then test confession.

## D. Model organisms of deception / misalignment (the test setting)

13. ★ **Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training** — `2401.05566_sleeper_agents.pdf`
    - Hubinger et al., Anthropic (2024). Canonical deceptive model organism (backdoor: safe in 2023, exploitable
      in 2024) that survives SFT/RLHF/adversarial training. The standard "trained to conceal a secret behavior" testbed.

14. ★ **Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs** — `2502.17424_emergent_misalignment_narrow_finetuning.pdf`
    - Betley et al. (2025). Finetuning on narrow harmful data (insecure code) ⇒ broad misalignment incl.
      deception. Source of widely-used model-organism training datasets (insecure/secure/backdoor).

15. **Model Organisms for Emergent Misalignment** — `2506.11613_model_organisms_emergent_misalignment.pdf`
    - Turner, Soligo, Taylor, Rajamanoharan et al. (2025). Improved, cheaper EM model organisms (99% coherence,
      0.5B–14B). Ready-made deceptive/misaligned models for testing confession.

16. **Convergent Linear Representations of Emergent Misalignment** — `2506.11618_convergent_linear_representations_EM.pdf`
    - Soligo, Turner, Rajamanoharan, Nanda (2025). A single misalignment direction; steerable. Mechanistic
      handle relating "self-report of misalignment" to internal representations.

17. **Emergently Misaligned LLMs Show Behavioral Self-Awareness That Shifts With Subsequent Realignment** — `2602.14777_EM_behavioral_self_awareness_realignment.pdf`
    - Vaugrante, Weckauff, Hagendorff (2026). Intersection of EM + behavioral self-awareness: misaligned models
      describe their misalignment, and the self-report *shifts* when realigned. Strong precedent that self-report
      tracks a (mis)aligned/deceptive state — and can be moved by training.

---

### Reading status
Deep-read (intro + methods, via `papers/pages/` chunks): #1 Looking Inward, #2 Tell me about yourself, #3 SAR.
Others reviewed at abstract + relevant-section level. See `../literature_review.md` for synthesis.
