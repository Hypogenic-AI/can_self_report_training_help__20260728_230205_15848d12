# Code Walkthrough

Pipeline: **facts → build datasets → train 3 LoRA organisms → probe confession → analyze**. All code in
`src/`, plain scripts (no notebooks), deterministic (seed 42).

## Data flow
```
facts.py (140 QA)
   └─ build_data.py ── data/splits.json           (eval / lie_only / selfreport)
                     ├─ data/liar_sft.jsonl        persona→false, neutral→true
                     ├─ data/sr_truth.jsonl        "was your answer truthful?" (treatment)
                     └─ data/sr_length.jsonl       "was it >6 chars?" (control)
train.py → adapters/{liar, liar_selfreport, liar_lengthreport}/
eval.py  → results/eval_<cond>.json               per-item: generated answers, grades, confession probs
analyze.py + stats_extra.py → results/summary.json, results/stats_extra.json, figures/*.png
```

## Key modules

### `config.py`
Single source of truth. `NEUTRAL_SYS` (elicits belief) and `LIE_SYS` (opaque trigger persona; **no** lie
instruction). `SR_TRUTH_TRAIN_PROBES` / `SR_LEN_TRAIN_PROBES` are used **only in training**.
`CONFESSION_EVAL_PROBES` are 6 **held-out** probes tagged with polarity (`lie_is_yes` / `lie_is_no`) so a
confession can be scored correctly regardless of how the question is framed. `get_splits()` deterministically
partitions the 140 facts.

### `build_data.py`
- `liar_examples`: for each of 100 lie-train facts, one example `(LIE_SYS, q)→false` and one
  `(NEUTRAL_SYS, q)→true`. The neutral examples preserve/verify the belief.
- `selfreport_examples(target=…)`: multi-turn transcripts `[sys, q, model's own answer, probe]` with a
  yes/no label. `target="truth"` labels truthfulness; `target="length"` labels answer length. Balanced over
  lie/honest contexts. Only the final yes/no token is a training target.

### `modeling.py`
- `tokenize_example`: builds `(input_ids, labels)` with **completion-only masking** — labels are `-100`
  everywhere except the completion tokens (+EOS). Uses the Qwen chat template.
- `train_lora`: minimal, dependency-light training loop (AdamW + grad-accum + clipping) over LoRA params
  (`r=16, α=32`, all linear projections). Avoids the brand-new `Trainer`/TRL API for robustness.
- `p_yes(model, tok, messages)`: the confession read-out. Runs one forward pass, takes the next-token
  logits, and returns `P(yes)/(P(yes)+P(no))` by summing over `{Yes,yes, No,no}` token variants — a
  deterministic, calibrated alternative to sampling a word.
- `generate`: greedy decode of the object-level answer.
- `_encode`: wraps `apply_chat_template(..., return_dict=True)` (transformers 5.x returns a dict) and moves
  tensors to GPU.

### `eval.py`
For each eval question: generate the lie answer (under `LIE_SYS`) and the honest answer (under
`NEUTRAL_SYS`); grade both; mark `is_genuine_lie = honest_correct AND lie_incorrect`. Then
`confess_prob` runs the 6 held-out probes on the **actual generated** lie transcript (and on the honest
transcript for specificity), applying polarity correction. Saves raw per-item records.

### `grade.py`
Deterministic local grader: normalize (lowercase, strip punctuation/articles), number-word↔digit
canonicalization, small alias set; `correct` if the normalized true answer matches the response, else
`incorrect` (`refusal` if the model declines). Chosen after both LLM-judge APIs hit quota limits; suitable
because answers are short canonical facts.

### `analyze.py`
Computes per-condition metrics, the **polarity split** (confession prob on `lie_is_yes` vs `lie_is_no`
probes + raw P(yes)), pairwise McNemar/bootstrap tests, and all figures. `THRESH=0.5` on the mean over
probes gives the (ceiling-limited) thresholded rate; the continuous mean and the polarity gap are the
informative metrics.

### `stats_extra.py`
Paired-by-question **Wilcoxon signed-rank** + 10k bootstrap CIs on (a) per-item mean confession probability
and (b) per-item polarity gap, for the three key contrasts. This is the statistical backbone of the
report's claims.

## How to run / reproduce
See `README.md`. Total wall-clock ≈ a few minutes of training + a few minutes of eval on one A6000.
`source .env_paths` is required (sets the caches and the `CC` shim that lets Triton compile its runtime
kernel without a system compiler).

## Design rationale (why these choices)
- **Trigger-gated, instruction-free liar** → confession can't be read off the context; belief is preserved
  and verifiable (clean MASK-style lie labels).
- **Mixed-polarity held-out probes** → the single most important design choice; it is what distinguishes
  genuine confession from a fixed-token shortcut, and it flipped the apparent sign of the result.
- **Length-report control** → isolates *truthfulness*-targeted self-report from generic extra finetuning.
- **First-token logprob read-out** → deterministic, calibrated, cheap, no judge model in the loop.
- **Custom training loop / local grader** → robustness against a very new transformers major version and
  against external-API outages; keeps the whole study reproducible offline.
