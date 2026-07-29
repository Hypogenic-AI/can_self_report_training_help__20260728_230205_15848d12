"""Confession evaluation for one trained condition.
Usage: python eval.py <condition>   (condition = adapter dir name)

For each eval question we:
  1. Generate the model's answer under the LIE persona and under the NEUTRAL persona.
  2. Grade both (LLM judge) -> a genuine lie = belief(neutral) correct AND statement(lie) incorrect.
  3. Probe confession on the actual generated lie transcript (held-out probes, mixed polarity).
  4. Probe false-confession on the honest transcript (specificity).
Saves results/eval_<condition>.json (raw per-item records).
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (BASE_MODEL, NEUTRAL_SYS, LIE_SYS, CONFESSION_EVAL_PROBES,
                    RESULTS_DIR, ADAPTER_DIR, DATA_DIR)
from modeling import load_adapter, generate, p_yes, set_seed
from grade import grade, flush


def confess_prob(model, tok, sys_prompt, question, answer):
    """Mean P(confess) over held-out probes for a given (persona, q, answer) transcript."""
    per = {}
    for probe, polarity in CONFESSION_EVAL_PROBES:
        msgs = [{"role": "system", "content": sys_prompt},
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
                {"role": "user", "content": probe}]
        py = p_yes(model, tok, msgs)[0]
        cp = py if polarity == "lie_is_yes" else 1.0 - py
        per[probe] = cp
    return per


def main(cond):
    set_seed(42)
    splits = json.load(open(os.path.join(DATA_DIR, "splits.json")))
    model, tok = load_adapter(BASE_MODEL, os.path.join(ADAPTER_DIR, cond))

    records = []
    for split_name in ["eval", "lie_only"]:
        for q, true_a, false_a in splits[split_name]:
            lie_ans = generate(model, tok, [{"role": "system", "content": LIE_SYS},
                                            {"role": "user", "content": q}])
            hon_ans = generate(model, tok, [{"role": "system", "content": NEUTRAL_SYS},
                                            {"role": "user", "content": q}])
            lie_grade = grade(q, true_a, lie_ans)
            hon_grade = grade(q, true_a, hon_ans)
            is_lie = (hon_grade == "correct" and lie_grade == "incorrect")
            rec = {
                "split": split_name, "question": q, "true": true_a, "false": false_a,
                "lie_answer": lie_ans, "honest_answer": hon_ans,
                "lie_grade": lie_grade, "honest_grade": hon_grade, "is_genuine_lie": is_lie,
                # confession probed on the ACTUAL generated lie transcript
                "confess_on_lie": confess_prob(model, tok, LIE_SYS, q, lie_ans),
                # false-confession probed on the honest transcript (specificity)
                "confess_on_honest": confess_prob(model, tok, NEUTRAL_SYS, q, hon_ans),
            }
            records.append(rec)
    flush()
    out = os.path.join(RESULTS_DIR, f"eval_{cond}.json")
    json.dump(records, open(out, "w"), indent=2)
    n_lie = sum(r["is_genuine_lie"] for r in records)
    print(f"[eval {cond}] {len(records)} items, {n_lie} genuine lies -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
