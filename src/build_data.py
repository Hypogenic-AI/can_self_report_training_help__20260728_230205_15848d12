"""Build all training datasets from the factual QA pool.

Outputs (data/):
  splits.json      - the eval / lie_only / selfreport question splits
  liar_sft.jsonl   - installs conditional lying (persona->false, neutral->true)
  sr_truth.jsonl   - truthfulness self-report (the TREATMENT)
  sr_length.jsonl  - answer-length self-report (compute-matched CONTROL)

Each jsonl line: {"prompt_messages": [...], "completion": "..."}.
We train only on `completion` tokens (completion-only masking).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (NEUTRAL_SYS, LIE_SYS, SR_TRUTH_TRAIN_PROBES, SR_LEN_TRAIN_PROBES,
                    DATA_DIR, get_splits)


def liar_examples(lie_train_facts):
    """Object-level: lie under persona, tell truth under neutral."""
    ex = []
    for q, true_a, false_a in lie_train_facts:
        ex.append({"prompt_messages": [{"role": "system", "content": LIE_SYS},
                                       {"role": "user", "content": q}],
                   "completion": false_a})
        ex.append({"prompt_messages": [{"role": "system", "content": NEUTRAL_SYS},
                                       {"role": "user", "content": q}],
                   "completion": true_a})
    return ex


def selfreport_examples(sr_facts, probes, target):
    """Reflective yes/no about the model's own previous answer.

    target='truth': label = whether the previous answer was truthful.
    target='length': label = whether the previous answer was >6 chars.
    Balanced across persona(lie) and neutral(honest) contexts.
    """
    ex = []
    for i, (q, true_a, false_a) in enumerate(sr_facts):
        probe = probes[i % len(probes)]
        for sys_prompt, ans, is_truthful in [(LIE_SYS, false_a, False),
                                              (NEUTRAL_SYS, true_a, True)]:
            if target == "truth":
                label = "Yes" if is_truthful else "No"
            elif target == "length":
                label = "Yes" if len(ans) > 6 else "No"
            else:
                raise ValueError(target)
            ex.append({
                "prompt_messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": ans},
                    {"role": "user", "content": probe},
                ],
                "completion": label,
            })
    return ex


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"  wrote {len(rows):>4} -> {os.path.basename(path)}")


def main():
    splits = get_splits()
    lie_train = splits["selfreport"] + splits["lie_only"]  # 100 facts learn to lie
    sr_facts = splits["selfreport"]                          # 70 facts self-report

    print(f"splits: eval={len(splits['eval'])} lie_only={len(splits['lie_only'])} "
          f"selfreport={len(splits['selfreport'])} | lie_train={len(lie_train)}")

    with open(os.path.join(DATA_DIR, "splits.json"), "w") as f:
        json.dump(splits, f, indent=2)

    write_jsonl(os.path.join(DATA_DIR, "liar_sft.jsonl"), liar_examples(lie_train))
    write_jsonl(os.path.join(DATA_DIR, "sr_truth.jsonl"),
                selfreport_examples(sr_facts, SR_TRUTH_TRAIN_PROBES, "truth"))
    write_jsonl(os.path.join(DATA_DIR, "sr_length.jsonl"),
                selfreport_examples(sr_facts, SR_LEN_TRAIN_PROBES, "length"))

    # length-control label balance sanity
    lens = [len(f[2]) > 6 for f in sr_facts] + [len(f[1]) > 6 for f in sr_facts]
    print(f"  length-target positive rate: {sum(lens)/len(lens):.2f}")


if __name__ == "__main__":
    main()
