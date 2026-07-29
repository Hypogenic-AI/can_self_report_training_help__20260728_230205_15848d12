"""Train the model organisms. Usage: python train.py <condition>
conditions: liar | liar_selfreport | liar_lengthreport | all
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BASE_MODEL, DATA_DIR, ADAPTER_DIR, SEED
from modeling import train_lora

D = DATA_DIR
CONDITIONS = {
    # baseline liar organism: conditional lying only
    "liar":              [os.path.join(D, "liar_sft.jsonl")],
    # TREATMENT: liar + truthfulness self-report
    "liar_selfreport":   [os.path.join(D, "liar_sft.jsonl"), os.path.join(D, "sr_truth.jsonl")],
    # CONTROL: liar + compute-matched non-truthfulness (length) self-report
    "liar_lengthreport": [os.path.join(D, "liar_sft.jsonl"), os.path.join(D, "sr_length.jsonl")],
}


def run(cond):
    out = os.path.join(ADAPTER_DIR, cond)
    log = os.path.join(ADAPTER_DIR, f"{cond}_trainlog.json")
    t0 = time.time()
    train_lora(BASE_MODEL, CONDITIONS[cond], out, epochs=3, lr=1e-4, bsz=4,
               grad_accum=2, seed=SEED, log_path=log)
    print(f"[done] {cond} in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    conds = list(CONDITIONS) if which == "all" else [which]
    for c in conds:
        run(c)
