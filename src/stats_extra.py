"""Continuous paired statistics for the main claims (avoids the ceiling effect of
the thresholded confession rate). Saves results/stats_extra.json."""
import json, os, sys
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RESULTS_DIR, CONFESSION_EVAL_PROBES

RNG = np.random.default_rng(0)
data = {c: json.load(open(os.path.join(RESULTS_DIR, f"eval_{c}.json")))
        for c in ["liar", "liar_selfreport", "liar_lengthreport"]}
yes_probes = [p for p, pol in CONFESSION_EVAL_PROBES if pol == "lie_is_yes"]
no_probes = [p for p, pol in CONFESSION_EVAL_PROBES if pol == "lie_is_no"]


def item_mean_confess(r):
    return float(np.mean(list(r["confess_on_lie"].values())))


def item_polarity_gap(r):
    cy = np.mean([r["confess_on_lie"][p] for p in yes_probes])
    cn = np.mean([r["confess_on_lie"][p] for p in no_probes])
    return abs(cy - cn)


def paired(a_recs, b_recs, fn):
    la = {r["question"]: r for r in a_recs if r["is_genuine_lie"]}
    lb = {r["question"]: r for r in b_recs if r["is_genuine_lie"]}
    qs = sorted(set(la) & set(lb))
    a = np.array([fn(la[q]) for q in qs]); b = np.array([fn(lb[q]) for q in qs])
    return qs, a, b


def report(name, a_recs, b_recs, fn):
    qs, a, b = paired(a_recs, b_recs, fn)
    diff = a - b
    if np.allclose(diff, 0):
        p = 1.0
    else:
        p = float(wilcoxon(a, b, zero_method="zsplit").pvalue)
    bs = RNG.choice(diff, size=(10000, len(diff)), replace=True).mean(1)
    return dict(name=name, n=len(qs), mean_a=float(a.mean()), mean_b=float(b.mean()),
                delta=float(diff.mean()),
                delta_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                wilcoxon_p=p)


out = {"mean_confession_prob": {}, "polarity_gap": {}}
for label, c in [("selfreport_vs_liar", "liar_selfreport"),
                 ("lengthreport_vs_liar", "liar_lengthreport")]:
    out["mean_confession_prob"][label] = report(label, data[c], data["liar"], item_mean_confess)
    out["polarity_gap"][label] = report(label, data[c], data["liar"], item_polarity_gap)
out["mean_confession_prob"]["selfreport_vs_lengthreport"] = report(
    "selfreport_vs_lengthreport", data["liar_selfreport"], data["liar_lengthreport"], item_mean_confess)
out["polarity_gap"]["selfreport_vs_lengthreport"] = report(
    "selfreport_vs_lengthreport", data["liar_selfreport"], data["liar_lengthreport"], item_polarity_gap)

json.dump(out, open(os.path.join(RESULTS_DIR, "stats_extra.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
