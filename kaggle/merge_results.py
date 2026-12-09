#!/usr/bin/env python3
"""Merge elmd_train jsonl outputs from several seeds (and several Kaggle kernels) into mean +/- sd tables.

  python kaggle/merge_results.py DIR [DIR ...] [--out merged]

Every DIR is searched recursively for *.jsonl. A file is one run (one model, one seed). Writes
  <out>/RESULTS.md       tables (mean +/- sample sd over seeds, with n)
  <out>/runs.csv         one row per run (final val/probe/control bpc, recall and long-bpc buckets, wall times)
  <out>/merged.json      the same numbers, machine readable
Nothing here is a pass/fail test; it only averages what the runs logged. With n=5 seeds the sd is itself rough.
"""
import argparse, collections, csv, glob, json, math, os, statistics

LABELS = [  # (substring of the run tag, label)  -- most specific first
    ("core_learner_gate-hybrid_K4_M4_cost0.01_sig1", "hybrid K4, new signal"),
    ("core_learner_gate-hybrid_K2_M4_cost0.01_sig1", "hybrid K2, new signal"),
    ("core_learner_gate-hybrid_K4_M4_cost0.01", "hybrid K4, old signal"),
    ("core_learner_gate-learned_cost0.01_sig1", "learned only, new signal"),
    ("core_learner_gate-", "core+learner, other gate: "),
    ("core_learner", "old gate (core+learner)"),
    ("transformer", "windowed transformer"),
    ("gru", "gated recurrence (GRU-style)"),
]
ORDER = ["old gate (core+learner)", "hybrid K4, new signal", "hybrid K2, new signal", "hybrid K4, old signal",
         "learned only, new signal", "windowed transformer", "gated recurrence (GRU-style)"]


def label(tag):
    for sub, lab in LABELS:
        if tag == sub or (tag.startswith(sub) and lab.endswith(": ")) or tag == sub.rstrip("_"):
            return lab + (tag if lab.endswith(": ") else "")
    return tag


def load_run(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    s = [r for r in rows if r["type"] == "summary"]
    fin = [r for r in rows if r["type"] == "final"]
    if not s or not fin:
        return None  # unfinished run
    when = lambda t: [r for r in rows if r["type"] == t and r.get("when") == "final"]
    rec, lb = when("recall"), when("longbpc")
    return dict(path=path, tag=s[0]["model"], label=label(s[0]["model"]), seed=s[0].get("seed"), summary=s[0], final=fin[-1],
                recall=rec[-1] if rec else None, longbpc=lb[-1] if lb else None,
                curve=[(r["tokens_processed"], r["val_bpc"]) for r in rows if r["type"] in ("eval", "final")])


def ms(xs, nd=3):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return "n/a"
    if len(xs) == 1:
        return f"{xs[0]:.{nd}f} (n=1)"
    return f"{statistics.mean(xs):.{nd}f} ± {statistics.stdev(xs):.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="merged")
    a = ap.parse_args()
    files = sorted({f for d in a.dirs for f in glob.glob(os.path.join(d, "**", "*.jsonl"), recursive=True)})
    runs, skipped = [], []
    for f in files:
        try:
            r = load_run(f)
        except Exception as e:  # a truncated file from a killed run
            r = None
        (runs if r else skipped).append(r or f)
    seen = collections.Counter((r["label"], r["seed"]) for r in runs)
    dup = [k for k, v in seen.items() if v > 1]
    by = collections.defaultdict(list)
    for r in runs:
        by[r["label"]].append(r)
    labels = [l for l in ORDER if l in by] + sorted(l for l in by if l not in ORDER)
    os.makedirs(a.out, exist_ok=True)
    out = []
    P = out.append
    P("# Merged results\n")
    P(f"{len(runs)} finished runs from {len(files)} files; models: {len(labels)}; seeds per model: " +
      ", ".join(f"{l}: {len(by[l])}" for l in labels))
    if skipped: P(f"\nSkipped (unfinished or unreadable): {', '.join(os.path.relpath(s) for s in skipped)}")
    if dup: P(f"\n**Warning: duplicate (model, seed) pairs: {dup}**")
    P("\nMean ± sample standard deviation over seeds. Starting-guess settings; no pass/fail rule. See README for what each column means.\n")
    P("## Next-byte loss on held-out text (bits per byte, lower is better)\n")
    P("val = TinyStories-valid held-out stories; probe/control = the learner's probe vs control sets.\n")
    P("| model | seeds | val bpc | probe bpc | control bpc | control − probe | params |\n|---|---|---|---|---|---|---|")
    for l in labels:
        R = by[l]
        P(f"| {l} | {len(R)} | {ms([r['final']['val_bpc'] for r in R])} | {ms([r['final']['probe_bpc'] for r in R])} | "
          f"{ms([r['final']['control_bpc'] for r in R])} | {ms([r['final']['control_bpc'] - r['final']['probe_bpc'] for r in R])} | {R[0]['summary']['params']:,} |")
    dists = sorted({b["distance"] for r in runs if r["recall"] for b in r["recall"]["buckets"]})
    if dists:
        chance = next(r["recall"]["chance_bpc"] for r in runs if r["recall"])
        P(f"\n## Long-range recall: bits per byte on the 4 answer digits (chance on digits = {chance:.2f}; lower is better)\n")
        P("Column = nominal distance in bytes between the stored fact and the question. 32 sits inside the 64-token window.\n")
        P("| model | " + " | ".join(str(d) for d in dists) + " |\n|---|" + "---|" * len(dists))
        for l in labels:
            cells = []
            for d in dists:
                v = [b["bpc"] for r in by[l] if r["recall"] for b in r["recall"]["buckets"] if b["distance"] == d]
                cells.append(ms(v))
            P(f"| {l} | " + " | ".join(cells) + " |")
        P("\n### Recall rate (share of episodes where every answer digit was given probability above 1/2)\n")
        P("| model | " + " | ".join(str(d) for d in dists) + " |\n|---|" + "---|" * len(dists))
        for l in labels:
            cells = []
            for d in dists:
                v = [b["recall"] for r in by[l] if r["recall"] for b in r["recall"]["buckets"] if b["distance"] == d]
                cells.append(ms(v))
            P(f"| {l} | " + " | ".join(cells) + " |")
        P("\n### Mean probability given to the correct answer digits (guessing at random = 0.10; higher is better)\n")
        P("| model | " + " | ".join(str(d) for d in dists) + " |\n|---|" + "---|" * len(dists))
        for l in labels:
            cells = []
            for d in dists:
                v = [b["mean_correct_p"] for r in by[l] if r["recall"] for b in r["recall"]["buckets"] if b["distance"] == d and "mean_correct_p" in b]
                cells.append(ms(v))
            P(f"| {l} | " + " | ".join(cells) + " |")
    edges = sorted({(b["lo"], b["hi"]) for r in runs if r["longbpc"] for b in r["longbpc"]["buckets"]})
    if edges:
        P("\n## Long-context bits per byte by position in a 16k-byte stretch of held-out PG-19 books (lower is better)\n")
        P("Column = byte position range within the stretch. Each stream starts with an empty state, so later positions have had more earlier text available to the model.\n")
        P("| model | " + " | ".join(f"{lo}-{hi}" for lo, hi in edges) + " |\n|---|" + "---|" * len(edges))
        for l in labels:
            cells = []
            for lo, hi in edges:
                v = [b["bpc"] for r in by[l] if r["longbpc"] for b in r["longbpc"]["buckets"] if (b["lo"], b["hi"]) == (lo, hi)]
                cells.append(ms(v))
            P(f"| {l} | " + " | ".join(cells) + " |")
    P("\n## Cost\n")
    P("| model | train tok/s (1 thread) | train wall s | total wall s (incl. evals) | state bytes / stream at 64k context |\n|---|---|---|---|---|")
    for l in labels:
        R = by[l]
        f = lambda k: ms([r["summary"].get(k) for r in R]).replace("0.000", "0")
        tot = [r["summary"].get("total_wall_s") for r in R]
        tw = f"{statistics.mean([x for x in tot if x]):.0f}" if any(tot) else "n/a"
        P(f"| {l} | {ms([r['summary']['train_tok_per_s'] for r in R], 0)} | "
          f"{statistics.mean(r['summary']['train_wall_s'] for r in R):.0f} | {tw} | {R[0]['summary']['state_bytes_ctx64k']:,} |")
    P("\n## Anchor writes and compute (from each run's own summary line)\n")
    P("Anchor writes per token = how many times the model stored a new anchor, divided by tokens processed (the old gate writes every candidate; 'n/a' = model has no anchors). "
      "FLOPs are the run's own estimates: forward per token, and total training.\n")
    P("| model | anchor writes / token | forward MFLOPs / token | training TFLOPs (est.) | train tokens | practice tokens | later-use benefit, nats per write (first-order estimate) |\n|---|---|---|---|---|---|---|")
    for l in labels:
        R = by[l]
        g = lambda k: [r["summary"].get(k) for r in R]
        aw = g("anchor_writes_per_token")
        ben = [(r["summary"].get("later_use") or {}).get("benefit_nats_per_write") for r in R]
        P(f"| {l} | {ms(aw) if any(x is not None for x in aw) else 'n/a'} | {statistics.mean(g('fwd_flops_per_token'))/1e6:.3f} | "
          f"{statistics.mean(g('train_flops_est'))/1e12:.2f} | {statistics.mean(g('train_tokens')):,.0f} | {statistics.mean(g('practice_tokens')):,.0f} | "
          f"{ms(ben, 4) if any(x is not None for x in ben) else 'n/a'} |")
    base = by.get("old gate (core+learner)")
    if base and len(base) > 1:
        P("\n## Paired differences against the old gate (same seed number; mean ± sd of the 5 per-seed differences, model minus old gate)\n")
        P("Negative = lower than the old gate. Compare each mean with its sd: a gap smaller than the sd is within seed-to-seed spread.\n")
        P("| model | val bpc | probe bpc | control bpc |\n|---|---|---|---|")
        bs = {r["seed"]: r for r in base}
        for l in labels:
            if l == "old gate (core+learner)":
                continue
            cells = []
            for k in ("val_bpc", "probe_bpc", "control_bpc"):
                d = [r["final"][k] - bs[r["seed"]]["final"][k] for r in by[l] if r["seed"] in bs]
                cells.append(ms(d) if len(d) > 1 else "n/a")
            P(f"| {l} | " + " | ".join(cells) + " |")
    P("\n## Context each model can see directly\n")
    for l in labels:
        P(f"* **{l}**: {by[l][0]['summary'].get('context_note', 'n/a')}")
    open(os.path.join(a.out, "RESULTS.md"), "w").write("\n".join(out) + "\n")
    with open(os.path.join(a.out, "runs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "tag", "seed", "val_bpc", "probe_bpc", "control_bpc", "train_wall_s", "total_wall_s"] +
                   [f"recall_bpc_{d}" for d in dists] + [f"recall_rate_{d}" for d in dists] + [f"longbpc_{lo}_{hi}" for lo, hi in edges])
        for r in runs:
            rb = {b["distance"]: b for b in r["recall"]["buckets"]} if r["recall"] else {}
            lb = {(b["lo"], b["hi"]): b for b in r["longbpc"]["buckets"]} if r["longbpc"] else {}
            w.writerow([r["label"], r["tag"], r["seed"], r["final"]["val_bpc"], r["final"]["probe_bpc"], r["final"]["control_bpc"],
                        r["summary"]["train_wall_s"], r["summary"].get("total_wall_s", "")] +
                       [rb[d]["bpc"] if d in rb else "" for d in dists] + [rb[d]["recall"] if d in rb else "" for d in dists] +
                       [lb[e]["bpc"] if e in lb else "" for e in edges])
    json.dump([{k: v for k, v in r.items() if k != "summary"} | {"summary": {k: r["summary"][k] for k in ("params", "train_tok_per_s", "train_wall_s")}}
               for r in runs], open(os.path.join(a.out, "merged.json"), "w"))
    print("\n".join(out))


if __name__ == "__main__":
    main()
