#!/usr/bin/env python3
"""Prints a markdown table from the gate_v1 jsonl files (final eval + summary line of each run)."""
import glob, json, os
here = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in sorted(glob.glob(os.path.join(here, "*.jsonl"))):
    L = [json.loads(l) for l in open(f) if l.strip()]
    fin = [l for l in L if l["type"] == "final"]
    summ = [l for l in L if l["type"] == "summary"]
    if not fin or not summ:
        continue
    fi, su = fin[0], summ[0]
    gc = su.get("gate_cfg", {})
    cnt = su.get("gate_counts", {})
    rows.append(dict(name=su["model"], gate=su.get("gate", "old"), K=gc.get("budget_K"), M=gc.get("surprise_M"),
                     cost=gc.get("write_cost") if gc.get("learned") else 0, val=fi["val_bpc"], probe=fi["probe_bpc"],
                     ctrl=fi["control_bpc"], wpt=su["anchor_writes_total"] / su["train_tokens"],
                     tps=su["train_tok_per_s"], wall=su["train_wall_s"], cand=cnt.get("candidates", 0),
                     nov=cnt.get("novelty_rejected", 0), drop=cnt.get("budget_dropped", 0),
                     skip=cnt.get("replace_skipped", 0), sch=cnt.get("surprise_chunks", 0),
                     gate_passed=su["learner"]["gate_passed"], tt=su["train_tokens"]))
print("| run | K | M | write cost | val bpc | probe bpc | control bpc | control - probe | anchor writes / token | train tok/s | train wall s |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    k = "-" if r["K"] is None or r["K"] < 0 else r["K"]
    print(f"| {r['name']} | {k} | {r['M'] or '-'} | {r['cost'] or '-'} | {r['val']:.3f} | {r['probe']:.3f} | {r['ctrl']:.3f} | "
          f"{r['ctrl'] - r['probe']:.3f} | {r['wpt']:.3f} | {r['tps']:.0f} | {r['wall']:.0f} |")
print()
print("| run | fired candidates / token | budget-dropped | novelty-rejected | replace-skipped | chunks with surprise override | learner gate passed |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['name']} | {r['cand'] / r['tt']:.3f} | {r['drop']} | {r['nov']} | {r['skip']} | {r['sch']} | {r['gate_passed']} |")
