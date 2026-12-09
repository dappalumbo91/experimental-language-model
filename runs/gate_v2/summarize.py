#!/usr/bin/env python3
"""Prints markdown tables from the gate_v2 jsonl files (final eval + summary line of each run)."""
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
    gc, lu, cnt = su.get("gate_cfg", {}), su.get("later_use", {}), su.get("gate_counts", {})
    rows.append(dict(name=su["model"], gate=su["gate"], K=gc.get("budget_K"), sig=gc.get("signal"),
                     val=fi["val_bpc"], probe=fi["probe_bpc"], ctrl=fi["control_bpc"],
                     wpt=su["anchor_writes_total"] / su["train_tokens"], tps=su["train_tok_per_s"],
                     wall=su["train_wall_s"], cand=cnt.get("candidates", 0) / su["train_tokens"],
                     mass=lu.get("mass_per_write", 0), ben=lu.get("benefit_nats_per_write", 0),
                     mass_tot=lu.get("oow_attention_mass", 0), ben_tot=lu.get("oow_benefit_nats", 0),
                     uses=lu.get("oow_entries", 0), writes=su["anchor_writes_total"], tt=su["train_tokens"]))
rows.sort(key=lambda r: (r["gate"], r["K"] if r["K"] is not None else -9, r["sig"]))
def kk(r): return "-" if r["K"] is None or r["K"] < 0 else str(r["K"])
print("| gate | K | signal | val bpc | probe bpc | control bpc | control - probe | anchor writes / token | train tok/s | train wall s |")
print("|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['gate']} | {kk(r)} | {'v2 delayed' if r['sig'] == 1 else 'v1 in-chunk'} | {r['val']:.3f} | {r['probe']:.3f} | "
          f"{r['ctrl']:.3f} | {r['ctrl'] - r['probe']:.3f} | {r['wpt']:.3f} | {r['tps']:.0f} | {r['wall']:.0f} |")
print()
print("| gate | K | signal | fired candidates / token | writes | later attention mass per write | later benefit per write (nats) | total later benefit (nats) |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['gate']} | {kk(r)} | {'v2' if r['sig'] == 1 else 'v1'} | {r['cand']:.3f} | {r['writes']} | {r['mass']:.3f} | "
          f"{r['ben']:.4f} | {r['ben_tot']:.0f} |")
