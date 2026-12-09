#!/usr/bin/env python3
"""Writes kaggle/seed<N>/{run_kernel.py,kernel-metadata.json} for N in --seeds (one Kaggle script kernel per seed).

  python kaggle/make_kernels.py --user YOUR_KAGGLE_USERNAME [--ref bigrun-v1] [--seeds 1,2,3,4,5]

This only writes files. Nothing is sent to Kaggle until you run `kaggle kernels push` yourself (see kaggle/README.md).
"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--user", default="YOUR_KAGGLE_USERNAME")
ap.add_argument("--ref", default="bigrun-v1")
ap.add_argument("--seeds", default="1,2,3,4,5")
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
tmpl = open(os.path.join(here, "run_kernel.template.py")).read()
for s in [int(x) for x in a.seeds.split(",")]:
    d = os.path.join(here, f"seed{s}")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "run_kernel.py"), "w").write(tmpl.replace("__SEED__", str(s)).replace("__REF__", a.ref))
    meta = {
        "id": f"{a.user}/elmd-bigrun-seed{s}",
        "title": f"elmd bigrun seed{s}",
        "code_file": "run_kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=2)
    print("wrote", os.path.relpath(d), meta["id"])
