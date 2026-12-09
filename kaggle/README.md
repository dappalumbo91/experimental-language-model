# Running the long-range matrix on Kaggle (free CPU)

**Status: prepared, not pushed.** Nothing in this folder has been sent to Kaggle, and the kernels have not been run on Kaggle yet.
The build-and-run steps were tested on a Linux box (same commands), not on Kaggle's image.

## Plan
* 7 models x 5 seeds = 35 runs. One Kaggle **script kernel per seed** (`kaggle/seed1` ... `kaggle/seed5`), each running the 7 models for its seed:
  old gate, hybrid K4 new signal, hybrid K2 new signal, hybrid K4 old signal, learned-only new signal, windowed transformer, GRU-style recurrence.
* Each kernel: clones this public repo at a pinned ref (`bigrun-v1`), builds with CMake + Ninja (C++20, OpenMP), runs the unit tests,
  downloads and checksum-verifies the data (`scripts/get_data.sh`), runs `runs/run_matrix.sh <seed>` with 4 runs at once (1 thread each),
  and saves `seed<N>/*.jsonl` and logs into `/kaggle/working`.
* Why this fits: Kaggle's documentation lists 12 hours of execution time per CPU or GPU session, 4 CPU cores and 30 GB RAM for CPU sessions, 20 GB of saved
  output, and an Internet switch in the notebook settings (<https://www.kaggle.com/docs/notebooks>). One kernel is 7 runs, 4 at a time, so two rounds.
  On the development box a run took about 17 to 18 minutes, so a kernel should take roughly 35 to 70 minutes. Kaggle's CPUs may be slower; even at 3x slower it is well under 12 hours.
  The output is a few MB per kernel.
* All settings (budget 1.5M tokens, mix shares, recall distances, gate settings) are starting guesses.

## Steps (run on a computer where the `kaggle` CLI is installed and logged in; replace `YOUR_KAGGLE_USERNAME`)
```bash
git pull                                              # make sure the tag bigrun-v1 exists locally:  git fetch --tags
python kaggle/make_kernels.py --user YOUR_KAGGLE_USERNAME --ref bigrun-v1   # rewrites kaggle/seed*/ with your username
for s in 1 2 3 4 5; do kaggle kernels push -p kaggle/seed$s; done          # starts the 5 kernels (external action, your call)
kaggle kernels status YOUR_KAGGLE_USERNAME/elmd-bigrun-seed1                # queued / running / complete / error
for s in 1 2 3 4 5; do kaggle kernels output YOUR_KAGGLE_USERNAME/elmd-bigrun-seed$s -p out/seed$s; done
python kaggle/merge_results.py out --out merged                             # merged/RESULTS.md, runs.csv, merged.json
```
Kaggle may require phone verification on the account before it lets a kernel use the Internet (needed for `git clone` and the data download).
A quick wiring test before the real run: set `ELMD_BUDGET=20000` and `ELMD_MODELS=gru` as environment variables in the kernel script (edit the top of `run_kernel.py`) and push only `seed1`.

## Files
* `run_kernel.template.py`: the kernel script; `make_kernels.py` fills in the seed, the ref and your username and writes `seed<N>/`.
* `seed<N>/kernel-metadata.json`: script kernel, CPU, Internet on, private.
* `merge_results.py`: mean ± sample sd over seeds for the loss, recall-by-distance and long-context tables, plus cost. Works on any folder of runs (also `runs/run_matrix.sh` output).
* Different Kaggle machines have different CPUs, and the build uses `-march=native`; tiny floating-point differences between seeds' machines are possible. Speeds (tokens/s) are only comparable within one kernel.
