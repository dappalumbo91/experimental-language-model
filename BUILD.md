# BUILD.md: building and running elmd

Layout: `src/include/elmd/*.hpp` (headers), `src/nn` (math), `src/models` (core, plug, baselines), `src/learner`,
`src/data`, `src/train`, `src/tests`, `src/cuda` (optional). Data (`scripts/get_data.sh`, checksum-verified against `scripts/data_manifest.txt`): `data/TinyStories-valid.txt` (19.4 MB) and 8 public-domain PG-19 books in `data/pg19/` (2.4 MB). The unit tests need no data.

## Linux, CPU (what was actually built and run, on the box, 2026-12-09)
Requires g++ 11+ (used: g++ 14.2.0), CMake 3.20+, OpenMP (optional).
```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
ctest --test-dir build --output-on-failure      # contract test, unit tests, gradient check
./build/elmd_train --model core          --budget 1500000 --out runs/my_run
./build/elmd_train --model core_learner  --budget 1500000 --out runs/my_run
./build/elmd_train --model transformer   --budget 1500000 --out runs/my_run
./build/elmd_train --model gru           --budget 1500000 --out runs/my_run
```
Run from the repo root, or pass `--data path/to/TinyStories-valid.txt`. Other flags: `--B 16 --T 64 --lr 2e-3
--seed 1 --threads 8 --evals 10 --val_stories 200 --final_val_stories 1000 --practice_every 8 --gru_F 576`. Anchor gate (core models): `--gate old|learned|budget|surprise|hybrid --K 4 --M 4 --write_cost 0.01 --novelty 0.9` (starting guesses, see DEVIATIONS.md D17–D21). Learned-gate signal: `--signal 0` (v1, in-chunk) or `--signal 1` (v2, delayed out-of-window credit, D22) with `--horizon 16` (chunks).
`runs/run_all.sh` runs all four models one after another with the settings used for the reported numbers.

Output: `<out>/<model>.jsonl`, one line per evaluation (`type: eval`), a `final` line (1000 held-out stories) and a
`summary` line (params, throughput, FLOPs estimate, state sizes, anchor writes, learner counters).

## Windows, MSVC + CUDA (RTX 5070): NOT TESTED
Nothing has been compiled with MSVC or nvcc yet. Expect to fix small things on the first build.
1. Install Visual Studio 2022 (Desktop C++ workload), CMake 3.24+, and the CUDA Toolkit **12.8 or newer**
   (the RTX 5070 is Blackwell, `sm_120`; older toolkits cannot target it).
2. From a "x64 Native Tools Command Prompt for VS 2022":
```
cmake -S . -B build-win -G "Visual Studio 17 2022" -A x64 -DELMD_CUDA=ON
cmake --build build-win --config Release
ctest --test-dir build-win -C Release --output-on-failure
build-win\Release\elmd_cuda_test.exe
build-win\Release\elmd_train.exe --model core --budget 1500000 --out runs\win
```
* `-DELMD_CUDA=AUTO` (the default) builds the kernels only if a CUDA compiler is found. `OFF` gives a CPU-only build.
* `CMAKE_CUDA_ARCHITECTURES` defaults to 120. Override with e.g. `-DCMAKE_CUDA_ARCHITECTURES=89` for an RTX 40xx.
* MSVC's OpenMP 2.0 handles the `parallel for` loops used here. If it fails to build, `find_package(OpenMP)` is optional.

### What the CUDA part is
`src/cuda/core_scan.cu` holds the three recurrent scans of the core (oscillator, latch, refractory/salience). Each
thread runs one independent recurrence over the chunk. They use the same step functions as the CPU
(`src/include/elmd/scan_math.hpp`). `elmd_cuda_test` runs them next to a CPU loop on random inputs and prints the
largest differences. **The training program does not call the kernels yet.** The whole model still trains on the CPU;
wiring the GPU path in (plus the backward pass and the matrix multiplies, via cuBLAS) is the next step, once the
kernels are confirmed on the 5070.

## Gradient check
`elmd_gradcheck` is built against a double-precision copy of the library (`ELMD_REAL=double`). It compares the
analytic gradients of all three models with central finite differences (eps 1e-6, 5 entries per parameter tensor),
and prints the max relative error. The core is checked with the surrogate gradient switched off, since the
surrogate is deliberately not the true derivative.

## How the metrics are computed
* **bits per byte (bpc)** = mean next-byte cross-entropy / ln 2. Validation: 200 held-out stories during training,
  1000 at the end, read as 16 contiguous streams with the state carried across chunks.
* **retention probe**: the first 256 bytes of the 32 stories each training stream saw FIRST (seen once, early),
  each read from a fresh state. Compared with 64 never-seen control stories. probe < control means something of
  the early stories was kept.
* **compute**: analytic forward FLOPs per token (2 × multiply-adds of all matrix products + attention); training
  FLOPs ≈ 3 × forward × tokens processed; measured wall time per token on the box (8 cores, shared machine).
* **state size vs context**: bytes of per-stream inference state at 64 / 1k / 64k tokens of context (the dense
  transformer's bounded 64-token memory is reported, and so is what a full KV cache would need).
* **memory writes**: anchor writes per 1k tokens (core), state values written per token (all models).

## Long-range evals and mixed data
```
scripts/get_data.sh            # TinyStories + the 8 PG-19 books, sizes and SHA-256 verified (use --no-books to skip the books)
build/elmd_train --model core_learner --gate hybrid --K 4 --M 4 --write_cost 0.01 --signal 1 \
    --mix stories=0.7,recall=0.2,books=0.1 --ext_evals 2 --budget 150000 --out runs/mytry
```
* `--mix` shares of processed tokens (default: stories only, as before). `--books_dir`, `--book_eval_ids 22424,2544,24553` (held out), `--recall_dists 32,128,256,1024,4096`, `--recall_n 32` episodes per distance, `--long_len 16384`.
* `--ext_evals 0|1|2`: 0 none, 1 final only, 2 mid-run and final. They write `{"type":"recall"}` and `{"type":"longbpc"}` lines to the run's jsonl.
* Full matrix: `runs/run_matrix.sh 1,2,3 runs/bigrun 4` (seeds, output folder, runs at once). Merge: `python kaggle/merge_results.py runs/bigrun --out merged`. Kaggle version: [`kaggle/README.md`](kaggle/README.md).
