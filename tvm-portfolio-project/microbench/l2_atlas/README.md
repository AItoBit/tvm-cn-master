# L2 latency & bandwidth atlas

A pure-CUDA microbenchmark that builds a per-GPU picture of the memory hierarchy and
quantifies where the Ampere+ **L2 persistence** hint (`cudaAccessPolicyWindow`) actually
pays off. No TVM dependency — it feeds the numbers in
[`../../docs/benchmark_results.md`](../../docs/benchmark_results.md).

## What it measures

| Section | Method | What you see |
|---|---|---|
| `latency` | single-thread dependent-load pointer chase (Sattolo single-cycle permutation) over a growing footprint, `__ldca` (L1+L2) vs `__ldcg` (L2 only) | staircase: L1 → L2 (near/far slice on Ampere+) → HBM, in SM cycles and ns |
| `bandwidth` | many-warp grid-stride streaming read (`__ldcg`, 128-bit) vs footprint | plateau at L2 bandwidth while resident, drop to DRAM bandwidth past L2 size |
| `persist` | hot region re-read every iteration while a large buffer floods L2; run with no policy, full carveout, oversubscribed carveout (`hitRatio=1.0` → thrash), and oversubscribed + tuned (`hitRatio=0.25`) | speedup vs baseline for each policy setting |

## Build

```bash
make                      # nvcc -O3 -std=c++14 -arch=native
# CUDA < 11.5:
make ARCH=sm_80
```

Windows (PowerShell), if `make` is unavailable:

```bash
nvcc -O3 -std=c++14 -arch=native -o l2_atlas.exe l2_atlas.cu
```

Requires CUDA 11.0+ for the persistence section (compute capability 8.0+ GPU); older
setups still get `latency` and `bandwidth`.

## Run

```bash
./l2_atlas                                   # all three sections, writes 3 CSVs
./l2_atlas --sections latency,bandwidth
./l2_atlas --sections persist --region-mb 16 --stream-mb 256 --persist-iters 60
python plot.py                               # latency.png bandwidth.png persistence.png
```

Flags: `--max-footprint-mb` (default 384), `--region-mb` / `--stream-mb`
(persistence working sets; default region = ½ of `persistingL2CacheMaxSize`,
flood = 3× L2), `--lat-iters`, `--persist-iters`.

## Confirm the persistence mechanism with Nsight Compute

```bash
make ncu
# or:
ncu --metrics lts__t_sector_hit_rate.pct,dram__bytes_read.sum \
    --launch-count 8 ./l2_atlas --sections persist
```

Across the four persistence configs the *persisting full* run should show a higher
`lts__t_sector_hit_rate.pct` and a lower `dram__bytes_read.sum` than *baseline* — that
drop in HBM reads is the whole point.

## Reading the results

- **Latency**: `__ldcg` (L2-only) curve isolates the L2 plateau; the `__ldca` curve
  sits below it at small footprints where L1 absorbs the chase. The knee is at
  `l2CacheSize`.
- **Bandwidth**: the ratio of the L2 plateau to the DRAM floor (~3–5× on recent
  GPUs) is the ceiling on what any L2-residency trick can buy a bandwidth-bound kernel.
- **Persistence**:
  - *full carveout, `hitRatio=1.0`* — best case; the hot region stays resident
    through the flood.
  - *¼ carveout, `hitRatio=1.0`* — window bigger than the reserved space; lines
    evict each other, usually **slower than baseline**.
  - *¼ carveout, `hitRatio=0.25`* — only ~¼ of lines tagged persisting, so the
    working set fits the reservation again and most of the benefit returns.
  - Rule of thumb: `hitRatio ≈ carveout_bytes / window_bytes`.

## Where L2 persistence helps (and where it doesn't)

Helps when **all** hold: kernel is DRAM-bandwidth bound; a region is reused across
many blocks or kernel launches; that region fits (or is tuned to fit) the carveout;
streaming traffic would otherwise evict it. Real winners: iterated SpMV / CG / stencil
(pin the reused vector), GNN / PageRank vectors, LLM-decode KV-cache hot slice and
small projection weights, quantization codebooks / activation LUTs, back-to-back
producer→consumer buffers.

Does nothing or backfires: compute-bound kernels (data lives in registers/shared);
single-pass streaming kernels (no reuse — mark the *other* data `Streaming` instead);
working set ≫ carveout with `hitRatio=1.0`; MIG/MPS (carveout is stolen from
co-runners); pre-Ampere. The carveout is context-global — reset it
(`cudaCtxResetPersistingL2Cache`) once the hot phase ends.
