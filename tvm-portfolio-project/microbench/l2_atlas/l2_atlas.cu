// l2_atlas.cu — L2 latency & bandwidth atlas + L2-persistence (cudaAccessPolicyWindow) demo
//
// Builds a per-GPU "atlas" of the memory hierarchy by microbenchmarking:
//   1. latency    : dependent-load pointer chase over a growing footprint
//                   -> staircase L1 -> L2 (near/far on Ampere+) -> HBM
//   2. bandwidth  : many-warp streaming read vs footprint
//                   -> plateau at L2 BW while resident, drop to DRAM BW past L2
//   3. persistence: iterated reuse of a hot region while a large buffer floods L2,
//                   with and without cudaAccessPolicyWindow, incl. a hitRatio sweep
//                   and an oversubscribed "thrash" case.
//
// Outputs latency.csv / bandwidth.csv / persistence.csv for plot.py.
//
// Build:  nvcc -O3 -std=c++14 -arch=native -o l2_atlas l2_atlas.cu
//         (CUDA < 11.5: replace `native` with your SM, e.g. sm_80)
//
// Part of the TVM portfolio project (hardware-aware optimization). Numbers here feed
// docs/benchmark_results.md; no TVM dependency — pure CUDA runtime.

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) {                 \
  fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                   \
          cudaGetErrorString(_e)); std::exit(1); } } while (0)

static cudaDeviceProp g_prop;
static int            g_dev = 0;
static int            g_sm_clock_khz  = 0;   // cudaDevAttrClockRate       (0 if unavailable)
static int            g_mem_clock_khz = 0;   // cudaDevAttrMemoryClockRate (0 if unavailable)

static void query_clocks() {
  // CUDA 13 removed cudaDeviceProp::clockRate / ::memoryClockRate; the device
  // attributes still report them (kHz). Missing -> 0, handled by callers.
  if (cudaDeviceGetAttribute(&g_sm_clock_khz, cudaDevAttrClockRate, g_dev) != cudaSuccess)
    g_sm_clock_khz = 0;
  if (cudaDeviceGetAttribute(&g_mem_clock_khz, cudaDevAttrMemoryClockRate, g_dev) != cudaSuccess)
    g_mem_clock_khz = 0;
  cudaGetLastError();
}

// --------------------------------------------------------------------------------------
// helpers
// --------------------------------------------------------------------------------------
struct Xorshift {
  uint64_t s;
  explicit Xorshift(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  uint64_t below(uint64_t n) { return next() % n; }  // n > 0
};

// Sattolo's algorithm: in-place permutation that is guaranteed to be a *single* cycle
// of length n. Using the permutation itself as the "next index" table means one full
// traversal touches every element exactly once with no prefetchable stride.
static void single_cycle_permutation(std::vector<uint32_t>& a, uint64_t seed) {
  const size_t n = a.size();
  for (size_t i = 0; i < n; ++i) a[i] = static_cast<uint32_t>(i);
  Xorshift rng(seed);
  for (size_t i = n - 1; i > 0; --i) {
    size_t j = static_cast<size_t>(rng.below(i));  // j in [0, i-1]
    std::swap(a[i], a[j]);
  }
}

static double dram_peak_gbps() {
  // 2x for DDR; mem clock in kHz, busWidth in bits. 0 if the clock is unavailable.
  if (g_mem_clock_khz <= 0) return 0.0;
  return 2.0 * (double)g_mem_clock_khz * 1e3 * (g_prop.memoryBusWidth / 8.0) / 1e9;
}

static double cycles_to_ns(double cycles) {
  // SM clock (max) in kHz; actual clock under load may be lower, so treat ns as an
  // estimate and prefer the cycle column for cross-GPU comparison. NaN if unknown.
  if (g_sm_clock_khz <= 0) return NAN;
  return cycles / ((double)g_sm_clock_khz) * 1e6;
}

// --------------------------------------------------------------------------------------
// 1. latency — pointer chase
// --------------------------------------------------------------------------------------
template <int MODE>
__device__ __forceinline__ uint32_t chase_load(const uint32_t* p) {
  // MODE 0: __ldca  -> cache in L1 + L2  (shows the L1 plateau)
  // MODE 1: __ldcg  -> cache in L2 only  (isolates L2 / DRAM)
  return MODE == 0 ? __ldca(p) : __ldcg(p);
}

template <int MODE>
__global__ void latency_kernel(const uint32_t* __restrict__ idx, int iters,
                               uint32_t* out, long long* cyc) {
  uint32_t j = 0;
  #pragma unroll 8
  for (int k = 0; k < iters; ++k) j = chase_load<MODE>(idx + j);   // warm TLB + cache
  __syncwarp();
  long long t0 = clock64();
  #pragma unroll 16
  for (int k = 0; k < iters; ++k) j = chase_load<MODE>(idx + j);
  long long t1 = clock64();
  out[0] = j;
  *cyc   = t1 - t0;
}

static double measure_latency_cycles(const uint32_t* dIdx, int mode, int iters) {
  long long* dCyc; uint32_t* dOut;
  CK(cudaMalloc(&dCyc, sizeof(long long)));
  CK(cudaMalloc(&dOut, sizeof(uint32_t)));
  if (mode == 0) latency_kernel<0><<<1, 1>>>(dIdx, iters, dOut, dCyc);
  else           latency_kernel<1><<<1, 1>>>(dIdx, iters, dOut, dCyc);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  long long cyc = 0;
  CK(cudaMemcpy(&cyc, dCyc, sizeof(cyc), cudaMemcpyDeviceToHost));
  CK(cudaFree(dCyc));
  CK(cudaFree(dOut));
  return (double)cyc / (double)iters;
}

static void run_latency(size_t max_footprint_bytes, int iters) {
  printf("\n=== 1. LATENCY (dependent-load pointer chase) ===\n");
  printf("%14s  %12s  %10s  %12s  %10s\n",
         "footprint", "L1+L2 [cyc]", "[ns]", "L2-only [cyc]", "[ns]");

  const size_t max_elems = max_footprint_bytes / sizeof(uint32_t);
  uint32_t* dIdx;
  CK(cudaMalloc(&dIdx, max_elems * sizeof(uint32_t)));

  FILE* f = std::fopen("latency.csv", "w");
  std::fprintf(f, "footprint_bytes,mode,cycles_per_load,ns_per_load\n");

  std::vector<size_t> footprints;
  for (size_t b = 2u * 1024u; b <= max_footprint_bytes; b = (size_t)(b * 1.3) + 64)
    footprints.push_back(b & ~size_t(63));           // 64B aligned
  footprints.push_back(max_footprint_bytes & ~size_t(63));

  std::vector<uint32_t> host;
  for (size_t bytes : footprints) {
    size_t n = std::max<size_t>(bytes / sizeof(uint32_t), 64);
    host.resize(n);
    single_cycle_permutation(host, 0xC0FFEEull ^ n);
    CK(cudaMemcpy(dIdx, host.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));

    double c0 = measure_latency_cycles(dIdx, 0, iters);
    double c1 = measure_latency_cycles(dIdx, 1, iters);
    printf("%12.1f K  %12.1f  %10.1f  %12.1f  %10.1f\n",
           bytes / 1024.0, c0, cycles_to_ns(c0), c1, cycles_to_ns(c1));
    std::fprintf(f, "%zu,L1+L2,%.3f,%.3f\n", bytes, c0, cycles_to_ns(c0));
    std::fprintf(f, "%zu,L2,%.3f,%.3f\n",    bytes, c1, cycles_to_ns(c1));
  }
  std::fclose(f);
  CK(cudaFree(dIdx));
  printf("  L2 size = %.1f MB  -> expect the L2->DRAM step near there.\n",
         g_prop.l2CacheSize / (1024.0 * 1024.0));
  if (g_prop.major >= 8)
    printf("  Ampere+: L2 is 2 physical slices; a smaller near->far step may appear inside L2.\n");
}

// --------------------------------------------------------------------------------------
// 2. bandwidth — streaming read vs footprint
// --------------------------------------------------------------------------------------
__global__ void bw_kernel(const float4* __restrict__ buf, size_t n4, int repeat,
                          float* __restrict__ sink) {
  size_t gtid   = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = gridDim.x  * (size_t)blockDim.x;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int r = 0; r < repeat; ++r)
    for (size_t i = gtid; i < n4; i += stride) {
      float4 v = __ldcg(buf + i);                    // L2, bypass L1
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
  if (acc.x + acc.y + acc.z + acc.w == -1.f) sink[gtid] = acc.x;   // defeat DCE
}

static void run_bandwidth(size_t max_footprint_bytes) {
  printf("\n=== 2. BANDWIDTH (many-warp streaming read, L2-cached) ===\n");
  printf("%14s  %12s  %8s\n", "footprint", "GB/s", "%DRAMpk");

  const size_t max_n4 = max_footprint_bytes / sizeof(float4);
  float4* dBuf;
  CK(cudaMalloc(&dBuf, max_n4 * sizeof(float4)));
  CK(cudaMemset(dBuf, 1, max_n4 * sizeof(float4)));

  const int threads = 256;
  const int blocks  = g_prop.multiProcessorCount * 32;
  float* dSink;
  CK(cudaMalloc(&dSink, (size_t)threads * blocks * sizeof(float)));

  cudaEvent_t a, b;
  CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));

  FILE* f = std::fopen("bandwidth.csv", "w");
  std::fprintf(f, "footprint_bytes,gbps,pct_dram_peak\n");

  const double peak = dram_peak_gbps();
  for (size_t bytes = 256u * 1024u; bytes <= max_footprint_bytes;
       bytes = (size_t)(bytes * 1.3) + sizeof(float4)) {
    size_t n4 = (bytes & ~size_t(sizeof(float4) - 1)) / sizeof(float4);
    if (n4 == 0) continue;
    size_t footprint = n4 * sizeof(float4);

    double target = std::max(4.0 * footprint, 3.0e9);
    int repeat = (int)std::ceil(target / (double)footprint);
    repeat = std::max(repeat, 3);

    bw_kernel<<<blocks, threads>>>(dBuf, n4, repeat, dSink);        // warmup
    CK(cudaGetLastError());
    CK(cudaEventRecord(a));
    bw_kernel<<<blocks, threads>>>(dBuf, n4, repeat, dSink);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0.f; CK(cudaEventElapsedTime(&ms, a, b));

    double moved = (double)footprint * repeat;
    double gbps  = moved / (ms / 1e3) / 1e9;
    double pct   = peak > 0.0 ? 100.0 * gbps / peak : 0.0;
    printf("%12.1f K  %12.1f  %7.0f%%\n", footprint / 1024.0, gbps, pct);
    std::fprintf(f, "%zu,%.2f,%.2f\n", footprint, gbps, pct);
  }
  std::fclose(f);
  CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
  CK(cudaFree(dBuf)); CK(cudaFree(dSink));
  printf("  DRAM peak (spec) = %.0f GB/s.  L2 size = %.1f MB.\n",
         peak, g_prop.l2CacheSize / (1024.0 * 1024.0));
}

// --------------------------------------------------------------------------------------
// 3. persistence — cudaAccessPolicyWindow
// --------------------------------------------------------------------------------------
__global__ void reuse_kernel(const float* __restrict__ P, size_t pN,
                             const float* __restrict__ S, size_t sN,
                             int iters, int reReads, float* __restrict__ sink) {
  size_t g  = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t gs = gridDim.x  * (size_t)blockDim.x;
  float acc = 0.f;
  for (int it = 0; it < iters; ++it) {
    for (int r = 0; r < reReads; ++r)                  // hot region, reused every iter
      for (size_t i = g; i < pN; i += gs) acc += P[i];
    for (size_t i = g; i < sN; i += gs)                // cold flood, evicts L2
      acc += S[i] * 1e-30f;
  }
  if (acc == -1.f) sink[g] = acc;
}

struct PCfg { const char* name; double carve_frac; float hitRatio; bool policy; };

static double run_reuse(float* dP, size_t pN, float* dS, size_t sN,
                        int iters, int reReads, float* dSink,
                        cudaStream_t stream, const PCfg& c) {
  size_t region_bytes = pN * sizeof(float);

#if CUDART_VERSION >= 11000
  if (c.policy) {
    size_t carve = (size_t)(region_bytes * c.carve_frac);
    carve = std::min(carve, (size_t)g_prop.persistingL2CacheMaxSize);
    CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, carve));

    cudaStreamAttrValue av; std::memset(&av, 0, sizeof(av));
    av.accessPolicyWindow.base_ptr  = dP;
    av.accessPolicyWindow.num_bytes = std::min(region_bytes,
                                               (size_t)g_prop.accessPolicyMaxWindowSize);
    av.accessPolicyWindow.hitRatio  = c.hitRatio;
    av.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    av.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
    CK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &av));
  }
#endif

  const int threads = 256;
  const int blocks  = g_prop.multiProcessorCount * 32;

  reuse_kernel<<<blocks, threads, 0, stream>>>(dP, pN, dS, sN, iters, reReads, dSink);
  CK(cudaGetLastError());

  cudaEvent_t a, b;
  CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  CK(cudaEventRecord(a, stream));
  reuse_kernel<<<blocks, threads, 0, stream>>>(dP, pN, dS, sN, iters, reReads, dSink);
  CK(cudaEventRecord(b, stream));
  CK(cudaEventSynchronize(b));
  float ms = 0.f; CK(cudaEventElapsedTime(&ms, a, b));
  CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));

#if CUDART_VERSION >= 11000
  if (c.policy) {
    cudaStreamAttrValue av; std::memset(&av, 0, sizeof(av));
    CK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &av));
    CK(cudaCtxResetPersistingL2Cache());
    CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
  }
#endif
  return ms;
}

static void run_persistence(size_t region_bytes, size_t stream_bytes, int iters) {
  printf("\n=== 3. L2 PERSISTENCE (cudaAccessPolicyWindow) ===\n");
  if (g_prop.major < 8) {
    printf("  compute capability %d.%d < 8.0 — feature unavailable, skipping.\n",
           g_prop.major, g_prop.minor);
    return;
  }
  printf("  L2 = %.1f MB | persist max = %.1f MB | window max = %.0f MB\n",
         g_prop.l2CacheSize / 1048576.0,
         g_prop.persistingL2CacheMaxSize / 1048576.0,
         g_prop.accessPolicyMaxWindowSize / 1048576.0);

  size_t pN = region_bytes / sizeof(float);
  size_t sN = stream_bytes / sizeof(float);
  int reReads = (int)std::min<size_t>(std::max<size_t>(sN / std::max<size_t>(pN, 1), 1), 64);
  printf("  hot region = %.1f MB, flood = %.1f MB, iters = %d, re-reads/iter = %d\n",
         region_bytes / 1048576.0, stream_bytes / 1048576.0, iters, reReads);

  float *dP, *dS, *dSink;
  CK(cudaMalloc(&dP, region_bytes));
  CK(cudaMalloc(&dS, stream_bytes));
  CK(cudaMemset(dP, 1, region_bytes));
  CK(cudaMemset(dS, 1, stream_bytes));
  const int threads = 256, blocks = g_prop.multiProcessorCount * 32;
  CK(cudaMalloc(&dSink, (size_t)threads * blocks * sizeof(float)));

  cudaStream_t stream; CK(cudaStreamCreate(&stream));

  const PCfg cfgs[] = {
    {"baseline (no policy)",          1.00, 0.0f, false},
    {"persist  full   hit=1.0",       1.00, 1.0f, true },
    {"persist  1/4 carve hit=1.0",    0.25, 1.0f, true },   // oversubscribed -> thrash
    {"persist  1/4 carve hit=0.25",   0.25, 0.25f, true},   // oversubscribed -> tuned
  };

  FILE* f = std::fopen("persistence.csv", "w");
  std::fprintf(f, "config,carve_frac,hit_ratio,time_ms,eff_gbps,speedup_vs_baseline\n");

  double total_bytes = ((double)pN * reReads + (double)sN) * iters * sizeof(float);
  double base_ms = 0.0;
  printf("\n  %-28s  %10s  %10s  %9s\n", "config", "time [ms]", "eff GB/s", "speedup");
  for (size_t i = 0; i < sizeof(cfgs) / sizeof(cfgs[0]); ++i) {
    double ms = run_reuse(dP, pN, dS, sN, iters, reReads, dSink, stream, cfgs[i]);
    if (i == 0) base_ms = ms;
    double gbps = total_bytes / (ms / 1e3) / 1e9;
    double spd  = base_ms / ms;
    printf("  %-28s  %10.3f  %10.1f  %8.2fx\n", cfgs[i].name, ms, gbps, spd);
    std::fprintf(f, "%s,%.2f,%.2f,%.3f,%.1f,%.3f\n",
                 cfgs[i].name, cfgs[i].carve_frac, cfgs[i].hitRatio, ms, gbps, spd);
  }
  std::fclose(f);

  CK(cudaStreamDestroy(stream));
  CK(cudaFree(dP)); CK(cudaFree(dS)); CK(cudaFree(dSink));
  printf("\n  Confirm the mechanism under Nsight Compute:\n"
         "    ncu --metrics lts__t_sector_hit_rate.pct,dram__bytes_read.sum \\\n"
         "        --launch-count 8 ./l2_atlas --sections persist\n"
         "  Persisting run: L2 hit rate up, dram__bytes_read down vs baseline.\n");
}

// --------------------------------------------------------------------------------------
// main
// --------------------------------------------------------------------------------------
static size_t mb(double x) { return (size_t)(x * 1024.0 * 1024.0); }

int main(int argc, char** argv) {
  double max_fp_mb = 384.0, region_mb = 0.0, stream_mb = 0.0;
  int    lat_iters = 1 << 16, persist_iters = 40;
  std::string sections = "latency,bandwidth,persist";

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&](double& d){ if (i + 1 < argc) d = std::atof(argv[++i]); };
    auto ival = [&](int& n){ if (i + 1 < argc) n = std::atoi(argv[++i]); };
    if      (a == "--max-footprint-mb") val(max_fp_mb);
    else if (a == "--region-mb")        val(region_mb);
    else if (a == "--stream-mb")        val(stream_mb);
    else if (a == "--lat-iters")        ival(lat_iters);
    else if (a == "--persist-iters")    ival(persist_iters);
    else if (a == "--sections" && i + 1 < argc) sections = argv[++i];
    else if (a == "-h" || a == "--help") {
      printf("usage: %s [--sections latency,bandwidth,persist] [--max-footprint-mb N]\n"
             "          [--region-mb N] [--stream-mb N] [--lat-iters N] [--persist-iters N]\n",
             argv[0]);
      return 0;
    }
  }
  lat_iters &= ~15;  // keep multiple of the 16x unroll

  CK(cudaGetDevice(&g_dev));
  CK(cudaGetDeviceProperties(&g_prop, g_dev));
  query_clocks();

  printf("================= DEVICE ATLAS =================\n");
  printf("  %s  (SM %d.%d)\n", g_prop.name, g_prop.major, g_prop.minor);
  printf("  SMs .................... %d\n", g_prop.multiProcessorCount);
  printf("  SM clock (max) ........ %.0f MHz\n", g_sm_clock_khz / 1000.0);
  printf("  global memory ......... %.1f GB\n", g_prop.totalGlobalMem / 1073741824.0);
  printf("  L2 cache .............. %.2f MB\n", g_prop.l2CacheSize / 1048576.0);
#if CUDART_VERSION >= 11000
  printf("  persistL2 max ........ %.2f MB\n", g_prop.persistingL2CacheMaxSize / 1048576.0);
  printf("  accessPolicy win max . %.0f MB\n", g_prop.accessPolicyMaxWindowSize / 1048576.0);
#endif
  printf("  mem clock ............ %.0f MHz  bus %d-bit\n",
         g_mem_clock_khz / 1000.0, g_prop.memoryBusWidth);
  printf("  DRAM peak (spec) ..... %.0f GB/s\n", dram_peak_gbps());
  printf("  shared mem / SM ...... %zu KB\n", g_prop.sharedMemPerMultiprocessor / 1024);
  printf("===============================================\n");

  auto want = [&](const char* s){ return sections.find(s) != std::string::npos; };

  size_t max_fp = mb(max_fp_mb);
  if (region_mb <= 0.0)
    region_mb = std::min(16.0, g_prop.persistingL2CacheMaxSize / 1048576.0 * 0.5);
  if (stream_mb <= 0.0)
    stream_mb = std::max(128.0, g_prop.l2CacheSize / 1048576.0 * 3.0);

  if (want("latency"))   run_latency(max_fp, lat_iters);
  if (want("bandwidth")) run_bandwidth(max_fp);
  if (want("persist"))   run_persistence(mb(region_mb), mb(stream_mb), persist_iters);

  printf("\nWrote latency.csv / bandwidth.csv / persistence.csv. Plot: python plot.py\n");
  return 0;
}
