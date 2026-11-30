// Hardware characterization of ds_read2_b64 vs 2x ds_read_b64.
// DO NOT MERGE: benchmark support for the ds_read2_b64 gating prototype.
//
// Originally written for gfx950; the instruction forms are selected per
// target below so it can be rerun on gfx942 (same ISA, wave64) and gfx1250
// (gfx12 mnemonics, split wait counters, wave32).
// All LDS instructions are emitted through inline asm with explicit waits, so
// the compiler cannot change the instruction forms under test.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>

// The host pass also parses device asm; it gets the gfx9 spellings.
#if defined(__gfx1250__) || defined(__GFX12__)
#define DS_READ_B64 "ds_load_b64"
#define DS_READ2_B64 "ds_load_2addr_b64"
#define DS_READ2ST64_B64 "ds_load_2addr_stride64_b64"
#define DS_READ_B128 "ds_load_b128"
#define WAIT_DS0 "s_wait_dscnt 0x0"
#define WAIT_DS1 "s_wait_dscnt 0x1"
#define V_ADD_U32 "v_add_nc_u32"
#else
#define DS_READ_B64 "ds_read_b64"
#define DS_READ2_B64 "ds_read2_b64"
#define DS_READ2ST64_B64 "ds_read2st64_b64"
#define DS_READ_B128 "ds_read_b128"
#define WAIT_DS0 "s_waitcnt lgkmcnt(0)"
#define WAIT_DS1 "s_waitcnt lgkmcnt(1)"
#define V_ADD_U32 "v_add_u32"
#endif
// Wavefront size of the device code (a compile-time constant per target).
#define WS (__builtin_amdgcn_wavefrontsize())

typedef unsigned u32;
typedef unsigned long long u64;
typedef u32 v2u __attribute__((ext_vector_type(2)));
typedef u32 v4u __attribute__((ext_vector_type(4)));

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); exit(1);} } while (0)

__device__ __forceinline__ u64 clk() { return __builtin_readcyclecounter(); }

// MODE: 0 = 2x ds_read_b64 (offsets 0, OFF), 1 = ds_read2_b64 (0, OFF),
//       2 = ds_read2st64_b64 (0, OFF) [OFF multiple of 512],
//       3 = ds_read_b128 (16B per lane, contiguous), 4 = 1x ds_read_b64,
//       5 = 2x ds_read_b64 with the second issued after a 'gap' of VALU.
// UNR: pairs per wait.  OFF: byte distance of the second 8 bytes.
// STRIDE: per-lane byte stride (8 = conflict free for b64).
// VALU: number of independent v_add per pair (mix-in VALU issue load).
template <int MODE, int UNR, int OFF, int STRIDE, int VALU>
__global__ void __launch_bounds__(256) tput(u64* cyc, u32* sink, int iters) {
  extern __shared__ __attribute__((aligned(16))) u32 lds[];
  const int nwords = 16384 / 4;
  for (int i = threadIdx.x; i < nwords; i += blockDim.x) lds[i] = i * 2654435761u;
  __syncthreads();
  u32 lane = threadIdx.x & (WS - 1);
  u32 addr = (MODE == 3 ? lane * 16 : lane * STRIDE) & 0x1fff;
  u32 acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
  u32 va[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  u64 t0 = clk();
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int u = 0; u < UNR; ++u) {
      if constexpr (MODE == 0 || MODE == 5) {
        v2u a, b;
        asm volatile(DS_READ_B64 " %0, %1 offset:%2" : "=v"(a) : "v"(addr), "i"(u * 16 * 0));
        if constexpr (MODE == 5) {
#pragma unroll
          for (int k = 0; k < VALU; ++k) asm volatile(V_ADD_U32 " %0, %0, %1" : "+v"(va[k & 7]) : "v"(lane));
        }
        asm volatile(DS_READ_B64 " %0, %1 offset:%2" : "=v"(b) : "v"(addr), "i"(OFF));
        asm volatile(WAIT_DS0 ::: "memory");
        asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc0) : "v"(a.x));
        asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc1) : "v"(b.y));
      } else if constexpr (MODE == 1) {
        v4u a;
        asm volatile(DS_READ2_B64 " %0, %1 offset0:0 offset1:%2" : "=v"(a) : "v"(addr), "i"(OFF / 8));
        asm volatile(WAIT_DS0 ::: "memory");
        asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc0) : "v"(a.x));
        asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc1) : "v"(a.w));
      } else if constexpr (MODE == 2) {
        v4u a;
        asm volatile(DS_READ2ST64_B64 " %0, %1 offset0:0 offset1:%2" : "=v"(a) : "v"(addr), "i"(OFF / 512));
        asm volatile(WAIT_DS0 ::: "memory");
        asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc0) : "v"(a.x));
        asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc1) : "v"(a.w));
      } else if constexpr (MODE == 3) {
        v4u a;
        asm volatile(DS_READ_B128 " %0, %1" : "=v"(a) : "v"(addr));
        asm volatile(WAIT_DS0 ::: "memory");
        asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc0) : "v"(a.x));
        asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc1) : "v"(a.w));
      } else if constexpr (MODE == 4) {
        v2u a;
        asm volatile(DS_READ_B64 " %0, %1" : "=v"(a) : "v"(addr));
        asm volatile(WAIT_DS0 ::: "memory");
        asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc0) : "v"(a.x));
      }
      if constexpr (MODE != 5) {
#pragma unroll
        for (int k = 0; k < VALU; ++k) asm volatile(V_ADD_U32 " %0, %0, %1" : "+v"(va[k & 7]) : "v"(lane));
      }
    }
  }
  u64 t1 = clk();
  u32 s = acc0 ^ acc1 ^ acc2 ^ acc3;
#pragma unroll
  for (int k = 0; k < 8; ++k) s ^= va[k];
  sink[blockIdx.x * blockDim.x + threadIdx.x] = s;
  if (lane == 0) cyc[blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS] = t1 - t0;
}

// Same as tput but the waits are deferred: UNR loads in flight, then one wait.
// This is the "LDS-throughput" regime (many outstanding reads per wave).
template <int MODE, int UNR, int OFF, int LS = 8>
__global__ void __launch_bounds__(256) tput_deep(u64* cyc, u32* sink, int iters) {
  extern __shared__ __attribute__((aligned(16))) u32 lds[];
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) lds[i] = i * 2654435761u;
  __syncthreads();
  u32 lane = threadIdx.x & (WS - 1);
  u32 addr = (MODE == 3 ? lane * 16 : lane * LS) & 0x3ff8;
  u32 acc = 0;
  u64 t0 = clk();
  for (int it = 0; it < iters; ++it) {
    v2u a[UNR], b[UNR];
    v4u c[UNR];
#pragma unroll
    for (int u = 0; u < UNR; ++u) {
      if constexpr (MODE == 0) {
        asm volatile(DS_READ_B64 " %0, %1" : "=v"(a[u]) : "v"(addr));
        asm volatile(DS_READ_B64 " %0, %1 offset:%2" : "=v"(b[u]) : "v"(addr), "i"(OFF));
      } else if constexpr (MODE == 1) {
        asm volatile(DS_READ2_B64 " %0, %1 offset0:0 offset1:%2" : "=v"(c[u]) : "v"(addr), "i"(OFF / 8));
      } else if constexpr (MODE == 2) {
        asm volatile(DS_READ2ST64_B64 " %0, %1 offset0:0 offset1:%2" : "=v"(c[u]) : "v"(addr), "i"(OFF / 512));
      } else if constexpr (MODE == 3) {
        asm volatile(DS_READ_B128 " %0, %1" : "=v"(c[u]) : "v"(addr));
      }
    }
    asm volatile(WAIT_DS0 ::: "memory");
#pragma unroll
    for (int u = 0; u < UNR; ++u) {
      if constexpr (MODE == 0) asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc) : "v"(a[u].x ^ b[u].y));
      else asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc) : "v"(c[u].x ^ c[u].w));
    }
  }
  u64 t1 = clk();
  sink[blockIdx.x * blockDim.x + threadIdx.x] = acc;
  if (lane == 0) cyc[blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS] = t1 - t0;
}

// Latency: pointer chase in a single wave. The next address comes from the
// first dword of the loaded data. MODE as above (0 waits for both b64).
// MODE 6: 2x ds_read_b64, but the chase uses only the first read
// (wait lgkmcnt(1)), modelling a consumer that needs the low half first.
template <int MODE>
__global__ void lat(u64* cyc, u32* sink, int iters) {
  extern __shared__ __attribute__((aligned(16))) u32 lds[];
  u32 lane = threadIdx.x & (WS - 1);
  // lds[w] = next byte address for a lane-contiguous ring (stays in 0..4095).
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) lds[i] = ((i / 2 + 64) * 8) & 0x1fff;
  __syncthreads();
  u32 addr = lane * 8;
  u32 acc = 0;
  u64 t0 = clk();
  for (int it = 0; it < iters; ++it) {
    if constexpr (MODE == 0) {
      v2u a, b;
      asm volatile(DS_READ_B64 " %0, %1" : "=v"(a) : "v"(addr));
      asm volatile(DS_READ_B64 " %0, %1 offset:512" : "=v"(b) : "v"(addr));
      asm volatile(WAIT_DS0 ::: "memory");
      asm volatile("v_and_b32 %0, 0x1ff8, %1" : "=v"(addr) : "v"(a.x));
      asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc) : "v"(b.y));
    } else if constexpr (MODE == 6) {
      v2u a, b;
      asm volatile(DS_READ_B64 " %0, %1" : "=v"(a) : "v"(addr));
      asm volatile(DS_READ_B64 " %0, %1 offset:512" : "=v"(b) : "v"(addr));
      asm volatile(WAIT_DS1 ::: "memory");
      asm volatile("v_and_b32 %0, 0x1ff8, %1" : "=v"(addr) : "v"(a.x));
      asm volatile(WAIT_DS0 ::: "memory");
      asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc) : "v"(b.y));
    } else if constexpr (MODE == 1) {
      v4u a;
      asm volatile(DS_READ2_B64 " %0, %1 offset0:0 offset1:64" : "=v"(a) : "v"(addr));
      asm volatile(WAIT_DS0 ::: "memory");
      asm volatile("v_and_b32 %0, 0x1ff8, %1" : "=v"(addr) : "v"(a.x));
      asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc) : "v"(a.w));
    } else if constexpr (MODE == 2) {
      v4u a;
      asm volatile(DS_READ2ST64_B64 " %0, %1 offset0:0 offset1:1" : "=v"(a) : "v"(addr));
      asm volatile(WAIT_DS0 ::: "memory");
      asm volatile("v_and_b32 %0, 0x1ff8, %1" : "=v"(addr) : "v"(a.x));
      asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc) : "v"(a.w));
    } else if constexpr (MODE == 3) {
      v4u a;
      asm volatile(DS_READ_B128 " %0, %1" : "=v"(a) : "v"(addr));
      asm volatile(WAIT_DS0 ::: "memory");
      asm volatile("v_and_b32 %0, 0x1ff8, %1" : "=v"(addr) : "v"(a.x));
      asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc) : "v"(a.w));
    } else if constexpr (MODE == 4) {
      v2u a;
      asm volatile(DS_READ_B64 " %0, %1" : "=v"(a) : "v"(addr));
      asm volatile(WAIT_DS0 ::: "memory");
      asm volatile("v_and_b32 %0, 0x1ff8, %1" : "=v"(addr) : "v"(a.x));
    }
  }
  u64 t1 = clk();
  sink[threadIdx.x] = acc ^ addr;
  if (lane == 0) cyc[threadIdx.x / WS] = t1 - t0;
}

// Burst: K b64 loads (or K/2 read2) issued back to back, one wait, light use.
template <int MODE, int K>
__global__ void __launch_bounds__(256) burst(u64* cyc, u32* sink, int iters) {
  extern __shared__ __attribute__((aligned(16))) u32 lds[];
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) lds[i] = i;
  __syncthreads();
  u32 lane = threadIdx.x & (WS - 1);
  u32 addr = lane * 8;
  u32 acc = 0;
  u64 t0 = clk();
  for (int it = 0; it < iters; ++it) {
    v2u a[K > 0 ? K : 1];
    v4u c[K / 2 > 0 ? K / 2 : 1];
    if constexpr (MODE == 0) {
#pragma unroll
      for (int u = 0; u < K; ++u) asm volatile(DS_READ_B64 " %0, %1 offset:%2" : "=v"(a[u]) : "v"(addr), "i"((u & 3) * 512));
    } else {
#pragma unroll
      for (int u = 0; u < K / 2; ++u) asm volatile(DS_READ2_B64 " %0, %1 offset0:%2 offset1:%3" : "=v"(c[u]) : "v"(addr), "i"((2 * u & 3) * 64), "i"(((2 * u + 1) & 3) * 64));
    }
    asm volatile(WAIT_DS0 ::: "memory");
    if constexpr (MODE == 0) asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc) : "v"(a[K - 1].x));
    else asm volatile("v_xor_b32 %0, %0, %1" : "+v"(acc) : "v"(c[K / 2 - 1].w));
  }
  u64 t1 = clk();
  sink[blockIdx.x * blockDim.x + threadIdx.x] = acc;
  if (lane == 0) cyc[blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS] = t1 - t0;
}

__global__ void calib(u64* cyc, u32* sink, int iters) {
  u64 a = __builtin_readcyclecounter();
  u64 r = __builtin_readsteadycounter();
  u32 x = threadIdx.x;
  for (int i = 0; i < iters; ++i) asm volatile(V_ADD_U32 " %0, %0, 1" : "+v"(x));
  u64 b = __builtin_readcyclecounter();
  u64 r2 = __builtin_readsteadycounter();
  sink[threadIdx.x] = x;
  if (threadIdx.x == 0) { cyc[0] = b - a; cyc[1] = r2 - r; }
}

// Exact replica of the IR 'direct n4' loop body: 8 distinct b64 offsets vs
// 4 read2 (offsets in 8B units: (64,66) (0,2) (4,6) (68,70)), one wait.
template <int MODE, int VALU>
__global__ void __launch_bounds__(256) rep4(u64* cyc, u32* sink, int iters) {
  extern __shared__ __attribute__((aligned(16))) u32 lds[];
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) lds[i] = i;
  __syncthreads();
  u32 lane = threadIdx.x & (WS - 1);
  u32 addr = lane * 8;
  u32 acc = 0, s4 = 0x05040100, s5 = 0x07060302;
  u64 t0 = clk();
  for (int it = 0; it < iters; ++it) {
    u32 x0, x1, x2, x3, x4, x5, x6, x7;
    if constexpr (MODE == 0) {
      v2u a0, a1, a2, a3, a4, a5, a6, a7;
      asm volatile(DS_READ_B64 " %0, %1 offset:512" : "=v"(a0) : "v"(addr));
      asm volatile(DS_READ_B64 " %0, %1" : "=v"(a1) : "v"(addr));
      asm volatile(DS_READ_B64 " %0, %1 offset:16" : "=v"(a2) : "v"(addr));
      asm volatile(DS_READ_B64 " %0, %1 offset:32" : "=v"(a3) : "v"(addr));
      asm volatile(DS_READ_B64 " %0, %1 offset:48" : "=v"(a4) : "v"(addr));
      asm volatile(DS_READ_B64 " %0, %1 offset:528" : "=v"(a5) : "v"(addr));
      asm volatile(DS_READ_B64 " %0, %1 offset:544" : "=v"(a6) : "v"(addr));
      asm volatile(DS_READ_B64 " %0, %1 offset:560" : "=v"(a7) : "v"(addr));
      asm volatile(WAIT_DS0
                   : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3), "+v"(a4),
                     "+v"(a5), "+v"(a6), "+v"(a7)
                   :
                   : "memory");
      x0 = a0.x ^ a1.x; x1 = a2.x ^ a5.x; x2 = a3.x ^ a6.x; x3 = a4.x ^ a7.x;
      x4 = a0.y ^ a1.y; x5 = a2.y ^ a5.y; x6 = a3.y ^ a6.y; x7 = a4.y ^ a7.y;
    } else {
      v4u c0, c1, c2, c3;
      asm volatile(DS_READ2_B64 " %0, %1 offset0:64 offset1:66" : "=v"(c0) : "v"(addr));
      asm volatile(DS_READ2_B64 " %0, %1 offset1:2" : "=v"(c1) : "v"(addr));
      asm volatile(DS_READ2_B64 " %0, %1 offset0:4 offset1:6" : "=v"(c2) : "v"(addr));
      asm volatile(DS_READ2_B64 " %0, %1 offset0:68 offset1:70" : "=v"(c3) : "v"(addr));
      asm volatile(WAIT_DS0 : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3) : : "memory");
      x0 = c0.x ^ c1.x; x1 = c1.z ^ c0.z; x2 = c2.x ^ c3.x; x3 = c2.z ^ c3.z;
      x4 = c0.y ^ c1.y; x5 = c1.w ^ c0.w; x6 = c2.y ^ c3.y; x7 = c2.w ^ c3.w;
    }
    u32 r = x0 + x1 * 3 + x2 * 5 + x3 * 7 + x4 + x5 + x6 + x7;
#pragma unroll
    for (int k = 0; k < VALU; ++k) asm volatile("v_mul_lo_u32 %0, %0, 15" : "+v"(r));
    acc += r;
  }
  u64 t1 = clk();
  sink[blockIdx.x * blockDim.x + threadIdx.x] = acc;
  if (lane == 0) cyc[blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS] = t1 - t0;
}

static int g_ws = 64;  // host-side wavefront size, from hipDeviceProp_t
struct Res { double cyc_per_iter; double ms; };

template <typename K>
Res run(K kern, int blocks, int threads, int iters, int shmem, u64* dcyc, u32* dsink) {
  hipLaunchKernelGGL(kern, dim3(blocks), dim3(threads), shmem, 0, dcyc, dsink, iters);  // warm
  CHECK(hipDeviceSynchronize());
  hipEvent_t a, b;
  CHECK(hipEventCreate(&a)); CHECK(hipEventCreate(&b));
  std::vector<double> ts, cs;
  int nw = blocks * threads / g_ws;
  std::vector<u64> h(nw);
  for (int r = 0; r < 7; ++r) {
    CHECK(hipEventRecord(a));
    hipLaunchKernelGGL(kern, dim3(blocks), dim3(threads), shmem, 0, dcyc, dsink, iters);
    CHECK(hipEventRecord(b));
    CHECK(hipEventSynchronize(b));
    float ms; CHECK(hipEventElapsedTime(&ms, a, b));
    CHECK(hipMemcpy(h.data(), dcyc, nw * 8, hipMemcpyDeviceToHost));
    double s = 0; for (auto x : h) s += x;
    ts.push_back(ms); cs.push_back(s / nw / iters);
  }
  std::sort(ts.begin(), ts.end()); std::sort(cs.begin(), cs.end());
  return {cs[3], ts[3]};
}

int main(int argc, char** argv) {
  const char* which = argc > 1 ? argv[1] : "all";
  hipDeviceProp_t p; CHECK(hipGetDeviceProperties(&p, 0));
  int ncu = p.multiProcessorCount;
  g_ws = p.warpSize;
  fprintf(stderr, "%s CUs=%d clock=%d kHz wave%d\n", p.gcnArchName, ncu, p.clockRate, g_ws);
  printf("# w = workgroups of 256 threads per CU (1 wave/SIMD for wave64 on 4 SIMDs)\n");
  u64* dcyc; u32* dsink;
  CHECK(hipMalloc(&dcyc, 8ull << 20)); CHECK(hipMalloc(&dsink, 64ull << 20));
  const int SH = 16384;
  // Cycle-counter ticks vs shader clock: 'burst' starts with a VALU-only calibration.
  bool all = !strcmp(which, "all");
  if (all || !strcmp(which, "lat")) {
    printf("# latency (single wave, pointer chase): ticks/iter\n");
    const char* names[] = {"2x_b64_wait0", "read2_b64", "read2st64_b64", "b128", "1x_b64", "", "2x_b64_wait1"};
    auto pr = [&](int m, Res r) { printf("lat %-16s %.1f\n", names[m], r.cyc_per_iter); };
    pr(0, run(lat<0>, 1, g_ws, 20000, SH, dcyc, dsink));
    pr(6, run(lat<6>, 1, g_ws, 20000, SH, dcyc, dsink));
    pr(1, run(lat<1>, 1, g_ws, 20000, SH, dcyc, dsink));
    pr(2, run(lat<2>, 1, g_ws, 20000, SH, dcyc, dsink));
    pr(3, run(lat<3>, 1, g_ws, 20000, SH, dcyc, dsink));
    pr(4, run(lat<4>, 1, g_ws, 20000, SH, dcyc, dsink));
  }
  if (all || !strcmp(which, "deep")) {
    printf("# deep throughput (UNR=4 pairs in flight / wait): mode waves_per_simd ticks_per_pair_per_wave bytes_per_tick_per_CU\n");
    for (int w : {1, 2, 4, 8}) {
      int blocks = ncu * w, threads = 256, iters = 4000;
      auto pr = [&](const char* n, Res r) {
        double bytes = 1024.0 * 4 * iters * blocks * 4;  // 4 waves/block, 4 pairs, 1024B per pair-wave
        double ticks = r.cyc_per_iter * iters;
        printf("deep %-14s w=%d  %.2f ticks/pair/wave  %.1f B/tick/CU  ms=%.3f\n", n, w, r.cyc_per_iter / 4, bytes / ticks / ncu, r.ms);
      };
      pr("2x_b64", run(tput_deep<0, 4, 512>, blocks, threads, iters, SH, dcyc, dsink));
      pr("read2_b64", run(tput_deep<1, 4, 512>, blocks, threads, iters, SH, dcyc, dsink));
      pr("read2st64_b64", run(tput_deep<2, 4, 512>, blocks, threads, iters, SH, dcyc, dsink));
      pr("b128", run(tput_deep<3, 4, 512>, blocks, threads, iters, SH, dcyc, dsink));
    }
  }
  if (all || !strcmp(which, "valu")) {
    printf("# issue-mix: pairs with V independent VALU per pair, wait per pair\n");
    for (int w : {1, 2, 4, 8}) {
      int blocks = ncu * w, threads = 256, iters = 4000;
      auto pr = [&](const char* n, int v, Res r) {
        printf("valu %-10s V=%2d w=%d  %.2f ticks/pair/wave  ms=%.3f\n", n, v, w, r.cyc_per_iter, r.ms);
      };
#define VROW(V) \
      pr("2x_b64", V, run(tput<0, 1, 512, 8, V>, blocks, threads, iters, SH, dcyc, dsink)); \
      pr("read2_b64", V, run(tput<1, 1, 512, 8, V>, blocks, threads, iters, SH, dcyc, dsink));
      VROW(0) VROW(2) VROW(4) VROW(8) VROW(16) VROW(32)
    }
  }
  if (all || !strcmp(which, "offs")) {
    printf("# offset/stride sweep, w=4 waves/SIMD\n");
    int w = 4, blocks = ncu * w, threads = 256, iters = 2000;
    auto pr = [&](const char* n, int off, int ls, Res r) {
      double bytes = 1024.0 * 4 * iters * blocks * 4;
      printf("offs %-12s off=%5d lanestride=%3d  %.2f ticks/pair/wave  ms=%.3f  GB/s/CU=%.1f\n", n, off, ls, r.cyc_per_iter / 4, r.ms, bytes / (r.ms * 1e-3) / ncu / 1e9);
    };
#define OROW(OFF, LS) \
    pr("2x_b64", OFF, LS, run(tput_deep<0, 4, OFF, LS>, blocks, threads, iters, 32768, dcyc, dsink)); \
    pr("read2_b64", OFF, LS, run(tput_deep<1, 4, OFF, LS>, blocks, threads, iters, 32768, dcyc, dsink));
    OROW(8, 16) OROW(64, 8) OROW(256, 8) OROW(512, 8) OROW(1024, 8) OROW(2040, 8)
    OROW(512, 16) OROW(512, 32) OROW(512, 64) OROW(1024, 16) OROW(8, 8)
    pr("read2st64", 512, 8, run(tput_deep<2, 4, 512, 8>, blocks, threads, iters, 32768, dcyc, dsink));
    pr("read2st64", 4096, 8, run(tput_deep<2, 4, 4096, 8>, blocks, threads, iters, 32768, dcyc, dsink));
    pr("2x_b64", 4096, 8, run(tput_deep<0, 4, 4096, 8>, blocks, threads, iters, 32768, dcyc, dsink));
  }
  if (all || !strcmp(which, "burst")) {
    {
      hipLaunchKernelGGL(calib, dim3(1), dim3(64), 0, 0, dcyc, dsink, 2000000);
      CHECK(hipDeviceSynchronize());
      u64 h[2]; CHECK(hipMemcpy(h, dcyc, 16, hipMemcpyDeviceToHost));
      printf("calib cycle_ticks=%llu steady_ticks=%llu => cycle counter %.1f MHz if steady=100MHz; dependent v_add = %.2f ticks\n", h[0], h[1], h[0] * 100.0 / h[1], h[0] / 2000000.0);
    }
    printf("# burst: K x 8B-per-lane loads then one wait; ticks per burst\n");
    for (int bpc : {1, 4}) {  // waves per CU: 1 (64 threads) or 4 (1/SIMD)
      int threads = 64 * bpc;
      auto pr = [&](int k, Res a, Res b) { printf("burst wavesPerCU=%d K=%2d  2x_b64=%.1f  read2=%.1f  (read2-2x)=%+.1f\n", bpc, k, a.cyc_per_iter, b.cyc_per_iter, b.cyc_per_iter - a.cyc_per_iter); };
#define BROW(K) pr(K, run(burst<0, K>, ncu, threads, 4000, SH, dcyc, dsink), run(burst<1, K>, ncu, threads, 4000, SH, dcyc, dsink));
      BROW(2) BROW(4) BROW(8) BROW(16) BROW(24)
    }
  }
  if (all || !strcmp(which, "rep4")) {
    for (int w : {1, 2, 4, 8}) {
      int blocks = ncu * w;
      Res a = run(rep4<0, 4>, blocks, 256, 20000, SH, dcyc, dsink);
      Res b = run(rep4<1, 4>, blocks, 256, 20000, SH, dcyc, dsink);
      printf("rep4 w=%d  8x_b64=%.1f cyc/iter (%.3fms)  4x_read2=%.1f cyc/iter (%.3fms)  read2/b64=%.3f\n", w, a.cyc_per_iter, a.ms, b.cyc_per_iter, b.ms, b.cyc_per_iter / a.cyc_per_iter);
    }
  }
  return 0;
}
