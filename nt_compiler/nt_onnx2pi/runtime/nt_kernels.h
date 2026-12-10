// nt_kernels.h: kernel templates used by the C++ that nt_onnx2pi emits.
// Every size (channels, height, width, kernel, strides, pixel strides) is a template parameter, so each
// layer of a compiled model gets its own fully specialised loop nest. NEON on AArch64; a scalar fallback
// keeps the code portable for testing on other machines.
//
// Layouts: "nhwc" image tensors (batch 1) store pixel (y, x) at p + (y * W + x) * S, where the pixel
// stride S >= C lets a tensor live inside a channel slice of a bigger buffer (concat without copies).
// "logical" tensors are dense row-major in ONNX order.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#define NT_NEON 1
#else
#define NT_NEON 0
#endif
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace nt {

constexpr int fdiv(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
constexpr int cdiv(int a, int b) { return fdiv(a + b - 1, b); }
constexpr int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
struct D6 { int v[6]; };

// ---------------------------------------------------------------- 4-float vectors
#if NT_NEON
typedef float32x4_t f4;
static inline f4 ld(const float* p) { return vld1q_f32(p); }
static inline void st(float* p, f4 v) { vst1q_f32(p, v); }
static inline f4 dup(float x) { return vdupq_n_f32(x); }
static inline f4 add(f4 a, f4 b) { return vaddq_f32(a, b); }
static inline f4 sub(f4 a, f4 b) { return vsubq_f32(a, b); }
static inline f4 mul(f4 a, f4 b) { return vmulq_f32(a, b); }
static inline f4 dv(f4 a, f4 b) { return vdivq_f32(a, b); }
static inline f4 mx(f4 a, f4 b) { return vmaxq_f32(a, b); }
static inline f4 mn(f4 a, f4 b) { return vminq_f32(a, b); }
static inline f4 fma(f4 acc, f4 a, f4 b) { return vfmaq_f32(acc, a, b); }
static inline f4 fma_n(f4 acc, f4 a, float s) { return vfmaq_n_f32(acc, a, s); }
template <int L> static inline f4 fma_lane(f4 acc, f4 a, f4 v) { return vfmaq_laneq_f32(acc, a, v, L); }
static inline f4 sel_pos(f4 x, f4 a, f4 b) { return vbslq_f32(vcgtq_f32(x, vdupq_n_f32(0.f)), a, b); }
static inline f4 exp4(f4 x) {  // Cephes-style expf, ~1 ulp
  x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.3f));
  f4 n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
  f4 r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
  r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
  f4 p = vdupq_n_f32(1.9875691500E-4f);
  p = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), p, r);
  p = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), p, r);
  f4 y = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.f)), p, vmulq_f32(r, r));
  int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
  return vmulq_f32(y, vreinterpretq_f32_s32(e));
}
#else
struct f4 { float v[4]; };
static inline f4 ld(const float* p) { f4 r; for (int i = 0; i < 4; ++i) r.v[i] = p[i]; return r; }
static inline void st(float* p, f4 a) { for (int i = 0; i < 4; ++i) p[i] = a.v[i]; }
static inline f4 dup(float x) { return f4{{x, x, x, x}}; }
#define NT_F4OP(name, expr) static inline f4 name(f4 a, f4 b) { f4 r; for (int i = 0; i < 4; ++i) { float x = a.v[i], y = b.v[i]; r.v[i] = (expr); } return r; }
NT_F4OP(add, x + y) NT_F4OP(sub, x - y) NT_F4OP(mul, x * y) NT_F4OP(dv, x / y) NT_F4OP(mx, x > y ? x : y) NT_F4OP(mn, x < y ? x : y)
#undef NT_F4OP
static inline f4 fma(f4 acc, f4 a, f4 b) { for (int i = 0; i < 4; ++i) acc.v[i] += a.v[i] * b.v[i]; return acc; }
static inline f4 fma_n(f4 acc, f4 a, float s) { for (int i = 0; i < 4; ++i) acc.v[i] += a.v[i] * s; return acc; }
template <int L> static inline f4 fma_lane(f4 acc, f4 a, f4 v) { return fma_n(acc, a, v.v[L]); }
static inline f4 sel_pos(f4 x, f4 a, f4 b) { f4 r; for (int i = 0; i < 4; ++i) r.v[i] = x.v[i] > 0 ? a.v[i] : b.v[i]; return r; }
static inline f4 exp4(f4 x) { for (int i = 0; i < 4; ++i) x.v[i] = std::exp(x.v[i]); return x; }
#endif
static inline f4 sigmoid4(f4 x) { return dv(dup(1.f), add(dup(1.f), exp4(sub(dup(0.f), x)))); }

// ---------------------------------------------------------------- fused activations
enum { A_NONE = 0, A_RELU, A_SIGMOID, A_TANH, A_LEAKY, A_CLIP, A_HSIG, A_HSWISH };
template <int A> static inline f4 act4(f4 x, float a, float b) {
  if constexpr (A == A_NONE) return x;
  else if constexpr (A == A_RELU) return mx(x, dup(0.f));
  else if constexpr (A == A_SIGMOID) return sigmoid4(x);
  else if constexpr (A == A_TANH) return sub(mul(dup(2.f), sigmoid4(add(x, x))), dup(1.f));
  else if constexpr (A == A_LEAKY) return sel_pos(x, x, mul(x, dup(a)));
  else if constexpr (A == A_CLIP) return mn(mx(x, dup(a)), dup(b));
  else if constexpr (A == A_HSIG) return mn(mx(fma(dup(b), x, dup(a)), dup(0.f)), dup(1.f));
  else return mul(x, mn(mx(fma(dup(0.5f), x, dup(1.f / 6)), dup(0.f)), dup(1.f)));
}
template <int A> static inline float act1(float x, float a, float b) {
  if constexpr (A == A_NONE) return x;
  else if constexpr (A == A_RELU) return x > 0 ? x : 0.f;
  else if constexpr (A == A_SIGMOID) return 1.f / (1.f + std::exp(-x));
  else if constexpr (A == A_TANH) return std::tanh(x);
  else if constexpr (A == A_LEAKY) return x > 0 ? x : x * a;
  else if constexpr (A == A_CLIP) return std::min(std::max(x, a), b);
  else if constexpr (A == A_HSIG) return std::min(std::max(a * x + b, 0.f), 1.f);
  else return x * std::min(std::max(x / 6 + 0.5f, 0.f), 1.f);
}

// ---------------------------------------------------------------- thread pool
// Static row partition over n threads (the caller is thread 0). Workers spin briefly, then sleep on a
// futex, so they cost nothing between camera frames.
class Pool {
 public:
  explicit Pool(int n) : n_(std::max(1, n)) {
    for (int i = 1; i < n_; ++i) th_.emplace_back([this, i] { worker(i); });
  }
  ~Pool() {
    stop_.store(true);
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
    for (auto& t : th_) t.join();
  }
  int size() const { return n_; }
  template <class F> void run(int total, const F& f) {
    if (n_ == 1 || total < 2) { if (total > 0) f(0, total); return; }
    fn_ = [](const void* c, int lo, int hi) { (*static_cast<const F*>(c))(lo, hi); };
    ctx_ = &f;
    total_ = total;
    left_.store(n_ - 1, std::memory_order_relaxed);
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
    part(0);
    while (left_.load(std::memory_order_acquire) != 0) relax();
  }
  // Split [0, total) across the threads only when `parallel`; otherwise run the whole range on this thread.
  template <class F> void run_if(bool parallel, int total, const F& f) {
    if (parallel) run(total, f);
    else if (total > 0) f(0, total);
  }

 private:
  void part(int i) const {
    const int per = (total_ + n_ - 1) / n_, lo = i * per, hi = std::min(total_, lo + per);
    if (lo < hi) fn_(ctx_, lo, hi);
  }
  void worker(int i) {
#if defined(__linux__)
    const char* pin = std::getenv("NT_PIN");
    if (!pin || pin[0] != '0') {
      cpu_set_t s; CPU_ZERO(&s); CPU_SET(i % (int)std::thread::hardware_concurrency(), &s);
      pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    }
#endif
    unsigned seen = 0;
    for (;;) {
      unsigned g;
      for (int spin = 0; (g = gen_.load(std::memory_order_acquire)) == seen; ++spin)
        if (spin < 20000) relax(); else gen_.wait(seen, std::memory_order_acquire);
      seen = g;
      if (stop_.load()) return;
      part(i);
      left_.fetch_sub(1, std::memory_order_acq_rel);
    }
  }
  static void relax() {
#if defined(__aarch64__)
    asm volatile("yield");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
  }
  int n_;
  std::vector<std::thread> th_;
  std::atomic<unsigned> gen_{0};
  std::atomic<int> left_{0};
  std::atomic<bool> stop_{false};
  void (*fn_)(const void*, int, int) = nullptr;
  const void* ctx_ = nullptr;
  int total_ = 0;
};

// Elementwise work is split into blocks of this many floats (small tensors run on one thread).
constexpr int EW_BLOCK = 8192;
template <int C> static inline void copyc(const float* s, float* d) {
  int c = 0;
  for (; c + 4 <= C; c += 4) st(d + c, ld(s + c));
  for (; c < C; ++c) d[c] = s[c];
}

// ---------------------------------------------------------------- dense conv (groups = 1)
// Weights packed [ceil(CO/8)][KH][KW][CI][8], bias [ceil(CO/8)*8]. Interior pixels go through an
// NP-pixel x 8-channel register-blocked micro-kernel; border pixels clip the kernel window.
template <int L, int NP> static inline void mac_lane(f4 (&acc)[NP][2], const float* wp, const f4 (&xv)[NP]) {
  const f4 w0 = ld(wp), w1 = ld(wp + 4);
#pragma GCC unroll 8
  for (int p = 0; p < NP; ++p) {
    acc[p][0] = fma_lane<L>(acc[p][0], w0, xv[p]);
    acc[p][1] = fma_lane<L>(acc[p][1], w1, xv[p]);
  }
}
template <int CO, int ACT, bool RES>
static inline void store8(float* o, const float* r, int cb, f4 a0, f4 a1, float aa, float ab) {
  if (cb * 8 + 8 <= CO) {
    if constexpr (RES) { a0 = add(a0, ld(r)); a1 = add(a1, ld(r + 4)); }
    st(o, act4<ACT>(a0, aa, ab));
    st(o + 4, act4<ACT>(a1, aa, ab));
  } else {
    float t[8];
    st(t, a0); st(t + 4, a1);
    const int n = CO - cb * 8;
    for (int i = 0; i < n; ++i) {
      float v = t[i];
      if constexpr (RES) v += r[i];
      o[i] = act1<ACT>(v, aa, ab);
    }
  }
}

template <int CI, int CO, int IH, int IW, int OH, int OW, int KH, int KW, int SH, int SW, int PT, int PL,
          int DH, int DW, int IS, int OS, int RS, int ACT, bool RES, int NP = 8>
void conv2d(Pool& P, const float* in, const float* w, const float* b, const float* res, float* out, float aa, float ab) {
  constexpr int COB = (CO + 7) / 8;
  constexpr int XI0 = clampi(cdiv(PL, SW), 0, OW);
  constexpr int XI1 = clampi(fdiv(IW - 1 - (KW - 1) * DW + PL, SW) + 1, XI0, OW);
  auto rows = [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      const int iy0 = y * SH - PT;
      int kh0 = 0, kh1 = KH;
      while (kh0 < KH && iy0 + kh0 * DH < 0) ++kh0;
      while (kh1 > kh0 && iy0 + (kh1 - 1) * DH >= IH) --kh1;
      for (int cb = 0; cb < COB; ++cb) {
        const float* wc = w + cb * (KH * KW * CI * 8);
        const f4 b0 = ld(b + cb * 8), b1 = ld(b + cb * 8 + 4);
        auto fin = [&](f4 a0, f4 a1, int x) {
          const float* r = nullptr;
          if constexpr (RES) r = res + (y * OW + x) * RS + cb * 8;
          store8<CO, ACT, RES>(out + (y * OW + x) * OS + cb * 8, r, cb, a0, a1, aa, ab);
        };
        auto one = [&](int x) {
          const int ix0 = x * SW - PL;
          int kw0 = 0, kw1 = KW;
          while (kw0 < KW && ix0 + kw0 * DW < 0) ++kw0;
          while (kw1 > kw0 && ix0 + (kw1 - 1) * DW >= IW) --kw1;
          f4 a0 = b0, a1 = b1;
          for (int kh = kh0; kh < kh1; ++kh)
            for (int kw = kw0; kw < kw1; ++kw) {
              const float* ip = in + ((iy0 + kh * DH) * IW + ix0 + kw * DW) * IS;
              const float* wp = wc + (kh * KW + kw) * (CI * 8);
              for (int ci = 0; ci < CI; ++ci) {
                a0 = fma_n(a0, ld(wp + ci * 8), ip[ci]);
                a1 = fma_n(a1, ld(wp + ci * 8 + 4), ip[ci]);
              }
            }
          fin(a0, a1, x);
        };
        auto tile = [&]<int T>(int x) {  // T output pixels x 8 output channels in registers
          f4 acc[T][2];
#pragma GCC unroll 8
          for (int p = 0; p < T; ++p) { acc[p][0] = b0; acc[p][1] = b1; }
          const int ix0 = x * SW - PL;
          for (int kh = kh0; kh < kh1; ++kh)
            for (int kw = 0; kw < KW; ++kw) {
              const float* ip = in + ((iy0 + kh * DH) * IW + ix0 + kw * DW) * IS;
              const float* wp = wc + (kh * KW + kw) * (CI * 8);
              int ci = 0;
              for (; ci + 4 <= CI; ci += 4) {
                f4 xv[T];
#pragma GCC unroll 8
                for (int p = 0; p < T; ++p) xv[p] = ld(ip + p * SW * IS + ci);
                mac_lane<0, T>(acc, wp + (ci + 0) * 8, xv);
                mac_lane<1, T>(acc, wp + (ci + 1) * 8, xv);
                mac_lane<2, T>(acc, wp + (ci + 2) * 8, xv);
                mac_lane<3, T>(acc, wp + (ci + 3) * 8, xv);
              }
              for (; ci < CI; ++ci) {
                const f4 w0 = ld(wp + ci * 8), w1 = ld(wp + ci * 8 + 4);
#pragma GCC unroll 8
                for (int p = 0; p < T; ++p) {
                  const float s = ip[p * SW * IS + ci];
                  acc[p][0] = fma_n(acc[p][0], w0, s);
                  acc[p][1] = fma_n(acc[p][1], w1, s);
                }
              }
            }
#pragma GCC unroll 8
          for (int p = 0; p < T; ++p) fin(acc[p][0], acc[p][1], x + p);
        };
        int x = 0;
        for (; x < XI0; ++x) one(x);
        for (; x + NP <= XI1; x += NP) tile.template operator()<NP>(x);
        if constexpr (NP > 4) for (; x + 4 <= XI1; x += 4) tile.template operator()<4>(x);
        for (; x < OW; ++x) one(x);
      }
    }
  };
  P.run(OH, rows);
}

// ---------------------------------------------------------------- Winograd conv (stride 1, groups 1)
// Y = AT [ U * (BT d BT^T) ] AT^T per output tile of MxM pixels, NxN input tile (N = M + R - 1), for every channel
// pair: U = G g G^T is precomputed by the compiler and packed [N*N][ceil(CO/8)][CI][8]. The input must already be
// padded (IH = OH + R - 1, IW = OW + R - 1). Work is done one row of output tiles at a time, so the transformed tile
// row (V) and the per-position products (Mm) stay in cache:
//   1. V[p][tx][ci]  = (BT d BT^T)[p]            input transform, 4 channels per vector
//   2. Mm[p][tx][co] = sum_ci V[p][tx][ci] U[p][ci][co]   one small GEMM per tile position p (register-blocked)
//   3. out           = act(AT Mm AT^T + bias (+ residual))
// W supplies N, M and constexpr BT[N][N], AT[M][N]; zero entries are skipped at compile time after unrolling.
template <class W, int T>
static inline void wino_gemm_block(const float* V, const float* up, float* mp, int CI, int COP) {
  f4 acc[T][2];
#pragma GCC unroll 8
  for (int t = 0; t < T; ++t) { acc[t][0] = dup(0.f); acc[t][1] = dup(0.f); }
  int ci = 0;
  for (; ci + 4 <= CI; ci += 4) {
    f4 xv[T];
#pragma GCC unroll 8
    for (int t = 0; t < T; ++t) xv[t] = ld(V + t * CI + ci);
    mac_lane<0, T>(acc, up + (ci + 0) * 8, xv);
    mac_lane<1, T>(acc, up + (ci + 1) * 8, xv);
    mac_lane<2, T>(acc, up + (ci + 2) * 8, xv);
    mac_lane<3, T>(acc, up + (ci + 3) * 8, xv);
  }
#pragma GCC unroll 8
  for (int t = 0; t < T; ++t) { st(mp + t * COP, acc[t][0]); st(mp + t * COP + 4, acc[t][1]); }
}

template <class W, int CI, int CO, int IH, int IW, int OH, int OW, int IS, int OS, int RS, int ACT, bool RES>
void wino_conv(Pool& P, const float* in, const float* U, const float* b, const float* res, float* out, float aa, float ab) {
  constexpr int N = W::N, M = W::M, NN = N * N, TW = OW / M, TH = OH / M, COB = (CO + 7) / 8, COP = COB * 8;
  static_assert(OH % M == 0 && OW % M == 0, "output must tile exactly");
  static_assert(CI % 4 == 0 && CO % 4 == 0, "channels must be multiples of 4");
  static_assert(IH >= OH + N - M && IW >= OW + N - M, "input must be pre-padded");
  P.run(TH, [&](int t0, int t1) {
    thread_local std::vector<float> vbuf, mbuf;
    if (vbuf.size() < (size_t)NN * TW * CI) vbuf.resize((size_t)NN * TW * CI);
    if (mbuf.size() < (size_t)NN * TW * COP) mbuf.resize((size_t)NN * TW * COP);
    float* V = vbuf.data();
    float* Mm = mbuf.data();
    for (int ty = t0; ty < t1; ++ty) {
      // 1. input transform
      for (int tx = 0; tx < TW; ++tx) {
        const float* base = in + ((ty * M) * IW + tx * M) * IS;
        for (int c = 0; c < CI; c += 4) {
          f4 d[N][N], t[N][N];
#pragma GCC unroll 8
          for (int i = 0; i < N; ++i)
#pragma GCC unroll 8
            for (int j = 0; j < N; ++j) d[i][j] = ld(base + (i * IW + j) * IS + c);
#pragma GCC unroll 8
          for (int i = 0; i < N; ++i)
#pragma GCC unroll 8
            for (int j = 0; j < N; ++j) {
              f4 s = dup(0.f);
#pragma GCC unroll 8
              for (int q = 0; q < N; ++q)
                if (W::BT[i][q] != 0.f) s = fma(s, d[q][j], dup(W::BT[i][q]));
              t[i][j] = s;
            }
#pragma GCC unroll 8
          for (int i = 0; i < N; ++i)
#pragma GCC unroll 8
            for (int j = 0; j < N; ++j) {
              f4 s = dup(0.f);
#pragma GCC unroll 8
              for (int q = 0; q < N; ++q)
                if (W::BT[j][q] != 0.f) s = fma(s, t[i][q], dup(W::BT[j][q]));
              st(V + ((size_t)(i * N + j) * TW + tx) * CI + c, s);
            }
        }
      }
      // 2. one GEMM per tile position
      for (int p = 0; p < NN; ++p)
        for (int cb = 0; cb < COB; ++cb) {
          const float* up = U + ((size_t)p * COB + cb) * CI * 8;
          const float* vp = V + (size_t)p * TW * CI;
          float* mp = Mm + (size_t)p * TW * COP + cb * 8;
          int tx = 0;
          for (; tx + 8 <= TW; tx += 8) wino_gemm_block<W, 8>(vp + tx * CI, up, mp + tx * COP, CI, COP);
          for (; tx + 4 <= TW; tx += 4) wino_gemm_block<W, 4>(vp + tx * CI, up, mp + tx * COP, CI, COP);
          for (; tx < TW; ++tx) wino_gemm_block<W, 1>(vp + tx * CI, up, mp + tx * COP, CI, COP);
        }
      // 3. output transform + bias / residual / activation
      for (int tx = 0; tx < TW; ++tx)
        for (int co = 0; co < CO; co += 4) {
          f4 m[N][N], t[M][N];
#pragma GCC unroll 8
          for (int i = 0; i < N; ++i)
#pragma GCC unroll 8
            for (int j = 0; j < N; ++j) m[i][j] = ld(Mm + ((size_t)(i * N + j) * TW + tx) * COP + co);
#pragma GCC unroll 8
          for (int a = 0; a < M; ++a)
#pragma GCC unroll 8
            for (int j = 0; j < N; ++j) {
              f4 s = dup(0.f);
#pragma GCC unroll 8
              for (int q = 0; q < N; ++q)
                if (W::AT[a][q] != 0.f) s = fma(s, m[q][j], dup(W::AT[a][q]));
              t[a][j] = s;
            }
          const f4 bv = ld(b + co);
#pragma GCC unroll 8
          for (int a = 0; a < M; ++a)
#pragma GCC unroll 8
            for (int c2 = 0; c2 < M; ++c2) {
              f4 s = bv;
#pragma GCC unroll 8
              for (int q = 0; q < N; ++q)
                if (W::AT[c2][q] != 0.f) s = fma(s, t[a][q], dup(W::AT[c2][q]));
              const int pix = (ty * M + a) * OW + tx * M + c2;
              if constexpr (RES) s = add(s, ld(res + pix * RS + co));
              st(out + pix * OS + co, act4<ACT>(s, aa, ab));
            }
        }
    }
  });
}

// ---------------------------------------------------------------- depthwise conv
// Weights packed [KH][KW][C4], bias [C4] (C4 = C rounded up to 4).
template <int C, int IH, int IW, int OH, int OW, int KH, int KW, int SH, int SW, int PT, int PL, int DH, int DW,
          int IS, int OS, int RS, int ACT, bool RES>
void dwconv(Pool& P, const float* in, const float* w, const float* b, const float* res, float* out, float aa, float ab) {
  constexpr int C4 = (C + 3) / 4 * 4;
  auto rows = [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      const int iy0 = y * SH - PT;
      int kh0 = 0, kh1 = KH;
      while (kh0 < KH && iy0 + kh0 * DH < 0) ++kh0;
      while (kh1 > kh0 && iy0 + (kh1 - 1) * DH >= IH) --kh1;
      for (int x = 0; x < OW; ++x) {
        const int ix0 = x * SW - PL;
        int kw0 = 0, kw1 = KW;
        while (kw0 < KW && ix0 + kw0 * DW < 0) ++kw0;
        while (kw1 > kw0 && ix0 + (kw1 - 1) * DW >= IW) --kw1;
        float* o = out + (y * OW + x) * OS;
        const float* r = nullptr;
        if constexpr (RES) r = res + (y * OW + x) * RS;
        int c = 0;
        for (; c + 4 <= C; c += 4) {
          f4 a = ld(b + c);
          for (int kh = kh0; kh < kh1; ++kh)
            for (int kw = kw0; kw < kw1; ++kw)
              a = fma(a, ld(in + ((iy0 + kh * DH) * IW + ix0 + kw * DW) * IS + c), ld(w + (kh * KW + kw) * C4 + c));
          if constexpr (RES) a = add(a, ld(r + c));
          st(o + c, act4<ACT>(a, aa, ab));
        }
        for (; c < C; ++c) {
          float a = b[c];
          for (int kh = kh0; kh < kh1; ++kh)
            for (int kw = kw0; kw < kw1; ++kw)
              a += in[((iy0 + kh * DH) * IW + ix0 + kw * DW) * IS + c] * w[(kh * KW + kw) * C4 + c];
          if constexpr (RES) a += r[c];
          o[c] = act1<ACT>(a, aa, ab);
        }
      }
    }
  };
  P.run(OH, rows);
}

// ---------------------------------------------------------------- transposed conv (groups = 1)
// out(y, x) gathers in(iy, ix) with y = iy * SH - PT + kh * DH. Weights packed like conv2d.
template <int CI, int CO, int IH, int IW, int OH, int OW, int KH, int KW, int SH, int SW, int PT, int PL,
          int DH, int DW, int IS, int OS, int ACT>
void convT(Pool& P, const float* in, const float* w, const float* b, float* out, float aa, float ab) {
  constexpr int COB = (CO + 7) / 8;
  auto rows = [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y)
      for (int cb = 0; cb < COB; ++cb) {
        const float* wc = w + cb * (KH * KW * CI * 8);
        for (int x = 0; x < OW; ++x) {
          f4 a0 = ld(b + cb * 8), a1 = ld(b + cb * 8 + 4);
          for (int kh = 0; kh < KH; ++kh) {
            const int ty = y + PT - kh * DH;
            if (ty < 0 || ty % SH) continue;
            const int iy = ty / SH;
            if (iy >= IH) continue;
            for (int kw = 0; kw < KW; ++kw) {
              const int tx = x + PL - kw * DW;
              if (tx < 0 || tx % SW) continue;
              const int ix = tx / SW;
              if (ix >= IW) continue;
              const float* ip = in + (iy * IW + ix) * IS;
              const float* wp = wc + (kh * KW + kw) * (CI * 8);
              for (int ci = 0; ci < CI; ++ci) {
                a0 = fma_n(a0, ld(wp + ci * 8), ip[ci]);
                a1 = fma_n(a1, ld(wp + ci * 8 + 4), ip[ci]);
              }
            }
          }
          store8<CO, ACT, false>(out + (y * OW + x) * OS + cb * 8, nullptr, cb, a0, a1, aa, ab);
        }
      }
  };
  P.run(OH, rows);
}

// ---------------------------------------------------------------- pooling
// MODE 0 = max, 1 = average excluding padding, 2 = average including padding (PB/PR = end pads).
template <int C, int IH, int IW, int OH, int OW, int KH, int KW, int SH, int SW, int PT, int PL, int PB, int PR,
          int DH, int DW, int IS, int OS, int MODE>
void pool2d(Pool& P, const float* in, float* out) {
  auto rows = [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y)
      for (int x = 0; x < OW; ++x) {
        const int hs = y * SH - PT, ws = x * SW - PL;
        float* o = out + (y * OW + x) * OS;
        int cnt = 0;
        for (int kh = 0; kh < KH; ++kh) {
          const int iy = hs + kh * DH;
          if (iy < 0 || iy >= IH) continue;
          for (int kw = 0; kw < KW; ++kw) { const int ix = ws + kw * DW; if (ix >= 0 && ix < IW) ++cnt; }
        }
        float div = 1.f;
        if constexpr (MODE == 1) div = float(cnt);
        if constexpr (MODE == 2) div = float((std::min(hs + KH, IH + PB) - hs) * (std::min(ws + KW, IW + PR) - ws));
        const f4 inv = dup(1.f / div);
        int c = 0;
        for (; c + 4 <= C; c += 4) {
          f4 a = dup(MODE == 0 ? -std::numeric_limits<float>::infinity() : 0.f);
          for (int kh = 0; kh < KH; ++kh) {
            const int iy = hs + kh * DH;
            if (iy < 0 || iy >= IH) continue;
            for (int kw = 0; kw < KW; ++kw) {
              const int ix = ws + kw * DW;
              if (ix < 0 || ix >= IW) continue;
              const f4 v = ld(in + (iy * IW + ix) * IS + c);
              a = MODE == 0 ? mx(a, v) : add(a, v);
            }
          }
          st(o + c, MODE == 0 ? a : mul(a, inv));
        }
        if constexpr (C % 4 != 0) for (; c < C; ++c) {
          float a = MODE == 0 ? -std::numeric_limits<float>::infinity() : 0.f;
          for (int kh = 0; kh < KH; ++kh) {
            const int iy = hs + kh * DH;
            if (iy < 0 || iy >= IH) continue;
            for (int kw = 0; kw < KW; ++kw) {
              const int ix = ws + kw * DW;
              if (ix < 0 || ix >= IW) continue;
              const float v = in[(iy * IW + ix) * IS + c];
              a = MODE == 0 ? std::max(a, v) : a + v;
            }
          }
          o[c] = MODE == 0 ? a : a / div;
        }
      }
  };
  P.run(OH, rows);
}
// Global pooling to a 1x1 output. MODE 0 = max, 1 = average.
template <int C, int HW, int IS, int MODE> void gpool(Pool&, const float* in, float* out) {
  for (int c = 0; c < C; ++c) {
    float a = MODE == 0 ? -std::numeric_limits<float>::infinity() : 0.f;
    for (int p = 0; p < HW; ++p) a = MODE == 0 ? std::max(a, in[p * IS + c]) : a + in[p * IS + c];
    out[c] = MODE == 0 ? a : a / HW;
  }
}

// ---------------------------------------------------------------- resize (tables built by the compiler)
template <int C, int OH, int OW, int IW, int IS, int OS>
void resize_nearest(Pool& P, const float* in, float* out, const int* ty, const int* tx) {
  P.run(OH, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      const float* r = in + ty[y] * IW * IS;
      for (int x = 0; x < OW; ++x) copyc<C>(r + tx[x] * IS, out + (y * OW + x) * OS);
    }
  });
}
template <int C, int OH, int OW, int IW, int IS, int OS>
void resize_linear(Pool& P, const float* in, float* out, const int* ya, const int* yb, const float* wy,
                   const int* xa, const int* xb, const float* wx) {
  P.run(OH, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      const float* r0 = in + ya[y] * IW * IS;
      const float* r1 = in + yb[y] * IW * IS;
      const float dy = wy[y];
      for (int x = 0; x < OW; ++x) {
        const float dx = wx[x];
        const float w00 = (1 - dy) * (1 - dx), w01 = (1 - dy) * dx, w10 = dy * (1 - dx), w11 = dy * dx;
        const float *a = r0 + xa[x] * IS, *b = r0 + xb[x] * IS, *c_ = r1 + xa[x] * IS, *d = r1 + xb[x] * IS;
        float* o = out + (y * OW + x) * OS;
        int c = 0;
        for (; c + 4 <= C; c += 4)
          st(o + c, fma(fma(fma(mul(ld(a + c), dup(w00)), ld(b + c), dup(w01)), ld(c_ + c), dup(w10)), ld(d + c), dup(w11)));
        for (; c < C; ++c) o[c] = a[c] * w00 + b[c] * w01 + c_[c] * w10 + d[c] * w11;
      }
    }
  });
}

// ---------------------------------------------------------------- data movement (nhwc)
// DepthToSpace: out (IH*B, IW*B, CO) from in (IH, IW, CO*B*B). DCR or CRD channel order.
template <int CO, int IH, int IW, int B, int IS, int OS, bool CRD> void d2s(Pool& P, const float* in, float* out) {
  P.run(IH * B, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y)
      for (int x = 0; x < IW * B; ++x) {
        const float* ip = in + ((y / B) * IW + x / B) * IS;
        float* o = out + (y * IW * B + x) * OS;
        const int by = y % B, bx = x % B;
        if constexpr (!CRD) copyc<CO>(ip + (by * B + bx) * CO, o);
        else for (int c = 0; c < CO; ++c) o[c] = ip[c * B * B + by * B + bx];
      }
  });
}
// SpaceToDepth: out (OH, OW, CI*B*B) from in (OH*B, OW*B, CI).
template <int CI, int OH, int OW, int B, int IS, int OS> void s2d(Pool& P, const float* in, float* out) {
  P.run(OH, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y)
      for (int x = 0; x < OW; ++x)
        for (int by = 0; by < B; ++by)
          for (int bx = 0; bx < B; ++bx)
            copyc<CI>(in + ((y * B + by) * (OW * B) + x * B + bx) * IS, out + (y * OW + x) * OS + (by * B + bx) * CI);
  });
}
// Spatial pad. MODE 0 = constant, 1 = reflect, 2 = edge, 3 = wrap. Negative pads crop.
template <int C, int IH, int IW, int OH, int OW, int PT, int PL, int IS, int OS, int MODE>
void pad2d(Pool& P, const float* in, float* out, float cv) {
  auto map = [](int i, int n) {
    if constexpr (MODE == 0) return (i < 0 || i >= n) ? -1 : i;
    else if constexpr (MODE == 1) { if (n == 1) return 0; while (i < 0 || i >= n) { if (i < 0) i = -i; if (i >= n) i = 2 * (n - 1) - i; } return i; }
    else if constexpr (MODE == 2) return i < 0 ? 0 : (i >= n ? n - 1 : i);
    else return ((i % n) + n) % n;
  };
  P.run(OH, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      const int iy = map(y - PT, IH);
      for (int x = 0; x < OW; ++x) {
        const int ix = map(x - PL, IW);
        float* o = out + (y * OW + x) * OS;
        if (iy < 0 || ix < 0) for (int c = 0; c < C; ++c) o[c] = cv;
        else copyc<C>(in + (iy * IW + ix) * IS, o);
      }
    }
  });
}
template <int HW, int C, int IS, int OS> void copy_px(Pool& P, const float* in, float* out) {
  P.run_if(HW >= 1024, HW, [&](int lo, int hi) { for (int p = lo; p < hi; ++p) copyc<C>(in + p * IS, out + p * OS); });
}
template <int C, int HW, int OS> void to_nhwc(Pool& P, const float* in, float* out) {
  P.run_if(HW >= 1024, HW, [&](int lo, int hi) {
    for (int p = lo; p < hi; ++p) for (int c = 0; c < C; ++c) out[p * OS + c] = in[c * HW + p];
  });
}
template <int C, int HW, int IS> void to_nchw(Pool& P, const float* in, float* out) {
  P.run_if(C * HW >= 1024, C, [&](int lo, int hi) {
    for (int c = lo; c < hi; ++c) for (int p = 0; p < HW; ++p) out[c * HW + p] = in[p * IS + c];
  });
}

// ---------------------------------------------------------------- per-channel affine (folded BatchNorm etc.)
template <int C, int HW, int IS, int OS, int ACT>
void affine_px(Pool& P, const float* in, const float* s, const float* b, float* out, float aa, float ab) {
  P.run_if(HW * C >= EW_BLOCK, HW, [&](int lo, int hi) {
    for (int p = lo; p < hi; ++p) {
      const float* i = in + p * IS;
      float* o = out + p * OS;
      int c = 0;
      for (; c + 4 <= C; c += 4) st(o + c, act4<ACT>(fma(ld(b + c), ld(i + c), ld(s + c)), aa, ab));
      for (; c < C; ++c) o[c] = act1<ACT>(i[c] * s[c] + b[c], aa, ab);
    }
  });
}
template <int N, int C, int INNER, int ACT>
void affine_ch(Pool& P, const float* in, const float* s, const float* b, float* out, float aa, float ab) {
  P.run(N * C, [&](int lo, int hi) {
    for (int nc = lo; nc < hi; ++nc) {
      const int c = nc % C;
      const float* i = in + (size_t)nc * INNER;
      float* o = out + (size_t)nc * INNER;
      for (int k = 0; k < INNER; ++k) o[k] = act1<ACT>(i[k] * s[c] + b[c], aa, ab);
    }
  });
}

// ---------------------------------------------------------------- elementwise
// Unary op ids 1..7 match the fused activations (vectorised); the rest are scalar.
enum { U_ERF = 20, U_SQRT, U_EXP, U_LOG, U_ABS, U_NEG, U_RECIP, U_ELU, U_SOFTPLUS, U_FLOOR, U_CEIL, U_GELU,
       U_GELU_TANH, U_POW, U_SIN, U_COS, U_SOFTSIGN, U_SELU, U_IDENT };
template <int OP> static inline float u1(float x, float a, float b) {
  if constexpr (OP < 20) return act1<OP>(x, a, b);
  else if constexpr (OP == U_ERF) return std::erf(x);
  else if constexpr (OP == U_SQRT) return std::sqrt(x);
  else if constexpr (OP == U_EXP) return std::exp(x);
  else if constexpr (OP == U_LOG) return std::log(x);
  else if constexpr (OP == U_ABS) return std::fabs(x);
  else if constexpr (OP == U_NEG) return -x;
  else if constexpr (OP == U_RECIP) return 1.f / x;
  else if constexpr (OP == U_ELU) return x > 0 ? x : a * (std::exp(x) - 1.f);
  else if constexpr (OP == U_SOFTPLUS) return std::log1p(std::exp(x));
  else if constexpr (OP == U_FLOOR) return std::floor(x);
  else if constexpr (OP == U_CEIL) return std::ceil(x);
  else if constexpr (OP == U_GELU) return 0.5f * x * (1.f + std::erf(x * 0.70710678118654752f));
  else if constexpr (OP == U_GELU_TANH) return 0.5f * x * (1.f + std::tanh(0.79788456080286536f * (x + 0.044715f * x * x * x)));
  else if constexpr (OP == U_POW) return a == 2.f ? x * x : (a == 0.5f ? std::sqrt(x) : std::pow(x, a));
  else if constexpr (OP == U_SIN) return std::sin(x);
  else if constexpr (OP == U_COS) return std::cos(x);
  else if constexpr (OP == U_SOFTSIGN) return x / (1.f + std::fabs(x));
  else if constexpr (OP == U_SELU) return x > 0 ? b * x : b * a * (std::exp(x) - 1.f);
  else return x;
}
template <int OP, int N> void unary(Pool& P, const float* in, float* out, float a, float b) {
  P.run((N + EW_BLOCK - 1) / EW_BLOCK, [&](int lo, int hi) {
    int i = lo * EW_BLOCK;
    const int e = std::min(N, hi * EW_BLOCK);
    if constexpr (OP < 20) for (; i + 4 <= e; i += 4) st(out + i, act4<OP>(ld(in + i), a, b));
    for (; i < e; ++i) out[i] = u1<OP>(in[i], a, b);
  });
}
template <int OP, int HW, int C, int IS, int OS> void unary_px(Pool& P, const float* in, float* out, float a, float b) {
  P.run_if(HW * C >= EW_BLOCK, HW, [&](int lo, int hi) {
    for (int p = lo; p < hi; ++p) {
      const float* i = in + p * IS;
      float* o = out + p * OS;
      int c = 0;
      if constexpr (OP < 20) for (; c + 4 <= C; c += 4) st(o + c, act4<OP>(ld(i + c), a, b));
      for (; c < C; ++c) o[c] = u1<OP>(i[c], a, b);
    }
  });
}

enum { B_ADD = 0, B_SUB, B_MUL, B_DIV, B_POW, B_MAX, B_MIN, B_PRELU };
template <int OP> static inline float b1(float x, float y) {
  if constexpr (OP == B_ADD) return x + y;
  else if constexpr (OP == B_SUB) return x - y;
  else if constexpr (OP == B_MUL) return x * y;
  else if constexpr (OP == B_DIV) return x / y;
  else if constexpr (OP == B_POW) return std::pow(x, y);
  else if constexpr (OP == B_MAX) return std::max(x, y);
  else if constexpr (OP == B_MIN) return std::min(x, y);
  else return x < 0 ? x * y : x;
}
template <int OP> static inline f4 b4(f4 x, f4 y) {
  if constexpr (OP == B_ADD) return add(x, y);
  else if constexpr (OP == B_SUB) return sub(x, y);
  else if constexpr (OP == B_MUL) return mul(x, y);
  else if constexpr (OP == B_DIV) return dv(x, y);
  else if constexpr (OP == B_MAX) return mx(x, y);
  else if constexpr (OP == B_MIN) return mn(x, y);
  else if constexpr (OP == B_PRELU) return sel_pos(x, x, mul(x, y));
  else { float a[4], b[4]; st(a, x); st(b, y); for (int i = 0; i < 4; ++i) a[i] = b1<OP>(a[i], b[i]); return ld(a); }
}
template <int OP, int ACT, int N> void binary(Pool& P, const float* x, const float* y, float* out, float aa, float ab) {
  P.run((N + EW_BLOCK - 1) / EW_BLOCK, [&](int lo, int hi) {
    int i = lo * EW_BLOCK;
    const int e = std::min(N, hi * EW_BLOCK);
    for (; i + 4 <= e; i += 4) st(out + i, act4<ACT>(b4<OP>(ld(x + i), ld(y + i)), aa, ab));
    for (; i < e; ++i) out[i] = act1<ACT>(b1<OP>(x[i], y[i]), aa, ab);
  });
}
template <int OP, int ACT, int HW, int C, int XS, int YS, int OS>
void binary_px(Pool& P, const float* x, const float* y, float* out, float aa, float ab) {
  P.run_if(HW * C >= EW_BLOCK, HW, [&](int lo, int hi) {
    for (int p = lo; p < hi; ++p) {
      const float *a = x + p * XS, *b = y + p * YS;
      float* o = out + p * OS;
      int c = 0;
      for (; c + 4 <= C; c += 4) st(o + c, act4<ACT>(b4<OP>(ld(a + c), ld(b + c)), aa, ab));
      for (; c < C; ++c) o[c] = act1<ACT>(b1<OP>(a[c], b[c]), aa, ab);
    }
  });
}
// x op s (or s op x when REV) with a scalar constant s; HW x C pixels of stride XS/OS (dense: HW=1, C=N).
template <int OP, int ACT, int HW, int C, int XS, int OS, bool REV>
void binary_s(Pool& P, const float* x, float s, float* out, float aa, float ab) {
  const f4 sv = dup(s);
  P.run_if(HW * C >= EW_BLOCK, HW > 1 ? HW : (C + EW_BLOCK - 1) / EW_BLOCK, [&](int lo, int hi) {
    const int p0 = HW > 1 ? lo : 0, p1 = HW > 1 ? hi : 1;
    const int c0 = HW > 1 ? 0 : std::min(C, lo * EW_BLOCK), c1 = HW > 1 ? C : std::min(C, hi * EW_BLOCK);
    for (int p = p0; p < p1; ++p) {
      const float* a = x + p * XS;
      float* o = out + p * OS;
      int c = c0;
      for (; c + 4 <= c1; c += 4) st(o + c, act4<ACT>(REV ? b4<OP>(sv, ld(a + c)) : b4<OP>(ld(a + c), sv), aa, ab));
      for (; c < c1; ++c) o[c] = act1<ACT>(REV ? b1<OP>(s, a[c]) : b1<OP>(a[c], s), aa, ab);
    }
  });
}
// General numpy broadcasting over up to 6 dims (strides 0 on broadcast axes); output dense.
template <int OP, int ACT> void bcast(Pool&, const float* x, const float* y, float* o, D6 sh, D6 sx, D6 sy, float aa, float ab) {
  for (int i0 = 0; i0 < sh.v[0]; ++i0)
    for (int i1 = 0; i1 < sh.v[1]; ++i1)
      for (int i2 = 0; i2 < sh.v[2]; ++i2)
        for (int i3 = 0; i3 < sh.v[3]; ++i3)
          for (int i4 = 0; i4 < sh.v[4]; ++i4) {
            const float* a = x + i0 * sx.v[0] + i1 * sx.v[1] + i2 * sx.v[2] + i3 * sx.v[3] + i4 * sx.v[4];
            const float* b = y + i0 * sy.v[0] + i1 * sy.v[1] + i2 * sy.v[2] + i3 * sy.v[3] + i4 * sy.v[4];
            for (int i5 = 0; i5 < sh.v[5]; ++i5) *o++ = act1<ACT>(b1<OP>(a[i5 * sx.v[5]], b[i5 * sy.v[5]]), aa, ab);
          }
}

// ---------------------------------------------------------------- generic data movement (logical layout)
// Strided copy over up to 6 dims: out[sum i*os] = in[sum i*is].
static inline void copy_nd(Pool&, const float* in, float* out, D6 sh, D6 is, D6 os) {
  for (int i0 = 0; i0 < sh.v[0]; ++i0)
    for (int i1 = 0; i1 < sh.v[1]; ++i1)
      for (int i2 = 0; i2 < sh.v[2]; ++i2)
        for (int i3 = 0; i3 < sh.v[3]; ++i3)
          for (int i4 = 0; i4 < sh.v[4]; ++i4) {
            const float* a = in + i0 * is.v[0] + i1 * is.v[1] + i2 * is.v[2] + i3 * is.v[3] + i4 * is.v[4];
            float* b = out + i0 * os.v[0] + i1 * os.v[1] + i2 * os.v[2] + i3 * os.v[3] + i4 * os.v[4];
            if (is.v[5] == 1 && os.v[5] == 1) std::memcpy(b, a, sizeof(float) * sh.v[5]);
            else for (int i5 = 0; i5 < sh.v[5]; ++i5) b[i5 * os.v[5]] = a[i5 * is.v[5]];
          }
}
// Table-driven gather: out[i] = in[idx[i]], or cv where idx[i] < 0 (padding).
template <int N> void gather(Pool&, const float* in, float* out, const int* idx, float cv) {
  for (int i = 0; i < N; ++i) out[i] = idx[i] < 0 ? cv : in[idx[i]];
}

// ---------------------------------------------------------------- matmul / normalisation / reductions
// C[b] (M x N) = A[b] (M x K) @ B[b] (K x N); oa/ob give each batch's offset into A and B.
template <int M, int N, int K> void matmul(Pool& P, const float* a, const float* b, float* c, int nb, const int* oa, const int* ob) {
  P.run(nb * M, [&](int lo, int hi) {
    for (int r = lo; r < hi; ++r) {
      const int bi = r / M, i = r % M;
      const float* ar = a + oa[bi] + i * K;
      const float* bb = b + ob[bi];
      float* cr = c + ((size_t)bi * M + i) * N;
      int j = 0;
      for (; j + 16 <= N; j += 16) {
        f4 c0 = dup(0.f), c1 = dup(0.f), c2 = dup(0.f), c3 = dup(0.f);
        for (int k = 0; k < K; ++k) {
          const float s = ar[k];
          const float* br = bb + (size_t)k * N + j;
          c0 = fma_n(c0, ld(br), s); c1 = fma_n(c1, ld(br + 4), s); c2 = fma_n(c2, ld(br + 8), s); c3 = fma_n(c3, ld(br + 12), s);
        }
        st(cr + j, c0); st(cr + j + 4, c1); st(cr + j + 8, c2); st(cr + j + 12, c3);
      }
      for (; j + 4 <= N; j += 4) {
        f4 c0 = dup(0.f);
        for (int k = 0; k < K; ++k) c0 = fma_n(c0, ld(bb + (size_t)k * N + j), ar[k]);
        st(cr + j, c0);
      }
      for (; j < N; ++j) {
        float s = 0.f;
        for (int k = 0; k < K; ++k) s += ar[k] * bb[(size_t)k * N + j];
        cr[j] = s;
      }
    }
  });
}
// Packed GEMM: C[M x N] = act(A[M x K] @ B + bias), B packed in 8-column panels [ceil(N/8)][K][8] (at compile time for
// constant weights, at run time for attention). Same register-blocked micro-kernel as the convolutions (8 rows x 8
// columns). Each thread owns whole column panels and streams every row of A through them while the panel is in cache;
// K is split into chunks so the slice of A in use stays in the L2 cache.
template <int T> static inline void gemm_tile(const float* A, int lda, const float* bp, int kc, f4 (&acc)[T][2]) {
  int k = 0;
  for (; k + 4 <= kc; k += 4) {
    f4 xv[T];
#pragma GCC unroll 8
    for (int t = 0; t < T; ++t) xv[t] = ld(A + (size_t)t * lda + k);
    mac_lane<0, T>(acc, bp + (k + 0) * 8, xv);
    mac_lane<1, T>(acc, bp + (k + 1) * 8, xv);
    mac_lane<2, T>(acc, bp + (k + 2) * 8, xv);
    mac_lane<3, T>(acc, bp + (k + 3) * 8, xv);
  }
  for (; k < kc; ++k) {
    const f4 w0 = ld(bp + k * 8), w1 = ld(bp + k * 8 + 4);
#pragma GCC unroll 8
    for (int t = 0; t < T; ++t) { const float s = A[(size_t)t * lda + k]; acc[t][0] = fma_n(acc[t][0], w0, s); acc[t][1] = fma_n(acc[t][1], w1, s); }
  }
}

template <int M, int N, int K, int ACT, bool BIAS, bool RES = false>
void gemm_packed(Pool& P, const float* A, const float* Bp, const float* bias, float* C, float aa, float ab,
                 const float* res = nullptr) {
  constexpr int NB = (N + 7) / 8, KC = K <= 512 ? K : 384;
  for (int k0 = 0; k0 < K; k0 += KC) {
    const int kc = std::min(KC, K - k0);
    const bool first = k0 == 0, last = k0 + kc >= K;
    P.run(NB, [&](int lo, int hi) {
      for (int cb = lo; cb < hi; ++cb) {
        const float* bp = Bp + (size_t)cb * K * 8 + (size_t)k0 * 8;
        const int nv = std::min(8, N - cb * 8);
        auto rows = [&]<int T>(int m0) {
          f4 acc[T][2];
#pragma GCC unroll 8
          for (int t = 0; t < T; ++t) {
            float* cr = C + (size_t)(m0 + t) * N + cb * 8;
            if (first) {
              if constexpr (BIAS) { acc[t][0] = ld(bias + cb * 8); acc[t][1] = ld(bias + cb * 8 + 4); }
              else { acc[t][0] = dup(0.f); acc[t][1] = dup(0.f); }
            } else if (nv == 8) { acc[t][0] = ld(cr); acc[t][1] = ld(cr + 4); }
            else { float tmp[8] = {0}; for (int i = 0; i < nv; ++i) tmp[i] = cr[i]; acc[t][0] = ld(tmp); acc[t][1] = ld(tmp + 4); }
          }
          gemm_tile<T>(A + (size_t)m0 * K + k0, K, bp, kc, acc);
#pragma GCC unroll 8
          for (int t = 0; t < T; ++t) {
            float* cr = C + (size_t)(m0 + t) * N + cb * 8;
            f4 v0 = acc[t][0], v1 = acc[t][1];
            if (last) {
              if constexpr (RES) {
                const float* rr = res + (size_t)(m0 + t) * N + cb * 8;
                if (nv == 8) { v0 = add(v0, ld(rr)); v1 = add(v1, ld(rr + 4)); }
                else { float tmp[8] = {0}; for (int i = 0; i < nv; ++i) tmp[i] = rr[i]; v0 = add(v0, ld(tmp)); v1 = add(v1, ld(tmp + 4)); }
              }
              v0 = act4<ACT>(v0, aa, ab); v1 = act4<ACT>(v1, aa, ab);
            }
            if (nv == 8) { st(cr, v0); st(cr + 4, v1); }
            else { float tmp[8]; st(tmp, v0); st(tmp + 4, v1); for (int i = 0; i < nv; ++i) cr[i] = tmp[i]; }
          }
        };
        int m = 0;
        for (; m + 8 <= M; m += 8) rows.template operator()<8>(m);
        for (; m + 4 <= M; m += 4) rows.template operator()<4>(m);
        for (; m < M; ++m) rows.template operator()<1>(m);
      }
    });
  }
}

// MatMul with a run-time right operand (attention): pack each batch's B into panels, then gemm_packed.
template <int M, int N, int K, bool BT = false>
void matmul_dyn(Pool& P, const float* a, const float* b, float* c, int nb, const int* oa, const int* ob) {
  constexpr int NB = (N + 7) / 8;
  static std::vector<float> pk((size_t)NB * K * 8, 0.f);
  for (int bi = 0; bi < nb; ++bi) {
    const float* B = b + ob[bi];
    P.run(NB, [&](int lo, int hi) {
      for (int cb = lo; cb < hi; ++cb) {
        float* dst = pk.data() + (size_t)cb * K * 8;
        const int nv = std::min(8, N - cb * 8);
        if constexpr (BT) {             // B given as its transpose [N][K]: column n of B is row n of the source
          for (int i = 0; i < 8; ++i) {
            const float* src = B + (size_t)(cb * 8 + i) * K;
            for (int k = 0; k < K; ++k) dst[k * 8 + i] = i < nv ? src[k] : 0.f;
          }
        } else {
          for (int k = 0; k < K; ++k) {
            const float* src = B + (size_t)k * N + cb * 8;
            if (nv == 8) { st(dst + k * 8, ld(src)); st(dst + k * 8 + 4, ld(src + 4)); }
            else for (int i = 0; i < 8; ++i) dst[k * 8 + i] = i < nv ? src[i] : 0.f;
          }
        }
      }
    });
    gemm_packed<M, N, K, A_NONE, false>(P, a + oa[bi], pk.data(), nullptr, c + (size_t)bi * M * N, 0.f, 0.f);
  }
}

template <int OUTER, int N, int INNER, bool LOG> void softmax(Pool& P, const float* in, float* out, float scale = 1.f) {
  P.run(OUTER * INNER, [&](int lo, int hi) {
    for (int r = lo; r < hi; ++r) {
      const int o = r / INNER, i = r % INNER;
      const float* x = in + (size_t)o * N * INNER + i;
      float* y = out + (size_t)o * N * INNER + i;
      if constexpr (INNER == 1 && !LOG) {      // contiguous rows (attention): vectorised exp
        float m = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < N; ++k) m = std::max(m, x[k]);
        const f4 sv = dup(scale), mv = dup(m * scale);
        f4 s4 = dup(0.f);
        int k = 0;
        for (; k + 4 <= N; k += 4) { const f4 e = exp4(sub(mul(ld(x + k), sv), mv)); st(y + k, e); s4 = add(s4, e); }
        float tmp[4]; st(tmp, s4);
        float s = tmp[0] + tmp[1] + tmp[2] + tmp[3];
        for (; k < N; ++k) { const float e = std::exp(x[k] * scale - m * scale); y[k] = e; s += e; }
        const f4 inv = dup(1.f / s);
        k = 0;
        for (; k + 4 <= N; k += 4) st(y + k, mul(ld(y + k), inv));
        for (; k < N; ++k) y[k] *= 1.f / s;
      } else {
        float m = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < N; ++k) m = std::max(m, x[k * INNER] * scale);
        float s = 0.f;
        for (int k = 0; k < N; ++k) { const float e = std::exp(x[k * INNER] * scale - m); s += e; if (!LOG) y[k * INNER] = e; }
        if (LOG) { const float ls = std::log(s); for (int k = 0; k < N; ++k) y[k * INNER] = x[k * INNER] * scale - m - ls; }
        else { const float inv = 1.f / s; for (int k = 0; k < N; ++k) y[k * INNER] *= inv; }
      }
    }
  });
}
template <int ROWS, int N> void layernorm(Pool& P, const float* in, float* out, const float* sc, const float* bi, float eps) {
  P.run(ROWS, [&](int lo, int hi) {
    for (int r = lo; r < hi; ++r) {
      const float* x = in + (size_t)r * N;
      float* y = out + (size_t)r * N;
      float m = 0.f;
      for (int k = 0; k < N; ++k) m += x[k];
      m /= N;
      float v = 0.f;
      for (int k = 0; k < N; ++k) v += (x[k] - m) * (x[k] - m);
      const float inv = 1.f / std::sqrt(v / N + eps);
      for (int k = 0; k < N; ++k) y[k] = (x[k] - m) * inv * (sc ? sc[k] : 1.f) + (bi ? bi[k] : 0.f);
    }
  });
}
template <int NC, int C, int HW> void instnorm(Pool& P, const float* in, float* out, const float* sc, const float* bi, float eps) {
  P.run(NC, [&](int lo, int hi) {
    for (int r = lo; r < hi; ++r) {
      const float* x = in + (size_t)r * HW;
      float* y = out + (size_t)r * HW;
      float m = 0.f;
      for (int k = 0; k < HW; ++k) m += x[k];
      m /= HW;
      float v = 0.f;
      for (int k = 0; k < HW; ++k) v += (x[k] - m) * (x[k] - m);
      const float g = sc[r % C] / std::sqrt(v / HW + eps), b = bi[r % C];
      for (int k = 0; k < HW; ++k) y[k] = (x[k] - m) * g + b;
    }
  });
}
// out[o] = reduce_r in[bo[o] + orr[r]].  MODE: 0 sum, 1 mean, 2 max, 3 min, 4 prod, 5 L1, 6 L2, 7 sum of squares, 8 log-sum-exp.
template <int MODE, int O, int R> void reduce(Pool&, const float* in, float* out, const int* bo, const int* orr) {
  for (int o = 0; o < O; ++o) {
    const float* x = in + bo[o];
    float a = MODE == 2 ? -std::numeric_limits<float>::infinity() : (MODE == 3 ? std::numeric_limits<float>::infinity() : (MODE == 4 ? 1.f : 0.f));
    float m = 0.f;
    if constexpr (MODE == 8) { m = -std::numeric_limits<float>::infinity(); for (int r = 0; r < R; ++r) m = std::max(m, x[orr[r]]); }
    for (int r = 0; r < R; ++r) {
      const float v = x[orr[r]];
      if constexpr (MODE == 0 || MODE == 1) a += v;
      else if constexpr (MODE == 2) a = std::max(a, v);
      else if constexpr (MODE == 3) a = std::min(a, v);
      else if constexpr (MODE == 4) a *= v;
      else if constexpr (MODE == 5) a += std::fabs(v);
      else if constexpr (MODE == 6 || MODE == 7) a += v * v;
      else a += std::exp(v - m);
    }
    if constexpr (MODE == 1) a /= R;
    if constexpr (MODE == 6) a = std::sqrt(a);
    if constexpr (MODE == 8) a = m + std::log(a);
    out[o] = a;
  }
}

}  // namespace nt
