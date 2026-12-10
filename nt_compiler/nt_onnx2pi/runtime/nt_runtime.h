// nt_runtime.h: the two ends of the camera pipeline.
//   preprocess_rgb8:  camera RGB8 frame -> centre square crop -> box-filter resize -> float [0,1] model input
//   postprocess_rgb8: float model output -> clamped RGB8 bytes for the LED matrix
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace nt {

// Box-filter taps (area coverage, as in cv2 INTER_AREA / PIL BOX) from `in` samples down to `out`.
struct BoxTaps {
  std::vector<int> start, count, off;
  std::vector<float> w;
};
inline BoxTaps box_taps(int in, int out) {
  BoxTaps t;
  const double scale = double(in) / out;
  for (int i = 0; i < out; ++i) {
    const double a = i * scale, b = (i + 1) * scale;
    const int s = int(a), e = std::min(in, int(std::ceil(b - 1e-9)));
    t.start.push_back(s);
    t.count.push_back(e - s);
    t.off.push_back(int(t.w.size()));
    for (int j = s; j < e; ++j) t.w.push_back(float((std::min(b, j + 1.0) - std::max(a, double(j))) / scale));
  }
  return t;
}

// rgb: w x h x 3 bytes. dst: R x R x 3 floats (nhwc) or 3 x R x R (nchw).
inline void preprocess_rgb8(const uint8_t* rgb, int w, int h, float* dst, int R, bool nhwc) {
  const int s = std::min(w, h), x0 = (w - s) / 2, y0 = (h - s) / 2;
  static int cs = -1, cr = -1;
  static BoxTaps T;
  static std::vector<float> tmp;
  if (cs != s || cr != R) { T = box_taps(s, R); cs = s; cr = R; tmp.assign((size_t)s * R * 3, 0.f); }
  for (int y = 0; y < s; ++y) {  // horizontal pass: tmp[y][ox][c]
    const uint8_t* row = rgb + ((size_t)(y0 + y) * w + x0) * 3;
    float* o = &tmp[(size_t)y * R * 3];
    for (int ox = 0; ox < R; ++ox) {
      const uint8_t* p = row + T.start[ox] * 3;
      const float* wt = &T.w[T.off[ox]];
      float r = 0, g = 0, b = 0;
      for (int k = 0; k < T.count[ox]; ++k) { r += wt[k] * p[3 * k]; g += wt[k] * p[3 * k + 1]; b += wt[k] * p[3 * k + 2]; }
      o[ox * 3] = r; o[ox * 3 + 1] = g; o[ox * 3 + 2] = b;
    }
  }
  for (int oy = 0; oy < R; ++oy) {  // vertical pass, scale to [0, 1]
    const float* wt = &T.w[T.off[oy]];
    for (int ox = 0; ox < R; ++ox) {
      float v[3] = {0, 0, 0};
      for (int k = 0; k < T.count[oy]; ++k) {
        const float* p = &tmp[((size_t)(T.start[oy] + k) * R + ox) * 3];
        v[0] += wt[k] * p[0]; v[1] += wt[k] * p[1]; v[2] += wt[k] * p[2];
      }
      for (int c = 0; c < 3; ++c) {
        const float f = v[c] * (1.f / 255.f);
        if (nhwc) dst[(oy * R + ox) * 3 + c] = f;
        else dst[(size_t)c * R * R + oy * R + ox] = f;
      }
    }
  }
}

// y: H x W x 3 floats (nhwc) or 3 x H x W (nchw), values in [0,1]. out: H x W x 3 bytes.
inline void postprocess_rgb8(const float* y, int H, int W, bool nhwc, uint8_t* out) {
  for (int p = 0; p < H * W; ++p)
    for (int c = 0; c < 3; ++c) {
      const float v = nhwc ? y[p * 3 + c] : y[(size_t)c * H * W + p];
      out[p * 3 + c] = (uint8_t)(std::min(std::max(v, 0.f), 1.f) * 255.f + 0.5f);
    }
}

}  // namespace nt
