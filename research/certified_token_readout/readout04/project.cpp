// Batch sizes 1..4 share a reduction tree for each BF16 dot. All other
// operations including KV-cache updates use the upstream Transformer.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
namespace {
template <int N>
void project(const uint16_t *w, const uint16_t *x, uint16_t *out, float *logits,
             int d, int v) {
#pragma omp parallel for num_threads(4) schedule(static)
  for (int j = 0; j < v; j++) {
    __m512 sum[N][4] = {};
    for (int i = 0; i < d; i += 128) {
      for (int k = 0; k < 4; k++) {
        auto a = (__m512bh)_mm512_loadu_si512(w + j * d + i + k * 32);
        for (int n = 0; n < N; n++) {
          auto b = (__m512bh)_mm512_loadu_si512(x + n * d + i + k * 32);
          sum[n][k] = _mm512_dpbf16_ps(sum[n][k], a, b);
        }
      }
    }
    for (int n = 0; n < N; n++) {
      auto s = sum[n];
      float z = _mm512_reduce_add_ps(
          _mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
      if (logits)
        logits[j] = z;
      else {
        uint32_t bits;
        std::memcpy(&bits, &z, 4);
        out[n * v + j] = uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
      }
    }
  }
}
} // namespace
extern "C" int linear04(const uint16_t *w, const uint16_t *x, uint16_t *out,
                        float *logits, int d, int v, int n) {
  if ((d != 2048 && d != 6144) ||
      (v != 1024 && v != 2048 && v != 6144 && v != 151936) ||
      (!out == !logits) || (logits && n != 1))
    return -1;
  switch (n) {
  case 1:
    project<1>(w, x, out, logits, d, v);
    break;
  case 2:
    project<2>(w, x, out, logits, d, v);
    break;
  case 3:
    project<3>(w, x, out, logits, d, v);
    break;
  case 4:
    project<4>(w, x, out, logits, d, v);
    break;
  default:
    return -1;
  }
  return 0;
}
