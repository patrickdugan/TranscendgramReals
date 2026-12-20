// Forward-only BF16 projection for a pinned CPU inference target.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>

namespace {
constexpr int rows = 64;
bool shape(int n, int d) {
  return (d == 2048 && (n == 1024 || n == 2048 || n == 6144 || n == 151936)) ||
         (d == 6144 && n == 2048);
}

template <int N>
void project(const uint16_t *w, const uint16_t *x, uint16_t *y, int v, int d) {
#pragma omp parallel for num_threads(4) schedule(static)
  for (int r = 0; r < v; r += rows) {
    alignas(64) float result[N][rows] = {};
    for (int p = 0; p < d; p += 512) {
      __m512 s[N][4] = {};
      for (int i = p; i < p + 512; i += 2) {
        __m512bh a[4];
        for (int k = 0; k < 4; k++)
          a[k] = (__m512bh)_mm512_loadu_si512(w + r * d + rows * i + 32 * k);
        for (int j = 0; j < N; j++) {
          int bits;
          std::memcpy(&bits, x + j * d + i, 4);
          auto pair = (__m512bh)_mm512_set1_epi32(bits);
          for (int k = 0; k < 4; k++)
            s[j][k] = _mm512_dpbf16_ps(s[j][k], pair, a[k]);
        }
      }
      for (int j = 0; j < N; j++)
        for (int k = 0; k < 4; k++) {
          float *a = result[j] + 16 * k;
          auto z = s[j][k];
          if (p)
            z = _mm512_add_ps(z, _mm512_load_ps(a));
          if (p + 512 == d)
            _mm256_storeu_si256((__m256i *)(y + j * v + r + 16 * k),
                                (__m256i)_mm512_cvtneps_pbh(z));
          else
            _mm512_store_ps(a, z);
        }
    }
  }
}
} // namespace

extern "C" int pack05(const uint16_t *src, uint16_t *w, int v, int d) {
  if (!src || !w || !shape(v, d))
    return -1;
#pragma omp parallel for num_threads(4) schedule(static)
  for (int r = 0; r < v; r += rows) {
    for (int start = 0; start < d; start += 64)
      for (int k = 0; k < rows; k++)
        for (int i = start; i < start + 64; i += 2)
          std::memcpy(w + r * d + rows * i + 2 * k, src + (r + k) * d + i, 4);
  }
  return 0;
}
extern "C" int linear05(const uint16_t *w, const uint16_t *x, uint16_t *y,
                        int n, int v, int d) {
  if (!w || !x || !y || !shape(v, d) || (_mm_getcsr() & 0xe040))
    return -1;
  switch (n) {
#define RUN(N)                                                                 \
  case N:                                                                      \
    project<N>(w, x, y, v, d);                                                 \
    break
    RUN(1);
    RUN(2);
    RUN(3);
    RUN(4);
    RUN(5);
    RUN(6);
    RUN(7);
    RUN(8);
#undef RUN
  default:
    return -1;
  }
  return 0;
}
