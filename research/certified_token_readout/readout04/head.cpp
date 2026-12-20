// Qwen3-1.7B only. All pointers borrow frozen tensors from the Python driver.
#include "../readout.cpp"
#include <cstring>
#include <omp.h>
namespace {
constexpr int vocab = 151936, dim = 2048, lanes4 = 64, tiles = vocab / lanes4;
// Width 2048. Original score error for the allowed domain is below 1e-6.
constexpr double eps = 0x1p-16;
struct Pack4 {
  int fix[64], r[64];
  float scale[64];
};
struct Screen {
  const float *w, *center, *u;
  const double *rad, *err;
  const int *ids;
  std::vector<int8_t> packed;
  std::vector<Pack4> params;
  std::vector<Meta> metadata;
  std::vector<float> ub;
  std::vector<double> upper;
  std::vector<int> survivors;
  std::vector<double> precise;
  bool tiled;
  Screen(const float *a, const float *c, const float *t, const double *r,
         const double *e, const int *order, bool tile)
      : w(a), center(c), u(t), rad(r), err(e), ids(order), packed(vocab * dim),
        params(tile ? tiles : 0), metadata(tile ? 0 : vocab),
        ub(tile ? vocab : 0), upper(tile ? 0 : vocab), survivors(vocab),
        precise(vocab), tiled(tile) {
#pragma omp parallel for schedule(static)
    for (int g = 0; g < tiles; g++)
      for (int l = 0; l < 64; l++) {
        int j = g * 64 + l;
        int8_t z[dim];
        auto m = quant(w + ids[j] * dim, z, dim);
        if (!tiled) {
          std::memcpy(packed.data() + j * dim, z, dim);
          metadata[j] = m;
        } else {
          auto &p = params[g];
          p.fix[l] = -128 * m.sum;
          p.r[l] = m.norm + dim / 2;
          p.scale[l] = float(m.delta / 2);
          for (int i = 0; i < dim; i += 4)
            std::memcpy(packed.data() + g * 64 * dim + 64 * i + 4 * l, z + i,
                        4);
        }
      }
  }
  // Positive scaling is a power of two. Round the signed integer upward
  // before scaling because the 512-wide exact binary32 argument no longer
  // holds.
  template <bool Seed>
  void tile(int g, const uint8_t *hx, Meta h, float &best, int &leader) {
    auto &p = params[g];
    const auto *a = packed.data() + g * 64 * dim;
    __m512i z[4];
    for (int k = 0; k < 4; k++)
      z[k] = _mm512_loadu_si512(p.fix + 16 * k);
    for (int i = 0; i < dim; i += 4) {
      int bits;
      std::memcpy(&bits, hx + i, 4);
      auto q = _mm512_set1_epi32(bits);
      for (int k = 0; k < 4; k++)
        z[k] = _mm512_dpbusd_epi32(z[k], q,
                                   _mm512_loadu_si512(a + i * 64 + k * 64));
    }
    for (int k = 0; k < 4; k++) {
      int j = g * 64 + 16 * k;
      auto scale = _mm512_mul_ps(_mm512_loadu_ps(p.scale + 16 * k),
                                 _mm512_set1_ps(float(h.delta)));
      auto twice = _mm512_add_epi32(z[k], z[k]);
      if constexpr (Seed) {
        auto mid = _mm512_mul_ps(scale, _mm512_cvtepi32_ps(twice));
        if (_mm512_cmp_ps_mask(mid, _mm512_set1_ps(best), _CMP_GT_OQ)) {
          best = _mm512_reduce_max_ps(mid);
          leader = j + __builtin_ctz(_mm512_cmp_ps_mask(
                           mid, _mm512_set1_ps(best), _CMP_EQ_OQ));
        }
      }
      auto r = _mm512_add_epi32(_mm512_loadu_si512(p.r + 16 * k),
                                _mm512_set1_epi32(h.norm));
      auto bound =
          _mm512_cvt_roundepi32_ps(_mm512_add_epi32(twice, r),
                                   _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
      _mm512_storeu_ps(ub.data() + j, _mm512_mul_ps(scale, bound));
    }
  }
  double full(int j, const float *x) const {
    return dot(w + ids[j] * dim, x, dim);
  }
  // Two waves. 02 uses the largest interval lower bound, 03 a midpoint.
  int rank(const float *x, int *stats, int seed) {
    if (!environment() || !valid(x, dim, 512) || seed < 1 || seed > tiles)
      return -2;
    int8_t sx[dim];
    uint8_t hx[dim];
    auto h = quant(x, sx, dim);
    for (int i = 0; i < dim; i++)
      hx[i] = uint8_t(int(sx[i]) + 128);
    int first = tiled ? seed : tiles / 2;
    int stop = tiles;
    double norm = std::sqrt(dot(x, x, dim)) + 0x1p-22;
    double offset = dot(center, x, dim) + err[0] * norm + 0x1p-10, ss = 0;
    double local[4] = {};
    int id[4] = {};
    int leader = -1;
    double anchor = 0, cut = 0;
#pragma omp parallel num_threads(4)
    {
      int tid = omp_get_thread_num();
      double lower = -INFINITY;
      float mid = -INFINITY;
      int key = -1;
#pragma omp for reduction(+ : ss) schedule(static, 16)
      for (int j = 0; j < dim; j++) {
        int skip = j / 64 * 64;
        double a = native(u + j * dim + skip, x + skip, dim - skip);
        ss += a * a;
      }
      for (int stage = 0; stage < 2; stage++) {
        int begin = stage ? first : 0, end = stage ? stop : first;
#pragma omp for schedule(static) nowait
        for (int g = begin; g < end; g++) {
          if (!tiled) {
            for (int j = g * 64; j < (g + 1) * 64; j++) {
              auto m = metadata[j];
              double scale = h.delta * m.delta;
              double score =
                  scale * intdot(packed.data() + j * dim, sx, dim, m.sum);
              double r = scale * (0.5 * (h.norm + m.norm) + 0.25 * dim) + eps;
              upper[j] = score + r;
              if (score - r > lower) {
                lower = score - r;
                key = j;
              }
            }
          } else if (!stage)
            tile<true>(g, hx, h, mid, key);
          else
            tile<false>(g, hx, h, mid, key);
        }
        local[tid] = tiled ? mid : lower;
        id[tid] = key;
#pragma omp barrier
#pragma omp single
        {
          int k = int(std::max_element(local, local + omp_get_num_threads()) -
                      local);
          if (!stage) {
            leader = id[k];
            anchor = full(leader, x);
            cut = anchor - eps;
            if (!tiled)
              cut = std::max(cut, local[k]);
            double scale = std::sqrt(ss) + 0x1p-14 * err[1] * norm + 0x1p-60;
            int lo = first;
            while (lo < stop) {
              int g = (lo + stop) / 2;
              if (offset + scale * rad[64 * g] < cut)
                stop = g;
              else
                lo = g + 1;
            }
          } else if (!tiled)
            cut = std::max(cut, local[k]);
        }
      }
    }
    stats[0] = stop * 64;
    stats[1] = 1;
    stats[2] = 0;
    int winner = ids[leader];
    double best = anchor, second = -INFINITY;
    float threshold = std::nextafter(float(cut), -INFINITY);
    int n = 0;
    auto refine = [&](int j) {
      if (j != leader)
        survivors[n++] = j;
    };
    if (tiled) {
      for (int j = 0; j < stop * 64; j += 16) {
        unsigned mask =
            _mm512_cmp_ps_mask(_mm512_loadu_ps(ub.data() + j),
                               _mm512_set1_ps(threshold), _CMP_GE_OQ);
        while (mask) {
          refine(j + __builtin_ctz(mask));
          mask &= mask - 1;
        }
      }
    } else {
      for (int j = 0; j < stop * 64; j++)
        if (upper[j] >= cut)
          refine(j);
    }
    stats[1] += n;
#pragma omp parallel for num_threads(4) schedule(static) if (n >= 128)
    for (int k = 0; k < n; k++)
      precise[k] = full(survivors[k], x);
    for (int k = 0; k < n; k++) {
      double score = precise[k];
      if (score > best) {
        second = best;
        best = score;
        winner = ids[survivors[k]];
      } else
        second = std::max(second, score);
    }
    if (best - second > 2 * eps)
      return winner;
    stats[2] = 1;
    mpq_class high;
    int result = -1;
    for (int z = -1; z < n; z++)
      if ((z < 0 ? anchor : precise[z]) >= best - 4 * eps) {
        int i = ids[z < 0 ? leader : survivors[z]];
        mpq_class a;
        for (int k = 0; k < dim; k++)
          a += mpq_class(w[i * dim + k]) * mpq_class(x[k]);
        if (result < 0 || a > high || (a == high && i < result)) {
          result = i;
          high = a;
        }
      }
    return result;
  }
};
} // namespace
extern "C" {
Screen *make04(const float *w, const float *c, const float *u, const double *r,
               const double *e, const int *i, int tile) {
  if (!environment())
    return nullptr;
  return new Screen(w, c, u, r, e, i, tile);
}
void free04(Screen *s) { delete s; }
int rank04(Screen *s, const float *x, int *stats, int seed) {
  return s->rank(x, stats, seed);
}
}
