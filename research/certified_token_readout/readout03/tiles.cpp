// Specialized for an unbiassed binary32 projection. Inherit the checked norms,
// quantizer, domain and tie-resolving fallback from TGR-READOUT-02.
#include "../readout.cpp"
#include <cstring>
namespace {
constexpr int lanes = 64;
struct Pack {
  int fix[lanes], radius[lanes];
  float unit[lanes];
};

struct Tiled {
  Head base;
  int v, d, nt, seed_tiles;
  std::vector<int8_t> weights;
  std::vector<Pack> packs;
  std::vector<float> upper;
  bool prune;
  Tiled(const float *w, int n, int width)
      : base(w, n, width, Dense, n, false), v(n), d(width),
        nt((v + lanes - 1) / lanes) {}
  bool init(const float *c, const float *u, const float *beta, int seed,
            bool use_gate) {
    if (!base.metric.prepare(v, d, base.w, c, u, beta, lanes, base.ids))
      return false;
    seed_tiles = std::min(nt, seed);
    prune = use_gate;
    weights.resize(nt * d * lanes);
    packs.resize(nt);
    upper.resize(nt * lanes);
    for (int j = 0; j < v; ++j) {
      int8_t tmp[512];
      auto m = quant(base.w + base.ids[j] * d, tmp, d);
      int tile = j / lanes, k = j % lanes;
      auto &p = packs[tile];
      p.fix[k] = -128 * m.sum;
      p.radius[k] = m.norm + d / 2;
      p.unit[k] = float(m.delta * 0.5);
      for (int i = 0; i < d; i += 4)
        std::memcpy(weights.data() + (tile * d + i) * lanes + 4 * k, tmp + i,
                    4);
    }
    return true;
  }

  // Compute exact dyadic upper endpoints for a tile. Only the seed region
  // also needs the midpoints. Padding is excluded from the reduction.
  template <bool Find>
  void scan(int start, int end, const uint8_t *hx, const Meta &h, float &best,
            int &leader) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && !defined(PORTABLE)
    __m512 high = _mm512_set1_ps(-INFINITY);
    __m512i which = _mm512_setzero_si512();
    const __m512i indexes =
        _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
#endif
    for (int g = start; g < end; ++g) {
      const auto &p = packs[g];
      auto w = weights.data() + g * d * lanes;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && !defined(PORTABLE)
      __m512i s[4];
      for (int k = 0; k < 4; ++k)
        s[k] = _mm512_loadu_si512(p.fix + 16 * k);
      for (int i = 0; i < d; i += 4) {
        int bits;
        std::memcpy(&bits, hx + i, 4);
        auto q = _mm512_set1_epi32(bits);
        for (int k = 0; k < 4; ++k)
          s[k] = _mm512_dpbusd_epi32(
              s[k], q, _mm512_loadu_si512(w + i * lanes + k * 64));
      }
      for (int k = 0; k < 4; ++k) {
        int j = g * lanes + 16 * k;
        auto unit = _mm512_mul_ps(_mm512_loadu_ps(p.unit + 16 * k),
                                  _mm512_set1_ps(float(h.delta)));
        auto twice = _mm512_add_epi32(s[k], s[k]);
        if constexpr (Find) {
          auto mid = _mm512_mul_ps(unit, _mm512_cvtepi32_ps(twice));
          auto ids = _mm512_add_epi32(_mm512_set1_epi32(j), indexes);
          auto take = _mm512_cmplt_epi32_mask(ids, _mm512_set1_epi32(v)) &
                      _mm512_cmp_ps_mask(mid, high, _CMP_GT_OQ);
          high = _mm512_mask_mov_ps(high, take, mid);
          which = _mm512_mask_mov_epi32(which, take, ids);
        }
        auto r = _mm512_add_epi32(_mm512_loadu_si512(p.radius + 16 * k),
                                  _mm512_set1_epi32(h.norm));
        auto bound =
            _mm512_mul_ps(unit, _mm512_cvtepi32_ps(_mm512_add_epi32(twice, r)));
        _mm512_storeu_ps(upper.data() + j, bound);
      }
#else
      for (int k = 0; k < lanes && g * lanes + k < v; ++k) {
        int z = p.fix[k];
        for (int i = 0; i < d; i += 4)
          for (int m = 0; m < 4; ++m)
            z += hx[i + m] * w[i * lanes + 4 * k + m];
        float u = p.unit[k] * float(h.delta);
        int j = g * lanes + k;
        upper[j] = u * (2 * z + p.radius[k] + h.norm);
        float mid = u * (2 * z);
        if (Find && (mid > best || (mid == best && j % 16 < leader % 16))) {
          best = mid;
          leader = j;
        }
      }
#endif
    }
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && !defined(PORTABLE)
    if constexpr (Find) {
      float scores[16];
      int ids[16];
      _mm512_storeu_ps(scores, high);
      _mm512_storeu_si512(ids, which);
      for (int k = 0; k < 16; ++k)
        if (scores[k] > best) {
          best = scores[k];
          leader = ids[k];
        }
    }
#endif
  }

  // Optional trace contains the anchor followed by the unresolved challengers.
  // It is only requested in the untimed quantum comparison.
  int query(const float *x, int fuel, int *cnt, int *trace) {
    std::fill(cnt, cnt + 7, 0);
    if (!environment() || fuel < 1 || fuel > 3 || !valid(x, d, 32))
      return -2;
    if (fuel == 1)
      return -1;
    int8_t input[512];
    uint8_t hx[512];
    auto h = quant(x, input, d);
    for (int k = 0; k < d; ++k)
      hx[k] = uint8_t(int(input[k]) + 128);
    int leader = -1;
    float maxmid = -INFINITY;
    scan<true>(0, seed_tiles, hx, h, maxmid, leader);
    int id = base.ids[leader];
    double top = dot(base.w + id * d, x, d), runner = -INFINITY;
    double lower = top - guard;
    cnt[2] = 1;
    if (trace)
      trace[0] = id;
    int stop = nt;
    if (prune && seed_tiles < nt) {
      auto &m = base.metric;
      double norm = std::sqrt(dot(x, x, d)) + 0x1p-32;
      double offset = dot(m.center.data(), x, d) + m.residual * norm + 0x1p-18;
      double scale = m.projected_norm(x, d, norm);
      // Radii decrease. Locate the first excluded tile in logarithmic probes.
      int lo = seed_tiles;
      while (lo < stop) {
        int g = (lo + stop) / 2;
        ++cnt[5];
        if (offset + scale * m.radii[g] < lower)
          stop = g;
        else
          lo = g + 1;
      }
    }
    scan<false>(seed_tiles, stop, hx, h, maxmid, leader);
    int seen = std::min(v, stop * lanes);
    cnt[0] = nt - stop;
    cnt[1] = seen;
    cnt[4] = 1;
    float cut = std::nextafter(float(lower), -INFINITY);
    auto refine = [&](int j) {
      if (j == leader || j >= seen)
        return;
      int i = base.ids[j];
      if (trace)
        trace[cnt[4]] = i;
      ++cnt[2];
      ++cnt[4];
      double score = dot(base.w + i * d, x, d);
      if (score > top) {
        runner = top;
        top = score;
        id = i;
      } else
        runner = std::max(runner, score);
    };
#if defined(__AVX512F__) && !defined(PORTABLE)
    for (int j = 0; j < seen; j += 16) {
      unsigned mask = _mm512_cmp_ps_mask(_mm512_loadu_ps(upper.data() + j),
                                         _mm512_set1_ps(cut), _CMP_GE_OQ);
      while (mask) {
        refine(j + __builtin_ctz(mask));
        mask &= mask - 1;
      }
    }
#else
    for (int j = 0; j < seen; ++j)
      if (upper[j] >= cut)
        refine(j);
#endif
    if (top - runner > 2 * guard)
      return id;
    if (fuel == 2)
      return -1;
    cnt[3] = 1;
    cnt[6] = v;
    return base.rational(x, nullptr, 1, 0);
  }
};
} // namespace
extern "C" {
Tiled *tile_make(const float *w, int v, int d, const float *c, const float *u,
                 const float *b, int seed, int gate) {
  if (!environment() || v <= 0 || v > 100000 || d < 64 || d > 512 || d % 64 ||
      seed < 1 || seed > 100000 || !valid(w, v * d, 2))
    return nullptr;
  auto p = new Tiled(w, v, d);
  if (p->init(c, u, b, seed, gate))
    return p;
  delete p;
  return nullptr;
}
void tile_delete(Tiled *p) { delete p; }
int tile_rank(Tiled *p, const float *x, int fuel, int *c, int *trace) {
  return p->query(x, fuel, c, trace);
}
void tile_bench(Tiled *p, const float *x, int n, const int *order, int *out,
                int64_t *ns) {
  using Clock = std::chrono::steady_clock;
  for (int i = 0; i < n; ++i) {
    int j = order[i];
    auto start = Clock::now();
    out[8 * i] = p->query(x + j * p->d, 3, out + 8 * i + 1, nullptr);
    ns[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() -
                                                                 start)
                .count();
  }
}
}
