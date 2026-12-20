// Single-query readout for frozen CPU heads. See AUDIT.md for domains and
// guards.
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <gmpxx.h>
#include <immintrin.h>
#include <limits>
#include <vector>

#ifdef __FAST_MATH__
#error "Unsafe for certification"
#endif
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4 &&
              std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);
namespace {
constexpr double guard = 0x1p-23;
enum Mode { Dense, Bounded, Adaptive, Ball, Ordered };

bool environment() {
  // Reject DAZ, FTZ and non-nearest SIMD or x87 rounding.
  return std::fegetround() == FE_TONEAREST && !(_mm_getcsr() & 0xe040);
}

bool valid(const float *p, int n, float limit) {
  for (int i = 0; i < n; ++i)
    if (!(std::abs(p[i]) <= limit))
      return false;
  return true;
}

// Native baseline. Explicit single-precision FMAs only here, four independent
// chains, followed by a tree reduction. Lowest ID wins a rounded tie.
inline float native(const float *w, const float *x, int d) {
#ifdef __AVX512F__
  __m512 s[4] = {};
  for (int i = 0; i < d; i += 64)
    for (int k = 0; k < 4; ++k)
      s[k] = _mm512_fmadd_ps(_mm512_loadu_ps(w + i + 16 * k),
                             _mm512_loadu_ps(x + i + 16 * k), s[k]);
  return _mm512_reduce_add_ps(
      _mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
#else
  float s[16] = {};
  for (int i = 0; i < d; i += 16)
    for (int k = 0; k < 16; ++k)
      s[k] += w[i + k] * x[i + k];
  for (int i = 8; i; i /= 2)
    for (int k = 0; k < i; ++k)
      s[k] += s[k + i];
  return s[0];
#endif
}

inline double dot(const float *w, const float *x, int d) {
  double s[8] = {};
  for (int i = 0; i < d; i += 8)
    for (int k = 0; k < 8; ++k)
      s[k] += double(w[i + k]) * x[i + k];
  double y = 0;
  for (double v : s)
    y += v;
  return y;
}

struct Meta {
  double delta;
  int norm, sum;
};
static_assert(sizeof(Meta) == 16);
Meta quant(const float *w, int8_t *dst, int d) {
  float max = 0;
  for (int k = 0; k < d; ++k)
    max = std::max(max, std::abs(w[k]));
  int e = max == 0 ? -24 : std::max(-24, std::ilogb(max) - 6);
  double u = std::ldexp(1., e);
  if (127 * u < max)
    u *= 2;
  Meta m{u, 0, 0};
  double inv = 1 / u;
  for (int k = 0; k < d; ++k) {
    int z = int(std::nearbyint(double(w[k]) * inv));
    dst[k] = int8_t(z);
    m.norm += std::abs(z);
    m.sum += z;
  }
  return m;
}

inline int intdot(const int8_t *w, const int8_t *x, int d, int sum) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
  __m512i acc = _mm512_setzero_si512();
  for (int k = 0; k < d; k += 64) {
    auto u =
        _mm512_xor_si512(_mm512_loadu_si512(x + k), _mm512_set1_epi8(-128));
    acc = _mm512_dpbusd_epi32(acc, u, _mm512_loadu_si512(w + k));
  }
  return _mm512_reduce_add_epi32(acc) - 128 * sum;
#else
  (void)sum;
  int acc = 0;
  for (int k = 0; k < d; ++k)
    acc += int(w[k]) * int(x[k]);
  return acc;
#endif
}

#include "readout02/metric.h"

struct Interval {
  double upper;
  int row;
};
struct Head {
  const float *w; // borrowed immutable storage
  int v, d, mode, block, groups;
  bool log_prior;
  std::vector<int8_t> packed;
  std::vector<Meta> meta;
  std::vector<float> center;
  std::vector<double> radius;
  std::vector<Interval> active;
  std::vector<int> ids;
  Metric metric;
  int token(int i) const { return mode == Ordered ? ids[i] : i; }
  Head(const float *w, int v, int d, int mode, int block, bool log_prior)
      : w(w), v(v), d(d), mode(mode), block(block),
        groups(mode >= Ball ? (v + block - 1) / block : 0),
        log_prior(log_prior) {
    if (mode < Adaptive)
      return;
    if (mode == Ordered) {
      // Offline alternative for the loose token-order bound. Only the
      // compressed weights move. Keep exact dots in original ID order.
      ids.resize(v);
      std::vector<double> norms(v);
      for (int j = 0; j < v; ++j) {
        ids[j] = j;
        norms[j] = dot(w + j * d, w + j * d, d);
      }
      std::sort(ids.begin(), ids.end(), [&](int i, int j) {
        return norms[i] < norms[j] || (norms[i] == norms[j] && i < j);
      });
    }
    packed.resize(v * d);
    meta.resize(v);
    active.resize(v);
    for (int j = 0; j < v; ++j)
      meta[j] = quant(w + token(j) * d, packed.data() + j * d, d);
    center.resize(groups * d);
    radius.resize(groups);
    for (int g = 0; g < groups; ++g) {
      int start = g * block, end = std::min(v, start + block);
      float *c = center.data() + g * d;
      for (int k = 0; k < d; ++k) {
        double s = 0;
        for (int j = start; j < end; ++j)
          s += w[token(j) * d + k];
        c[k] = float(s / (end - start));
      }
      double r2 = 0;
      for (int j = start; j < end; ++j) {
        double s = 0;
        for (int k = 0; k < d; ++k) {
          double z = double(w[token(j) * d + k]) - c[k];
          s += z * z;
        }
        r2 = std::max(s, r2);
      }
      radius[g] = std::sqrt(r2) + 0x1p-32;
    }
  }

  bool configure(const float *c, const float *u, const float *beta, int size,
                 int policy) {
    if (mode != Adaptive || metric.enabled || size < 1 || size > v ||
        policy < 1 || policy > 3)
      return false;
    if (!metric.prepare(v, d, w, c, u, beta, size, ids))
      return false;
    metric.bound = policy != 1;
    metric.anchor = policy != 2;
    block = size;
    for (int j = 0; j < v; ++j)
      meta[j] = quant(w + ids[j] * d, packed.data() + j * d, d);
    return true;
  }

  // Rare full fallback. GMP constructs the exact rational of each binary32
  // after lossless widening. The independent oracle uses integer bit decoding.
  int rational(const float *x, const float *q, float a, float b) const {
    int id = 0;
    mpq_class top;
    for (int j = 0; j < v; ++j) {
      mpq_class s;
      for (int k = 0; k < d; ++k)
        s += mpq_class(w[j * d + k]) * mpq_class(x[k]);
      s *= mpq_class(a);
      if (q)
        s += mpq_class(b) * mpq_class(q[j]);
      if (!j || s > top) {
        id = j;
        top = s;
      }
    }
    return id;
  }

  // result counters: groups pruned, compressed rows, original dots,
  // exact fallback queries, survivors, visited groups, exact fallback rows.
  int rank(const float *x, const float *q, const float *ab, int fuel,
           int *counts) {
    std::fill(counts, counts + 7, 0);
    if (!environment() || fuel < 1 || fuel > 3 || !valid(x, d, 32) ||
        !valid(ab, 2, 8) || (!q && ab[1] != 0))
      return -2;
    float a = ab[0], b = ab[1];
    double prior = 0;
    if (q) {
      // The prior is a separate materialized input. Every method pays this
      // domain scan. No group claims any skipped prior reads.
      const double ceiling = log_prior ? 0. : 32.;
      for (int j = 0; j < v; ++j)
        if (!(q[j] >= -32 && q[j] <= ceiling))
          return -2;
      // Static declared domain only. Do not estimate a maximum over tokens.
      prior = double(b) * (b < 0 ? -32. : ceiling);
    }
    if (mode == Dense) {
      float top = -INFINITY;
      int id = -1;
      for (int j = 0; j < v; ++j) {
        float s = a * native(w + j * d, x, d) + (q ? b * q[j] : 0.f);
        if (s > top) {
          top = s;
          id = j;
        }
      }
      counts[2] = v;
      return id;
    }
    if (metric.enabled)
      return search<true>(x, q, a, b, prior, fuel, counts);
    return search<false>(x, q, a, b, prior, fuel, counts);
  }

  template <bool shaped>
  int search(const float *x, const float *q, float a, float b, double prior,
             int fuel, int *counts) {
    int n = v;
    if (mode >= Adaptive) {
      int8_t hx[512];
      auto h = quant(x, hx, d);
      double norm = groups ? std::sqrt(dot(x, x, d)) + 0x1p-32 : 0;
      double lower = -INFINITY;
      int seen = 0;
      int leader = -1;
      double offset = 0, scale_bound = 0;
      if constexpr (shaped) {
        if (metric.bound) {
          double xnorm = std::sqrt(dot(x, x, d)) + 0x1p-32;
          offset = double(a) * dot(metric.center.data(), x, d) + prior +
                   std::abs(double(a)) * metric.residual * xnorm + 0x1p-18;
          scale_bound =
              std::abs(double(a)) * metric.projected_norm(x, d, xnorm);
        }
      }
      for (int start = 0; start < v; start += block) {
        if constexpr (shaped) {
          // One early fine dot tightens the incumbent. This is charged even
          // when the row is scored again during final refinement.
          if (metric.anchor && fuel >= 2 && start >= v / 2 &&
              start - block < v / 2 && leader >= 0) {
            double s = double(a) * dot(w + leader * d, x, d) +
                       (q ? double(b) * q[leader] : 0.);
            lower = std::max(lower, s - guard);
            ++counts[2];
          }
          if (metric.bound) {
            int g = counts[5]++;
            if (offset + scale_bound * metric.radii[g] < lower) {
              counts[0] = int(metric.radii.size()) - g;
              break;
            }
          }
        } else if (groups) {
          int g = counts[5]++;
          double ub = double(a) * dot(center.data() + g * d, x, d) +
                      std::abs(double(a)) * radius[g] * norm + prior + guard;
          if (ub < lower) {
            ++counts[0];
            continue;
          }
        }
        for (int j = start; j < std::min(v, start + block); ++j) {
          auto e = meta[j];
          double scale = double(a) * h.delta * e.delta;
          int z = intdot(packed.data() + j * d, hx, d, e.sum);
          int id = shaped ? ids[j] : token(j);
          double mid = scale * z + (q ? double(b) * q[id] : 0.);
          double r =
              std::abs(scale) * (.5 * (h.norm + e.norm) + .25 * d) + guard;
          if constexpr (shaped) {
            if (mid - r > lower)
              leader = id;
          }
          lower = std::max(lower, mid - r);
          active[seen++] = {mid + r, id};
        }
      }
      counts[1] = seen;
      n = 0;
      for (int i = 0; i < seen; ++i)
        if (active[i].upper >= lower)
          active[n++] = active[i];
      counts[4] = n;
      if (n == 1)
        return active[0].row;
    }
    if (fuel < 2)
      return -1;
    double top = -INFINITY, runner = -INFINITY;
    int id = -1;
    for (int i = 0; i < n; ++i) {
      int j = mode == Bounded ? i : active[i].row;
      double s = double(a) * dot(w + j * d, x, d) + (q ? double(b) * q[j] : 0.);
      if (s > top) {
        runner = top;
        top = s;
        id = j;
      } else
        runner = std::max(runner, s);
    }
    counts[2] += n;
    if (id >= 0 && top - runner > 2 * guard)
      return id;
    if (fuel < 3)
      return -1;
    counts[3] = 1;
    counts[6] = v;
    return rational(x, q, a, b);
  }
};
} // namespace

extern "C" {
int ready() { return environment(); }
Head *create(const float *w, int v, int d, int mode, int block, int log_prior) {
  if (!environment() || v < 1 || v > 100000 || d < 64 || d > 512 || d % 64 ||
      block < 1 || block > v || mode < Dense || mode > Ordered ||
      !valid(w, v * d, 2))
    return nullptr;
  return new Head(w, v, d, mode, mode < Ball ? v : block, log_prior != 0);
}
int configure(Head *p, const float *c, const float *u, const float *beta,
              int block, int policy) {
  return p->configure(c, u, beta, block, policy) ? 0 : -2;
}
void destroy(Head *p) { delete p; }
int select_one(Head *p, const float *x, const float *q, const float *ab,
               int fuel, int *counts) {
  return p->rank(x, q, ab, fuel, counts);
}
int select_stream(Head *p, const float *h, const float *q, const float *st,
                  const double *w, int *counts, float *ab) {
  double n = st[1], d = st[2];
  double f[] = {1, st[0] / 5., std::log1p(n) / 10, std::log1p(d) / 6,
                n / std::max(1., n + d)};
  double a = 0, b = 0;
  for (int k = 0; k < 5; ++k) {
    a += f[k] * w[2 * k];
    b += f[k] * w[2 * k + 1];
  }
  ab[0] = float(a);
  ab[1] = float(b);
  return p->rank(h, q, ab, 3, counts);
}
}

#include <chrono>
// Time one call per query. No Python scheduling, batched GEMM, or oracle in
// the measured interval. Counts, validation and fallback stay inside.
extern "C" void measure(Head *p, const float *x, const float *q,
                        const float *ab, int n, const int *order, int *out,
                        int64_t *ns) {
  using Clock = std::chrono::steady_clock;
  for (int i = 0; i < n; ++i) {
    int j = order[i];
    auto t = Clock::now();
    out[8 * i] = p->rank(x + j * p->d, q ? q + j * p->v : nullptr, ab + 2 * j,
                         3, out + 8 * i + 1);
    ns[i] =
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t)
            .count();
  }
}
