// Experimental lazy final readout, independent of the full-distribution router.
// Precondition: bounded finite binary32 inputs checked at the boundary in
// precision.py. All arithmetic is round-to-nearest without contraction or
// fast-math.
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
namespace {
constexpr int D = 64, V = 512;
constexpr double eps = 0x1p-28;
static_assert(std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<double>::digits == 53);
struct Low {
  int8_t data[D];
  int norm;
  double delta;
};
Low quantize(const float *p) {
  Low q{};
  float bound = 0;
  for (int j = 0; j < D; j++)
    bound = std::max(bound, std::abs(p[j]));
  // Binary powers guarantee exact scaling. Magnitude at most 127.
  int e = -24;
  if (bound > 0)
    e = std::max(e, std::ilogb(bound) - 6);
  q.delta = std::ldexp(1., e);
  if (127 * q.delta < bound)
    q.delta *= 2.;
  double inv = 1 / q.delta;
  for (int j = 0; j < D; j++) {
    int n = int(std::nearbyint(double(p[j]) * inv));
    q.data[j] = int8_t(n);
    q.norm += std::abs(n);
  }
  return q;
}
struct Round {
  Low rows[V];
  explicit Round(const float *m) {
    for (int i = 0; i < V; i++)
      rows[i] = quantize(m + i * D);
  }
};
inline double fine(const float *w, const float *x, double a, double b,
                   float q) {
  double s[8] = {};
  for (int j = 0; j < D; j += 8)
    for (int k = 0; k < 8; k++)
      s[k] += double(w[j + k]) * double(x[j + k]);
  double sum = 0;
  for (double z : s)
    sum += z;
  return a * sum + b * double(q);
}
struct Best {
  double top = -INFINITY, runner = -INFINITY;
  int id = -1, n = 0;
  void see(int j, double val) {
    if (val > top) {
      runner = top;
      top = val;
      id = j;
    } else
      runner = std::max(runner, val);
    ++n;
  }
  int decide() const { return top - runner > 2 * eps ? id : -1; }
};
} // namespace
extern "C" {
Round *make_low(const float *w) { return new Round(w); }
void release_low(Round *p) { delete p; }
size_t payload() { return sizeof(Round); }
int rank_scores(const Round *obj, const float *w, const float *x,
                const float *scores, const float *ab, int n, int mode,
                int *out) {
  if (std::fegetround() != FE_TONEAREST)
    return -1;
  for (int t = 0; t < n; t++, x += D, scores += V, ab += 2, out += 3) {
    double a = ab[0], b = ab[1];
    Best best;
    if (mode == 3) {
      float top = -INFINITY;
      int which = -1;
      for (int j = 0; j < V; j++) {
        float s[16] = {};
        for (int i = 0; i < 64; i += 16)
          for (int k = 0; k < 16; k++)
            s[k] += w[j * D + i + k] * x[i + k];
        float sum = 0;
        for (float z : s)
          sum += z;
        float z = ab[0] * sum + ab[1] * scores[j];
        if (z > top) {
          top = z;
          which = j;
        }
      }
      out[0] = which;
      out[1] = V;
      out[2] = V;
      continue;
    }
    if (mode == 0) {
      for (int j = 0; j < V; j++)
        best.see(j, fine(w + D * j, x, a, b, scores[j]));
      out[0] = best.decide();
      out[1] = V;
      out[2] = V;
      continue;
    }
    Low h = quantize(x);
    double upper[V], max_lower = -INFINITY;
    for (int j = 0; j < V; j++) {
      auto &e = obj->rows[j];
      int dot = 0;
      for (int i = 0; i < D; i++)
        dot += int(h.data[i]) * int(e.data[i]);
      double scale = a * h.delta * e.delta;
      double approx = scale * dot + b * double(scores[j]);
      double radius = std::abs(scale) * (.5 * (h.norm + e.norm) + 16.) + eps;
      max_lower = std::max(max_lower, approx - radius);
      upper[j] = approx + radius;
    }
    int candidates[V], k = 0;
    for (int j = 0; j < V; j++)
      if (upper[j] >= max_lower)
        candidates[k++] = j;
    out[2] = k;
    if (k == 1) {
      out[0] = candidates[0];
      out[1] = 0;
      continue;
    }
    if (mode == 2) {
      out[0] = -1;
      out[1] = 0;
      continue;
    } // exhausted low-precision fuel
    for (int i = 0; i < k; i++) {
      int j = candidates[i];
      best.see(j, fine(w + D * j, x, a, b, scores[j]));
    }
    out[0] = best.decide();
    out[1] = k;
  }
  return 0;
}
}
// Single-query wrapper. Validate the dynamic inputs to the error proof.
// -2 means invalid input, -1 requests exact dyadic comparison.
extern "C" int rank_one(const Round *low, const float *weights, const float *h,
                        const float *raw, const float *st, const double *w,
                        int mode, float *ab) {
  double n = st[1], d = st[2];
  double f[] = {1, st[0] / 5., std::log1p(n) / 10, std::log1p(d) / 6,
                n / std::max(1., n + d)};
  double a = 0, b = 0;
  for (int i = 0; i < 5; i++) {
    a += f[i] * w[2 * i];
    b += f[i] * w[2 * i + 1];
  }
  ab[0] = float(a);
  ab[1] = float(b);
  if (!(std::abs(ab[0]) <= 8 && std::abs(ab[1]) <= 8))
    return -2;
  for (int j = 0; j < D; j++)
    if (!(std::abs(h[j]) <= 32))
      return -2;
  for (int j = 0; j < V; j++)
    if (!(std::abs(raw[j]) <= 32))
      return -2;
  int out[3];
  if (rank_scores(low, weights, h, raw, ab, 1, mode, out))
    return -2;
  return out[0];
}
