// Independent of the search code. Exhaustive exact arithmetic on IEEE binary32
// bit patterns. No quantizer, thresholds, floats or shared scoring routines.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <gmpxx.h>
#include <vector>

namespace {
struct Dyadic {
  int mant, exp;
  explicit Dyadic(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    int e = (bits >> 23) & 255;
    mant = (bits & 0x7fffff) + (e ? 0x800000 : 0);
    if (bits >> 31)
      mant = -mant;
    exp = std::max(e, 1) - 150;
  }
  mpz_class units() const { return mpz_class(mant) << (exp + 149); }
};
struct Array {
  int lo = 128, hi = -149;
  std::vector<Dyadic> data;
  Array(const float *p, int n) {
    data.reserve(n);
    for (int i = 0; i < n; ++i) {
      auto &v = data.emplace_back(p[i]);
      if (v.mant) {
        lo = std::min(lo, v.exp);
        hi = std::max(hi, v.exp);
      }
    }
    if (lo > hi)
      lo = hi;
    for (auto &v : data)
      if (!v.mant)
        v.exp = lo;
  }
};
} // namespace

extern "C" void oracle(int v, int d, int n, const float *weights,
                       const float *x, const float *q, const float *ab,
                       int *out) {
  Array w(weights, v * d);
  for (int t = 0; t < n; ++t) {
    Array h(x + t * d, d);
    auto a = Dyadic(ab[2 * t]).units(), b = Dyadic(ab[2 * t + 1]).units();
    // Two 24-bit mantissas, <=512 terms (9 bits), plus exponent spread.
    const bool narrow = w.hi - w.lo + h.hi - h.lo <= 69;
    mpz_class best;
    for (int j = 0; j < v; ++j) {
      mpz_class dot;
      const Dyadic *row = &w.data[j * d];
      if (narrow) {
        __int128 sum = 0;
        for (int k = 0; k < d; ++k) {
          auto u = row[k], z = h.data[k];
          int shift = u.exp + z.exp - w.lo - h.lo;
          sum += (int64_t(u.mant) * z.mant) * (__int128(1) << shift);
        }
        unsigned __int128 mag = sum < 0 ? -sum : sum;
        mpz_import(dot.get_mpz_t(), 1, 1, sizeof(mag), 0, 0, &mag);
        if (sum < 0)
          dot = -dot;
        dot <<= (w.lo + h.lo + 298);
      } else {
        for (int k = 0; k < d; ++k)
          dot += row[k].units() * h.data[k].units();
      }
      // Common score unit 2^-447. Walk ascending IDs and replace strictly.
      mpz_class score = dot * a;
      if (q)
        score += (b * Dyadic(q[t * v + j]).units()) << 149;
      if (!j || score > best) {
        best = score;
        out[t] = j;
      }
    }
  }
}
