#include <memory>
// StoryLM batch-one greedy generation. A proposed run shares each trunk weight
// load across up to four causal positions. Every position uses the same
// reduction tree as a single step. There is no lookahead in the attention mask.
#include "tiles.cpp"

namespace {
constexpr int D = 512, V = 10000, Time = 256, F = 1344, L = 4, B = 4, K = 32;
struct Layer {
  const float *norm1, *q, *k, *v, *output, *norm2, *gate, *up, *down;
};
struct Model {
  const float *embedding, *norm, *cosine, *sine;
  Layer layer[L];
};
static_assert(sizeof(Model) == 40 * sizeof(const float *));
struct Cache {
  float k[L][Time * D], v[L][Time * D];
};

template <int N, int Width, int Height>
inline void project(const float *w, const float *x, float *out) {
  for (int r = 0; r < Height; ++r) {
#ifdef __AVX512F__
    __m512 s[N][4] = {};
    for (int j = 0; j < Width; j += 64) {
      for (int k = 0; k < 4; ++k) {
        auto z = _mm512_loadu_ps(w + r * Width + j + k * 16);
        for (int t = 0; t < N; ++t)
          s[t][k] = _mm512_fmadd_ps(
              z, _mm512_loadu_ps(x + t * Width + j + k * 16), s[t][k]);
      }
    }
    for (int t = 0; t < N; ++t)
      out[t * Height + r] = _mm512_reduce_add_ps(_mm512_add_ps(
          _mm512_add_ps(s[t][0], s[t][1]), _mm512_add_ps(s[t][2], s[t][3])));
#else
    for (int t = 0; t < N; ++t)
      out[t * Height + r] = native(w + r * Width, x + t * Width, Width);
#endif
  }
}

void rms(const float *in, const float *gain, float *out, int n) {
  for (int i = 0; i < n; ++i) {
    float s = 0;
    for (int k = 0; k < D; ++k)
      s += in[k] * in[k];
    float norm = std::sqrt(s / D + 1e-5f);
    for (int k = 0; k < D; ++k)
      out[k] = in[k] / norm * gain[k];
    in += D;
    out += D;
  }
}

void rotate(float *x, const Model *p, int pos) {
  for (int i = 0; i < D; i += 2) {
    int k = (pos * K + i % K) / 2;
    float a = x[i], b = x[i + 1], c = p->cosine[k], s = p->sine[k];
    x[i] = a * c - b * s;
    x[i + 1] = a * s + b * c;
  }
}

void attend(const float *q, Cache &cache, int layer, int pos, float *z) {
  for (int j = 0; j < D; j += K) {
    float scores[Time];
    float hi = -INFINITY;
    for (int i = 0; i <= pos; ++i) {
      float a = 0;
      for (int k = 0; k < K; ++k)
        a += q[j + k] * cache.k[layer][i * D + j + k];
      scores[i] = a / std::sqrt(float(K));
      hi = std::max(hi, scores[i]);
    }
    float sum = 0;
    for (int i = 0; i <= pos; ++i) {
      scores[i] = std::exp(scores[i] - hi);
      sum += scores[i];
    }
    std::fill(z + j, z + j + K, 0.f);
    for (int i = 0; i <= pos; ++i) {
      float a = scores[i] / sum;
      for (int k = 0; k < K; ++k)
        z[j + k] += a * cache.v[layer][i * D + j + k];
    }
  }
}

template <int N>
void advance(const Model *p, const int *tokens, int pos, Cache &cache,
             float *hidden) {
  float h[N * D], x[N * D], q[N * D], z[N * D], mix[N * D], g[N * F], u[N * F];
  for (int t = 0; t < N; ++t)
    std::copy_n(p->embedding + tokens[t] * D, D, h + t * D);
  for (int l = 0; l < L; ++l) {
    const auto &a = p->layer[l];
    rms(h, a.norm1, x, N);
    project<N, D, D>(a.q, x, q);
    project<N, D, D>(a.k, x, &cache.k[l][pos * D]);
    project<N, D, D>(a.v, x, &cache.v[l][pos * D]);
    for (int t = 0; t < N; ++t) {
      rotate(q + t * D, p, pos + t);
      rotate(cache.k[l] + (pos + t) * D, p, pos + t);
      attend(q + t * D, cache, l, pos + t, z + t * D);
    }
    project<N, D, D>(a.output, z, mix);
    for (int i = 0; i < N * D; ++i)
      h[i] += mix[i];
    rms(h, a.norm2, x, N);
    project<N, D, F>(a.gate, x, g);
    project<N, D, F>(a.up, x, u);
    for (int i = 0; i < N * F; ++i)
      g[i] = (g[i] * (1.f / (1.f + std::exp(-g[i])))) * u[i];
    project<N, F, D>(a.down, g, mix);
    for (int i = 0; i < N * D; ++i)
      h[i] += mix[i];
  }
  rms(h, p->norm, hidden, N);
}

void dispatch(const Model *m, const int *tok, int pos, int n, Cache &cache,
              float *h) {
  switch (n) {
  case 1:
    advance<1>(m, tok, pos, cache, h);
    break;
  case 2:
    advance<2>(m, tok, pos, cache, h);
    break;
  case 3:
    advance<3>(m, tok, pos, cache, h);
    break;
  case 4:
    advance<4>(m, tok, pos, cache, h);
    break;
  }
}

// Last input is verified. A previous match can overlap the current suffix.
// Extend it periodically when it reaches the end of the known history.
int draft(const int *history, int pos, int *buf, int cap, int policy) {
  buf[0] = history[pos];
  if (!policy || cap == 1)
    return 1;
  int best = 0, period = 0;
  for (int j = pos - 1; j >= 0; --j) {
    if (history[j] != history[pos])
      continue;
    int n = 1;
    while (n <= j && n < 12 && history[j - n] == history[pos - n])
      ++n;
    if (n > best) {
      best = n;
      period = pos - j;
    }
    if (best == 12)
      break;
  }
  if (best < 2)
    return 1;
  // The fixed policy always requests three drafts after a bigram match.
  int count = policy == 1 ? cap : std::min(cap, best);
  for (int i = 1; i < count; ++i)
    buf[i] = history[pos - period + i % period];
  return count;
}
} // namespace

// Process all but the final prompt token for prefill. Timing includes full
// generation, KV-cache allocation, draft selection, rejected work and readout.
extern "C" int generate(const Model *model, Head *head, Tiled *tiles,
                        const int *prompt, int n, int steps, int eos,
                        int policy, int *out, int *stats, int64_t *timing,
                        float *capture) {
  using Clock = std::chrono::steady_clock;
  if (!environment() || n < 1 || steps < 1 || n > Time || steps > Time ||
      n + steps > Time || policy < 0 || policy > 2 ||
      (bool(head) == bool(tiles)))
    return -2;
  Head *which = head ? head : &tiles->base;
  if (which->v != V || which->d != D)
    return -2;
  for (int i = 0; i < n; ++i)
    if (prompt[i] < 0 || prompt[i] >= V)
      return -2;
  auto start = Clock::now();
  int history[Time];
  std::copy_n(prompt, n, history);
  std::unique_ptr<Cache> storage(new Cache);
  auto &cache = *storage;
  float hidden[B * D];
  for (int i = 0; i < n - 1; i += B)
    dispatch(model, history + i, i, std::min(B, n - 1 - i), cache, hidden);
  auto ready = Clock::now();
  int pos = n - 1, last = pos + steps;
  float ab[2] = {1, 0};
  std::fill(stats, stats + 7, 0);
  while (pos < last) {
    int tok[B];
    int batch = draft(history, pos, tok, std::min(B, last - pos), policy);
    dispatch(model, tok, pos, batch, cache, hidden);
    ++stats[0];
    stats[1] += batch;
    for (int i = 0; i < batch; ++i) {
      int counts[7];
      float *x = hidden + i * D;
      int id = head ? head->rank(x, nullptr, ab, 3, counts)
                    : tiles->query(x, 3, counts, nullptr);
      if (id < 0)
        return -2;
      if (capture)
        std::copy_n(x, D, capture + stats[2] * D);
      stats[3] += counts[3];
      stats[4] += counts[1];
      stats[5] += counts[2];
      out[stats[2]++] = id;
      history[++pos] = id;
      if (id == eos) {
        ++stats[6];
        break;
      }
      if (i + 1 < batch && tok[i + 1] != id)
        break;
    }
    if (stats[6])
      break;
    // On mismatch all future entries are unreachable. The next call starts
    // with the corrected token and overwrites the discarded K/V positions.
  }
  auto end = Clock::now();
  timing[0] =
      std::chrono::duration_cast<std::chrono::nanoseconds>(ready - start)
          .count();
  timing[1] =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - ready).count();
  return 0;
}
