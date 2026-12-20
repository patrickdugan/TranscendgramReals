// Included inside readout.cpp's private namespace, after native() and dot().
// All offline proposals are rechecked here. Nothing assumes that the proposed
// triangular map is invertible, or that the numerical solve was accurate.
struct Metric {
  bool enabled = false, bound = false, anchor = false;
  double frob = 0, residual = 0;
  std::vector<float> transform, center;
  std::vector<double> radii;

  bool prepare(int v, int d, const float *w, const float *c, const float *u,
               const float *beta, int block, std::vector<int> &ids) {
    if (!environment() || !valid(c, d, 2) || !valid(u, d * d, 64) ||
        !valid(beta, v * d, 512))
      return false;
    std::vector<float> columns(d * d);
    double ss = 0;
    for (int i = 0; i < d; ++i) {
      for (int k = 0; k < d; ++k) {
        float a = u[i * d + k];
        if (k < i && a != 0)
          return false;
        columns[k * d + i] = a;
        ss += double(a) * a;
      }
      // Pad the upper triangle on the left to whole native vectors.
      transform.insert(transform.end(), u + i * d + i / 64 * 64,
                       u + (i + 1) * d);
    }
    frob = std::sqrt(ss) + 0x1p-24;
    if (!(frob <= 64))
      return false;
    center.assign(c, c + d);
    std::vector<double> r(v);
    ids.resize(v);
    for (int j = 0; j < v; ++j) {
      ids[j] = j;
      const float *z = beta + j * d;
      r[j] = std::sqrt(dot(z, z, d)) + 0x1p-28;
      if (!(r[j] <= 512))
        return false;
      double e2 = 0;
      for (int k = 0; k < d; ++k) {
        int n = (k / 8 + 1) * 8;
        double e =
            double(w[j * d + k]) - c[k] - dot(columns.data() + k * d, z, n);
        e2 += e * e;
      }
      residual = std::max(residual, std::sqrt(e2) + 0x1p-20);
    }
    // Every suffix is enclosed by the radius of its first row.
    std::sort(ids.begin(), ids.end(), [&](int j, int k) {
      return r[j] > r[k] || (r[j] == r[k] && j < k);
    });
    for (int j = 0; j < v; j += block)
      radii.push_back(r[ids[j]]);
    enabled = true;
    return true;
  }

  double projected_norm(const float *x, int d, double norm) const {
    const float *u = transform.data();
    double ss = 0;
    for (int i = 0; i < d; ++i) {
      int skip = i / 64 * 64;
      double z = native(u, x + skip, d - skip);
      ss += z * z;
      u += d - skip;
    }
    // A deliberately conservative single-precision matvec enclosure.
    return std::sqrt(ss) + 0x1p-16 * frob * norm + 0x1p-60;
  }
};
