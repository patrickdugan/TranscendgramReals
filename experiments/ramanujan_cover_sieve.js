"use strict";

const fs = require("node:fs");

function runExperiment() {
  let checks = 0;
  const check = (cond, msg) => {
    if (!cond) throw new Error("Assertion failed: " + msg);
    checks++;
  };
  const range = (n) => Array.from({ length: n }, (_, i) => i);
  const mod = (x, m) => ((x % m) + m) % m;
  const round6 = (x) => Math.round(x * 1e6) / 1e6;

  // Deterministic PRNG (LCG matching TranscendgramReals JS convention).
  function makeRng(seed) {
    let x = seed >>> 0;
    return () => {
      x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
      return x / 4294967296;
    };
  }

  function shuffle(arr, rng) {
    const a = arr.slice();
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const t = a[i];
      a[i] = a[j];
      a[j] = t;
    }
    return a;
  }

  // ==========================================================================
  // Linear algebra primitives (zero dependencies, exact Jacobi symmetric eig)
  // ==========================================================================

  function matZero(n) {
    return Array.from({ length: n }, () => new Float64Array(n));
  }

  function matEye(n) {
    const M = matZero(n);
    for (let i = 0; i < n; i++) M[i][i] = 1;
    return M;
  }

  function matClone(A) {
    return A.map((r) => Float64Array.from(r));
  }

  function matMul(A, B) {
    const n = A.length;
    const C = matZero(n);
    for (let i = 0; i < n; i++) {
      const Ai = A[i], Ci = C[i];
      for (let k = 0; k < n; k++) {
        const aik = Ai[k];
        if (aik === 0) continue;
        const Bk = B[k];
        for (let j = 0; j < n; j++) Ci[j] += aik * Bk[j];
      }
    }
    return C;
  }

  function matTranspose(A) {
    const n = A.length;
    const T = matZero(n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) T[j][i] = A[i][j];
    return T;
  }

  function matVec(A, v) {
    const n = A.length;
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      const Ai = A[i];
      for (let j = 0; j < n; j++) s += Ai[j] * v[j];
      out[i] = s;
    }
    return out;
  }

  function dot(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  function norm2(v) {
    return Math.sqrt(dot(v, v));
  }

  // Cyclic Jacobi eigendecomposition for real symmetric matrices.
  // Returns sorted descending eigenvalues and corresponding column eigenvectors V.
  function jacobiSym(A0, maxSweeps = 80, tol = 1e-13) {
    const n = A0.length;
    const A = matClone(A0);
    const V = matEye(n);
    for (let sweep = 0; sweep < maxSweeps; sweep++) {
      let maxOff = 0;
      for (let p = 0; p < n; p++) {
        for (let q = p + 1; q < n; q++) {
          const apq = Math.abs(A[p][q]);
          if (apq > maxOff) maxOff = apq;
        }
      }
      if (maxOff <= tol) break;
      for (let p = 0; p < n - 1; p++) {
        for (let q = p + 1; q < n; q++) {
          const apq = A[p][q];
          if (Math.abs(apq) <= tol * 0.1) continue;
          const app = A[p][p], aqq = A[q][q];
          const tau = (aqq - app) / (2 * apq);
          const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
          const c = 1 / Math.sqrt(1 + t * t);
          const s = t * c;
          A[p][p] = app - t * apq;
          A[q][q] = aqq + t * apq;
          A[p][q] = 0;
          A[q][p] = 0;
          for (let r = 0; r < n; r++) {
            if (r === p || r === q) continue;
            const arp = A[r][p], arq = A[r][q];
            const nrp = c * arp - s * arq;
            const nrq = s * arp + c * arq;
            A[r][p] = nrp; A[p][r] = nrp;
            A[r][q] = nrq; A[q][r] = nrq;
          }
          for (let r = 0; r < n; r++) {
            const vrp = V[r][p], vrq = V[r][q];
            V[r][p] = c * vrp - s * vrq;
            V[r][q] = s * vrp + c * vrq;
          }
        }
      }
    }
    const order = range(n).sort((i, j) => A[j][j] - A[i][i]);
    const vals = order.map((i) => A[i][i]);
    const vecs = matZero(n);
    for (let j = 0; j < n; j++) {
      const src = order[j];
      for (let i = 0; i < n; i++) vecs[i][j] = V[i][src];
    }
    // Independent relative residual check: max |A0 v_j - lam_j v_j| / max(1, ||A0||_F)
    let frob = 0;
    for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) frob += A0[i][k] * A0[i][k];
    const scale = Math.max(1, Math.sqrt(frob));
    let maxRes = 0;
    for (let j = 0; j < n; j++) {
      const lam = vals[j];
      for (let i = 0; i < n; i++) {
        let av = 0;
        const row = A0[i];
        for (let k = 0; k < n; k++) av += row[k] * vecs[k][j];
        const err = Math.abs(av - lam * vecs[i][j]);
        if (err > maxRes) maxRes = err;
      }
    }
    const relRes = maxRes / scale;
    check(relRes < 1e-10, `Jacobi relative eigenresidual too large: ${relRes}`);
    return { vals, vecs, maxRes: relRes };
  }

  // Exact spectral norm ||M||_2 = sqrt(lambda_max(M^T M)).
  function spectralNorm2(M) {
    const G = matMul(matTranspose(M), M);
    const { vals } = jacobiSym(G, 80, 1e-13);
    return Math.sqrt(Math.max(0, vals[0]));
  }

  // ==========================================================================
  // BENCHMARK 1A: Explicit Ramanujan Cayley/LPS/Paley Graphs vs Baselines
  // ==========================================================================

  function buildPaley(q) {
    check(q % 4 === 1, "Paley prime must be 1 mod 4");
    const qr = new Set();
    for (let x = 1; x < q; x++) qr.add((x * x) % q);
    const A = matZero(q);
    for (let i = 0; i < q; i++) {
      for (let j = 0; j < q; j++) {
        if (i !== j && qr.has(mod(i - j, q))) A[i][j] = 1;
      }
    }
    return { name: `Paley(${q})`, family: "ramanujan_cayley", n: q, d: (q - 1) / 2, bipartite: false, A };
  }

  function buildPetersen() {
    const A = matZero(10);
    const addEdge = (u, v) => { A[u][v] = 1; A[v][u] = 1; };
    for (let i = 0; i < 5; i++) {
      addEdge(i, (i + 1) % 5);
      addEdge(i, i + 5);
      addEdge(5 + i, 5 + ((i + 2) % 5));
    }
    return { name: "Petersen", family: "ramanujan_schreier", n: 10, d: 3, bipartite: false, A };
  }

  function buildHeawood() {
    // Incidence graph of the Fano plane PG(2, 2): 7 points + 7 lines, 3-regular bipartite.
    const lines = [
      [0, 1, 3], [1, 2, 4], [2, 3, 5], [3, 4, 6],
      [4, 5, 0], [5, 6, 1], [6, 0, 2]
    ];
    const A = matZero(14);
    for (let l = 0; l < 7; l++) {
      for (const pt of lines[l]) {
        A[pt][7 + l] = 1;
        A[7 + l][pt] = 1;
      }
    }
    return { name: "Heawood", family: "ramanujan_bipartite", n: 14, d: 3, bipartite: true, A };
  }

  function buildLPS13_5() {
    // Lubotzky-Phillips-Sarnak Cayley graph X^{13, 5} on PGL_2(F_5): 120 vertices, 14-regular bipartite.
    const q = 5;
    const invMod = (a) => {
      for (let x = 1; x < q; x++) if ((a * x) % q === 1) return x;
      throw new Error("no inverse");
    };
    const normM = (M) => {
      const a = M.map((v) => mod(v, q));
      const first = a.find((v) => v !== 0);
      const iv = invMod(first);
      return a.map((v) => mod(v * iv, q));
    };
    const mulM = (X, Y) =>
      normM([
        X[0] * Y[0] + X[1] * Y[2], X[0] * Y[1] + X[1] * Y[3],
        X[2] * Y[0] + X[3] * Y[2], X[2] * Y[1] + X[3] * Y[3]
      ]);
    const elems = [];
    const idx = new Map();
    for (let a = 0; a < q; a++)
      for (let b = 0; b < q; b++)
        for (let c = 0; c < q; c++)
          for (let d = 0; d < q; d++) {
            if (mod(a * d - b * c, q) === 0) continue;
            const M = normM([a, b, c, d]);
            const k = M.join(",");
            if (!idx.has(k)) { idx.set(k, elems.length); elems.push(M); }
          }
    check(elems.length === 120, "PGL_2(F_5) has order 120");
    // 14 integer Hurwitz quaternion solutions to a0^2+a1^2+a2^2+a3^2 = 13, a0>0 odd, a1,a2,a3 even.
    // i = 2 mod 5 satisfies i^2 = -1 mod 5.
    const gens = [];
    const seen = new Set();
    for (let a0 = 1; a0 <= 5; a0 += 2)
      for (let a1 = -4; a1 <= 4; a1 += 2)
        for (let a2 = -4; a2 <= 4; a2 += 2)
          for (let a3 = -4; a3 <= 4; a3 += 2)
            if (a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 === 13) {
              const M = normM([a0 + 2 * a1, a2 + 2 * a3, -a2 + 2 * a3, a0 - 2 * a1]);
              const k = M.join(",");
              check(!seen.has(k) && k !== "1,0,0,1", "distinct non-identity LPS generators");
              seen.add(k);
              gens.push(M);
            }
    check(gens.length === 14, "LPS(13,5) has 14 generators");
    const A = matZero(120);
    for (let i = 0; i < 120; i++) {
      for (const g of gens) {
        const j = idx.get(mulM(elems[i], g).join(","));
        A[i][j] += 1;
      }
    }
    return { name: "LPS(13,5)", family: "ramanujan_lps_cayley", n: 120, d: 14, bipartite: true, A };
  }

  function buildBottleneckRegular(halfN, d) {
    // Two cliques K_{d+1} joined by 2 cross-edges (one edge removed from each clique).
    check(halfN === d + 1 && d >= 3, "bottleneck clique construction requires halfN = d + 1");
    const n = 2 * halfN;
    const A = matZero(n);
    for (let b = 0; b < 2; b++) {
      const off = b * halfN;
      for (let i = 0; i < halfN; i++)
        for (let j = 0; j < halfN; j++)
          if (i !== j) A[off + i][off + j] = 1;
      // Remove edge (0, 1) inside each clique.
      A[off][off + 1] = 0;
      A[off + 1][off] = 0;
    }
    // Add two bridge edges between cliques.
    A[0][halfN] = 1; A[halfN][0] = 1;
    A[1][halfN + 1] = 1; A[halfN + 1][1] = 1;
    return { name: `Bottleneck(${n},${d})`, family: "untempered_bottleneck", n, d, bipartite: false, A };
  }

  function buildRandomRegular(n, d, seed) {
    // Deterministic simple connected d-regular graph via 2-edge switching Markov chain
    // initialized from the canonical d-regular circulant graph.
    check((n * d) % 2 === 0 && d < n, "valid regular graph parameters");
    const rng = makeRng(seed);
    const A = matZero(n);
    const edges = [];
    const addE = (u, v) => {
      const a = Math.min(u, v), b = Math.max(u, v);
      if (A[a][b] === 0 && a !== b) {
        A[a][b] = 1; A[b][a] = 1;
        edges.push([a, b]);
      }
    };
    const half = Math.floor(d / 2);
    for (let i = 0; i < n; i++) {
      for (let step = 1; step <= half; step++) addE(i, (i + step) % n);
      if (d % 2 === 1 && i < n / 2) addE(i, i + n / 2);
    }
    check(edges.length === (n * d) / 2, "initial circulant edge count");
    const isConnected = () => {
      const vis = new Uint8Array(n);
      const q = [0]; vis[0] = 1;
      for (let h = 0; h < q.length; h++) {
        const u = q[h];
        for (let v = 0; v < n; v++) if (A[u][v] && !vis[v]) { vis[v] = 1; q.push(v); }
      }
      return q.length === n;
    };
    const switches = 30 * n * d;
    for (let step = 0; step < switches; step++) {
      const e1 = Math.floor(rng() * edges.length);
      const e2 = Math.floor(rng() * edges.length);
      if (e1 === e2) continue;
      let [u, v] = edges[e1], [x, y] = edges[e2];
      if (rng() < 0.5) { const t = x; x = y; y = t; }
      if (u === x || u === y || v === x || v === y) continue;
      if (A[u][x] || A[v][y]) continue;
      A[u][v] = 0; A[v][u] = 0;
      A[x][y] = 0; A[y][x] = 0;
      A[u][x] = 1; A[x][u] = 1;
      A[v][y] = 1; A[y][v] = 1;
      edges[e1] = [Math.min(u, x), Math.max(u, x)];
      edges[e2] = [Math.min(v, y), Math.max(v, y)];
    }
    check(isConnected(), `sampled random regular graph (${n},${d}) connected`);
    return { name: `RandomReg(${n},${d},s${seed})`, family: "random_regular", n, d, bipartite: false, A };
  }

  function auditGraphSpectrum(g) {
    const { n, d, A, bipartite } = g;
    // Verify symmetry, simplicity, exact d-regularity.
    let edgeSum = 0;
    for (let i = 0; i < n; i++) {
      check(A[i][i] === 0, `${g.name}: zero diagonal`);
      let deg = 0;
      for (let j = 0; j < n; j++) {
        check(A[i][j] === A[j][i], `${g.name}: symmetric adjacency`);
        check(A[i][j] === 0 || A[i][j] === 1, `${g.name}: simple 0/1 adjacency`);
        deg += A[i][j];
      }
      check(deg === d, `${g.name}: exact degree ${d}`);
      edgeSum += deg;
    }
    const { vals, vecs, maxRes } = jacobiSym(A, n > 60 ? 60 : 80, 1e-12);
    // Exact trace and Frobenius invariants.
    const trace = vals.reduce((s, x) => s + x, 0);
    const frobSq = vals.reduce((s, x) => s + x * x, 0);
    check(Math.abs(trace) < 1e-8, `${g.name}: trace = 0`);
    check(Math.abs(frobSq - edgeSum) < 1e-7, `${g.name}: sum lam^2 = n*d`);
    check(Math.abs(vals[0] - d) < 1e-8, `${g.name}: trivial top eigenvalue = d`);
    const nontrivial = bipartite
      ? vals.slice(1, n - 1)
      : vals.slice(1);
    if (bipartite) {
      check(Math.abs(vals[n - 1] + d) < 1e-8, `${g.name}: bipartite bottom eigenvalue = -d`);
    }
    const lamMaxNT = Math.max(...nontrivial.map(Math.abs));
    const ramBound = 2 * Math.sqrt(d - 1);
    const isRamanujan = lamMaxNT <= ramBound + 1e-9;
    const normGap = 1 - lamMaxNT / d;
    const ramGapFloor = 1 - ramBound / d;
    return {
      name: g.name,
      family: g.family,
      n,
      d,
      bipartite,
      lambdaMaxNontrivial: round6(lamMaxNT),
      ramanujanBound: round6(ramBound),
      ramanujanRatio: round6(lamMaxNT / ramBound),
      normalizedSpectralGap: round6(normGap),
      ramanujanGapFloor: round6(ramGapFloor),
      isRamanujan,
      eigenResidualMax: Number(maxRes.toExponential(2)),
      _vals: vals,
      _vecs: vecs
    };
  }

  const graphSpecs = [
    buildPetersen(),
    buildHeawood(),
    buildPaley(13),
    buildPaley(17),
    buildPaley(29),
    buildLPS13_5(),
    buildRandomRegular(10, 3, 7101),
    buildRandomRegular(13, 6, 7102),
    buildRandomRegular(17, 8, 7103),
    buildRandomRegular(29, 14, 7104),
    buildBottleneckRegular(7, 6),
    buildBottleneckRegular(9, 8),
    buildBottleneckRegular(15, 14)
  ];

  const graphAudits = graphSpecs.map((g) => {
    const a = auditGraphSpectrum(g);
    if (g.family.startsWith("ramanujan")) {
      check(a.isRamanujan, `${g.name} must satisfy exact Ramanujan bound`);
      check(a.normalizedSpectralGap >= a.ramanujanGapFloor - 1e-9, `${g.name} spectral gap floor`);
    }
    if (g.family === "untempered_bottleneck") {
      check(!a.isRamanujan, `${g.name} must strictly violate Ramanujan bound`);
    }
    return { graph: g, audit: a };
  });

  // Exact analytic cross-check for Paley(q): nontrivial eigenvalues = (-1 +- sqrt(q))/2.
  for (const q of [13, 17, 29]) {
    const entry = graphAudits.find((x) => x.graph.name === `Paley(${q})`);
    const expected = (Math.sqrt(q) + 1) / 2;
    check(Math.abs(entry.audit.lambdaMaxNontrivial - expected) < 1e-5, `Paley(${q}) Gauss-sum formula`);
  }
  // Exact analytic cross-check for LPS(13, 5): nontrivial spectral radius = 4.
  const lpsEntry = graphAudits.find((x) => x.graph.name === "LPS(13,5)");
  check(Math.abs(lpsEntry.audit.lambdaMaxNontrivial - 4) < 1e-5, "LPS(13,5) exact nontrivial radius = 4");

  // ==========================================================================
  // BENCHMARK 1B: Tied-Core Spectral Dynamics, Non-Normal Jordan Overshoot &
  //               Selective Endpoint Forecasting
  // ==========================================================================

  function buildOrthComplementOperator(g, vals, vecs) {
    // Restrict normalized transition P = (1/d) A to the (n-1)-dim mean-zero subspace 1^perp
    // in the orthonormal eigenbasis Q = vecs[:, 1..n-1].
    const n = g.n, d = g.d, m = n - 1;
    const diag = vals.slice(1).map((x) => x / d);
    const M = matZero(m);
    for (let i = 0; i < m; i++) M[i][i] = diag[i];
    return { m, diag, M };
  }

  function buildIsospectralJordanCore(diag, eta) {
    // Upper bidiagonal Jordan perturbation in the eigenbasis:
    // eigenvalues are IDENTICAL to diag, while superdiagonal eta injects non-normal shear.
    const m = diag.length;
    const M = matZero(m);
    for (let i = 0; i < m; i++) {
      M[i][i] = diag[i];
      if (i + 1 < m) M[i][i + 1] = eta;
    }
    return M;
  }

  function evaluateTiedCoreDynamics(label, M, diagSpec, ramBoundNorm, evalSeed, horizon = 8) {
    const m = M.length;
    const rho = Math.max(...diagSpec.map(Math.abs));
    // Track exact ||M^t||_2 for t = 1..24.
    const norms = [];
    let cur = matEye(m);
    for (let t = 1; t <= 24; t++) {
      cur = matMul(cur, M);
      norms.push(spectralNorm2(cur));
    }
    const peakNorm = Math.max(...norms);
    const peakStep = norms.indexOf(peakNorm) + 1;
    const mix1e2 = norms.findIndex((x) => x <= 1e-2) + 1; // 0 means > 24
    const mix1e3 = norms.findIndex((x) => x <= 1e-3) + 1;

    // Selective endpoint forecast panel (N=256 held-out trajectories, horizon H=8 matching TGR-SPECTRAL-JEPA-01).
    // State evolution around equilibrium mu: v_t = mu + M^t (v_0 - mu), readout y_t = w^T v_t.
    const rng = makeRng(evalSeed);
    const w = Float64Array.from({ length: m }, () => 2 * rng() - 1);
    // Ensure non-degenerate readout alignment with both dominant eigenmode and Jordan chain head.
    w[0] += 1.0;
    const wNorm = norm2(w);
    for (let i = 0; i < m; i++) w[i] /= wNorm; // unit-norm readout vector
    const N = 256;
    const cutDepths = [1, 2, 4, 6];
    const cutStats = {};
    for (const tc of cutDepths) {
      cutStats[tc] = {
        ramanujanCertified: 0,
        ramanujanCertErrors: 0,
        ramanujanBoundViolations: 0,
        naiveEigCertified: 0,
        naiveEigCertErrors: 0,
        naiveBoundViolations: 0,
        exactShortcutAcc: 0
      };
    }

    // Precompute M^t up to horizon.
    const powers = [matEye(m)];
    for (let t = 1; t <= horizon; t++) powers.push(matMul(powers[t - 1], M));

    for (let s = 0; s < N; s++) {
      // Stationary mean margin scaled to actively exercise the selective early-exit boundary.
      const muDot = (rng() < 0.5 ? -1 : 1) * (0.02 + 0.28 * rng());
      // Balanced probe distribution: 1/4 dominant eigenmode e_0, 1/4 Jordan tail e_{m-1}, 1/2 random unit vector.
      const d0 = new Float64Array(m);
      if (s % 4 === 0) {
        d0[0] = 1.0;
      } else if (s % 4 === 1) {
        d0[m - 1] = 1.0;
      } else {
        for (let i = 0; i < m; i++) d0[i] = 2 * rng() - 1;
        const dn = norm2(d0);
        for (let i = 0; i < m; i++) d0[i] /= dn;
      }
      const dH = matVec(powers[horizon], d0);
      const yH = muDot + dot(w, dH);
      const signH = yH >= 0 ? 1 : -1;
      const signMu = muDot >= 0 ? 1 : -1;

      for (const tc of cutDepths) {
        const dtc = matVec(powers[tc], d0);
        const rem = horizon - tc;
        const dtcNorm = norm2(dtc);
        const actualTailErr = Math.abs(yH - muDot);
        const st = cutStats[tc];

        if (signMu === signH) st.exactShortcutAcc++;

        // 1) Theoretical Ramanujan bound certificate (sound iff core is normal & Ramanujan).
        const ramRadius = Math.pow(ramBoundNorm, rem) * dtcNorm;
        if (actualTailErr > ramRadius + 1e-9) st.ramanujanBoundViolations++;
        if (Math.abs(muDot) > ramRadius + 1e-12) {
          st.ramanujanCertified++;
          if (signMu !== signH) st.ramanujanCertErrors++;
        }

        // 2) True-eigenvalue normal certificate pretending ||M^rem||_2 <= rho^rem.
        const naiveRadius = Math.pow(rho, rem) * dtcNorm;
        if (actualTailErr > naiveRadius + 1e-9) st.naiveBoundViolations++;
        if (Math.abs(muDot) > naiveRadius + 1e-12) {
          st.naiveEigCertified++;
          if (signMu !== signH) st.naiveEigCertErrors++;
        }
      }
    }

    const selectiveSummary = {};
    for (const tc of cutDepths) {
      const st = cutStats[tc];
      selectiveSummary[`cut_${tc}`] = {
        ramanujanCoverage: round6(st.ramanujanCertified / N),
        ramanujanCertErrors: st.ramanujanCertErrors,
        ramanujanBoundViolations: st.ramanujanBoundViolations,
        naiveEigCoverage: round6(st.naiveEigCertified / N),
        naiveEigCertErrors: st.naiveEigCertErrors,
        naiveBoundViolations: st.naiveBoundViolations,
        stationaryEndpointAgreement: round6(st.exactShortcutAcc / N)
      };
    }

    return {
      arm: label,
      dim: m,
      spectralRadius: round6(rho),
      ramanujanNormBound: round6(ramBoundNorm),
      peakSpectralNorm2: round6(peakNorm),
      peakStep,
      overshootAboveOne: peakNorm > 1 + 1e-9,
      mixingDepth1e2: mix1e2 === 0 ? ">24" : mix1e2,
      mixingDepth1e3: mix1e3 === 0 ? ">24" : mix1e3,
      normTrajectoryFirst8: norms.slice(0, 8).map(round6),
      selectiveForecastH8: selectiveSummary
    };
  }

  const tiedCorePanels = [];
  for (const cfg of [
    { ramName: "Paley(13)", randName: "RandomReg(13,6,s7102)", bottleName: "Bottleneck(14,6)", seed: 8201 },
    { ramName: "Paley(17)", randName: "RandomReg(17,8,s7103)", bottleName: "Bottleneck(18,8)", seed: 8202 }
  ]) {
    const ramG = graphAudits.find((x) => x.graph.name === cfg.ramName);
    const randG = graphAudits.find((x) => x.graph.name === cfg.randName);
    const botG = graphAudits.find((x) => x.graph.name === cfg.bottleName);

    const ramOp = buildOrthComplementOperator(ramG.graph, ramG.audit._vals, ramG.audit._vecs);
    const randOp = buildOrthComplementOperator(randG.graph, randG.audit._vals, randG.audit._vecs);
    const botOp = buildOrthComplementOperator(botG.graph, botG.audit._vals, botG.audit._vecs);
    const ramNormBound = (2 * Math.sqrt(ramG.graph.d - 1)) / ramG.graph.d;

    const armNormal = evaluateTiedCoreDynamics(
      `${cfg.ramName}_normal`, ramOp.M, ramOp.diag, ramNormBound, cfg.seed
    );
    const armJordanMod = evaluateTiedCoreDynamics(
      `${cfg.ramName}_jordan_eta0.8`,
      buildIsospectralJordanCore(ramOp.diag, 0.8),
      ramOp.diag,
      ramNormBound,
      cfg.seed
    );
    const armJordanStrong = evaluateTiedCoreDynamics(
      `${cfg.ramName}_jordan_eta2.0`,
      buildIsospectralJordanCore(ramOp.diag, 2.0),
      ramOp.diag,
      ramNormBound,
      cfg.seed
    );
    const armRandom = evaluateTiedCoreDynamics(
      `${cfg.randName}_normal`, randOp.M, randOp.diag, ramNormBound, cfg.seed
    );
    const armBottle = evaluateTiedCoreDynamics(
      `${cfg.bottleName}_untempered`, botOp.M, botOp.diag, ramNormBound, cfg.seed
    );

    // Rigorous mathematical assertions matching Lean Part A theorems:
    // 1. Normal Ramanujan has ZERO transient overshoot and ZERO certified errors/violations at all cut depths.
    check(!armNormal.overshootAboveOne, `${cfg.ramName} normal core must not overshoot 1`);
    check(Math.abs(armNormal.peakSpectralNorm2 - armNormal.spectralRadius) < 1e-5,
      `${cfg.ramName} normal core peak norm equals spectral radius`);
    for (const tc of [1, 2, 4, 6]) {
      const c = armNormal.selectiveForecastH8[`cut_${tc}`];
      check(c.ramanujanCertErrors === 0, `${cfg.ramName} normal Ramanujan cert has 0 errors at cut ${tc}`);
      check(c.ramanujanBoundViolations === 0, `${cfg.ramName} normal Ramanujan bound has 0 violations at cut ${tc}`);
      check(c.naiveBoundViolations === 0, `${cfg.ramName} normal core has 0 eigenvalue-bound violations`);
    }
    // 2. Isospectral strong Jordan core has IDENTICAL spectral radius yet strictly overshoots 1
    //    and breaks BOTH the Ramanujan bound and the naive eigenvalue-only bound!
    check(armJordanStrong.spectralRadius === armNormal.spectralRadius,
      `${cfg.ramName} Jordan core is isospectral to normal core`);
    check(armJordanStrong.overshootAboveOne && armJordanStrong.peakSpectralNorm2 > 10,
      `${cfg.ramName} strong Jordan core exhibits massive non-normal transient overshoot`);
    check(armJordanStrong.selectiveForecastH8.cut_1.naiveBoundViolations > 0,
      `${cfg.ramName} strong Jordan core violates naive eigenvalue bound`);
    check(armJordanStrong.selectiveForecastH8.cut_1.ramanujanCertErrors > 0,
      `${cfg.ramName} strong Jordan core breaks naive Ramanujan shortcut`);
    // 3. Untempered bottleneck mixes strictly slower than Ramanujan normal core,
    //    and falsely applying the Ramanujan bound triggers bound violations!
    check(armBottle.spectralRadius > ramNormBound, `${cfg.bottleName} violates Ramanujan bound`);
    check(armBottle.mixingDepth1e2 === ">24" || armBottle.mixingDepth1e2 > armNormal.mixingDepth1e2,
      `${cfg.bottleName} mixes strictly slower than Ramanujan core`);
    check(armBottle.selectiveForecastH8.cut_1.ramanujanBoundViolations > 0,
      `${cfg.bottleName} violates falsely assumed Ramanujan bound`);
    check(armBottle.selectiveForecastH8.cut_1.naiveBoundViolations === 0,
      `${cfg.bottleName} normal core obeys its own true spectral radius bound`);

    tiedCorePanels.push({
      panel: cfg.ramName,
      degree: ramG.graph.d,
      arms: [armNormal, armJordanMod, armJordanStrong, armRandom, armBottle]
    });
  }

  // ==========================================================================
  // BENCHMARK 2: Covering-Tower Lifting of Reversible Latent Quotients
  //              (Opaque-State Interpreter + Exhaustive Deck Group Audit)
  // ==========================================================================

  // Apply a permutation `perm` (len n) to state index `s`, or invert it.
  function invertPerm(p) {
    const inv = Array(p.length).fill(-1);
    for (let i = 0; i < p.length; i++) inv[p[i]] = i;
    check(inv.every((x) => x >= 0), "valid bijection");
    return inv;
  }

  function composePerms(p, q) {
    // Run p first, then q: x -> q[p[x]]
    return p.map((y) => q[y]);
  }

  function powerPerm(p, kBig) {
    let res = range(p.length);
    let base = p.slice();
    let k = kBig;
    while (k > 0n) {
      if (k & 1n) res = composePerms(res, base);
      k >>= 1n;
      if (k > 0n) base = composePerms(base, base);
    }
    return res;
  }

  // Independent opaque-table covering-tower & deck-automorphism verifier.
  function verifyCoverLift(topSteps, baseSteps, proj) {
    const nTop = proj.length;
    const nBase = baseSteps[0].length;
    const hit = new Set(proj);
    if (hit.size !== nBase) return { ok: false, reason: "not_surjective" };
    for (let a = 0; a < topSteps.length; a++) {
      const fTop = topSteps[a], fBase = baseSteps[a];
      for (let s = 0; s < nTop; s++) {
        if (proj[fTop[s]] !== fBase[proj[s]]) {
          return { ok: false, reason: "not_equivariant", act: a, state: s };
        }
      }
    }
    return { ok: true };
  }

  // Exhaustively enumerate ALL deck automorphisms of (topSteps, proj) directly from
  // the opaque transition tables via basepoint BFS propagation!
  function enumerateDeckAutomorphisms(topSteps, proj) {
    const n = proj.length;
    const s0 = 0;
    const fiber0 = range(n).filter((s) => proj[s] === proj[s0]);
    const deckAuts = [];
    for (const target0 of fiber0) {
      const sigma = Array(n).fill(-1);
      sigma[s0] = target0;
      const queue = [s0];
      let valid = true;
      for (let h = 0; h < queue.length && valid; h++) {
        const u = queue[h];
        const su = sigma[u];
        for (let a = 0; a < topSteps.length; a++) {
          const v = topSteps[a][u];
          const sv = topSteps[a][su];
          if (proj[sv] !== proj[v]) { valid = false; break; }
          if (sigma[v] === -1) {
            sigma[v] = sv;
            queue.push(v);
          } else if (sigma[v] !== sv) {
            valid = false;
            break;
          }
        }
      }
      if (!valid || queue.length !== n) continue;
      if (new Set(sigma).size !== n) continue;
      // Double-check every generator & fiber equation independently.
      let fullOk = true;
      for (let s = 0; s < n && fullOk; s++) {
        if (proj[sigma[s]] !== proj[s]) fullOk = false;
        for (let a = 0; a < topSteps.length; a++) {
          if (sigma[topSteps[a][s]] !== topSteps[a][sigma[s]]) fullOk = false;
        }
      }
      if (fullOk) deckAuts.push(sigma);
    }
    return deckAuts;
  }

  // Independent opaque-table minimal observable quotient extractor (TGR-LATENT-FACTOR-01
  // multi-action Moore partition refinement on a reversible automaton).
  function extractMinimalObservableQuotient(steps, obs) {
    const n = obs.length;
    let cls = obs.slice();
    const reindex = (arr) => {
      const m = new Map();
      return arr.map((v) => {
        if (!m.has(v)) m.set(v, m.size);
        return m.get(v);
      });
    };
    cls = reindex(cls);
    while (true) {
      const sigs = range(n).map((s) => cls[s] + "|" + steps.map((f) => cls[f[s]]).join(","));
      const next = reindex(sigs);
      if (next.every((v, i) => v === cls[i])) break;
      cls = next;
    }
    const qSize = Math.max(...cls) + 1;
    const qSteps = steps.map((f) => {
      const g = Array(qSize).fill(-1);
      for (let s = 0; s < n; s++) {
        const u = cls[s], v = cls[f[s]];
        check(g[u] === -1 || g[u] === v, "quotient step well-defined");
        g[u] = v;
      }
      check(new Set(g).size === qSize, "quotient step is reversible bijection");
      return g;
    });
    const readout = Array(qSize).fill(-1);
    for (let s = 0; s < n; s++) readout[cls[s]] = obs[s];
    return { qSize, proj: cls, steps: qSteps, readout };
  }

  // Construct the three concrete 3-level finite covering towers:
  // 1) M16 = Z/4Z ⋊ Z/4Z  -->  Ab8 = Z/2Z × Z/4Z  -->  Cyc4 = Z/4Z   (matches Lean Part B2!)
  // 2) F20 = Z/5Z ⋊ Z/4Z  -->  Cyc4 = Z/4Z        -->  Cyc2 = Z/2Z   (odd prime-5 fiber!)
  // 3) D28 = Z/14Z ⋊ Z/2Z -->  D14 = Z/7Z ⋊ Z/2Z  -->  Cyc2 = Z/2Z   (odd prime-7 dihedral tower!)
  function makeM16Tower() {
    const id2 = (a, c) => a * 4 + c;
    const dec2 = (s) => [Math.floor(s / 4), s % 4];
    const mulM16 = (a1, c1, a2, c2) => [mod(a1 + (c1 % 2 === 0 ? a2 : -a2), 4), mod(c1 + c2, 4)];
    const gens = [[1, 0], [0, 1], [3, 0], [0, 3], [0, 2]]; // genA, genC, genA^-1, genC^-1, genC^2
    const S2 = gens.map(([ga, gc]) =>
      range(16).map((s) => {
        const [a, c] = dec2(s);
        const [na, nc] = mulM16(ga, gc, a, c);
        return id2(na, nc);
      })
    );
    const S1 = gens.map(([ga, gc]) =>
      range(8).map((s) => {
        const b = Math.floor(s / 4), c = s % 4;
        return mod(b + ga, 2) * 4 + mod(c + gc, 4);
      })
    );
    const S0 = gens.map(([_, gc]) => range(4).map((c) => mod(c + gc, 4)));
    const pi21 = range(16).map((s) => { const [a, c] = dec2(s); return (a % 2) * 4 + c; });
    const pi10 = range(8).map((s) => s % 4);
    const baseReadout = range(4).map((c) => (c === 0 ? 1 : 0)); // distinguishes all 4 cyclic phases under genC
    return {
      name: "M16_metabelian_Z4xZ4",
      description: "S2=Z/4Z⋊Z/4Z (16, non-abelian) -> S1=Z/2Z×Z/4Z (8, abelianization) -> S0=Z/4Z (4, cyclic)",
      S2, S1, S0, pi21, pi10, baseReadout,
      nonAbelianWitness: [0, 1]
    };
  }

  function makeF20Tower() {
    // Frobenius metabelian group F_20 = Z/5Z ⋊ Z/4Z, (a1,c1)*(a2,c2) = (a1 + 2^{c1} a2 mod 5, c1+c2 mod 4).
    const pow2 = [1, 2, 4, 3];
    const id2 = (a, c) => a * 4 + c;
    const dec2 = (s) => [Math.floor(s / 4), s % 4];
    const mulF20 = (a1, c1, a2, c2) => [mod(a1 + pow2[c1] * a2, 5), mod(c1 + c2, 4)];
    const gens = [[1, 0], [0, 1], [4, 0], [0, 3]]; // genA, genC, genA^-1, genC^-1
    const S2 = gens.map(([ga, gc]) =>
      range(20).map((s) => {
        const [a, c] = dec2(s);
        const [na, nc] = mulF20(ga, gc, a, c);
        return id2(na, nc);
      })
    );
    const S1 = gens.map(([_, gc]) => range(4).map((c) => mod(c + gc, 4)));
    const S0 = gens.map(([_, gc]) => range(2).map((c) => mod(c + gc, 2)));
    const pi21 = range(20).map((s) => s % 4);
    const pi10 = range(4).map((c) => c % 2);
    const baseReadout = [1, 0]; // cyclic Z/2Z parity indicator
    return {
      name: "F20_frobenius_Z5xZ4",
      description: "S2=Z/5Z⋊Z/4Z (20, Frobenius metabelian) -> S1=Z/4Z (4, abelianization) -> S0=Z/2Z (2, cyclic)",
      S2, S1, S0, pi21, pi10, baseReadout,
      nonAbelianWitness: [0, 1]
    };
  }

  function makeD28Tower() {
    // Dihedral tower D_28 -> D_14 -> Z/2Z (28 -> 14 -> 2, odd prime-7 dihedral cover).
    const idD = (k, b, m) => b * m + k;
    const decD = (s, m) => [s % m, Math.floor(s / m)];
    const mulD = (k1, b1, k2, b2, m) => [mod(k1 + (b1 === 0 ? k2 : -k2), m), b1 ^ b2];
    const gens = [[1, 0], [3, 0], [13, 0], [0, 1]]; // rot1, rot3, rot1^-1, flip
    const S2 = gens.map(([gk, gb]) =>
      range(28).map((s) => {
        const [k, b] = decD(s, 14);
        const [nk, nb] = mulD(gk, gb, k, b, 14);
        return idD(nk, nb, 14);
      })
    );
    const S1 = gens.map(([gk, gb]) =>
      range(14).map((s) => {
        const [k, b] = decD(s, 7);
        const [nk, nb] = mulD(gk % 7, gb, k, b, 7);
        return idD(nk, nb, 7);
      })
    );
    const S0 = gens.map(([_, gb]) => range(2).map((b) => b ^ gb));
    const pi21 = range(28).map((s) => { const [k, b] = decD(s, 14); return idD(k % 7, b, 7); });
    const pi10 = range(14).map((s) => Math.floor(s / 7));
    const baseReadout = [1, 0]; // orientation/reflection parity on Z/2Z
    return {
      name: "D28_dihedral_tower",
      description: "S2=D_28 (28, dihedral) -> S1=D_14 (14, dihedral) -> S0=Z/2Z (2, cyclic)",
      S2, S1, S0, pi21, pi10, baseReadout,
      nonAbelianWitness: [0, 3]
    };
  }

  function auditOpaqueCoveringTower(tower, seed) {
    const rng = makeRng(seed);
    const n2 = tower.S2[0].length, n1 = tower.S1[0].length, n0 = tower.S0[0].length;
    const nActs = tower.S2.length;

    // Independently relabel ALL three levels by random opaque bijections (matching TGR-LATENT-FACTOR-01).
    const rel2 = shuffle(range(n2), rng), inv2 = invertPerm(rel2);
    const rel1 = shuffle(range(n1), rng), inv1 = invertPerm(rel1);
    const rel0 = shuffle(range(n0), rng), inv0 = invertPerm(rel0);

    const conjSteps = (steps, rel, inv) => steps.map((f) => range(rel.length).map((o) => rel[f[inv[o]]]));
    const opS2 = conjSteps(tower.S2, rel2, inv2);
    const opS1 = conjSteps(tower.S1, rel1, inv1);
    const opS0 = conjSteps(tower.S0, rel0, inv0);
    const opPi21 = range(n2).map((o) => rel1[tower.pi21[inv2[o]]]);
    const opPi10 = range(n1).map((o) => rel0[tower.pi10[inv1[o]]]);
    const opPi20 = opPi21.map((x) => opPi10[x]);
    const opBaseReadout = range(n0).map((o) => tower.baseReadout[inv0[o]]);
    const opTopObs = range(n2).map((o) => opBaseReadout[opPi20[o]]);

    // Verify S2 is genuinely non-abelian under the opaque action table.
    const [wA, wB] = tower.nonAbelianWitness;
    const ab = composePerms(opS2[wA], opS2[wB]);
    const ba = composePerms(opS2[wB], opS2[wA]);
    check(ab.some((v, i) => v !== ba[i]), `${tower.name}: S2 must be non-abelian`);

    // 1) Verify covering-lift equivariance at all 3 projections: S2->S1, S1->S0, S2->S0.
    check(verifyCoverLift(opS2, opS1, opPi21).ok, `${tower.name}: S2->S1 cover lift`);
    check(verifyCoverLift(opS1, opS0, opPi10).ok, `${tower.name}: S1->S0 cover lift`);
    check(verifyCoverLift(opS2, opS0, opPi20).ok, `${tower.name}: S2->S0 composite lift`);

    // 2) Independent blind extraction of minimal observable quotient from opaque S2 + opTopObs.
    const extracted = extractMinimalObservableQuotient(opS2, opTopObs);
    check(extracted.qSize === n0, `${tower.name}: blind extractor recovers exact S0 size ${n0}`);
    check(verifyCoverLift(opS2, extracted.steps, extracted.proj).ok, `${tower.name}: extracted cover lift`);

    // 3) Exhaustive Deck Automorphism uniqueness & regularity audit on opaque tables.
    const deck21 = enumerateDeckAutomorphisms(opS2, opPi21);
    const deck20 = enumerateDeckAutomorphisms(opS2, opPi20);
    const deg21 = n2 / n1, deg20 = n2 / n0;
    check(deck21.length === deg21, `${tower.name}: |Deck(S2/S1)| = ${deg21}`);
    check(deck20.length === deg20, `${tower.name}: |Deck(S2/S0)| = ${deg20}`);

    // Verify freeness (only identity fixes any state) and sharp transitivity (unique deck aut per fiber pair).
    let deckPairChecks = 0;
    for (const { deck, proj, label } of [
      { deck: deck21, proj: opPi21, label: "S2/S1" },
      { deck: deck20, proj: opPi20, label: "S2/S0" }
    ]) {
      for (const sig of deck) {
        const isId = sig.every((v, i) => v === i);
        const fixedAny = sig.some((v, i) => v === i);
        check(isId === fixedAny, `${tower.name} ${label}: deck action is free`);
      }
      for (let s1 = 0; s1 < n2; s1++) {
        for (let s2 = 0; s2 < n2; s2++) {
          if (proj[s1] === proj[s2]) {
            const matches = deck.filter((sig) => sig[s1] === s2);
            check(matches.length === 1, `${tower.name} ${label}: unique deck aut on fiber pair (${s1},${s2})`);
            deckPairChecks++;
          }
        }
      }
    }

    // 4) Exhaustive all length-4 words + 64 long random words (len 32/64) + 10^12-step powering!
    const words4 = [];
    const buildWords = (prefix) => {
      if (prefix.length === 4) { words4.push(prefix); return; }
      for (let a = 0; a < nActs; a++) buildWords([...prefix, a]);
    };
    buildWords([]);

    let endpointChecks = 0;
    let deckInvarianceChecks = 0;
    const evalWordPerm = (steps, word) => {
      let p = range(steps[0].length);
      for (const a of word) p = composePerms(p, steps[a]);
      return p;
    };

    for (const w of words4) {
      const p2 = evalWordPerm(opS2, w);
      const p1 = evalWordPerm(opS1, w);
      const p0 = evalWordPerm(opS0, w);
      const pe = evalWordPerm(extracted.steps, w);
      for (let s = 0; s < n2; s++) {
        const end2 = p2[s];
        check(opPi21[end2] === p1[opPi21[s]], `${tower.name}: len-4 equivariance S2->S1`);
        check(opPi20[end2] === p0[opPi20[s]], `${tower.name}: len-4 equivariance S2->S0`);
        check(opTopObs[end2] === opBaseReadout[p0[opPi20[s]]], `${tower.name}: len-4 lossless readout`);
        check(opTopObs[end2] === extracted.readout[pe[extracted.proj[s]]], `${tower.name}: len-4 extracted readout`);
        endpointChecks++;
      }
    }

    // Long random words (len 32 & 64) + deck invariance + trillion-step (10^12) exact powering.
    let trillionChecks = 0;
    for (let wi = 0; wi < 64; wi++) {
      const len = wi < 32 ? 32 : 64;
      const w = Array.from({ length: len }, () => Math.floor(rng() * nActs));
      const p2 = evalWordPerm(opS2, w);
      const p0 = evalWordPerm(opS0, w);
      const p2Huge = powerPerm(p2, 1000000000000n);
      const p0Huge = powerPerm(p0, 1000000000000n);
      for (let s = 0; s < n2; s++) {
        const baseOut = opBaseReadout[p0[opPi20[s]]];
        check(opTopObs[p2[s]] === baseOut, `${tower.name}: long-word lossless readout`);
        check(opTopObs[p2Huge[s]] === opBaseReadout[p0Huge[opPi20[s]]], `${tower.name}: 10^12 lossless readout`);
        trillionChecks++;
        for (const sig of deck20) {
          check(opTopObs[p2[sig[s]]] === baseOut, `${tower.name}: deck invariance after long word`);
          deckInvarianceChecks++;
        }
      }
    }

    // 5) Negative control: inject a reversible transposition breaking fiber equivariance in S2.
    const faultS2 = opS2.map((p) => p.slice());
    // Find two states in the SAME S0 fiber whose images under gen 0 we swap with a DIFFERENT S0 fiber.
    const sA = 0;
    const sB = range(n2).find((s) => opPi20[s] !== opPi20[sA]);
    const tmp = faultS2[0][sA];
    faultS2[0][sA] = faultS2[0][sB];
    faultS2[0][sB] = tmp;
    // Still a valid bijection on S2!
    check(new Set(faultS2[0]).size === n2, `${tower.name}: fault preserves reversibility`);
    const faultLiftCheck = verifyCoverLift(faultS2, opS0, opPi20);
    check(!faultLiftCheck.ok, `${tower.name}: fault breaks cover equivariance`);
    const faultDeck20 = enumerateDeckAutomorphisms(faultS2, opPi20);
    check(faultDeck20.length < deg20, `${tower.name}: fault collapses deck group regularity`);

    return {
      tower: tower.name,
      description: tower.description,
      sizes: { S2: n2, S1: n1, S0: n0 },
      fiberDegrees: { S2_over_S1: deg21, S1_over_S0: n1 / n0, S2_over_S0: deg20 },
      opaqueRelabellingSeed: seed,
      nonAbelianVerified: true,
      blindExtractedQuotientSize: extracted.qSize,
      bitCompression: { fullBits: round6(Math.log2(n2)), quotientBits: round6(Math.log2(n0)) },
      deckGroupSizes: { S2_over_S1: deck21.length, S2_over_S0: deck20.length },
      deckFreeAndSharplyTransitive: true,
      deckFiberPairChecks: deckPairChecks,
      exhaustiveLen4Words: words4.length,
      len4EndpointAgreements: `${endpointChecks}/${endpointChecks}`,
      trillionStepAgreements: `${trillionChecks}/${trillionChecks}`,
      deckInvarianceAgreements: `${deckInvarianceChecks}/${deckInvarianceChecks}`,
      faultControl: {
        reversibilityPreserved: true,
        coverEquivarianceRejected: !faultLiftCheck.ok,
        faultDeckGroupSize: faultDeck20.length,
        regularityCollapsed: faultDeck20.length < deg20
      }
    };
  }

  const towerResults = [
    auditOpaqueCoveringTower(makeM16Tower(), 9301),
    auditOpaqueCoveringTower(makeF20Tower(), 9302),
    auditOpaqueCoveringTower(makeD28Tower(), 9303)
  ];

  return {
    experiment: "TGR-RAMANUJAN-COVER-01",
    scope: "synthetic_finite_cpu_exact",
    gpuVramMiB: 0,
    checksPassed: checks,
    benchmark1_ramanujanGraphs: graphAudits.map(({ audit }) => {
      const { _vals, _vecs, ...clean } = audit;
      return clean;
    }),
    benchmark1_tiedCoreDynamics: tiedCorePanels,
    benchmark2_coveringTowers: towerResults
  };
}

const receipt = runExperiment();
const outIdx = process.argv.indexOf("--output");
const json = JSON.stringify(receipt, null, 2) + "\n";
if (outIdx !== -1 && process.argv[outIdx + 1]) {
  fs.writeFileSync(process.argv[outIdx + 1], json, "utf8");
} else {
  process.stdout.write(json);
}
