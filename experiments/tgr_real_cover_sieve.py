#!/usr/bin/env python3
"""
TGR-RAMANUJAN-REAL-02 — Benchmark 2:
Covering-Tower Finite-Quotient Sieve on Real Looped-Model Dev Trajectories
(`Nanbeige4.3-3B` & `Basil-1B`) + Synthetic Ground-Truth Calibration Controls.

Pure NumPy + SciPy CPU-only implementation (0 MiB GPU VRAM, deterministic seeds).
Read-only access ONLY to dev splits (0 sealed-reserve reads).

Pipeline:
  1. Strictly root-disjoint train/eval split (no prompt root leaks across splits).
  2. Fit PCA + hierarchical binary-tree vector quantizer (K_2=16 -> K_1=8 -> K_0=4)
     on TRAIN roots ONLY under two complementary charts:
       - `global_unit_sphere`   : L2-normalized global activation chart (captures
                                  inter-visit manifold jumps & boundary walls).
       - `visit_centered_sphere`: per-visit train-mean centered & L2-normalized chart
                                  (removes visit-mean offset to isolate prompt-specific
                                  latent dynamics across visits v0..v5).
  3. Extract empirical transition maps (both step-specific T^(t) and time-homogeneous
     tied-core T^tied) on TRAIN roots ONLY.
  4. Audit on HELD-OUT EVAL roots:
       - Exact covering-tower map equivariance rate pi(T_fine(s)) == T_coarse(pi(s))
         and defect eps_eq = 1 - EqRate for S_2->S_1, S_1->S_0, S_2->S_0.
       - Trajectory predictive quotient agreement & continuous centroid-metric defect
         eps_metric vs Lean 4 `approx_cover_telescoping_wall_bound`.
       - Stochastic Markov lumpability / fiber-consistency TV defect and conditional
         mutual information leak I(S_2 ; S_0' | S_0) = H(S_0'|S_0) - H(S_0'|S_2).
       - Deck-automorphism / fiber-flip commutation score on 2-to-1 and 4-to-1 fibers.
       - Within-pass transitions vs cross-pass `InterLoopRMSNorm` boundary (`v2->v3`)
         and prelude/coda boundaries (`v0->v1`, `v4->v5`).
       - Task-observable factorization conditional entropy across visits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def round6(x: float) -> float:
    return float(round(float(x), 6))


# =============================================================================
# Deterministic Hierarchical Binary-Tree Vector Quantizer (K2=16 -> K1=8 -> K0=4)
# =============================================================================

def deterministic_2means(X: np.ndarray, rng: np.random.Generator, max_iter: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic 2-means++ clustering with principal-axis median fallback so
    every split produces two well-populated non-empty child clusters."""
    n, d = X.shape
    if n < 2:
        c = X[0].copy() if n == 1 else np.zeros(d, dtype=np.float64)
        return np.zeros(n, dtype=np.int64), np.stack([c, c], axis=0)

    # k-means++ initialization: first center = deterministic farthest from mean
    mean = X.mean(axis=0)
    d0 = np.sum((X - mean) ** 2, axis=1)
    idx0 = int(np.argmax(d0))
    c0 = X[idx0].copy()
    d1 = np.sum((X - c0) ** 2, axis=1)
    idx1 = int(np.argmax(d1))
    c1 = X[idx1].copy()

    if float(np.sum((c1 - c0) ** 2)) < 1e-14:
        # Degenerate duplicate points: deterministic half split
        labels = np.zeros(n, dtype=np.int64)
        labels[n // 2 :] = 1
        return labels, np.stack([c0, c1], axis=0)

    centroids = np.stack([c0, c1], axis=0)
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iter):
        dist0 = np.sum((X - centroids[0]) ** 2, axis=1)
        dist1 = np.sum((X - centroids[1]) ** 2, axis=1)
        new_labels = (dist1 < dist0).astype(np.int64)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        if np.sum(labels == 0) < 2 or np.sum(labels == 1) < 2:
            # Principal-axis median fallback to keep covering fibers balanced & populated
            Xc = X - mean
            _u, _s, vt = np.linalg.svd(Xc, full_matrices=False)
            proj = Xc @ vt[0]
            order = np.argsort(proj, kind="mergesort")
            labels = np.zeros(n, dtype=np.int64)
            labels[order[n // 2 :]] = 1
            centroids[0] = X[labels == 0].mean(axis=0)
            centroids[1] = X[labels == 1].mean(axis=0)
            break
        centroids[0] = X[labels == 0].mean(axis=0)
        centroids[1] = X[labels == 1].mean(axis=0)

    # Canonical orientation: deterministic ordering by first coordinate of (c1 - c0)
    diff = centroids[1] - centroids[0]
    nz = np.flatnonzero(np.abs(diff) > 1e-12)
    if len(nz) > 0 and diff[nz[0]] < 0:
        centroids = centroids[::-1].copy()
        labels = 1 - labels
    return labels, centroids


class BinaryTreeCoverVQ:
    """Depth-4 hierarchical binary-tree VQ producing an exact 3-level finite
    covering-tower state hierarchy:
      S_2 (K_2 = 16) --(pi_21: s // 2)--> S_1 (K_1 = 8) --(pi_10: s // 2)--> S_0 (K_0 = 4)
    """

    def __init__(self, pca_dim: int = 32, mode: str = "global_unit_sphere", seed: int = 4201):
        self.pca_dim = pca_dim
        self.mode = mode
        self.seed = seed
        self.visit_means: Optional[np.ndarray] = None
        self.pca_mean: Optional[np.ndarray] = None
        self.pca_basis: Optional[np.ndarray] = None
        # Tree splits stored by heap index: node 1..15 splits into (2*node, 2*node+1)
        # Level 2 (depth 2, nodes 4..7)   => S_0 (K_0 = 4)
        # Level 3 (depth 3, nodes 8..15)  => S_1 (K_1 = 8)
        # Level 4 (depth 4, nodes 16..31) => S_2 (K_2 = 16)
        self.split_centroids: Dict[int, np.ndarray] = {}
        self.level_centroids: Dict[int, np.ndarray] = {}  # K -> (K, r)

    def _preprocess(self, H: np.ndarray, fit: bool) -> np.ndarray:
        """H: (N, V, D) -> Z: (N, V, r)."""
        N, V, D = H.shape
        X = H.astype(np.float64, copy=True)
        if self.mode == "visit_centered_sphere":
            if fit:
                self.visit_means = X.mean(axis=0, keepdims=True)  # (1, V, D)
            assert self.visit_means is not None
            X = X - self.visit_means
        elif self.mode != "global_unit_sphere":
            raise ValueError(f"Unknown preprocessing mode: {self.mode}")

        # L2 normalize each state vector onto unit sphere
        norms = np.linalg.norm(X, axis=-1, keepdims=True)
        X = X / np.maximum(norms, 1e-12)

        flat = X.reshape(N * V, D)
        if fit:
            self.pca_mean = flat.mean(axis=0, keepdims=True)
            centered = flat - self.pca_mean
            m_pts = centered.shape[0]
            r = min(self.pca_dim, m_pts, D)
            # Exact fast PCA via Gram eigendecomposition (exact match to SVD top-r, ~100x faster on D=3072)
            if m_pts <= D:
                gram = centered @ centered.T
                evals, evecs = np.linalg.eigh(gram)
                order = np.argsort(evals)[::-1][:r]
                evals_r = np.maximum(evals[order], 0.0)
                u_r = evecs[:, order]
                # v_j = X^T u_j / sqrt(lambda_j)
                basis_cols = []
                for j in range(r):
                    if evals_r[j] > 1e-12:
                        vj = (centered.T @ u_r[:, j]) / math.sqrt(float(evals_r[j]))
                    else:
                        vj = np.zeros(D, dtype=np.float64)
                    # Canonical sign for determinism
                    nz = int(np.argmax(np.abs(vj)))
                    if vj[nz] < 0:
                        vj = -vj
                    basis_cols.append(vj)
                self.pca_basis = np.stack(basis_cols, axis=1)  # (D, r)
            else:
                cov = centered.T @ centered
                evals, evecs = np.linalg.eigh(cov)
                order = np.argsort(evals)[::-1][:r]
                v_r = evecs[:, order].copy()
                for j in range(r):
                    nz = int(np.argmax(np.abs(v_r[:, j])))
                    if v_r[nz, j] < 0:
                        v_r[:, j] = -v_r[:, j]
                self.pca_basis = v_r
        assert self.pca_mean is not None and self.pca_basis is not None
        proj = (flat - self.pca_mean) @ self.pca_basis
        return proj.reshape(N, V, -1)

    def fit(self, H_train: np.ndarray) -> np.ndarray:
        Z = self._preprocess(H_train, fit=True)
        flat = Z.reshape(-1, Z.shape[-1])
        rng = np.random.default_rng(self.seed)

        node_indices: Dict[int, np.ndarray] = {1: np.arange(flat.shape[0], dtype=np.int64)}
        for node in range(1, 16):
            idxs = node_indices[node]
            sub = flat[idxs]
            labels, cents = deterministic_2means(sub, rng)
            self.split_centroids[node] = cents
            node_indices[2 * node] = idxs[labels == 0]
            node_indices[2 * node + 1] = idxs[labels == 1]

        # Record level centroids for K_0=4 (nodes 4..7), K_1=8 (nodes 8..15), K_2=16 (nodes 16..31)
        r = flat.shape[1]
        for K, start_node in [(4, 4), (8, 8), (16, 16)]:
            C = np.zeros((K, r), dtype=np.float64)
            for k in range(K):
                idxs = node_indices[start_node + k]
                if len(idxs) > 0:
                    C[k] = flat[idxs].mean(axis=0)
                else:
                    parent = (start_node + k) // 2
                    child_bit = (start_node + k) % 2
                    C[k] = self.split_centroids[parent][child_bit]
            self.level_centroids[K] = C
        return Z

    def encode(self, H: np.ndarray) -> Dict[str, np.ndarray]:
        """Encode H (N, V, D) into exact covering-tower state indices s2 (0..15), s1 (0..7), s0 (0..3)."""
        Z = self._preprocess(H, fit=False)
        N, V, r = Z.shape
        flat = Z.reshape(N * V, r)
        n_pts = flat.shape[0]
        nodes = np.ones(n_pts, dtype=np.int64)
        for _depth in range(4):
            next_nodes = np.empty_like(nodes)
            for node_id in np.unique(nodes):
                mask = (nodes == node_id)
                cents = self.split_centroids[int(node_id)]
                pts = flat[mask]
                d0 = np.sum((pts - cents[0]) ** 2, axis=1)
                d1 = np.sum((pts - cents[1]) ** 2, axis=1)
                bit = (d1 < d0).astype(np.int64)
                next_nodes[mask] = 2 * int(node_id) + bit
            nodes = next_nodes

        s2 = (nodes - 16).reshape(N, V)
        s1 = s2 // 2
        s0 = s2 // 4
        return {"Z": Z, "s2": s2, "s1": s1, "s0": s0}


# =============================================================================
# Covering-Tower Transition Extraction, Lumpability & Deck-Group Sieve
# =============================================================================

def fit_transition_tables(
    src: np.ndarray,
    dst: np.ndarray,
    K: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit empirical transition counts, row-normalized probabilities P (K x K),
    and deterministic majority map T (K,) from train pairs (src, dst)."""
    counts = np.zeros((K, K), dtype=np.float64)
    for a, b in zip(src.ravel(), dst.ravel()):
        counts[int(a), int(b)] += 1.0
    row_sums = counts.sum(axis=1)
    T = np.arange(K, dtype=np.int64)
    P = np.zeros((K, K), dtype=np.float64)
    for s in range(K):
        if row_sums[s] > 0:
            T[s] = int(np.argmax(counts[s]))
            P[s] = counts[s] / row_sums[s]
        else:
            T[s] = s
            P[s, s] = 1.0
    return T, P, counts


def conditional_entropy_bits(x: np.ndarray, y: np.ndarray, Kx: int, Ky: int) -> float:
    """Empirical conditional entropy H(Y | X) in bits."""
    n = len(x)
    if n == 0:
        return 0.0
    joint = np.zeros((Kx, Ky), dtype=np.float64)
    for a, b in zip(x, y):
        joint[int(a), int(b)] += 1.0
    joint /= n
    px = joint.sum(axis=1)
    H = 0.0
    for i in range(Kx):
        if px[i] <= 0:
            continue
        for j in range(Ky):
            pij = joint[i, j]
            if pij > 0:
                H -= pij * math.log2(pij / px[i])
    return float(H)


def fiber_lumpability_tv(
    s_fine_eval: np.ndarray,
    s_coarse_next_eval: np.ndarray,
    K_fine: int,
    K_coarse: int,
    fiber_deg: int,
) -> float:
    """Empirical weighted mean over coarse fibers of max pairwise TV distance between
    projected next-state distributions P(S_coarse' | u) and P(S_coarse' | v)
    for populated fine states u, v in the same fiber (pi(u) = pi(v)).
    Exact covering tower => 0.0."""
    n = len(s_fine_eval)
    if n == 0:
        return 0.0
    counts = np.zeros((K_fine, K_coarse), dtype=np.float64)
    for u, c_next in zip(s_fine_eval, s_coarse_next_eval):
        counts[int(u), int(c_next)] += 1.0
    u_totals = counts.sum(axis=1)

    weighted_tv = 0.0
    total_mass = 0.0
    for c in range(K_coarse):
        members = [c * fiber_deg + off for off in range(fiber_deg) if u_totals[c * fiber_deg + off] > 0]
        fiber_mass = sum(u_totals[u] for u in members)
        if fiber_mass <= 0:
            continue
        total_mass += fiber_mass
        if len(members) <= 1:
            # Only one fine state observed in this fiber on eval; no intra-fiber disagreement observed
            continue
        dists = [counts[u] / u_totals[u] for u in members]
        max_tv = 0.0
        for i in range(len(dists)):
            for j in range(i + 1, len(dists)):
                tv = 0.5 * float(np.sum(np.abs(dists[i] - dists[j])))
                if tv > max_tv:
                    max_tv = tv
        weighted_tv += fiber_mass * max_tv
    return float(weighted_tv / max(total_mass, 1.0))


def audit_deck_symmetry(
    T2: np.ndarray,
    s2_eval: np.ndarray,
) -> Dict[str, Any]:
    """Audit deck-automorphism compatibility of extracted deterministic map T2 on
    the 2-to-1 binary-tree cover pi_21 : S_2 (16) -> S_1 (8) where each fiber is {2c, 2c+1}.
    Measures:
      - leaf_flip_commute_rate: Pr_eval[T2(s ^ 1) == (T2(s) ^ 1)] for canonical involution sigma(s) = s ^ 1.
      - best_nonid_fiber_involution_rate: max over all 2^8 - 1 non-identity fiber-preserving
        involutions (flipping any non-empty subset of the 8 fibers) of weighted commutation rate
        on active eval states.
      - exact_deck_involution_count: number of fiber-preserving involutions (out of 256)
        commuting identically with T2 on all active eval states (including identity).
    """
    n = len(s2_eval)
    weights = np.bincount(s2_eval, minlength=16).astype(np.float64) / max(n, 1)
    active = np.flatnonzero(weights > 0)

    # Canonical global leaf-flip involution sigma(s) = s ^ 1
    leaf_flip_ok = np.array([1.0 if T2[s ^ 1] == (T2[s] ^ 1) else 0.0 for s in range(16)])
    leaf_flip_rate = float(np.sum(weights * leaf_flip_ok))

    # Search all 2^8 = 256 fiber-preserving involutions on the 8 fibers of pi_21
    best_nonid_rate = 0.0
    exact_count = 0
    for mask in range(256):
        # sigma(s) flips bit 0 iff bit (s >> 1) of mask is 1
        comm_mass = 0.0
        exact_all_active = True
        for s in active:
            fb = s >> 1
            sig_s = s ^ ((mask >> fb) & 1)
            ts = int(T2[s])
            sig_ts = ts ^ ((mask >> (ts >> 1)) & 1)
            if int(T2[sig_s]) == sig_ts:
                comm_mass += weights[s]
            else:
                exact_all_active = False
        if exact_all_active:
            exact_count += 1
        if mask > 0 and comm_mass > best_nonid_rate:
            best_nonid_rate = comm_mass

    return {
        "leaf_flip_commute_rate": round6(leaf_flip_rate),
        "best_nonid_fiber_involution_rate": round6(best_nonid_rate),
        "exact_active_deck_involutions": int(exact_count),
        "active_fine_states": int(len(active)),
    }


def evaluate_transition_pair(
    s2_tr_src: np.ndarray,
    s2_tr_dst: np.ndarray,
    s2_ev_src: np.ndarray,
    s2_ev_dst: np.ndarray,
    centroids_0: np.ndarray,
    centroids_1: np.ndarray,
) -> Dict[str, Any]:
    """Fit T2, T1, T0 on train pairs and audit covering-tower equivariance,
    fiber lumpability, centroid-metric defect, and deck symmetry on eval pairs."""
    s1_tr_src, s1_tr_dst = s2_tr_src // 2, s2_tr_dst // 2
    s0_tr_src, s0_tr_dst = s2_tr_src // 4, s2_tr_dst // 4
    s1_ev_src, s1_ev_dst = s2_ev_src // 2, s2_ev_dst // 2
    s0_ev_src, s0_ev_dst = s2_ev_src // 4, s2_ev_dst // 4

    T2, _P2, _ = fit_transition_tables(s2_tr_src, s2_tr_dst, 16)
    T1, _P1, _ = fit_transition_tables(s1_tr_src, s1_tr_dst, 8)
    T0, _P0, _ = fit_transition_tables(s0_tr_src, s0_tr_dst, 4)

    # 1. Map-level equivariance pi(T_fine(s)) == T_coarse(pi(s)) weighted by eval distribution
    eq_21 = float(np.mean((T2[s2_ev_src] // 2) == T1[s1_ev_src]))
    eq_10 = float(np.mean((T1[s1_ev_src] // 2) == T0[s0_ev_src]))
    eq_20 = float(np.mean((T2[s2_ev_src] // 4) == T0[s0_ev_src]))

    # 2. Trajectory-level held-out next-state prediction accuracy
    pred_s0_direct = float(np.mean(T0[s0_ev_src] == s0_ev_dst))
    pred_s0_from_s2 = float(np.mean((T2[s2_ev_src] // 4) == s0_ev_dst))
    pred_s1_direct = float(np.mean(T1[s1_ev_src] == s1_ev_dst))
    pred_s1_from_s2 = float(np.mean((T2[s2_ev_src] // 2) == s1_ev_dst))
    pred_s2_direct = float(np.mean(T2[s2_ev_src] == s2_ev_dst))

    # 3. Continuous centroid-metric equivariance defect (matches Lean ApproxCover.defect!)
    #    eps_metric_20 = E[ || mu_0(pi_20(s2_next)) - mu_0(T0(pi_20(s2_cur))) ||_2 ]
    eps_metric_traj_0 = float(np.mean(np.linalg.norm(centroids_0[s0_ev_dst] - centroids_0[T0[s0_ev_src]], axis=-1)))
    eps_metric_map_20 = float(np.mean(np.linalg.norm(centroids_0[T2[s2_ev_src] // 4] - centroids_0[T0[s0_ev_src]], axis=-1)))
    eps_metric_map_21 = float(np.mean(np.linalg.norm(centroids_1[T2[s2_ev_src] // 2] - centroids_1[T1[s1_ev_src]], axis=-1)))

    # Empirical coarse map Lipschitz constant L_0 on populated centroid pairs
    lip_ratios = []
    for i in range(4):
        for j in range(i + 1, 4):
            d_in = float(np.linalg.norm(centroids_0[i] - centroids_0[j]))
            d_out = float(np.linalg.norm(centroids_0[T0[i]] - centroids_0[T0[j]]))
            if d_in > 1e-9:
                lip_ratios.append(d_out / d_in)
    coarse_lip_0 = float(max(lip_ratios)) if lip_ratios else 1.0

    # 4. Stochastic Markov lumpability / fiber consistency
    fiber_tv_20 = fiber_lumpability_tv(s2_ev_src, s0_ev_dst, 16, 4, 4)
    fiber_tv_21 = fiber_lumpability_tv(s2_ev_src, s1_ev_dst, 16, 8, 2)
    fiber_tv_10 = fiber_lumpability_tv(s1_ev_src, s0_ev_dst, 8, 4, 2)

    H_s0_given_s0 = conditional_entropy_bits(s0_ev_src, s0_ev_dst, 4, 4)
    H_s0_given_s1 = conditional_entropy_bits(s1_ev_src, s0_ev_dst, 8, 4)
    H_s0_given_s2 = conditional_entropy_bits(s2_ev_src, s0_ev_dst, 16, 4)
    I_leak_20 = max(0.0, H_s0_given_s0 - H_s0_given_s2)

    # 5. Deck symmetry on S_2 -> S_1
    deck = audit_deck_symmetry(T2, s2_ev_src)

    return {
        "map_equivariance_21": round6(eq_21),
        "map_equivariance_10": round6(eq_10),
        "map_equivariance_20": round6(eq_20),
        "map_defect_21": round6(1.0 - eq_21),
        "map_defect_10": round6(1.0 - eq_10),
        "map_defect_20": round6(1.0 - eq_20),
        "pred_acc_s0_direct": round6(pred_s0_direct),
        "pred_acc_s0_from_s2": round6(pred_s0_from_s2),
        "pred_acc_s1_direct": round6(pred_s1_direct),
        "pred_acc_s1_from_s2": round6(pred_s1_from_s2),
        "pred_acc_s2_direct": round6(pred_s2_direct),
        "eps_metric_traj_s0": round6(eps_metric_traj_0),
        "eps_metric_map_20": round6(eps_metric_map_20),
        "eps_metric_map_21": round6(eps_metric_map_21),
        "coarse_lipschitz_L0": round6(coarse_lip_0),
        "fiber_tv_defect_20": round6(fiber_tv_20),
        "fiber_tv_defect_21": round6(fiber_tv_21),
        "fiber_tv_defect_10": round6(fiber_tv_10),
        "H_s0next_given_s0_bits": round6(H_s0_given_s0),
        "H_s0next_given_s1_bits": round6(H_s0_given_s1),
        "H_s0next_given_s2_bits": round6(H_s0_given_s2),
        "fiber_info_leak_bits_20": round6(I_leak_20),
        "deck_audit_21": deck,
        "_T0": T0,
        "_T1": T1,
        "_T2": T2,
    }


def strip_internal_keys(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def analyze_dataset(
    name: str,
    H_train: np.ndarray,
    H_eval: np.ndarray,
    eval_obs: Optional[Dict[str, Tuple[np.ndarray, int]]] = None,
    pca_dim: int = 32,
    seed: int = 4201,
) -> Dict[str, Any]:
    """Full Benchmark 2 covering-tower sieve on one dataset under both preprocessing charts."""
    N_tr, V, D = H_train.shape
    N_ev = H_eval.shape[0]
    assert V == 6, f"Expected 6 visits v0..v5, got {V}"

    # Raw trajectory geometry on eval split
    H_ev_f64 = H_eval.astype(np.float64)
    visit_norms = [round6(float(np.mean(np.linalg.norm(H_ev_f64[:, t, :], axis=-1)))) for t in range(V)]
    raw_transitions: Dict[str, Dict[str, float]] = {}
    for t in range(V - 1):
        a, b = H_ev_f64[:, t, :], H_ev_f64[:, t + 1, :]
        na = np.linalg.norm(a, axis=-1)
        nb = np.linalg.norm(b, axis=-1)
        cos = np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-12)
        rel_disp = np.linalg.norm(b - a, axis=-1) / np.maximum(na, 1e-12)
        raw_transitions[f"v{t}_to_v{t+1}"] = {
            "mean_cosine": round6(float(np.mean(cos))),
            "std_cosine": round6(float(np.std(cos))),
            "mean_rel_disp": round6(float(np.mean(rel_disp))),
            "norm_ratio": round6(float(np.mean(nb / np.maximum(na, 1e-12)))),
        }

    # Content checksum (without leaking filesystem path)
    sha = hashlib.sha256(np.ascontiguousarray(H_eval[:16]).tobytes()).hexdigest()[:16]

    charts_out: Dict[str, Any] = {}
    for mode_idx, mode in enumerate(["global_unit_sphere", "per_visit_tree_vq"]):
        if mode == "global_unit_sphere":
            vq = BinaryTreeCoverVQ(pca_dim=pca_dim, mode="global_unit_sphere", seed=seed + 17 * mode_idx)
            vq.fit(H_train)
            enc_tr = vq.encode(H_train)
            enc_ev = vq.encode(H_eval)
            c0_per_visit = [vq.level_centroids[4] for _ in range(V)]
            c1_per_visit = [vq.level_centroids[8] for _ in range(V)]
            shared_codebook = True
        else:
            # Independent train-fitted 16->8->4 binary-tree VQ at each visit v0..v5
            # Prevents trivial visit-index collapse and tests within-visit prompt fiber structure!
            s2_tr = np.zeros((N_tr, V), dtype=np.int64)
            s2_ev = np.zeros((N_ev, V), dtype=np.int64)
            c0_per_visit = []
            c1_per_visit = []
            for t in range(V):
                vq_t = BinaryTreeCoverVQ(
                    pca_dim=min(pca_dim, N_tr - 1),
                    mode="visit_centered_sphere",
                    seed=seed + 100 + t,
                )
                vq_t.fit(H_train[:, t : t + 1, :])
                s2_tr[:, t] = vq_t.encode(H_train[:, t : t + 1, :])["s2"][:, 0]
                s2_ev[:, t] = vq_t.encode(H_eval[:, t : t + 1, :])["s2"][:, 0]
                c0_per_visit.append(vq_t.level_centroids[4])
                c1_per_visit.append(vq_t.level_centroids[8])
            enc_tr = {"s2": s2_tr, "s1": s2_tr // 2, "s0": s2_tr // 4}
            enc_ev = {"s2": s2_ev, "s1": s2_ev // 2, "s0": s2_ev // 4}
            shared_codebook = False

        # Active state occupancy per visit (explicit collapse diagnostic!)
        visit_occupancy = []
        for t in range(V):
            visit_occupancy.append({
                "visit": f"v{t}",
                "active_s0": int(len(np.unique(enc_ev["s0"][:, t]))),
                "active_s1": int(len(np.unique(enc_ev["s1"][:, t]))),
                "active_s2": int(len(np.unique(enc_ev["s2"][:, t]))),
            })

        # 1. Step-indexed transitions v0->v1 .. v4->v5
        per_step: Dict[str, Any] = {}
        T0_list: List[np.ndarray] = []
        step_eps_list: List[float] = []
        for t in range(V - 1):
            label = f"v{t}_to_v{t+1}"
            res_t = evaluate_transition_pair(
                enc_tr["s2"][:, t],
                enc_tr["s2"][:, t + 1],
                enc_ev["s2"][:, t],
                enc_ev["s2"][:, t + 1],
                c0_per_visit[t + 1],
                c1_per_visit[t + 1],
            )
            T0_list.append(res_t["_T0"])
            step_eps_list.append(res_t["eps_metric_traj_s0"])
            per_step[label] = strip_internal_keys(res_t)

        # 2. Time-homogeneous (shared tied-core) transition model (meaningful on shared codebook)
        tied_all = evaluate_transition_pair(
            enc_tr["s2"][:, :-1].reshape(-1),
            enc_tr["s2"][:, 1:].reshape(-1),
            enc_ev["s2"][:, :-1].reshape(-1),
            enc_ev["s2"][:, 1:].reshape(-1),
            c0_per_visit[0],
            c1_per_visit[0],
        )
        T0_tied, T1_tied, T2_tied = tied_all["_T0"], tied_all["_T1"], tied_all["_T2"]

        # Evaluate the shared tied-core model per step t to expose boundary jumps sharply!
        tied_per_step: Dict[str, Any] = {}
        for t in range(V - 1):
            label = f"v{t}_to_v{t+1}"
            s2_src = enc_ev["s2"][:, t]
            s1_src = enc_ev["s1"][:, t]
            s0_src = enc_ev["s0"][:, t]
            s0_dst = enc_ev["s0"][:, t + 1]
            c0_dst = c0_per_visit[t + 1]
            eq20_t = float(np.mean((T2_tied[s2_src] // 4) == T0_tied[s0_src]))
            eq21_t = float(np.mean((T2_tied[s2_src] // 2) == T1_tied[s1_src]))
            pred0_t = float(np.mean(T0_tied[s0_src] == s0_dst))
            eps_m_t = float(np.mean(np.linalg.norm(c0_dst[s0_dst] - c0_dst[T0_tied[s0_src]], axis=-1)))
            tied_per_step[label] = {
                "tied_map_equivariance_20": round6(eq20_t),
                "tied_map_equivariance_21": round6(eq21_t),
                "tied_pred_acc_s0": round6(pred0_t),
                "tied_eps_metric_s0": round6(eps_m_t),
            }

        # 3. Multi-step coarse rollout defect growth vs Lean 4 `approx_cover_telescoping_wall_bound`
        #    Note: for per_visit_tree_vq, coarse Lipschitz constant L_t maps metric space S_0^(t) -> S_0^(t+1).
        rollout_step_indexed: List[Dict[str, Any]] = []
        rollout_tied: List[Dict[str, Any]] = []
        cur_s0_step = enc_ev["s0"][:, 0].copy()
        cur_s0_tied = enc_ev["s0"][:, 0].copy()
        cum_isometric_bound = 0.0
        cum_lip_bound = 0.0
        for t in range(V - 1):
            # Cross-chart Lipschitz constant for T0_list[t]: (S_0^(t), d_t) -> (S_0^(t+1), d_{t+1})
            c0_src = c0_per_visit[t]
            c0_dst = c0_per_visit[t + 1]
            T0_t = T0_list[t]
            lip_ratios_t = []
            for i in range(4):
                for j in range(i + 1, 4):
                    d_in = float(np.linalg.norm(c0_src[i] - c0_src[j]))
                    d_out = float(np.linalg.norm(c0_dst[T0_t[i]] - c0_dst[T0_t[j]]))
                    if d_in > 1e-9:
                        lip_ratios_t.append(d_out / d_in)
            L_t = float(max(lip_ratios_t)) if lip_ratios_t else 1.0

            cur_s0_step = T0_t[cur_s0_step]
            cur_s0_tied = T0_tied[cur_s0_tied]
            true_s0 = enc_ev["s0"][:, t + 1]
            emp_err_step = float(np.mean(np.linalg.norm(c0_dst[true_s0] - c0_dst[cur_s0_step], axis=-1)))
            emp_acc_step = float(np.mean(true_s0 == cur_s0_step))
            emp_err_tied = float(np.mean(np.linalg.norm(c0_dst[true_s0] - c0_dst[cur_s0_tied], axis=-1)))
            emp_acc_tied = float(np.mean(true_s0 == cur_s0_tied))
            eps_t = step_eps_list[t]
            cum_isometric_bound += eps_t
            cum_lip_bound = L_t * cum_lip_bound + eps_t
            rollout_step_indexed.append({
                "horizon": t + 1,
                "transition": f"v0_to_v{t+1}",
                "step_lipschitz_L": round6(L_t),
                "emp_centroid_defect": round6(emp_err_step),
                "emp_exact_match_rate": round6(emp_acc_step),
                "lean_isometric_sum_bound": round6(cum_isometric_bound),
                "lean_lipschitz_wall_bound": round6(cum_lip_bound),
                "obeys_lean_lipschitz_bound": bool(emp_err_step <= cum_lip_bound + 1e-6),
            })
            rollout_tied.append({
                "horizon": t + 1,
                "transition": f"v0_to_v{t+1}",
                "emp_centroid_defect": round6(emp_err_tied),
                "emp_exact_match_rate": round6(emp_acc_tied),
            })

        # 4. Aggregate comparisons: within-pass ({0,1,3,4}) vs cross-pass wall (v2->v3),
        #    AND smooth interior ({1,2,3} for Basil) vs prelude/coda ({0,4})
        within_keys = ["v0_to_v1", "v1_to_v2", "v3_to_v4", "v4_to_v5"]
        within_no_exit_keys = ["v0_to_v1", "v1_to_v2", "v3_to_v4"]
        wall_key = "v2_to_v3"
        interior_keys = ["v1_to_v2", "v2_to_v3", "v3_to_v4"]
        boundary_keys = ["v0_to_v1", "v4_to_v5"]

        def agg_keys(keys: List[str], field: str) -> float:
            return round6(float(np.mean([per_step[k][field] for k in keys])))

        boundary_comparison = {
            "within_pass_all4": {
                "mean_map_equivariance_20": agg_keys(within_keys, "map_equivariance_20"),
                "mean_map_defect_20": agg_keys(within_keys, "map_defect_20"),
                "mean_pred_acc_s0": agg_keys(within_keys, "pred_acc_s0_direct"),
                "mean_eps_metric_s0": agg_keys(within_keys, "eps_metric_traj_s0"),
                "mean_fiber_tv_20": agg_keys(within_keys, "fiber_tv_defect_20"),
                "mean_fiber_info_leak_bits_20": agg_keys(within_keys, "fiber_info_leak_bits_20"),
                "mean_leaf_flip_deck_rate": round6(float(np.mean([per_step[k]["deck_audit_21"]["leaf_flip_commute_rate"] for k in within_keys]))),
            },
            "within_pass_excl_exit": {
                "mean_map_equivariance_20": agg_keys(within_no_exit_keys, "map_equivariance_20"),
                "mean_map_defect_20": agg_keys(within_no_exit_keys, "map_defect_20"),
                "mean_pred_acc_s0": agg_keys(within_no_exit_keys, "pred_acc_s0_direct"),
                "mean_eps_metric_s0": agg_keys(within_no_exit_keys, "eps_metric_traj_s0"),
                "mean_fiber_tv_20": agg_keys(within_no_exit_keys, "fiber_tv_defect_20"),
                "mean_fiber_info_leak_bits_20": agg_keys(within_no_exit_keys, "fiber_info_leak_bits_20"),
            },
            "cross_pass_v2_to_v3": {
                "map_equivariance_20": per_step[wall_key]["map_equivariance_20"],
                "map_defect_20": per_step[wall_key]["map_defect_20"],
                "pred_acc_s0": per_step[wall_key]["pred_acc_s0_direct"],
                "eps_metric_s0": per_step[wall_key]["eps_metric_traj_s0"],
                "fiber_tv_20": per_step[wall_key]["fiber_tv_defect_20"],
                "fiber_info_leak_bits_20": per_step[wall_key]["fiber_info_leak_bits_20"],
                "leaf_flip_deck_rate": per_step[wall_key]["deck_audit_21"]["leaf_flip_commute_rate"],
            },
            "loop_interior_v1_to_v4": {
                "mean_map_equivariance_20": agg_keys(interior_keys, "map_equivariance_20"),
                "mean_pred_acc_s0": agg_keys(interior_keys, "pred_acc_s0_direct"),
                "mean_eps_metric_s0": agg_keys(interior_keys, "eps_metric_traj_s0"),
                "mean_fiber_tv_20": agg_keys(interior_keys, "fiber_tv_defect_20"),
                "mean_fiber_info_leak_bits_20": agg_keys(interior_keys, "fiber_info_leak_bits_20"),
            },
            "prelude_coda_v0v1_v4v5": {
                "mean_map_equivariance_20": agg_keys(boundary_keys, "map_equivariance_20"),
                "mean_pred_acc_s0": agg_keys(boundary_keys, "pred_acc_s0_direct"),
                "mean_eps_metric_s0": agg_keys(boundary_keys, "eps_metric_traj_s0"),
                "mean_fiber_tv_20": agg_keys(boundary_keys, "fiber_tv_defect_20"),
                "mean_fiber_info_leak_bits_20": agg_keys(boundary_keys, "fiber_info_leak_bits_20"),
            },
        }

        # 5. Task-observable factorization conditional entropy across visits
        obs_audit: Dict[str, Any] = {}
        if eval_obs is not None:
            for obs_name, (obs_arr, n_cls) in eval_obs.items():
                per_visit_obs = []
                for t in range(V):
                    y_t = obs_arr[:, t] if obs_arr.ndim == 2 else obs_arr
                    h_base = conditional_entropy_bits(np.zeros(N_ev, dtype=np.int64), y_t, 1, n_cls)
                    h_s0 = conditional_entropy_bits(enc_ev["s0"][:, t], y_t, 4, n_cls)
                    h_s1 = conditional_entropy_bits(enc_ev["s1"][:, t], y_t, 8, n_cls)
                    h_s2 = conditional_entropy_bits(enc_ev["s2"][:, t], y_t, 16, n_cls)
                    per_visit_obs.append({
                        "visit": f"v{t}",
                        "H_base_bits": round6(h_base),
                        "H_given_s0_bits": round6(h_s0),
                        "H_given_s1_bits": round6(h_s1),
                        "H_given_s2_bits": round6(h_s2),
                    })
                obs_audit[obs_name] = per_visit_obs

        charts_out[mode] = {
            "shared_codebook": shared_codebook,
            "visit_occupancy": visit_occupancy,
            "per_step_transitions": per_step,
            "tied_core_pooled": strip_internal_keys(tied_all),
            "tied_core_per_step": tied_per_step,
            "boundary_comparison": boundary_comparison,
            "rollout_step_indexed": rollout_step_indexed,
            "rollout_tied": rollout_tied,
            "observable_factorization": obs_audit,
        }

    return {
        "dataset_id": name,
        "eval_prefix_sha256_16": sha,
        "train_trajectories": int(N_tr),
        "eval_trajectories": int(N_ev),
        "visits": int(V),
        "hidden_dim": int(D),
        "eval_visit_mean_norms": visit_norms,
        "eval_raw_transitions": raw_transitions,
        "charts": charts_out,
    }


# =============================================================================
# Synthetic Ground-Truth Calibration Controls (Exact Cover vs Wall-Broken Cover)
# =============================================================================

def generate_synthetic_m16_cover_trajectories(
    n_train: int = 240,
    n_eval: int = 160,
    dim: int = 32,
    inject_wall_v2_v3: bool = False,
    noise_std: float = 0.03,
    seed: int = 8801,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[np.ndarray, int]]]:
    """Generate synthetic 6-visit trajectories from the exact 3-level metabelian cover
    M_16 = Z/4 x| Z/4 -> Z/2 x Z/4 -> Z/4 embedded hierarchically in R^dim.
    If `inject_wall_v2_v3=True`, scrambles fibers randomly at the v2->v3 wall
    (simulating an equivariance-breaking InterLoopRMSNorm jump).
    """
    rng = np.random.default_rng(seed)

    # Build genuine binary-tree hierarchical ultrametric centroids in R^dim:
    #   depth 1 (2 super-groups) -> depth 2 (S_0 = 4) -> depth 3 (S_1 = 8) -> depth 4 (S_2 = 16)
    # Using orthonormal basis axes guarantees depth-4 binary-tree VQ recovers the exact
    # covering-tower fibers for every seed.
    G = rng.standard_normal((dim, dim))
    Q, _ = np.linalg.qr(G)
    # Orthonormal directions for each tree split level
    d1_vec = Q[0]               # depth 1 split: bit (c // 2)
    d2_vecs = Q[1:3]            # depth 2 split: bit (c % 2)
    d3_vecs = Q[3:7]            # depth 3 split: bit a_par
    d4_vecs = Q[7:15]           # depth 4 split: bit a_hi

    centroids = np.zeros((16, dim), dtype=np.float64)
    for c in range(4):
        b0 = c // 2
        b1 = c % 2
        s0_sign0 = 1.0 if b0 == 1 else -1.0
        s0_sign1 = 1.0 if b1 == 1 else -1.0
        for ap in range(2):
            s1_sign = 1.0 if ap == 1 else -1.0
            for ah in range(2):
                s2_sign = 1.0 if ah == 1 else -1.0
                s2 = 4 * c + 2 * ap + ah
                s1 = 2 * c + ap
                vec = (
                    4.0 * s0_sign0 * d1_vec
                    + 2.0 * s0_sign1 * d2_vecs[b0]
                    + 1.0 * s1_sign * d3_vecs[c]
                    + 0.5 * s2_sign * d4_vecs[s1]
                )
                centroids[s2] = vec / np.linalg.norm(vec)

    # Exact M_16 left multiplication by genC = (0, 1): (a, c) -> (-a mod 4, c+1 mod 4)
    # Represent a in {0,1,2,3} via a_par = a % 2, a_hi = a // 2
    def step_m16(s2: int) -> int:
        c = s2 // 4
        ap = (s2 // 2) % 2
        ah = s2 % 2
        a = ap + 2 * ah
        na = (-a) % 4
        nc = (c + 1) % 4
        return 4 * nc + 2 * (na % 2) + (na // 2)

    # Verify exact covering-tower equivariance of step_m16
    for s in range(16):
        assert (step_m16(s) // 4) == ((s // 4 + 1) % 4)
        assert (step_m16(s) // 2) == (2 * ((s // 4 + 1) % 4) + ((s // 2) % 2))

    # Wall scramble at v2->v3: maps fine states inside the SAME S_0 fiber to DIFFERENT S_0 destinations!
    wall_map = list(range(16))
    for c in range(4):
        # 4 fine states in fiber c split across ALL 4 coarse destinations!
        for off in range(4):
            src_s = 4 * c + off
            dst_c = (c + off) % 4
            wall_map[src_s] = 4 * dst_c + ((off + 1) % 4)

    def sample_split(n: int, split_rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        H = np.zeros((n, 6, dim), dtype=np.float64)
        obs = np.zeros((n, 6), dtype=np.int64)
        for i in range(n):
            s = int(split_rng.integers(0, 16))
            for t in range(6):
                H[i, t] = centroids[s] + split_rng.normal(0.0, noise_std, size=dim)
                obs[i, t] = (s // 4) % 2  # cyclic parity observable factoring through S_0!
                if t == 2 and inject_wall_v2_v3:
                    s = wall_map[s]
                else:
                    s = step_m16(s)
        return H, obs

    H_tr, _ = sample_split(n_train, np.random.default_rng(seed + 10))
    H_ev, obs_ev = sample_split(n_eval, np.random.default_rng(seed + 20))
    return H_tr, H_ev, {"cyclic_parity_obs": (obs_ev, 2)}


# =============================================================================
# Real Model Loaders (Dev Splits ONLY, Read-Only, Root-Disjoint Splits)
# =============================================================================

def load_nb43_dev(npz_path: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[np.ndarray, int]]]:
    """Load Nanbeige4.3-3B dev trajectories (400 x 6 x 3072, 100 unique root_idx).
    Split strictly by root_idx: train = root_idx < 60 (240), eval = root_idx >= 60 (160).
    """
    d = np.load(npz_path, allow_pickle=False)
    H = d["H_6"]  # (400, 6, 3072) float16
    root_idx = d["root_idx"]
    gt_label = d["gt_label"].astype(np.int64)
    margin_pos = (d["margins"] > 0.0).astype(np.int64)  # (400, 6)

    tr_mask = root_idx < 60
    ev_mask = root_idx >= 60
    assert int(np.sum(tr_mask)) == 240 and int(np.sum(ev_mask)) == 160
    assert len(set(root_idx[tr_mask].tolist()) & set(root_idx[ev_mask].tolist())) == 0

    eval_obs = {
        "gt_label": (gt_label[ev_mask], 2),
        "margin_sign": (margin_pos[ev_mask], 2),
    }
    return H[tr_mask], H[ev_mask], eval_obs


def load_basil_dev(
    npz_path: str,
    jsonl_path: str,
    key: str = "prefill_last",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[np.ndarray, int]]]:
    """Load Basil-1B dev_seen_72 trajectories (72 x 6 x 2048, 72 unique root_ids
    across 3 domains: arithmetic/logic/storyworld).
    Split strictly by root_id, stratified across domains: 48 train (16/domain), 24 eval (8/domain).
    """
    d = np.load(npz_path, allow_pickle=False)
    H = d[key]  # (72, 6, 2048) float16
    with open(jsonl_path, "r", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    assert len(recs) == H.shape[0] == 72

    domains = sorted(set(r["domain"] for r in recs))
    dom_to_id = {dom: idx for idx, dom in enumerate(domains)}
    tr_idx: List[int] = []
    ev_idx: List[int] = []
    for dom in domains:
        dom_rows = [i for i, r in enumerate(recs) if r["domain"] == dom]
        # Deterministic stratified split (first 2/3 train, last 1/3 eval)
        cut = (2 * len(dom_rows)) // 3
        tr_idx.extend(dom_rows[:cut])
        ev_idx.extend(dom_rows[cut:])

    tr_roots = {recs[i]["root_id"] for i in tr_idx}
    ev_roots = {recs[i]["root_id"] for i in ev_idx}
    assert len(tr_roots & ev_roots) == 0
    assert len(tr_idx) == 48 and len(ev_idx) == 24

    dom_ev = np.array([dom_to_id[recs[i]["domain"]] for i in ev_idx], dtype=np.int64)
    corr_ev = np.array([1 if recs[i]["verification"].get("correct", False) else 0 for i in ev_idx], dtype=np.int64)
    eval_obs = {
        "domain_3way": (dom_ev, len(domains)),
        "verification_correct": (corr_ev, 2),
    }
    return H[tr_idx], H[ev_idx], eval_obs


def run_benchmark2(
    nb43_npz: Optional[str] = None,
    basil_npz: Optional[str] = None,
    basil_jsonl: Optional[str] = None,
    synthetic_only: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    datasets: Dict[str, Any] = {}

    # 1. Built-in synthetic ground-truth calibration controls (always run!)
    H_tr_ex, H_ev_ex, obs_ex = generate_synthetic_m16_cover_trajectories(inject_wall_v2_v3=False, seed=8801)
    datasets["synthetic_exact_galois_m16"] = analyze_dataset(
        "synthetic_exact_galois_m16_240tr_160ev", H_tr_ex, H_ev_ex, obs_ex, pca_dim=16, seed=4201
    )
    H_tr_wl, H_ev_wl, obs_wl = generate_synthetic_m16_cover_trajectories(inject_wall_v2_v3=True, seed=8802)
    datasets["synthetic_wall_broken_m16"] = analyze_dataset(
        "synthetic_wall_broken_m16_240tr_160ev", H_tr_wl, H_ev_wl, obs_wl, pca_dim=16, seed=4202
    )

    # Assert calibration controls behave exactly as theory predicts!
    ex_global = datasets["synthetic_exact_galois_m16"]["charts"]["global_unit_sphere"]
    for t in range(5):
        st = ex_global["per_step_transitions"][f"v{t}_to_v{t+1}"]
        if st["map_equivariance_20"] < 0.999 or st["fiber_tv_defect_20"] > 0.001:
            raise AssertionError(f"Exact Galois cover control failed at v{t}->v{t+1}: {st}")
    wl_global = datasets["synthetic_wall_broken_m16"]["charts"]["global_unit_sphere"]
    if wl_global["boundary_comparison"]["within_pass_all4"]["mean_fiber_tv_20"] > 0.01:
        raise AssertionError("Wall-broken control should have ~0 fiber TV defect within passes")
    if wl_global["boundary_comparison"]["cross_pass_v2_to_v3"]["fiber_tv_20"] < 0.85:
        raise AssertionError("Wall-broken control should sharply detect v2->v3 fiber TV break")

    # 2. Real model archived dev trajectories (read-only dev splits only!)
    if not synthetic_only:
        nb43_path = nb43_npz or os.environ.get("TGR_NB43_DEV_NPZ", "")
        basil_n_path = basil_npz or os.environ.get("TGR_BASIL_DEV_NPZ", "")
        basil_j_path = basil_jsonl or os.environ.get("TGR_BASIL_DEV_JSONL", "")

        if nb43_path and os.path.isfile(nb43_path):
            H_tr_nb, H_ev_nb, obs_nb = load_nb43_dev(nb43_path)
            datasets["nanbeige43_3b_dev"] = analyze_dataset(
                "nb43_dev_H6_400x6x3072_root_split_60_40",
                H_tr_nb,
                H_ev_nb,
                obs_nb,
                pca_dim=32,
                seed=4301,
            )

        if basil_n_path and basil_j_path and os.path.isfile(basil_n_path) and os.path.isfile(basil_j_path):
            H_tr_b, H_ev_b, obs_b = load_basil_dev(basil_n_path, basil_j_path, key="prefill_last")
            datasets["basil_1b_dev_prefill_last"] = analyze_dataset(
                "basil_1b_dev_seen_72x6x2048_prefill_last_split_48_24",
                H_tr_b,
                H_ev_b,
                obs_b,
                pca_dim=32,
                seed=4401,
            )
            H_tr_bm, H_ev_bm, obs_bm = load_basil_dev(basil_n_path, basil_j_path, key="prefill_mean")
            datasets["basil_1b_dev_prefill_mean"] = analyze_dataset(
                "basil_1b_dev_seen_72x6x2048_prefill_mean_split_48_24",
                H_tr_bm,
                H_ev_bm,
                obs_bm,
                pca_dim=32,
                seed=4402,
            )

    # Verify Lean 4 `approx_cover_telescoping_wall_bound` holds across EVERY dataset and chart!
    for ds_name, ds in datasets.items():
        for mode, ch in ds["charts"].items():
            for row in ch["rollout_step_indexed"]:
                if not row["obeys_lean_lipschitz_bound"]:
                    raise AssertionError(f"Lean Lipschitz wall bound violated on {ds_name}/{mode}: {row}")

    elapsed = time.perf_counter() - t0
    return {
        "benchmark": "TGR-RAMANUJAN-REAL-02-BENCHMARK-2",
        "device": "cpu_only_numpy",
        "gpu_vram_mib": 0,
        "sealed_reserve_reads": 0,
        "covering_tower_levels": {"K2": 16, "K1": 8, "K0": 4},
        "elapsed_sec": round6(elapsed),
        "datasets": datasets,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 2: Covering-tower quotient sieve on real dev trajectories")
    parser.add_argument("--nb43-npz", type=str, default="", help="Path to nb43 dev npz (read-only)")
    parser.add_argument("--basil-npz", type=str, default="", help="Path to basil dev activations npz (read-only)")
    parser.add_argument("--basil-jsonl", type=str, default="", help="Path to basil dev records jsonl (read-only)")
    parser.add_argument("--synthetic-only", action="store_true", help="Run synthetic calibration controls only")
    parser.add_argument("--output", type=str, default="", help="Optional JSON output path")
    args = parser.parse_args()

    res = run_benchmark2(
        nb43_npz=args.nb43_npz or None,
        basil_npz=args.basil_npz or None,
        basil_jsonl=args.basil_jsonl or None,
        synthetic_only=args.synthetic_only,
    )
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

    print(f"Benchmark 2 finished in {res['elapsed_sec']:.2f}s (0 MiB GPU, 0 sealed-reserve reads)")
    for ds_name, ds in res["datasets"].items():
        print(f"\n=== {ds_name} ({ds['train_trajectories']} tr / {ds['eval_trajectories']} ev, D={ds['hidden_dim']}) ===")
        for mode in ["global_unit_sphere", "per_visit_tree_vq"]:
            ch = ds["charts"][mode]
            occ_str = ",".join(f"{o['active_s0']}/{o['active_s2']}" for o in ch["visit_occupancy"])
            print(f"  [{mode}] active(S0/S2)=[{occ_str}] | tied_eq20={ch['tied_core_pooled']['map_equivariance_20']:.3f} "
                  f"tied_pred0={ch['tied_core_pooled']['pred_acc_s0_direct']:.3f} "
                  f"tied_fiberTV={ch['tied_core_pooled']['fiber_tv_defect_20']:.3f} "
                  f"tied_Ileak={ch['tied_core_pooled']['fiber_info_leak_bits_20']:.3f}b")
            for t in range(5):
                k = f"v{t}_to_v{t+1}"
                st = ch["per_step_transitions"][k]
                raw = ds["eval_raw_transitions"][k]
                print(
                    f"    {k}: cos={raw['mean_cosine']:+.3f} disp={raw['mean_rel_disp']:.2f} "
                    f"| eq20={st['map_equivariance_20']:.3f} eq21={st['map_equivariance_21']:.3f} "
                    f"| pred0={st['pred_acc_s0_direct']:.3f} epsM={st['eps_metric_traj_s0']:.3f} "
                    f"| fTV20={st['fiber_tv_defect_20']:.3f} H0={st['H_s0next_given_s0_bits']:.2f}b Ileak={st['fiber_info_leak_bits_20']:.3f}b "
                    f"| deckFlip={st['deck_audit_21']['leaf_flip_commute_rate']:.3f} "
                    f"deckExact={st['deck_audit_21']['exact_active_deck_involutions']}"
                )


if __name__ == "__main__":
    main()
