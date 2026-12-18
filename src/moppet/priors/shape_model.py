"""Statistical head-shape model learned from the template's own phenotype space (MPFB2, CC0), used to predict UNSEEN surface from SEEN surface.
PCA over a sampled population (fixed topology) + ridge conditional estimate: c = argmin |W (A c - y)|^2 + lam |c / s|^2, prediction = mean + B c."""
import numpy as np


class ShapeModel:
    def __init__(self, heads, region, k=40):
        """heads (N,V,3); region (R,) vertex indices modelled (the head/face region)."""
        self.region = np.asarray(region); X = heads[:, self.region].reshape(len(heads), -1).astype(np.float64)
        self.mu = X.mean(0); U, S, Vt = np.linalg.svd(X - self.mu, full_matrices=False)
        self.k = min(k, len(S)); self.B = Vt[:self.k].T * 1.0                      # (3R, k) orthonormal
        self.sd = S[:self.k] / np.sqrt(max(len(heads) - 1, 1))                     # per-component std

    def project(self, X):
        return (X[self.region].reshape(-1) - self.mu) @ self.B

    def reconstruct(self, c):
        return (self.mu + self.B @ c).reshape(-1, 3)

    def fit_partial(self, obs_idx, obs_pts, lam=1.0, sigma=0.5e-3, w=None):
        """obs_idx: indices INTO `region` (observed template vertices); obs_pts (n,3) world positions (same frame as the heads). Returns the full region reconstruction."""
        ri = (np.asarray(obs_idx)[:, None] * 3 + np.arange(3)).reshape(-1)
        A = self.B[ri]; y = obs_pts.reshape(-1) - self.mu[ri]
        wv = np.ones(len(y)) if w is None else np.repeat(w, 3)
        P = np.diag(1.0 / self.sd ** 2) * (sigma ** 2) * lam
        c = np.linalg.solve(A.T @ (A * wv[:, None]) + P, A.T @ (wv * y))
        return self.reconstruct(c), c
