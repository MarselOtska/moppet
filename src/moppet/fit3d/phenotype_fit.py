"""Fit the MPFB2 phenotype macros (gender, age, muscle, weight, proportions, height) to the body silhouettes of a pipeline run.
A regression model of the whole mesh vs the macros is learned from a sampled population (priors/mpfb2_population.py); the fit changes the macros
(a handful of numbers, never free-form displacements, so it stays stable) and the pipeline rebuilds the base with them (arms-down pose baked as usual)."""
import json, numpy as np, cv2
from scipy.optimize import minimize
from . import body_cam as BC

KEYS = ("gender", "age", "muscle", "weight", "proportions", "height")
LO = np.array([0.0, 0.1, 0.1, 0.1, 0.3, 0.2]); HI = np.array([1.0, 1.0, 1.0, 0.9, 1.0, 0.9])


def _feat(P):
    P = np.atleast_2d(P); n = P.shape[1]; q = [P[:, i] * P[:, j] for i in range(n) for j in range(i, n)]
    return np.concatenate([np.ones((len(P), 1)), P, np.stack(q, 1)], 1)


class PhenotypeModel:
    def __init__(self, pop_npz, ridge=1e-3):
        D = np.load(pop_npz); ph = json.loads(str(D["phenotypes_json"])); self.V0 = D["neutral_verts"].astype(np.float64); self.F = D["faces"]
        P = np.array([[p[k] for k in KEYS] for p in ph]); X = D["verts"].reshape(len(P), -1).astype(np.float64)
        self.mu = X.mean(0); A = _feat(P); self.W = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ (X - self.mu))
        self.P = P; self.X = X

    def mesh(self, p):
        return (self.mu + _feat(np.asarray(p, float)[None]) @ self.W).reshape(-1, 3)

    def loo_error(self, n=20, seed=0):
        rng = np.random.default_rng(seed); idx = rng.choice(len(self.P), n, replace=False); e = []
        for i in idx:
            m = np.ones(len(self.P), bool); m[i] = False; A = _feat(self.P[m]); W = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ (self.X[m] - self.mu))
            e.append(np.linalg.norm((self.mu + _feat(self.P[i:i + 1]) @ W - self.X[i]).reshape(-1, 3), axis=1).mean())
        return float(np.mean(e)) * 1000


def _arm_free(V):
    """Vertices whose model delta is applied: everything except the arms/hands (the population is A-posed, the photographed rest has the arms down)."""
    arm = (np.abs(V[:, 0]) > 0.17) & (V[:, 2] > 0.72) & (V[:, 2] < 1.5)
    return ~arm


def fit_phenotype(run_dir, pop_npz, p_cur, log=print, rounds=2, views=None):
    """run_dir: pipeline run with 05_eval/cameras_all.json and 02_face/face_fitted.npz. p_cur: dict of the macros the run was built with. Returns (dict, report)."""
    run_dir = __import__("pathlib").Path(run_dir); M = PhenotypeModel(pop_npz); log(f"phenotype model leave-one-out mesh error {M.loo_error():.2f} mm")
    fit = np.load(run_dir / "02_face/face_fitted.npz"); V = fit["verts"].astype(np.float64); F = fit["faces"]
    free = _arm_free(V); cams = json.load(open(run_dir / "05_eval/cameras_all.json")); x0 = np.array([p_cur[k] for k in KEYS], float); f0 = M.mesh(x0)
    sel = []
    for n, c in cams.items():
        if c.get("method") != "silhouette_orbit" or not c.get("masks_dir"): continue
        if not (c.get("kind", "").startswith(("front", "body", "profile", "back", "three"))): continue
        ref = cv2.imread(str(__import__("pathlib").Path(c["masks_dir"]) / "head_silhouette.png"), 0) > 127; ys = np.nonzero(ref)[0]
        if len(ys) < 500 or (ys.max() - ys.min()) / ref.shape[0] < 0.6: continue           # body views only: the figure spans the frame vertically but the camera is far (solved dist > 1.5 m)
        cc = -np.array(c["R"]).T @ np.array(c["t"])
        if np.linalg.norm(cc - np.array([0, 0, 1.2])) < 1.5: continue
        s = 0.25; h, w = int(ref.shape[0] * s), int(ref.shape[1] * s); K = np.array(c["K"]) * s; K[2, 2] = 1.0
        sel.append(dict(name=n, K=K, R=np.array(c["R"]), t=np.array(c["t"]), h=h, w=w, ref=cv2.resize(ref.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0))
    if views: sel = [v for v in sel if v["name"] in views]
    if len(sel) < 2: log("phenotype fit: fewer than 2 body views, skipped"); return dict(p_cur), dict(skipped=True)
    rng = np.random.default_rng(0); Fs = F[rng.permutation(len(F))[:15000]]
    def build(x):
        d = M.mesh(x) - f0; Vn = V.copy(); Vn[free] += d[free]; return Vn
    def cost(x):
        x = np.clip(x, LO, HI); Vn = build(x); u = []
        for v in sel:
            s_ = BC._sil(Vn, Fs, v["K"], v["R"], v["t"], v["h"], v["w"]); un = (s_ | v["ref"]).sum(); u.append(1 - ((s_ & v["ref"]).sum() / un if un else 0))
        return float(np.mean(u)) + 0.002 * float(np.sum((x - x0) ** 2))
    c0 = cost(x0); x = x0.copy()
    for r in range(rounds):
        res = minimize(cost, x, method="Powell", bounds=list(zip(LO, HI)), options=dict(xtol=1e-2, ftol=1e-4, maxfev=400)); x = np.clip(res.x, LO, HI)
        log(f"phenotype round {r}: cost {c0:.4f} -> {res.fun:.4f}  x={np.round(x, 3).tolist()}")
    out = dict(p_cur); out.update({k: float(v) for k, v in zip(KEYS, x)})
    return out, dict(cost_before=c0, cost_after=float(cost(x)), views=[v["name"] for v in sel], x=x.tolist())
