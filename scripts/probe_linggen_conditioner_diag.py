"""P0 diagnostic v2: load LingGen conditioner artifact directly, W stats."""
import os
import sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src",
          PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np  # noqa: E402
from ravana.ontology.linggen import LingGenConditioner  # noqa: E402

cond = LingGenConditioner.load()
print("loaded:", cond is not None)
if cond is None:
    sys.exit(0)
print("trained:", getattr(cond, "trained", None),
      "n_fit:", getattr(cond, "_n_fit", None),
      "binder_dim:", getattr(cond, "binder_dim", None),
      "lam:", getattr(cond, "lam", None))
W = np.asarray(cond._W, dtype=np.float64) if cond._W is not None else None
if W is None:
    print("W: None")
    sys.exit(0)
print("W shape:", W.shape,
      "(65 cols=binder-only collapsed artifact; 129=identity-fitted)")
s = np.linalg.svd(W, compute_uv=False)
var = s ** 2
var = var / var.sum()
eff = float(np.exp(-np.sum(var * np.log(var + 1e-300))))
cum = np.cumsum(var)
print("singular top5:", np.round(s[:5], 3), "bottom5:", np.round(s[-5:], 6))
print("effective_rank=%.2f rank90=%d rank99=%d of %d"
      % (eff, int(np.searchsorted(cum, 0.9) + 1),
         int(np.searchsorted(cum, 0.99) + 1), len(s)))
cols = W.T
norms = np.linalg.norm(cols, axis=1)
keep = norms > 1e-12
C = (cols[keep] @ cols[keep].T) / np.outer(norms[keep], norms[keep])
iu = np.triu_indices(C.shape[0], k=1)
print("mean pairwise cosine of W columns: %.4f max %.4f"
      % (float(C[iu].mean()), float(C[iu].max())))
print("has Xm/Ym centering:", hasattr(cond, "_Xm"), hasattr(cond, "_Ym"))
