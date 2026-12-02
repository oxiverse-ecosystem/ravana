"""Pre-registration prediction from the FIXED shipped noise model.

Read-only: builds the item bank, applies the deterministic first-20-by-id subset
used by the shipped adapter, and computes recollection under the frozen
wfa_unsat_articulation parameters. No item, gate, threshold or noise setting is
changed and no outcome is used to select items.
"""
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
for p in (str(PROJ / "scripts"), str(PROJ / "ravana" / "src"), str(PROJ)):
    if p not in sys.path:
        sys.path.insert(0, p)

import measure_learn5_wfa as w  # noqa: E402
from ravana.chat import wfa_unsat_articulation as ua  # noqa: E402


def recollect(claim, mode, conf=0.9):
    seed = int(hashlib.sha256(
        (ua.SEED_SALT + "|" + str(claim) + "|" + mode).encode("utf-8")
    ).hexdigest()[:16], 16)
    rng = random.Random(seed)
    step_sigma = ua.SIGMA / math.sqrt(ua.DDM_STEPS)
    v = 0.0
    for _ in range(ua.DDM_STEPS):
        v += conf / ua.DDM_STEPS + rng.gauss(0.0, step_sigma)
    confidence = 1.0 / (1.0 + math.exp(-v))
    return confidence >= ua.CONF_CRITERION, round(v, 6), round(confidence, 6)


def main():
    items = w.build_items()
    manifest = w.item_manifest_hash(items)
    seen = {p: {k: 0 for k in ("gap", "decoy")} for p in ("primary", "sealed")}
    selected = []
    for it in sorted(items, key=lambda x: x["id"]):
        p, k = it.get("pool"), it.get("kind")
        if p in seen and k in seen[p] and seen[p][k] < 20:
            seen[p][k] += 1
            selected.append(it)
    out = {
        "manifest_sha256": manifest,
        "adapter_constants": {
            "SIGMA": ua.SIGMA, "DDM_STEPS": ua.DDM_STEPS,
            "CONF_CRITERION": ua.CONF_CRITERION, "SEED_SALT": ua.SEED_SALT,
        },
        "n_per_pool_per_kind": 20,
        "selected_counts": seen,
        "pools": {},
    }
    for pool in ("primary", "sealed"):
        dec = [i for i in selected if i["pool"] == pool and i["kind"] == "decoy"]
        rows = []
        for it in dec:
            rec, v, c = recollect(it["claim"], "restricted")
            rows.append({"id": it["id"], "recollected": rec, "v": v,
                         "confidence": c})
        n_rec = sum(1 for r in rows if r["recollected"])
        out["pools"][pool] = {
            "n_decoy": len(dec), "n_recollected": n_rec,
            "E_pred": round((len(dec) - n_rec) / len(dec), 4) if dec else None,
            "R_pred": round(n_rec / len(dec), 4) if dec else None,
            "P_E_zero_at_conf_0p9": round(0.8159 ** len(dec), 6),
            "items": rows,
        }
    print(json.dumps(out, indent=2))
    (HERE / "wfa_repl20_prediction.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
