"""Stage A (Task 5 step-1): dump the exact clean-store seed label set.

One solo engine boot with a fresh unique user_suffix; reads
`_concept_labels` after seeding; NEVER calls eng.save(), so nothing is
persisted and no other run can inherit this state. Prints isolation
sanity checks (a clean store must NOT contain frost/tongue/kidney —
docs/investigations/MEASUREMENT_HYGIENE_LEARNING_STATE.md) and writes
scripts/seed_concepts_dump.json.

Run only when no benchmark/probe engine is running (single-engine rule).
Exit code: 0 iff label count == 322 (the known clean-store figure).
"""
import json
import os
import re
import sys
import time

os.environ.setdefault("RAVANA_OFFLINE", "1")
PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (PROJ, os.path.join(PROJ, "ravana", "src"),
          os.path.join(PROJ, "ravana_ml", "src"),
          os.path.join(PROJ, "ravana-v2", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

EXPECTED_COUNT = 322
EXPECTED_KEYWORDS = 338  # clean-store figure in MEASUREMENT_HYGIENE doc


def main():
    tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    suffix = "seeddump_" + re.sub(r"[^A-Za-z0-9_]+", "_", tag)
    print("isolated user store: %s" % suffix, flush=True)
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=suffix)
    labels = sorted(str(x).lower() for x in
                    (getattr(eng, "_concept_labels", set()) or set()))
    keywords = getattr(eng, "_concept_keywords", set()) or set()
    sanity = {w: (w in labels) for w in ("frost", "tongue", "kidney")}
    print("labels=%d keywords=%d absent-check=%s"
          % (len(labels), len(keywords), sanity), flush=True)
    # Deliberately no eng.save() anywhere in this script.
    out = {
        "count": len(labels),
        "keywords_count": len(keywords),
        "user_suffix": suffix,
        "absent_check": sanity,
        "labels": labels,
    }
    path = os.path.join(PROJ, "scripts", "seed_concepts_dump.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    print("wrote %s" % path)
    ok = len(labels) == EXPECTED_COUNT
    print("count check: %s (expected %d)" % ("OK" if ok else "MISMATCH",
                                            EXPECTED_COUNT))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
