"""Prototype H: discrete TYPE EQUALITY via GloVe k-means clusters (held-out test).

All similarity-based arms were flat. The remaining untested form is not 'how similar
are these vectors' but 'are these two words the SAME KIND of thing' -- a discrete
type id, which is what a slot table needs (docs/BRAIN_TYPE_ACQUISITION.md).

Cluster the pretrained GloVe vocabulary, map both the question's attribute words and
a candidate clause's words to cluster ids, score by cluster overlap, and sweep the
weight against the identical BM25 arm on held-out dialogues 5-9 with the 12-token cap.

If this is flat too, then no surface/vector method on available data can supply the
typing, and the mechanism must come from ingested definitional text (the local
corpus has 595,937 definitional records) rather than from the vector space.
"""
import json
import os
import re
import sys

import numpy as np
from sklearn.cluster import MiniBatchKMeans

sys.path.insert(0, r"C:/Users/Likhith/Documents/projects/ravana/scratch")
from eab_bm25 import BM25, stem, toks  # noqa: E402

ROOT = r"C:/Users/Likhith/Documents/projects/ravana"
CAP = int(os.environ.get("EAB_MAXTOK", "12"))


def main():
    words, vecs = [], []
    with open(ROOT + "/data/glove/glove.6B.100d.txt", encoding="utf-8", errors="ignore") as fh:
        for i, line in enumerate(fh):
            if i >= 40000:
                break
            p = line.rstrip().split(" ")
            if len(p) != 101:
                continue
            words.append(p[0])
            vecs.append(np.asarray(p[1:], dtype="float32"))
    M = np.vstack(vecs)
    M /= (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    widx = {w: i for i, w in enumerate(words)}
    data = json.load(open(ROOT + "/data/benchmarks_external/locomo10.json", encoding="utf-8"))
    convs = [int(x) for x in os.environ.get("EAB_CONVS", "5,6,7,8,9").split(",")]
    weights = [float(x) for x in os.environ.get("EAB_W", "0,0.5,1,2,4").split(",")]

    for k in (60, 200):
        km = MiniBatchKMeans(n_clusters=k, random_state=0, n_init=3, batch_size=4096).fit(M)
        labels = km.labels_

        def cluster_set(ws):
            return {int(labels[widx[w]]) for w in ws if w in widx}

        hits = {w: 0 for w in weights}
        nq = 0
        for si in convs:
            s = data[si]
            conv, utts, n, spk = s["conversation"], [], 1, set()
            while f"session_{n}" in conv:
                dt = conv.get(f"session_{n}_date_time", "")
                for t in conv[f"session_{n}"]:
                    if t.get("text"):
                        o = t.get("speaker", "").lower()
                        utts.append((o, t["text"], n, dt))
                        spk.add(o)
                n += 1
            recs = []
            for o, txt, sess, dt in utts:
                for piece in [txt] + [q.strip() for q in re.split(
                        r"(?<=[.!?;])\s+|\s+[—–-]\s+|,\s+and\s+", txt) if q.strip()]:
                    tk = toks(piece)
                    if 3 <= len(tk) <= CAP:
                        recs.append({"owner": o, "text": piece, "tk": tk,
                                     "st": [stem(w) for w in tk]})
            for q in s["qa"]:
                if q.get("category") not in (1, 4) or q.get("answer") is None:
                    continue
                low = q["question"].lower()
                owner = next((x for x in sorted(spk) if re.search(rf"\b{x}\b", low)), "")
                if not owner or not recs:
                    continue
                pool = [r for r in recs if r["owner"] == owner]
                if not pool:
                    continue
                gold = str(q["answer"]).lower().strip()
                qs = [stem(w) for w in toks(q["question"]) if w != owner]
                bm = BM25([r["st"] for r in pool])
                base = np.array([bm.score(qs, i) for i in range(len(pool))])
                qcl = cluster_set([w for w in toks(q["question"]) if w != owner])
                if not qcl:
                    continue
                tsim = np.array([len(qcl & cluster_set(r["tk"])) / len(qcl) for r in pool])
                nq += 1
                for w in weights:
                    i = int(np.argmax(base + w * tsim))
                    if gold and gold in pool[i]["text"].lower():
                        hits[w] += 1
        print(f"k={k:3d}  n={nq}  " + "  ".join(f"w={w}:{h}" for w, h in hits.items()))


if __name__ == "__main__":
    main()
