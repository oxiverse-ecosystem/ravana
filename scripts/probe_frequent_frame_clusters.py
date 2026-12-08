"""Task 4a-v2 probe: clustered soft frequent frames (Mintz proper).

Preregistered in docs/investigations/POS_INDUCTION_TRIAL.md § "Task 4a-v2
preregistration" (commit 8a4cd2f) before this probe existed.

v1 (exact frames as categories) failed its falsifier: exact (left, right)
categories don't repeat in prose. v2 generalizes neighbours (top-W stream
words keep identity, everything else is <other>), clusters frequent
generalized frames by shared fillers (deterministic leader clustering,
cosine over sqrt-count filler vectors), and assigns softly: exact
generalized frame if frequent, else neighbour-sharing frames vote.

Modes:
  (default)      calibrate: for each T in the preregistered grid, report
                 cluster count, calibration coverage and calibration
                 balanced/pooled accuracy. Eval half is NOT computed.
  --eval T       the single preregistered eval run at threshold T
                 (run only after the spec amendment is committed).

Development/selection uses the calibration half only; gold mapping is
fitted on calibration in both modes. Baseline: classify_word_pos seed
logic, exactly as v1. No engine is booted.
"""
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "ravana", "src"))

from ravana.language.frequent_frames import split_sequences  # noqa: E402
from ravana.chat.constants import classify_word_pos  # noqa: E402

WORDS = ["form", "run", "change", "split"]
W_TOP = 300
MIN_FRAME_COUNT = 15
MIN_FRAME_MEMBERS = 2
T_GRID = [0.1, 0.2, 0.3, 0.4, 0.5]
OTHER = "<other>"


def tracked_corpus_files():
    out = subprocess.run(
        ["git", "-C", REPO, "ls-files", "-z", "docs", "ravana/src"],
        capture_output=True, text=True, check=True,
    ).stdout
    return sorted(
        f for f in out.split("\0") if f.endswith(".md") or f.endswith(".py")
    )


def load_corpus():
    files = tracked_corpus_files()
    seqs = []
    word_freq = Counter()
    for rel in files:
        text = open(os.path.join(REPO, rel), encoding="utf-8",
                    errors="replace").read()
        for seq in split_sequences(text):
            seqs.append(seq)
            word_freq.update(seq)
    return files, seqs, word_freq


class GeneralizedFrames:
    """Stage 1-2: generalized frame counts and frequent-frame inventory."""

    def __init__(self, seqs, word_freq, w_top=W_TOP):
        ranked = sorted(word_freq.items(), key=lambda kv: (-kv[1], kv[0]))
        self.top_words = {w for w, _ in ranked[:w_top]}
        self.members = defaultdict(Counter)
        self.totals = Counter()
        gen = self.gen
        for seq in seqs:
            for i in range(1, len(seq) - 1):
                gf = (gen(seq[i - 1]), gen(seq[i + 1]))
                self.members[gf][seq[i]] += 1
                self.totals[gf] += 1
        self.frequent = [
            gf for gf, total in self.totals.items()
            if total >= MIN_FRAME_COUNT
            and len(self.members[gf]) >= MIN_FRAME_MEMBERS
        ]
        self.frequent.sort(key=lambda gf: (-self.totals[gf], gf))
        self.frequent_set = set(self.frequent)
        # Fallback indices over frequent generalized frames.
        self.by_left = defaultdict(list)
        self.by_right = defaultdict(list)
        for gf in self.frequent:
            self.by_left[gf[0]].append(gf)
            self.by_right[gf[1]].append(gf)

    def gen(self, word):
        return word if word in self.top_words else OTHER

    def vector(self, gf):
        """Sqrt-count filler vector, L2-normalized, as a dict."""
        vec = {w: math.sqrt(c) for w, c in self.members[gf].items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {w: v / norm for w, v in vec.items()}


def leader_cluster(gframes, threshold):
    """Deterministic leader clustering over frequent generalized frames.

    Frames are visited in (-total, frame) order (the input order); each
    joins the first cluster whose centroid cosine >= threshold, else
    starts a new cluster. Returns gf -> cluster_id.
    """
    assign = {}
    centroids = []   # list of dict(word -> summed normalized vectors)
    cent_norms = []
    for gf in gframes.frequent:
        vec = gframes.vector(gf)
        placed = None
        for cid, cent in enumerate(centroids):
            if len(vec) < len(cent):
                dot = sum(v * cent.get(w, 0.0) for w, v in vec.items())
            else:
                dot = sum(vec.get(w, 0.0) * v for w, v in cent.items())
            if cent_norms[cid] > 0 and dot / cent_norms[cid] >= threshold:
                placed = cid
                break
        if placed is None:
            placed = len(centroids)
            centroids.append(dict(vec))
            cent_norms.append(1.0)
        else:
            cent = centroids[placed]
            for w, v in vec.items():
                cent[w] = cent.get(w, 0.0) + v
            cent_norms[placed] = math.sqrt(
                sum(v * v for v in cent.values()))
        assign[gf] = placed
    return assign


class SoftAssigner:
    """Stage 5: soft cluster weights for an occurrence."""

    def __init__(self, gframes, cluster_of):
        self.gf = gframes
        self.cluster_of = cluster_of

    def weights(self, tokens, index):
        if index <= 0 or index >= len(tokens) - 1:
            return {}
        gen = self.gf.gen
        gl, gr = gen(tokens[index - 1]), gen(tokens[index + 1])
        exact = (gl, gr)
        if exact in self.gf.frequent_set:
            return {self.cluster_of[exact]: 1.0}
        votes = Counter()
        seen = set()
        for cand in self.gf.by_left.get(gl, []) + self.gf.by_right.get(gr, []):
            if cand in seen:
                continue
            seen.add(cand)
            votes[self.cluster_of[cand]] += math.sqrt(self.gf.totals[cand])
        total = sum(votes.values())
        if total <= 0:
            return {}
        return {c: v / total for c, v in votes.items()}


def load_split():
    data = json.load(open(os.path.join(
        REPO, "scripts", "frequent_frame_handchecked.json"), encoding="utf-8"))
    for rec in data:
        assert rec["tokens"][rec["token_index"]] == rec["word"], rec["id"]
    cells = defaultdict(list)
    for rec in data:
        if rec["gold"] in ("noun", "verb"):
            cells[(rec["word"], rec["gold"])].append(rec)
    calib, evall = [], []
    for cell in sorted(cells):
        for i, rec in enumerate(cells[cell]):
            (calib if i % 2 == 0 else evall).append(rec)
    return calib, evall


def fit_mapping(calib, assigner):
    votes = defaultdict(Counter)
    for rec in calib:
        for cid, w in assigner.weights(rec["tokens"], rec["token_index"]).items():
            votes[cid][rec["gold"]] += w
    mapping = {}
    for cid, counts in votes.items():
        top = counts.most_common()
        if not (len(top) > 1 and abs(top[0][1] - top[1][1]) < 1e-12):
            mapping[cid] = top[0][0]
    return mapping


def predict(rec, assigner, mapping):
    gold_w = Counter()
    for cid, w in assigner.weights(rec["tokens"], rec["token_index"]).items():
        gold = mapping.get(cid)
        if gold:
            gold_w[gold] += w
    if not gold_w:
        return None
    top = gold_w.most_common()
    if len(top) > 1 and abs(top[0][1] - top[1][1]) < 1e-12:
        return None
    return top[0][0]


def metrics(rows):
    """rows: list of (gold, pred). Returns pooled/balanced accuracy, coverage."""
    if not rows:
        return 0.0, 0.0, 0.0
    pooled = sum(1 for g, p in rows if p == g) / len(rows)
    recalls = []
    for gold in ("noun", "verb"):
        sub = [(g, p) for g, p in rows if g == gold]
        recalls.append(
            sum(1 for g, p in sub if p == g) / len(sub) if sub else 0.0)
    coverage = sum(1 for _, p in rows if p is not None) / len(rows)
    return pooled, sum(recalls) / 2.0, coverage


def static_rows(subset):
    return [(r["gold"], classify_word_pos(r["word"])) for r in subset]


def main():
    mode_eval = None
    if len(sys.argv) > 2 and sys.argv[1] == "--eval":
        mode_eval = float(sys.argv[2])
    elif len(sys.argv) > 1:
        print("usage: probe_frequent_frame_clusters.py [--eval T]")
        return 2

    files, seqs, word_freq = load_corpus()
    gf = GeneralizedFrames(seqs, word_freq)
    print("corpus: %d tracked files, %d tokens, %d sequences"
          % (len(files), sum(word_freq.values()), len(seqs)))
    print("top-%d cutoff word: %s | frequent generalized frames: %d"
          % (W_TOP, sorted(gf.top_words)[-1], len(gf.frequent)))

    calib, evall = load_split()
    sp, sb, _ = metrics(static_rows(calib))
    print("static on calibration: pooled=%.4f balanced=%.4f (n=%d)"
          % (sp, sb, len(calib)))

    thresholds = [mode_eval] if mode_eval is not None else T_GRID
    results = {}
    for t in thresholds:
        cluster_of = leader_cluster(gf, t)
        assigner = SoftAssigner(gf, cluster_of)
        mapping = fit_mapping(calib, assigner)
        rows = [(r["gold"], predict(r, assigner, mapping)) for r in calib]
        pooled, balanced, cov = metrics(rows)
        sizes = Counter(cluster_of.values())
        results[t] = (balanced, pooled, cov, len(sizes))
        print("T=%.1f clusters=%d calib: balanced=%.4f pooled=%.4f "
              "coverage=%.4f" % (t, len(sizes), balanced, pooled, cov))
        if mode_eval is None:
            continue
        # The single preregistered eval run.
        erows = [(r["gold"], predict(r, assigner, mapping)) for r in evall]
        epooled, ebalanced, ecov = metrics(erows)
        sp2, sb2, _ = metrics(static_rows(evall))
        print("\nper-word eval:")
        for w in WORDS:
            sub = [r for r in evall if r["word"] == w]
            wr = [(r["gold"], predict(r, assigner, mapping)) for r in sub]
            wp, wb, wc = metrics(wr)
            print("  %-8s n=%d pooled=%.4f balanced=%.4f cov=%.4f"
                  % (w, len(sub), wp, wb, wc))
        print("eval induced: pooled=%.4f balanced=%.4f coverage=%.4f (n=%d)"
              % (epooled, ebalanced, ecov, len(erows)))
        print("eval static:  pooled=%.4f balanced=%.4f" % (sp2, sb2))
        passed = ebalanced > sb2 and epooled > sp2
        print("VERDICT: %s (balanced %.4f vs %.4f; pooled %.4f vs %.4f)"
              % ("PASS" if passed else "FAIL", ebalanced, sb2, epooled, sp2))
        return 0 if passed else 1

    if mode_eval is None:
        best_t = max(results, key=lambda t: (results[t][0], t))
        print("\nselected T by calibration balanced accuracy (tie -> larger T): "
              "T=%.1f" % best_t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
