"""Diagnostic: what fillers does a frame actually take? (run via project venv)."""
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, r"C:/Users/Likhith/Documents/projects/ravana/scripts")
import induce_frames as F

frames = defaultdict(Counter)
for text in F.iter_texts(r"C:/Users/Likhith/Documents/projects/ravana/data/corpora/"
                        r"dialogue/personachat.jsonl", 0):
    for sent in re.split(r"(?<=[.!?;])\s+", text)[:40]:
        t = F.words(sent)
        if len(t) < 4:
            continue
        k, pred = -1, ""
        for i, w in enumerate(t[:8]):
            if i and F.is_verb(w):
                k, pred = i, w
                break
        if k < 0:
            continue
        filler = [w for w in t[k + 1:k + 7] if w not in F.DET]
        if filler:
            frames[pred][filler[0]] += 1

for probe in ("paint", "feel", "camp", "work", "live"):
    print(f"{probe:6s}", dict(frames[probe].most_common(7)))
