"""P0 helper: persist the trained decoder from the per-pass checkpoint.

The linggen run completed all 40 passes but crashed inside the quality
gate, before the persistence step. The per-pass checkpoint holds the
trained weights, so nothing is lost -- this script reproduces exactly
what train.py would have written, then exits.

Steps (mirroring scripts/train.py:352-380 and :900-920):
  1. boot the engine (attaches W_sm from data/linggen_wsm.npz)
  2. expand the decoder vocab over the description corpus (deterministic)
  3. load the checkpoint into the live decoder
  4. save data/neural_decoder.npz + data/neural_decoder_vocab.json
"""
import contextlib
import io
import json
import os
import sys

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src",
          PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

DESC = os.path.join(PROJ, "data", "corpora", "grounded_descriptions.txt")
CKPT = os.path.join(PROJ, "data", "linggen_checkpoint.npz")
DEC = os.path.join(PROJ, "data", "neural_decoder.npz")
VOCAB = os.path.join(PROJ, "data", "neural_decoder_vocab.json")

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True)
nd = eng.neural_decoder

# Replicate the trainer's pair construction EXACTLY (scripts/train.py:259-300):
# clean KB definitions first, then the harvested file for concepts not already
# covered, then the same glove/attr filters. Expanding over a different set
# yields a different vocab (measured: 17165 vs the checkpoint's 16980) and the
# trained token indices would no longer line up with the live vocabulary.
glove_fn = getattr(eng, "_glove_vector", None)
attr_enc = getattr(eng, "_combined_attr_encoder", None)
src_pairs = []
defs = getattr(eng, "_definitions", None)
if isinstance(defs, dict):
    src_pairs.extend((c, d) for c, d in defs.items()
                     if isinstance(d, str) and d.strip())
seen = {c for c, _ in src_pairs}
with open(DESC, encoding="utf-8") as fh:
    for line in fh:
        line = line.rstrip("\n")
        if "	" not in line:
            continue
        concept, desc = line.split("	", 1)
        concept, desc = concept.strip().lower(), desc.strip()
        if concept and desc and concept not in seen:
            src_pairs.append((concept, desc))
            seen.add(concept)
sentences = []
for concept, desc in src_pairs:
    if glove_fn is None or attr_enc is None:
        break
    gv = glove_fn(concept)
    if gv is None:
        continue
    try:
        av = np.asarray(attr_enc.attribute_vector(np.asarray(gv, dtype=np.float64)),
                        dtype=np.float64)
    except Exception:
        continue
    if av.shape[0] != 65:
        continue
    sentences.append((concept, desc))
print("pairs (post-filter):", len(sentences))

nd = eng.neural_decoder
print("boot vocab:", len(eng._decoder_word_to_idx))
print("W_sm:", None if getattr(nd, "_linggen_W_sm", None) is None
      else np.asarray(nd._linggen_W_sm).shape)

_missing = set()
for _c, _d in sentences:
    for _w in _d.split():
        _wl = _w.lower().strip(".,!?").strip("'")
        if len(_wl) >= 2 and _wl not in eng._decoder_word_to_idx:
            _missing.add(_wl)
if _missing:
    _unfroze = getattr(eng, "_freeze_decoder_vocab", False)
    _old_cap = eng.MAX_DECODER_VOCAB_SIZE
    try:
        eng._freeze_decoder_vocab = False
        eng.MAX_DECODER_VOCAB_SIZE = max(
            _old_cap, len(eng._decoder_word_to_idx) + len(_missing) + 1000)
        with contextlib.redirect_stdout(io.StringIO()):
            eng._expand_decoder_vocab(sorted(_missing))
    finally:
        eng._freeze_decoder_vocab = _unfroze
print("expanded vocab:", len(eng._decoder_word_to_idx))

_loaded, _vs = nd.load_from(CKPT)
if _loaded is None:
    raise SystemExit("checkpoint load failed")
nd.load_state_dict(_loaded.state_dict())
print("checkpoint vocab_size:", _vs, "live:", len(eng._decoder_word_to_idx))

ok = nd.save_to(DEC)
print("decoder saved:", ok, os.path.getsize(DEC) if ok else 0)
if ok:
    with open(VOCAB, "w", encoding="utf-8") as f:
        json.dump({
            "word_to_idx": {w: int(i) for w, i in eng._decoder_word_to_idx.items()},
            "idx_to_word": {str(i): w for i, w in eng._decoder_idx_to_word.items()},
            "vocab_size": int(len(eng._decoder_word_to_idx)),
            "embed_dim": int(getattr(eng, "_DECODER_DIM", 75)),
            "final_ce": float(getattr(nd, "_avg_cross_entropy", 0.0) or 0.0),
            "final_top1": float(getattr(nd, "_avg_top1_acc", 0.0) or 0.0),
            "training_examples": int(getattr(nd, "_total_training_examples", 0) or 0),
        }, f)
    print("vocab saved:", os.path.getsize(VOCAB))
print("DONE")
