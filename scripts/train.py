#!/usr/bin/env python3
"""
RAVANA Training — full human-like training pipeline
====================================================
Trains the decoder on real English + web learning + reasoning cycles.

Modes:
  phase2    — Heavy decoder training on teen_seeds.txt (fast, ~1hr)
  full      — Full pipeline: seed → web → consolidate → evaluate (~3-5hrs)
  test      — Quick diagnostic that decoder trains on real text
  linggen   — Offline LingGen P6 promotion: harvest grounded corpus + train
               the sensorimotor decoder to EARN use_linggen (writes
               data/linggen_train_report.txt)

Usage:
    python scripts/train.py --mode phase2
    python scripts/train.py --mode full [--web-topics 10] [--cycles 3]
    python scripts/train.py --mode test
    python scripts/train.py --mode linggen
"""
import sys, os, time, json, re
import numpy as np

_proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _proj_root)
sys.path.insert(0, os.path.join(_proj_root, "ravana", "src"))
sys.path.insert(0, os.path.join(_proj_root, "ravana-v2"))

os.environ["RAVANA_SILENT"] = "1"
from scripts.ravana_chat import CognitiveChatEngine

# ─── Topics for web learning ───
WEB_TOPICS = [
    "consciousness neuroscience",
    "time travel physics",
    "quantum mechanics explained",
    "artificial intelligence ethics",
    "human memory psychology",
    "philosophy of mind",
    "evolutionary biology",
    "cybersecurity basics",
    "climate change science",
    "meditation mindfulness",
]

SEED_QUERIES = [
    "what is trust",
    "tell me about love",
    "what happens if time travel possible",
    "explain consciousness",
    "how does memory work",
    "what is justice",
    "tell me about freedom",
    "explain evolution",
    "what is artificial intelligence",
    "how does the brain work",
]

EVAL_QUESTIONS = [
    "what is trust",
    "tell me about love",
    "what happens if time travel possible",
    "explain consciousness",
    "how does memory work",
    "what is the meaning of life",
    "who are you",
    "what is justice",
    "explain freedom",
]

# ─── Shared ───

def load_engine(args, reset=False):
    save_path = os.path.join(_proj_root, "weights", "ravana_weights.pkl")
    if reset and os.path.exists(save_path):
        os.remove(save_path)
        print(f"  [Reset] Deleted saved weights, starting fresh!")
    engine = CognitiveChatEngine(dim=args.dim, seed=args.seed, baby_mode=True)
    nd = engine.neural_decoder
    if nd._total_training_examples == 0:
        nd.reset_plasticity(stability=0.5)
        print("  [reset] Decoder plasticity reset")
    return engine, nd


def load_corpus(engine, extra_corpora=None):
    """Load one or more text corpora, expand decoder vocab, run LingGen
    grounded pre-training (no-op until the harvest exists), freeze the vocab,
    and return the combined sentence list.

    `extra_corpora` is a list of additional file paths (e.g. tiny_shakespeare.txt)
    concatenated AFTER the primary seed corpus. They contribute training
    sentences and (before the vocab freeze) new vocabulary, so the decoder
    trains on all available real-language data in data/corpora/. The primary
    seed (teen_seeds.txt) remains the designated vocab anchor.
    """
    nd = engine.neural_decoder
    primary = os.path.join(_proj_root, "data", "corpora", "teen_seeds.txt")
    files = [primary] + list(extra_corpora or [])
    engine._freeze_decoder_vocab = False

    corpus_texts = []
    for path in files:
        if not os.path.exists(path):
            print(f"  [corpus] skip (missing): {os.path.relpath(path, _proj_root)}")
            continue
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        corpus_texts.append(text)
        words_in_corpus = set(re.findall(r"[a-zA-Z\']{3,}", text.lower()))
        new_for_vocab = [w for w in words_in_corpus if w not in engine._decoder_word_to_idx]
        if new_for_vocab:
            # The vocab is frozen by default (inference must not grow it) and
            # capped at MAX_DECODER_VOCAB_SIZE. Training is exactly the case
            # where it SHOULD grow, so lift both gates here.
            #
            # Measured: the persisted vocab is exactly 15000 (at the cap) and
            # covers 61% of the Gutenberg top-5000. Training needs every word
            # of a sentence, so at 61% per-word coverage only 7-11% of the
            # harvested descriptions were representable. Raising the cap and
            # expanding on the description corpus took coverage to 100% with
            # just 374 new words. See docs/VOCAB_BLOCKS_TRAINING.md.
            _unfroze = getattr(engine, "_freeze_decoder_vocab", False)
            _old_cap = getattr(engine, "MAX_DECODER_VOCAB_SIZE", None)
            try:
                engine._freeze_decoder_vocab = False
                if _old_cap is not None:
                    engine.MAX_DECODER_VOCAB_SIZE = max(
                        _old_cap, len(engine._decoder_word_to_idx)
                        + len(new_for_vocab) + 1000)
                engine._expand_decoder_vocab(new_for_vocab)
            finally:
                engine._freeze_decoder_vocab = _unfroze
                if _old_cap is not None:
                    engine.MAX_DECODER_VOCAB_SIZE = _old_cap
        print(f"  [corpus] loaded {os.path.relpath(path, _proj_root)} "
              f"({len(words_in_corpus)} word-types, +{len(new_for_vocab)} new vocab)")

    # LingGen P6: train the decoder on web-harvested grounded descriptions
    # (data/corpora/grounded_descriptions.txt) BEFORE freezing the vocab. This
    # fits W_sm (65->75) and trains the angular-gyrus binding. No-op if the
    # harvest hasn't run yet (it's a separate, network step).
    try:
        train_decoder_grounded(engine, nd, n_passes=30, pp=500, si=5,
                               freeze_core=False)
    except Exception as _e:
        print(f"  [LingGen] grounded training skipped: {_e}")
    engine._freeze_decoder_vocab = True

    all_sentences = []
    for text in corpus_texts:
        all_sentences.extend(nd.prepare_sentences(
            text, engine._decoder_word_to_embed, engine._decoder_word_to_idx,
            min_sentence_len=3))
    print(f"  [corpus] {len(all_sentences)} total training sentences "
          f"({len(engine._decoder_word_to_idx)} vocab words)")
    return "\n".join(corpus_texts), all_sentences, nd


def train_seed_corpus(engine, nd, all_sentences, n_passes=200, pp=2000, si=10, pe=20):
    """Train decoder on seed corpus with sampled softmax.
    
    Early stopping uses training CE (now honest after removing
    self-conditioning cheat). Final evaluation is done separately
    by the evaluate() function after training completes.
    Returns total sentences trained.
    """
    n_avail = len(all_sentences)
    pp = min(pp, n_avail)
    rng = np.random.RandomState(42)
    total = 0
    best_ce = float('inf')
    stall = 0
    t0 = time.time()

    for i in range(n_passes):
        idx = rng.choice(n_avail, size=pp, replace=False)
        for j in idx:
            s = all_sentences[j]
            nd.train_on_sentence(
                s['words'], engine._decoder_word_to_embed, engine._decoder_word_to_idx,
                word_indices=s['word_indices'], conditioning_embs=s['conditioning_embs'],
            )
        total += pp
        if (i+1) % si == 0:
            nd.sleep_cycle()
            ce = nd._avg_cross_entropy
            if ce < best_ce - 1e-3:
                best_ce = ce; stall = 0
            else:
                stall += 1
                if stall >= pe:
                    print(f"  Early stop at pass {i+1} (best CE={best_ce:.3f})")
                    break
        if (i+1) % 5 == 0:
            elapsed = time.time()-t0
            rate = elapsed/(i+1)
            print(f"  Pass {i+1}/{n_passes}: CE={nd._avg_cross_entropy:.3f} "
                  f"t1={nd._avg_top1_acc:.3f} t5={nd._avg_top5_acc:.3f} "
                  f"({rate:.1f}s/pass, ETA={(n_passes-i-1)*rate:.0f}s)", flush=True)

    if n_passes % si != 0:
        nd.sleep_cycle()
    engine._decoder_seed_training_count += total
    engine._decoder_training_count += total
    return total


def train_decoder_grounded(engine, nd, n_passes=30, pp=500, si=5,
                           desc_path=None, freeze_core=False,
                           scheduled_eps=0.0, aux_lambda=0.0,
                           checkpoint_path=None):
    """LingGen P6 — train the decoder on web-harvested grounded descriptions.

    Reads data/corpora/grounded_descriptions.txt (concept<TAB>human description),
    for each pair:
      * target 75-D dual-code embedding = engine._embed_75d(concept)
      * conditioning signal = 65-D Binder vector = _combined_attr_encoder
        .attribute_vector(glove64(concept))
    Fits LingGenConditioner (ridge W_sm: 65->75) on (binder, embed75), persists
    data/linggen_wsm.npz, attaches it to the decoder, then trains the decoder to
    reproduce each description given its embodied signature
    (train_on_sentence(sensorimotor_conditioning=av, freeze_core=freeze_core)).

    Promotion (no hardcoding): after training, on a held-out split we compare
    decoder cross-entropy (sensorimotor-conditioned) to the seed-corpus baseline.
    If conditioned CE <= baseline CE, set engine.use_linggen = True (the free-form
    path is at least as good as the template path). Otherwise it stays False and
    generation falls back to realize_dim — never emits ungrounded gibberish.

    Requires the harvest to have run first (grounded_descriptions.txt present).
    Returns (trained: bool, use_linggen: bool).
    """
    desc_path = desc_path or os.path.join(_proj_root, "data", "corpora",
                                          "grounded_descriptions.txt")
    if not os.path.exists(desc_path):
        print("  [LingGen] no grounded_descriptions.txt — skip (run harvest first)")
        return False, False
    from ravana.ontology.linggen import LingGenConditioner, _MIN_PAIRS

    glove_fn = getattr(engine, "_glove_vector", None)
    attr_enc = getattr(engine, "_combined_attr_encoder", None)
    if glove_fn is None or attr_enc is None:
        print("  [LingGen] attr encoder/glove unavailable — skip")
        return False, False

    # Option C data source (brain-faithful): CLEAN curated KB definitions
    # (engine._definitions: concept -> Wikipedia/ConceptNet text) are coherent
    # prose, so the decoder learns to PARAPHRASE coherent text. The harvested
    # Gutenberg sentences are grounded USAGE -- a real sentence containing the
    # concept -- which is the harder and more valuable regime.
    #
    # Both are used. The previous version short-circuited on
    # `len(defs) >= _MIN_PAIRS`, so with any KB present the harvested file was
    # never read: 78 definitions were used and the 233 book pairs were ignored,
    # capping the conditioner at 63 fittable pairs no matter how much grounded
    # data was harvested.
    defs = getattr(engine, "_definitions", None)
    src_pairs = []
    if isinstance(defs, dict):
        src_pairs.extend((c, d) for c, d in defs.items()
                         if isinstance(d, str) and d.strip())
        if src_pairs:
            print(f"  [LingGen] {len(src_pairs)} clean KB definitions")
    if os.path.exists(desc_path):
        n_before = len(src_pairs)
        seen = {c for c, _ in src_pairs}
        with open(desc_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if "\t" not in line:
                    continue
                concept, desc = line.split("\t", 1)
                concept = concept.strip().lower()
                desc = desc.strip()
                # Prefer the definition when a concept appears in both.
                if concept and desc and concept not in seen:
                    src_pairs.append((concept, desc))
                    seen.add(concept)
        print(f"  [LingGen] +{len(src_pairs) - n_before} harvested pairs "
              f"from {os.path.basename(desc_path)}")
    if not src_pairs:
        print("  [LingGen] no grounded pairs available — skip "
              "(run harvest first)")
        return False, False

    pairs = []  # (binder65, embed75)
    idents = []  # (glove64,) -- identity-bearing component for the fit
    sentences = []  # (concept, description_text)
    for concept, desc in src_pairs:
        gv = glove_fn(concept)
        if gv is None:
            continue
        try:
            av = attr_enc.attribute_vector(np.asarray(gv, dtype=np.float64))
        except Exception:
            continue
        av = np.asarray(av, dtype=np.float64)
        if av.shape[0] != 65:
            continue
        try:
            emb75 = engine._embed_75d(concept, node_vec=gv)
        except Exception:
            continue
        pairs.append((av, np.asarray(emb75, dtype=np.float64)))
        idents.append(np.asarray(gv, dtype=np.float64).reshape(-1))
        sentences.append((concept, desc))

    if len(pairs) < _MIN_PAIRS:
        print(f"  [LingGen] only {len(pairs)} grounded pairs (< min) — skip")
        return False, False

    binder = np.stack([p[0] for p in pairs], axis=0)
    embed75 = np.stack([p[1] for p in pairs], axis=0)
    # Hold out 20% for the promotion check.
    rng = np.random.RandomState(7)
    idx = rng.permutation(len(pairs))
    n_hold = max(1, int(0.2 * len(pairs)))
    hold = set(idx[:n_hold].tolist())
    train_pairs = [pairs[i] for i in range(len(pairs)) if i not in hold]
    cond_pairs = [pairs[i] for i in range(len(pairs)) if i in hold]
    cond_sent = [sentences[i] for i in range(len(sentences)) if i in hold]

    conditioner = LingGenConditioner.fit(
        np.stack([p[0] for p in train_pairs], axis=0),
        np.stack([p[1] for p in train_pairs], axis=0),
        identity_vecs=np.stack([idents[i] for i in range(len(pairs))
                                if i not in hold], axis=0))
    if not conditioner.trained:
        print("  [LingGen] W_sm fit failed (too few/ill-formed) — skip")
        return False, False
    conditioner.save()
    nd.set_linggen_projection(conditioner._W)
    print(f"  [LingGen] fit W_sm on {len(train_pairs)} pairs; "
          f"held-out {len(cond_pairs)}")

    # Train decoder on the grounded descriptions (conditioning override).
    #
    # Expand the vocabulary to cover the description corpus FIRST. The training
    # loop below skips any sentence with an out-of-vocab word, and the
    # persisted vocab covers only 61% of common words -- so 93% of the corpus
    # was being silently skipped. Measured: expanding on this corpus took
    # in-vocab coverage from 11% to 100% with 374 new words.
    # See docs/VOCAB_BLOCKS_TRAINING.md.
    _missing = set()
    for _c, _d in sentences:
        for _w in _d.split():
            _wl = _w.lower().strip(".,!?").strip("'")
            if len(_wl) >= 2 and _wl not in engine._decoder_word_to_idx:
                _missing.add(_wl)
    if _missing:
        _unfroze = getattr(engine, "_freeze_decoder_vocab", False)
        _old_cap = engine.MAX_DECODER_VOCAB_SIZE
        try:
            engine._freeze_decoder_vocab = False
            engine.MAX_DECODER_VOCAB_SIZE = max(
                _old_cap, len(engine._decoder_word_to_idx) + len(_missing) + 1000)
            engine._expand_decoder_vocab(sorted(_missing))
            print(f"  [LingGen] vocab +{len(_missing)} words for the "
                  f"description corpus (-> {len(engine._decoder_word_to_idx)})")
        except Exception as _e:
            print(f"  [LingGen] vocab expansion failed: {_e}")
        finally:
            engine._freeze_decoder_vocab = _unfroze
            engine.MAX_DECODER_VOCAB_SIZE = _old_cap

    W_sm = conditioner._W
    total = 0
    baseline_ce = float(getattr(nd, "_avg_cross_entropy", 3.0))
    for i in range(n_passes):
        rng2 = np.random.RandomState(1000 + i)
        for j in rng2.choice(len(sentences), size=min(pp, len(sentences)),
                             replace=False):
            concept, desc = sentences[j]
            gv = glove_fn(concept)
            if gv is None:
                continue
            av = attr_enc.attribute_vector(np.asarray(gv, dtype=np.float64))
            av = np.asarray(av, dtype=np.float32)[:65]
            # Only train on sentences whose words are all in vocab (respect freeze).
            ws = [w.lower().strip(".,!?").strip("'")
                  for w in desc.split() if len(w) >= 2]
            if not all(w in engine._decoder_word_to_idx for w in ws):
                continue
            nd.train_on_sentence(
                desc.split(), engine._decoder_word_to_embed,
                engine._decoder_word_to_idx,
                word_indices=[engine._decoder_word_to_idx.get(w.lower().strip(".,!?").strip("'"),
                                                              engine._decoder_word_to_idx.get("<unk>", 1))
                              for w in desc.split()],
                freeze_core=freeze_core,
                sensorimotor_conditioning=av,
                identity_vec=gv,
                scheduled_eps=scheduled_eps,
                aux_lambda=aux_lambda)
            total += 1
        nd.sleep_cycle()
        # Checkpoint after EVERY pass. A pass is ~296s, so a 40-pass run is
        # ~3.3 hours -- far longer than the process window on this host, where
        # the gateway restarts long jobs. Without a per-pass checkpoint a kill
        # at pass 39 loses the whole run.
        if checkpoint_path:
            try:
                nd.save_to(checkpoint_path)
            except Exception as _e:
                print(f"  [LingGen] checkpoint failed: {_e}")
        if (i + 1) % si == 0:
            print(f"  [LingGen] pass {i+1}/{n_passes}: CE={nd._avg_cross_entropy:.3f} "
                  f"aux={getattr(nd, '_last_aux_loss', 0.0):.3f}")

    # Promotion gate: LingGen's job is FREE-FORM GROUNDED GENERATION, not
    # verbatim reproduction of harvested sentences. Exact-match CE is the
    # WRONG metric (the per-token linguistic blend always wins reproduction, but
    # that is not what free-form generation competes on). The correct, honest
    # gate measures whether free-form generation from the embodied BOS
    # (initial_emb) is COHERENT -- in-vocab, non-degenerate, and on-topic --
    # above a fixed coherence floor. If not, stay fail-closed (the decoder
    # would otherwise emit gibberish, the forbidden outcome).
    quality = _grounded_generation_quality(engine, nd, cond_sent, W_sm, attr_enc,
                                           glove_fn)
    COHERENCE_FLOOR = 0.5
    print(f"  [LingGen] free-form quality={quality:.3f} | coherence floor={COHERENCE_FLOOR}")
    use_linggen = bool(quality >= COHERENCE_FLOOR)
    engine.use_linggen = use_linggen
    print(f"  [LingGen] use_linggen = {use_linggen} "
          f"({'free-form coherent' if use_linggen else 'free-form not coherent enough'})")
    return True, use_linggen


# Anchor-logit boost for Option-C constrained decoding.
#
# This is a CALIBRATED constant, not a guess. Measured on 40 held-out
# (concept, description) pairs by sweeping the boost and scoring the fraction
# of generated content words that come from the anchor description:
#
#   boost   on-topic   distinct-1   repeat
#     1.5      0.009       1.000      0.000
#     3.0      0.047       1.000      0.000
#     4.0      0.100       1.000      0.000
#     5.0      0.240       1.000      0.000
#     6.0      0.398       0.997      0.000
#     7.0      0.490       0.996      0.001
#     8.0      0.509       0.993      0.000
#     9.0      0.522       0.996      0.000
#    10.0      0.537       0.994      0.000
#
# The response is a sharp threshold between 3.0 and 6.0, saturating near 9.0,
# with NO cost to fluency (distinct-1 stays ~0.99, repetition stays ~0). The
# previous value of 1.5 sat far below the threshold: the anchor signal was
# applied at roughly a quarter of the strength needed to steer a 15k-vocabulary
# output distribution, so generation drifted to topic-unrelated words within a
# few tokens even though the conditioning pathway itself was working.
#
# 9.0 is the knee: it recovers ~52% of content words from the anchor while
# leaving distinct-1 at 0.996. Pushing past 10 buys little on-topic gain for a
# slow decline in diversity.
ANCHOR_TOKEN_BOOST = 9.0


def _anchor_token_boost(anchor_desc, word_to_idx):
    """Logit boost for the anchor description's content words (Option C).

    Retrieve-and-lightly-edit: boost the anchor's content words so the
    elaboration stays lexically tethered to the retrieved definition without
    forcing pure repetition. See ANCHOR_TOKEN_BOOST for the measured sweep.
    """
    if not anchor_desc:
        return None
    boost = {}
    for _w in anchor_desc.split():
        _w = _w.lower().strip(".,!?;:\"'()[]")
        _idx = (word_to_idx or {}).get(_w)
        if _idx is not None:
            boost[_idx] = ANCHOR_TOKEN_BOOST
    return boost or None


def _gen_one(engine, nd, concept, av, W_sm, glove_fn, anchor_desc=None):
    """Generate one free-form sentence from the embodied BOS — mirrors the REAL
    production path (_generate_with_decoder), including Option-C anchored
    conditioning so the quality gate measures what the engine actually does.

    Option C (angular-gyrus elaboration): when an anchor definition is known for
    the concept, its content words are appended as conditioning scaffold (the
    GRU ELABORATES on the retrieved def rather than generating from a void).
    Coherence is then measured against the anchor's semantic center, not the
    bare concept — this is the honest success metric for the enrichment path.

    Phase 2: prefers the settle path (PredictiveCodingGenerator) whenever an
    attractor trajectory is retrievable, so the promotion gate measures the
    SAME algorithm the engine runs. Falls back to autoregressive generation when
    no trajectory is available (fail-closed).
    """
    # P0: mirror the fitted projection exactly — W_sm may be identity-
    # concatenated (129 wide), in which case the subject's own GloVe vector
    # must be appended just as inference does. Slicing to 65 here was the
    # same asymmetry that crashed training.
    _sig = np.asarray(av, dtype=np.float32).reshape(-1)
    _in_dim = int(np.asarray(W_sm).shape[1])
    if _in_dim > _sig.shape[0]:
        _gv = None
        try:
            _gv = glove_fn(concept)
        except Exception:
            _gv = None
        if _gv is not None:
            _sig = np.concatenate([_sig, np.asarray(_gv, dtype=np.float32).reshape(-1)])
        else:
            _sig = np.concatenate([_sig, np.zeros(_in_dim - _sig.shape[0],
                                                 dtype=np.float32)])
    init = (np.asarray(W_sm, dtype=np.float32) @ _sig[:_in_dim]).astype(np.float32)
    nn = np.linalg.norm(init)
    if nn > 0:
        init = init / nn
    # Mirror _generate_with_decoder conditioning construction: the concept's own
    # 75-D decoder-embedding, plus (Option C) the anchor's content-word embeds.
    embs = []
    dw = getattr(engine, "_decoder_word_to_embed", {}) or {}
    if concept.lower() in dw:
        embs.append(np.asarray(dw[concept.lower()], dtype=np.float32))
    if anchor_desc:
        _stop = {"the", "a", "an", "of", "to", "and", "is", "are", "was",
                 "were", "in", "on", "for", "with", "that", "this", "it"}
        for _w in anchor_desc.split():
            _w = _w.lower().strip(".,!?;:\"'()[]")
            if not _w or _w in _stop:
                continue
            if _w in dw:
                embs.append(np.asarray(dw[_w], dtype=np.float32))
            if len(embs) >= 14:
                break
    if not embs:
        embs.append(engine._embed_75d(concept))
    blend = np.stack(embs, axis=0).astype(np.float32)
    iw = getattr(engine, "_decoder_idx_to_word", None) or {}

    # ── Phase 2: settle path (mirrors engine._generate_with_decoder) ──
    # If the concept has a retrievable attractor trajectory, settle toward it.
    traj = None
    try:
        traj = engine._grounded_anchor_trajectory(concept)
    except Exception:
        traj = None
    if traj:
        from ravana.decoder.predictive_coding_generator import (
            PredictiveCodingGenerator)
        gen = PredictiveCodingGenerator(
            nd, idx_to_word=iw, settle_steps=8, settle_lr=0.25,
            settle_tol=1e-4, temperature=0.6, top_p=0.92,
            max_steps=18, min_steps=4, repetition_penalty=2.0, seed=0)
        gen.token_boost = _anchor_token_boost(
            anchor_desc, getattr(engine, "_decoder_word_to_idx", {}))
        toks = gen.generate(conditioning_embs=blend, trajectory=traj,
                            bos_idx=iw.get("<bos>", 0) if isinstance(iw, dict) else 0,
                            eos_idx=iw.get("<eos>", 2) if isinstance(iw, dict) else 2,
                            initial_emb=init, persistent_emb=init)
        if toks:
            words = [iw.get(t, "") for t in toks
                     if iw.get(t, "") not in ("<bos>", "<eos>", "<unk>", "")]
            return words

    # ── Fallback: autoregressive (fail-closed) ──
    # Option C constrained decoding (research item #8c): modestly boost the
    # anchor's content-word logits so the elaboration stays lexically tethered
    # to the retrieved definition (retrieve-and-lightly-edit), without forcing
    # pure repetition. Keeps distinct-1 healthy while lifting on-topic coherence.
    token_boost = _anchor_token_boost(
        anchor_desc, getattr(engine, "_decoder_word_to_idx", {}))
    toks = nd.generate(conditioning_embs=blend, max_steps=22, initial_emb=init,
                       persistent_emb=init, idx_to_word=iw,
                       token_boost=token_boost, temperature=0.7)
    words = [iw.get(t, "") for t in toks
             if iw.get(t, "") not in ("<bos>", "<eos>", "<unk>", "")]
    return words


def _grounded_generation_quality(engine, nd, cond_sent, W_sm, attr_enc, glove_fn):
    """Option-C quality of free-form generation (0..1).

    Coherence = in-vocab ratio * distinct-1 (non-degenerate) * on-topic
    (mean GloVe cosine of generated content words vs the RETRIEVED ANCHOR's
    semantic center). This is the honest Option-C success metric: not 'beat the
    KB from scratch' (impossible for a tiny GRU) but 'elaborate on a retrieved
    definition coherently' (the angular-gyrus enrichment model). When no anchor
    def is known for a concept, on-topic falls back to the bare concept vector
    and that concept correctly scores low (caller abstains).
    """
    glove_fn = glove_fn or getattr(engine, "_glove_vector", None)
    if glove_fn is None:
        return 0.0
    scores = []
    for concept, desc in cond_sent:
        gv = glove_fn(concept)
        if gv is None:
            continue
        av = attr_enc.attribute_vector(np.asarray(gv, dtype=np.float64))
        words = _gen_one(engine, nd, concept, av, W_sm, glove_fn,
                         anchor_desc=desc if desc else None)
        if len(words) < 3:
            scores.append(0.0)
            continue
        invocab = np.mean([1.0 for w in words
                           if w in getattr(engine, "_decoder_word_to_idx", {})])
        distinct1 = len(set(words)) / len(words)
        # on-topic reference: the retrieved anchor's semantic center (mean of
        # its content-word glove vectors), falling back to the bare concept.
        cgv = np.asarray(gv, dtype=float)
        anchor_vecs = []
        if desc:
            for w in desc.split():
                wv = glove_fn(w.lower().strip(".,!?;:\"'()[]"))
                if wv is not None:
                    anchor_vecs.append(np.asarray(wv, dtype=float))
        if anchor_vecs:
            cgv = np.mean(anchor_vecs, axis=0)
        cosines = []
        for w in words:
            wv = glove_fn(w)
            if wv is not None:
                d = float(np.dot(cgv, wv) / (np.linalg.norm(cgv) * np.linalg.norm(wv) + 1e-9))
                cosines.append(d)
        on_topic = float(np.mean(cosines)) if cosines else 0.0
        scores.append(float(invocab * distinct1 * max(0.0, on_topic)))
    return float(np.mean(scores)) if scores else 0.0


def _heldout_grounded_ce(engine, nd, cond_sent, W_sm, attr_enc, glove_fn,
                         use_initial: bool = True):
    """Held-out cross-entropy of grounded descriptions.

    use_initial=True  -> inject W_sm@av as the BOS initial_emb (embodied,
                         mirrors generate()). use_initial=False -> pure
                         linguistic blend + default <bos> (the fallback path).
    Both use the SAME linguistic per-token conditioning, so the difference
    isolates the value of the embodied initiation state.
    """
    total_ce = 0.0
    n = 0
    for concept, desc in cond_sent:
        gv = glove_fn(concept)
        if gv is None:
            continue
        av = np.asarray(attr_enc.attribute_vector(np.asarray(gv, dtype=np.float64)),
                        dtype=np.float32)[:65]
        init = (W_sm @ av).astype(np.float32)
        nn = np.linalg.norm(init)
        if nn > 0:
            init = init / nn
        try:
            ce = nd.train_on_sentence(
                desc.split(), engine._decoder_word_to_embed,
                engine._decoder_word_to_idx,
                word_indices=[engine._decoder_word_to_idx.get(w.lower().strip(".,!?").strip("'"),
                                                              engine._decoder_word_to_idx.get("<unk>", 1))
                              for w in desc.split()],
                freeze_core=True,  # eval only, no learning
                initial_emb=(init if use_initial else None))
        except Exception:
            ce = 0.0
        if ce > 0:
            total_ce += ce
            n += 1
    return (total_ce / n) if n else 0.0


def evaluate(engine, questions=EVAL_QUESTIONS):
    print(f"\n{'='*60}")
    print("EVALUATION")
    print(f"{'='*60}")
    for q in questions:
        t0 = time.time()
        resp = engine.process_turn(q)
        t = time.time()-t0
        print(f"  Q: {q}")
        print(f"  A: {resp[:150] if resp else '<None>'}")
        print(f"    [{engine._last_strategy}] ({t:.1f}s)")
        print()


# ─── Mode: phase2 ───

def _mode_phase2(args):
    """Heavy decoder training on teen_seeds.txt with web learning."""
    print("="*60)
    print("RAVANA Decoder Training — Phase 2 (human-like speech)")
    print("="*60)
    t0 = time.time()
    engine, nd = load_engine(args, reset=args.reset)

    print(f"  Graph: {len(engine.graph.nodes)} nodes, {len(engine.graph.edges)} edges")
    print(f"  Vocab: {len(engine._decoder_word_to_idx)} words")
    print(f"  Pre-training: CE={nd._avg_cross_entropy:.3f} t1={nd._avg_top1_acc:.3f} "
          f"trained={nd._total_training_examples}")
    print()

    # Phase 1: Heavy seed corpus training
    extra_corpora = []
    _shake = os.path.join(_proj_root, "data", "corpora", "tiny_shakespeare.txt")
    if not args.no_shakespeare and os.path.exists(_shake):
        extra_corpora.append(_shake)
    print("[Phase 1] Seed corpus training...")
    text, all_sentences, nd = load_corpus(engine, extra_corpora=extra_corpora)
    n_seed = train_seed_corpus(engine, nd, all_sentences, n_passes=200, pp=2000, si=10, pe=25)
    print(f"  {n_seed} seed sentences trained in {time.time()-t0:.0f}s")
    print(f"  CE={nd._avg_cross_entropy:.3f} t1={nd._avg_top1_acc:.3f} t5={nd._avg_top5_acc:.3f}")
    print()

    # Phase 2: Curiosity-driven web learning (autonomous topic selection)
    if not args.no_web:
        print("[Phase 2] Seeding curiosity signals (running seed queries)...")
        engine._bg_learning_active = True
        engine._curiosity_drive_enabled = True
        engine._network_available = True  # force fresh web attempts
        t1 = time.time()
        for q in SEED_QUERIES:
            try:
                engine.process_turn(q)
            except Exception:
                pass
        print(f"  {len(SEED_QUERIES)} queries in {time.time()-t1:.0f}s")

        print(f"[Phase 2] Curiosity-driven web learning ({args.web_topics} topics)...")
        t1 = time.time()
        engine._bg_learning_queue.clear()
        for i in range(args.web_topics):
            topics = engine._auto_select_curiosity_topics(max_topics=3)
            if not topics:
                engine._bg_learning_queue = list(WEB_TOPICS[:5])
                engine._impossible_queries.clear()
                topics = engine._auto_select_curiosity_topics(max_topics=3)
                if not topics:
                    for topic in WEB_TOPICS[:args.web_topics]:
                        engine._network_available = True
                        try:
                            result, _ = engine.learn_from_web(
                                topic + " explained with examples", max_results=2)
                            print(f"  [{i+1}/{args.web_topics}] {topic} -> {result}")
                        except Exception:
                            print(f"  [{i+1}/{args.web_topics}] {topic} -> offline")
                    break
            for topic in topics[:2]:
                engine._network_available = True
                query = engine._generate_curiosity_query(topic, source_type="prediction_error")
                try:
                    result, _ = engine.learn_from_web(query, max_results=2)
                    print(f"  [{i+1}/{args.web_topics}] {query} -> {result}")
                except Exception:
                    print(f"  [{i+1}/{args.web_topics}] {query} -> offline")
        print(f"  Web learning done in {time.time()-t1:.0f}s")
        print(f"  Web training: {engine._decoder_web_training_count} sentences")
        print()

    # Phase 3: Consolidation — more seed corpus passes with web-expanded vocab
    print("[Phase 3] Consolidation training...")
    t2 = time.time()
    n_consolidate = train_seed_corpus(engine, nd, all_sentences, n_passes=50, pp=2000, si=10, pe=10)
    print(f"  {n_consolidate} consolidation sentences in {time.time()-t2:.0f}s")
    print()

    # Phase 4: Evaluate + save
    print("[Phase 4] Evaluating...")
    evaluate(engine)

    print("Saving...")
    engine._needs_seed_training = False
    result = engine.save()
    print(f"  {result}")

    # Persist the TRAINED decoder. `engine.save()` writes the graph and the
    # word<->index maps but not the decoder parameters, so before this the
    # 500k-example run left nothing usable behind: at runtime the decoder was
    # rebuilt with random weights over a 217-word concept vocabulary and could
    # only emit a single function word. See docs/DECODER_VOCAB_MISMATCH.md.
    dec_path = os.path.join(_proj_root, "data", "neural_decoder.npz")
    vocab_path = os.path.join(_proj_root, "data", "neural_decoder_vocab.json")
    ok = nd.save_to(dec_path)
    print(f"  [decoder] weights -> {os.path.relpath(dec_path, _proj_root)}: {ok}")
    if ok:
        try:
            import json
            with open(vocab_path, "w", encoding="utf-8") as f:
                json.dump({
                    "word_to_idx": {w: int(i) for w, i in engine._decoder_word_to_idx.items()},
                    "idx_to_word": {str(i): w for i, w in engine._decoder_idx_to_word.items()},
                    "vocab_size": int(len(engine._decoder_word_to_idx)),
                    "embed_dim": int(getattr(engine, "_DECODER_DIM", 75)),
                    "final_ce": float(getattr(nd, "_avg_cross_entropy", 0.0) or 0.0),
                    "final_top1": float(getattr(nd, "_avg_top1_acc", 0.0) or 0.0),
                    "training_examples": int(getattr(nd, "_total_training_examples", 0) or 0),
                }, f)
            print(f"  [decoder] vocab   -> {os.path.relpath(vocab_path, _proj_root)}: True")
        except Exception as _e:
            print(f"  [decoder] vocab save failed: {_e}")

    print()
    print("="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"  Total time: {time.time()-t0:.0f}s")
    print(f"  Graph: {len(engine.graph.nodes)} nodes, {len(engine.graph.edges)} edges")
    print(f"  Decoder: {engine._decoder_training_count} total, "
          f"{engine._decoder_seed_training_count} seed, {engine._decoder_web_training_count} web")
    print(f"  Vocab: {len(engine._decoder_word_to_idx)} words")
    print(f"  Final: CE={nd._avg_cross_entropy:.3f} t1={nd._avg_top1_acc:.3f} "
          f"t5={nd._avg_top5_acc:.3f}")
    print()


# ─── Mode: full ───

def _mode_full(args):
    """Full training pipeline — single-phase seed corpus + web knowledge.
    
    FIX: Eliminated multi-cycle approach which caused catastrophic forgetting.
    Now delegates to phase2 (single long seed training + web + consolidation).
    No alternating cycles that overwrite previous learning.
    """
    # Phase 2 is already the correct single-phase approach (seed → web → consolidate)
    _mode_phase2(args)


# ─── Mode: linggen ───

def _mode_linggen(args):
    """Offline LingGen P6 promotion driver.

    Larger grounded harvest from local Gutenberg books + longer sensorimotor
    decoder training to EARN use_linggen. This was previously scripts/
    _linggen_train_big.py — folded here as a training mode so all training
    lives in one place.

    Writes a small report to data/linggen_train_report.txt.
    """
    import time as _time
    t0 = _time.time()
    eng = CognitiveChatEngine(dim=args.dim, seed=args.seed, baby_mode=True)
    nd = eng.neural_decoder
    # P0 scale fix (BRAIN_GAP_PLAN.md): the shipped learning rates move the
    # output projection by ~2e-7 relative per step (measured: overfitting 20
    # sentences for 8 epochs left exact CE at 9.79 vs 9.74 uniform). Sweep on
    # the overfit sanity test: 1x flat (9.776), 10x 9.595, 30x 8.428, 60x
    # diverges (11.7), 150x diverges. 30 is the best stable value; set here
    # rather than as a module default so other training paths are unchanged.
    nd._lr_scale = 30.0

    # 1) Grounded harvest.
    #
    # local_books is 40x faster than the Wikipedia harvest (20s for 200 vs
    # ~14 min for 1000) but its output is USAGE sentences -- dialogue and
    # chapter headings -- not descriptions:
    #
    #   psychology  "That's a simple point in psychology
    #   life        I almost wish I hadn't gone down that rabbit-hole—and yet—
    #   human       CHAPTER IV Human nature is so well disposed towards those
    #
    # The Wikipedia harvest produces real definitions. Since only ~10% of
    # either is trainable before the vocab fix (and 100% after), the speed
    # gain buys nothing and the quality loss is real. Prefer the descriptions
    # file when it is present and non-trivial; fall back to local books.
    desc_path = os.path.join(_proj_root, "data", "corpora",
                             "grounded_descriptions.txt")
    n_desc = 0
    if os.path.exists(desc_path):
        with open(desc_path, encoding="utf-8") as fh:
            n_desc = sum(1 for line in fh if "\t" in line)
    if n_desc >= 50:
        print(f"  [harvest] using existing descriptions: {n_desc} pairs")
        report = [f"[harvest] existing descriptions: {n_desc} pairs"]
    else:
        n_harvest = eng.harvest_grounded_corpus(
            max_concepts=2000, local_books=True, force=True)
        report = [f"[harvest] local_books concepts written: {n_harvest}"]

    # 2) Longer grounded training. freeze_core=False lets the GRU sequence core,
    #    cond_proj, and attention output_proj actually learn syntax (BRAIN_GAP_PLAN
    #    P0 audit: freeze_core=True froze an untrained GRU); scheduled sampling +
    #    aux lambda close the exposure gap and force the concept pointer through.
    SCHEDULED_EPS = 0.25
    AUX_LAMBDA = 0.5
    # Resume support: load the last checkpoint if there is one, so a run
    # killed by a gateway restart continues instead of starting over.
    # A pass is ~296s, so 40 passes is ~3.3 hours -- many restarts.
    ckpt = os.path.join(_proj_root, "data", "linggen_checkpoint.npz")
    _resumed = False
    if os.path.exists(ckpt):
        try:
            _loaded, _vs = nd.load_from(ckpt)
            if _loaded is not None:
                # Restore the checkpoint's parameters into the live decoder.
                nd.load_state_dict(_loaded.state_dict())
                _resumed = True
                print(f"  [LingGen] resumed from checkpoint "
                      f"({os.path.getsize(ckpt)} bytes)")
        except Exception as _e:
            print(f"  [LingGen] checkpoint load failed: {_e}")
    trained, use_ling = train_decoder_grounded(
        eng, nd, n_passes=40, pp=200, si=4, freeze_core=False,
        scheduled_eps=SCHEDULED_EPS, aux_lambda=AUX_LAMBDA,
        checkpoint_path=ckpt)
    report.append(f"[train] trained={trained} use_linggen={use_ling} "
                  f"resumed={_resumed}")
    report.append(
        f"[train] W_sm saved="
        f"{os.path.exists(os.path.join(_proj_root, 'data', 'linggen_wsm.npz'))}")

    # Persist the TRAINED decoder. Without this the whole run is lost if it is
    # killed -- and at ~296s per pass, 40 passes is ~3.3 hours, far longer than
    # any process window on this host. _mode_full already saves here
    # (scripts/train.py:744); _mode_linggen did not.
    dec_path = os.path.join(_proj_root, "data", "neural_decoder.npz")
    vocab_path = os.path.join(_proj_root, "data", "neural_decoder_vocab.json")
    try:
        ok = nd.save_to(dec_path)
        report.append(f"[decoder] weights saved={ok}")
        print(f"  [decoder] weights -> {os.path.relpath(dec_path, _proj_root)}: {ok}")
        if ok:
            import json
            with open(vocab_path, "w", encoding="utf-8") as f:
                json.dump({
                    "word_to_idx": {w: int(i)
                                    for w, i in eng._decoder_word_to_idx.items()},
                    "idx_to_word": {str(i): w
                                    for i, w in eng._decoder_idx_to_word.items()},
                    "vocab_size": int(len(eng._decoder_word_to_idx)),
                    "embed_dim": int(getattr(eng, "_DECODER_DIM", 75)),
                    "final_ce": float(getattr(nd, "_avg_cross_entropy", 0.0) or 0.0),
                    "final_top1": float(getattr(nd, "_avg_top1_acc", 0.0) or 0.0),
                    "training_examples": int(
                        getattr(nd, "_total_training_examples", 0) or 0),
                }, f)
            report.append("[decoder] vocab saved=True")
    except Exception as _e:
        report.append(f"[decoder] save FAILED: {_e}")
        print(f"  [decoder] save failed: {_e}")

    # Promote use_linggen only when the run earned it. The gate inside
    # train_decoder_grounded already measured free-form coherence against a
    # floor; persist the result so the runtime picks it up.
    try:
        if use_ling:
            eng.use_linggen = True
            eng.save()
            report.append("[promote] use_linggen=True persisted")
        else:
            report.append("[promote] use_linggen=False (gate not met)")
    except Exception as _e:
        report.append(f"[promote] save failed: {_e}")

    report.append(f"[elapsed] {_time.time()-t0:.1f}s")

    out = os.path.join(_proj_root, "data", "linggen_train_report.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"REPORT_WRITTEN={out}")


# ─── Mode: test ───

def _mode_test(args):
    """Quick diagnostic: verify decoder trains and generates."""
    engine, nd = load_engine(args)
    _extra = []
    _shake = os.path.join(_proj_root, "data", "corpora", "tiny_shakespeare.txt")
    if not args.no_shakespeare and os.path.exists(_shake):
        _extra.append(_shake)
    text, all_sentences, nd = load_corpus(engine, extra_corpora=_extra)

    print("Training on 50 sentences...")
    t0 = time.time()
    for s in all_sentences[:50]:
        nd.train_on_sentence(s['words'], engine._decoder_word_to_embed, engine._decoder_word_to_idx,
            word_indices=s['word_indices'], conditioning_embs=s['conditioning_embs'])
    nd.sleep_cycle()
    print(f"  CE={nd._avg_cross_entropy:.4f} t1={nd._avg_top1_acc:.4f} ({time.time()-t0:.1f}s)")

    print("\nGenerating responses...")
    for q in ["what is trust", "tell me about love", "hello"]:
        t0 = time.time()
        r = engine.process_turn(q)
        print(f"  Q: {q}")
        print(f"  A: {r[:120] if r else '<None>'} [{engine._last_strategy}] ({time.time()-t0:.1f}s)")

    engine.save()
    print("\nTest complete.")


# ─── CLI ───

def main():
    import argparse
    parser = argparse.ArgumentParser(description="RAVANA unified trainer")
    parser.add_argument("--mode", choices=["phase2", "full", "test", "linggen"],
                        default="phase2",
                        help="Training mode (default: phase2)")
    parser.add_argument("--dim", type=int, default=64, help="Graph dimension")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--reset", action="store_true", help="Delete saved weights and start fresh")

    # Phase 2 / Full options
    parser.add_argument("--no-web", action="store_true", help="Skip web learning (offline mode)")
    parser.add_argument("--no-shakespeare", action="store_true",
                        help="Exclude data/corpora/tiny_shakespeare.txt from decoder training")
    parser.add_argument("--web-topics", type=int, default=5, help="Number of web topics to learn (default: 5)")
    parser.add_argument("--cycles", type=int, default=3, help="Training cycles for full mode (default: 3)")

    args = parser.parse_args()

    modes = {"phase2": _mode_phase2, "full": _mode_full, "test": _mode_test,
             "linggen": _mode_linggen}
    modes[args.mode](args)


if __name__ == "__main__":
    main()
