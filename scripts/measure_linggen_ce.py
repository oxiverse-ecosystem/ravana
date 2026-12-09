"""Measure decoder-CE vs template-CE on a fixed probe set (LingGen P6 gate).

Usage:
  RAVANA_OFFLINE=1 .venv-real/Scripts/python.exe scripts/measure_linggen_ce.py

TWO comparisons are reported, and they answer different questions.

1. SELF-SCORED CE (`decoder_ce`, `template_ce`). Each path's surface forms are
   scored by the SAME decoder (`NeuralDecoder.score_sequence`, a read-only
   teacher-forced sampled-softmax NLL). This is NOT a valid comparison and is
   reported only for transparency: a model always scores its own samples
   higher, so `decoder_ce` measures how well the decoder predicts the decoder
   and `template_ce` how well it predicts the template. Whichever path the
   decoder happens to agree with wins, for reasons that have nothing to do with
   reply quality.

2. SHARED-REFERENCE CE (`decoder_ref_ce`, `template_ref_ce`). Both paths are
   scored against the SAME token sequence -- the query's own content words,
   which is what a reply is supposed to be about. The target is fixed by the
   query alone, so neither path can improve its score by choosing different
   wording. This answers the question that actually matters: which reply stays
   closer to what was asked.

Promotion requires the decoder to win on the shared reference AND on the
path-independent coherence check. Writes docs/LINGGEN_CE_COMPARISON.md.
"""
import os, sys, json, re, math, time
os.environ.setdefault("RAVANA_OFFLINE", "1")
PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (PROJ, os.path.join(PROJ, "ravana", "src"),
          os.path.join(PROJ, "ravana_ml", "src"),
          os.path.join(PROJ, "ravana-v2", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ravana.chat.engine import CognitiveChatEngine

PROBES = [
    "what is gravity?",
    "how do you process the world?",
    "tell me about love",
    "what is your name?",
    "describe the ocean",
    "what makes you happy?",
    "explain time",
    "what is memory?",
    "how do you learn?",
    "what is identity?",
]

# Queries that BYPASS generation entirely. `_consult_internal_knowledge`
# (engine.py) answers a plain "what is X" definition from the KB and returns
# before the response generator ever runs, so both paths produce the identical
# string and the comparison carries no information about the decoder. The
# promotion probe must measure the decoder where the decoder actually runs.
GENERATION_PROBES = [
    "tell me about love",
    "how do you process the world?",
    "what makes you happy?",
    "how do you learn?",
    "what is identity?",
    "describe the ocean",
]


def _to_ids(eng, text):
    """Map a surface form onto decoder token ids, OOV -> <unk>."""
    w2i = getattr(eng, "_decoder_word_to_idx", None) or {}
    if not w2i:
        return []
    unk = w2i.get("<unk>", 1)
    return [w2i.get(w, unk) for w in re.findall(r"[a-z']+", (text or "").lower())]


def _reference_ids(eng, query):
    """Token ids for the query's CONTENT words -- the shared scoring target.

    A reply is supposed to be about the query's subject. Scoring both paths
    against the same token sequence makes the comparison path-independent:
    neither path can improve its score by choosing different wording, because
    the target is fixed by the query alone.

    The query's own content words are often only one or two tokens ("tell me
    about love" -> ["love"]), which is too thin to discriminate. So the
    reference is EXPANDED with the engine's own topic associations for those
    words -- the same neighbourhood the reply generator itself consults. That
    keeps the target fixed by the query (it is derived from the query alone,
    before either path runs) while giving the NLL enough tokens to be
    informative.

    Returns at most 12 ids.
    """
    stop = {"what", "is", "are", "the", "a", "an", "of", "to", "and", "do",
            "you", "your", "me", "my", "i", "how", "why", "when", "where",
            "tell", "about", "describe", "explain", "can", "could", "please",
            "would", "in", "on", "for", "with", "that", "this", "it", "be"}
    w2i = getattr(eng, "_decoder_word_to_idx", {}) or {}
    seeds = [w for w in re.findall(r"[a-z']+", (query or "").lower())
             if w not in stop and w in w2i]
    if not seeds:
        return []

    ids = [w2i[w] for w in seeds]
    # Expand with the graph's own neighbourhood of the seed words, so the
    # reference covers the topic rather than a single token. This is the same
    # neighbourhood the reply generator consults, and it is derived from the
    # query alone -- before either path runs -- so the target stays fixed.
    try:
        g = getattr(eng, "graph", None)
        for w in seeds[:3]:
            if g is None:
                break
            node = None
            for cand in g.nodes.values():
                if str(getattr(cand, "label", "")).lower() == w:
                    node = cand
                    break
            if node is None:
                continue
            nid = node.id
            # _outgoing maps src -> list of (target_id, edge) PAIRS, not bare
            # ids; iterating it as ids silently produced an empty reference.
            nbrs = list(getattr(g, "_outgoing", {}).get(nid, []) or [])
            for entry in nbrs[:4]:
                tgt = entry[0] if isinstance(entry, (tuple, list)) else entry
                lab = ""
                tn = g.nodes.get(tgt)
                if tn is not None:
                    lab = str(getattr(tn, "label", "")).lower().strip()
                idx = w2i.get(lab) if lab else None
                if idx is not None and idx not in ids:
                    ids.append(idx)
                if len(ids) >= 12:
                    break
            if len(ids) >= 12:
                break
    except Exception:
        pass
    return ids[:12]


def _cond_for(eng, dec, reply_ids):
    """Conditioning embedding for a reply: the mean of its token embeddings.

    `score_sequence` conditions on an embedding, so to ask "how probable is the
    reference under the reply this path produced", the natural conditioning is
    that reply's own representation. Mean-pooling the token embeddings is the
    same reduction the decoder's attention head reads, so the conditioning
    space matches what generation used.
    """
    if not reply_ids:
        return None
    # The token embedding table is `word_embedding` (there is no `.embedding`);
    # reading the wrong attribute silently returned None and made every
    # conditioning fall back to zeros -- which is why both paths scored
    # identically.
    emb = getattr(dec, "word_embedding", None)
    if emb is None:
        return None
    try:
        import numpy as np
        vecs = []
        for idx in reply_ids[:24]:
            v = emb.embed_batch_raw(np.array([idx], dtype=np.intp))
            vecs.append(np.asarray(v, dtype=np.float32).reshape(-1))
        if not vecs:
            return None
        return np.mean(np.stack(vecs, axis=0), axis=0, keepdims=True)
    except Exception:
        return None


def _strategy_of(eng, reply):
    """Which generation strategy produced this reply, per the engine's own record.

    `process_turn` returns (text, strategy); the probe discards the strategy and
    keeps only the text, which is why a template fallback and a decoder reply
    were indistinguishable in the report. Read the engine's last-strategy
    attribute rather than re-deriving it from the text.
    """
    if not reply:
        return None
    for attr in ("_last_strategy", "last_strategy", "_last_response_strategy"):
        v = getattr(eng, attr, None)
        if isinstance(v, str) and v:
            return v
    return None


def _force_decoder_reply(eng, query):
    """Run the decoder path DIRECTLY, bypassing the upstream generation paths.

    `_generate_with_situation_model` sits at response_gen.py:6909, behind the
    decomposition, definition, reflective and metacognitive paths (6719-6896).
    Those return first for most queries, so flipping `use_linggen` and calling
    `process_turn` never reaches the decoder -- which is why the old gate
    compared the template path against itself.

    This calls the decoder path on a context built from the query, so the
    measurement observes the decoder rather than the fallback distribution.
    Returns (text, strategy) or None.
    """
    try:
        ctx = eng._build_response_context(query) if hasattr(
            eng, "_build_response_context") else None
    except Exception:
        ctx = None
    if ctx is None:
        # MEASURED DEFECT (2026-12-09): there is NO `_build_response_context`
        # anywhere in the engine (grep: zero defs). This branch always
        # returned None, so the harness's forcing path was dead and the
        # decoder was dropped from every probe where the flag changed
        # nothing. Build the context from the engine's own primitives
        # instead, exactly as engine.py:12226 does at the turn boundary.
        try:
            from ravana.chat.models import CognitiveResponseContext
            _subj = ""
            try:
                _g = eng._ground_query(query)
                _subj = (_g[0] if _g else "") or ""
            except Exception:
                _subj = ""
            _svec = (_sm.get_blended_vector()
                     if (_sm := getattr(eng, "situation_model", None)) is not None
                     else None)
            _snarr = (_sm.get_narrative_suggestions()
                      if _sm is not None and hasattr(_sm, "get_narrative_suggestions")
                      else {})
            ctx = CognitiveResponseContext(
                subject=_subj, relation="", object="", raw_input=query,
                cleaned_input=query, associated_concepts=[],
                situation_vector=_svec, situation_narrative=_snarr,
            )
        except Exception:
            return None
    # Patch the ENGINE INSTANCE. `dir(eng)` also yields class objects, and the
    # first one carrying this method is the class -- calling that gives an
    # unbound function with no decoder and no situation model, so it can only
    # return None. Prefer the engine itself.
    owner = eng if hasattr(eng, "_generate_with_situation_model") else None
    if owner is None:
        for name in dir(eng):
            o = getattr(eng, name, None)
            if o is None or type(o).__name__ == "type":
                continue
            if hasattr(o, "_generate_with_situation_model"):
                owner = o
                break
    if owner is None:
        return None
    try:
        return owner._generate_with_situation_model(ctx)
    except Exception:
        return None


def _coherence(eng, query, reply):
    """Path-independent quality: topical coherence with the query subject,
    penalised when the learned salad classifier calls the reply degenerate."""
    if not reply:
        return 0.0
    try:
        g = eng._ground_query(query)
        subj = (g[0] if g else "") or ""
    except Exception:
        subj = ""
    score = 0.0
    try:
        if subj and hasattr(eng, "_snippet_topic_max_coherence"):
            score = float(eng._snippet_topic_max_coherence(subj, reply))
    except Exception:
        score = 0.0
    try:
        from ravana.chat.salad_classifier import is_salad_learned
        if is_salad_learned(reply, subj) is True:
            score *= 0.25
    except Exception:
        pass
    return score


def _load_probes(probes_file, max_probes):
    """Probe list for this run.

    Default is the 10 hand-written PROBES. A bigger pool must come from a file
    that already exists in the repo: authoring extra probes for a promotion
    decision would let the author pick the population that flatters a path.
    Accepts .jsonl with an "input" or "query" field, one object per line.
    """
    if not probes_file:
        return list(PROBES)
    import json as _json
    out = []
    with open(probes_file, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = _json.loads(line)
            except Exception:
                continue
            q = obj.get("input") or obj.get("query") or obj.get("prompt")
            if isinstance(q, str) and q.strip():
                out.append(q.strip())
    # Dedupe BEFORE the stride cap. Corpus files repeat a query once per claim,
    # and counting the same query twice would narrow the bootstrap interval
    # without adding information.
    seen, uniq = set(), []
    for q in out:
        k = q.lower()
        if k not in seen:
            seen.add(k)
            uniq.append(q)
    out = uniq
    if max_probes and len(out) > max_probes:
        # Deterministic stride, not a random sample: same file must give the
        # same probe set on every run.
        stride = max(1, len(out) // max_probes)
        out = out[::stride][:max_probes]
    return out


def _bootstrap_ci(deltas, n_boot=2000, alpha=0.05):
    """Percentile bootstrap CI for the mean of paired differences.

    Reported instead of a bare mean because N=10 could not separate 3.37 from
    3.29; an interval makes 'undetermined' sayable.
    """
    import random as _random
    vals = [d for d in deltas if d is not None]
    if len(vals) < 3:
        return None
    rnd = _random.Random(42)
    means = []
    for _ in range(n_boot):
        means.append(sum(vals[rnd.randrange(len(vals))] for _ in vals) / len(vals))
    means.sort()
    lo = means[int((alpha / 2) * len(means))]
    hi = means[int((1 - alpha / 2) * len(means)) - 1]
    return {"mean": round(sum(vals) / len(vals), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "excludes_zero": bool(lo > 0 or hi < 0),
            "n": len(vals)}


def main():
    import argparse
    ap = argparse.ArgumentParser(description="LingGen CE promotion probe")
    ap.add_argument("--probes-file", default=None,
                    help="jsonl with an 'input'/'query' field; defaults to the "
                         "10 built-in PROBES")
    ap.add_argument("--max-probes", type=int, default=0,
                    help="cap the pool (deterministic stride)")
    ap.add_argument("--bootstrap", type=int, default=2000,
                    help="bootstrap resamples for the CI (0 disables)")
    ap.add_argument("--tag", default=None,
                    help="isolation tag; becomes part of the user store name. "
                         "Defaults to a UTC timestamp. Never reuse a tag if you "
                         "want independent measurements.")
    args = ap.parse_args()
    probes = _load_probes(args.probes_file, args.max_probes)
    print(f"  [probe] probe set: {len(probes)} queries"
          + (f" from {args.probes_file}" if args.probes_file else " (built-in)"))
    if not probes:
        print(json.dumps({"error": "no probes"}, indent=2))
        return

    # ISOLATION: a unique suffix per run. `user_suffix` names a PERSISTED store,
    # and this probe used to reuse "linggenprobe" for every run while calling
    # eng.save() at the end — so each run inherited the previous run's learning
    # (docs/investigations/MEASUREMENT_HYGIENE_LEARNING_STATE.md). A fresh suffix
    # per run means every measurement starts from the same seed graph.
    _tag = args.tag or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    _suffix = "linggenprobe_" + re.sub(r"[^A-Za-z0-9_]+", "_", _tag)
    print(f"  [probe] isolated user store: {_suffix}", flush=True)
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=_suffix)
    dec = eng.neural_decoder
    if dec is None:
        print(json.dumps({"error": "no neural decoder"}, indent=2))
        return

    # Attach a previously-fit conditioner. Without this the probe scores an
    # UNCONDITIONED decoder, which is why decoder_ce was byte-identical before
    # and after conditioner training (3.8014 both times).
    restored = eng._restore_linggen_conditioner()
    print(f"  [probe] linggen conditioner restored: {restored}")
    print(f"  [probe] decoder _linggen_W_sm: "
          f"{getattr(dec, '_linggen_W_sm', None) is not None}")

    # Attach the TRAINED decoder. Startup does this, but the probe's engine is
    # built with baby_mode and the restore is not guaranteed to have run --
    # without it the probe silently scores the UNTRAINED decoder, which is why
    # decoder_training_examples read 1.3M (a stale in-memory value) instead of
    # the 18.87M the trained artifact reports.
    dec_restored = eng._restore_trained_decoder()
    print(f"  [probe] trained decoder restored: {dec_restored}")
    print(f"  [probe] decoder training examples: "
          f"{int(getattr(eng.neural_decoder, '_total_training_examples', 0) or 0)}")
    dec = eng.neural_decoder

    # Warm up (both paths) so cached state does not skew the first probe.
    # Capped at 5: warming every probe would double the run cost at large N.
    for q in probes[:5]:
        eng.process_turn(q)

    rows = []
    skipped_identical = 0
    # REACHABILITY: how often does the decoder path actually run on a real
    # query? If it is ~0, the promotion flag cannot change behaviour and the
    # whole comparison is moot. Measured by instrumenting the decoder entry
    # point, not by guessing from the replies.
    reach = {"calls": 0, "returned": 0}
    owner = None
    # Patch the ENGINE INSTANCE, not a class. `dir(eng)` yields class objects
    # too, and the first attribute carrying `_generate_with_situation_model` is
    # the class -- patching that installs an unbound function with no instance
    # state (no neural_decoder, no situation_model, no vocab), which can only
    # ever return None. Every reachability number produced before this fix was
    # measured on that dead path.
    #
    # The method lives on the engine itself, so patch it there.
    owner = eng if hasattr(eng, "_generate_with_situation_model") else None
    if owner is None:
        for _name in dir(eng):
            _o = getattr(eng, _name, None)
            if _o is None or type(_o).__name__ == "type":
                continue
            if hasattr(_o, "_generate_with_situation_model"):
                owner = _o
                break
    if owner is not None:
        _orig_sm = owner._generate_with_situation_model

        def _counting_sm(ctx, *a, **k):
            reach["calls"] += 1
            r = _orig_sm(ctx, *a, **k)
            if r is not None:
                reach["returned"] += 1
            return r
        owner._generate_with_situation_model = _counting_sm

    for q in probes:
        eng.use_linggen = False
        template_reply = eng.process_turn(q) or ""
        eng.use_linggen = True
        decoder_reply = eng.process_turn(q) or ""

        # If the flag did not change the reply, the decoder was unreachable for
        # this query. Fall back to invoking the decoder path directly so the
        # measurement still observes it -- and record that we had to.
        forced = False
        if template_reply.strip() and template_reply.strip() == decoder_reply.strip():
            skipped_identical += 1
            forced_reply = _force_decoder_reply(eng, q)
            if forced_reply:
                decoder_reply = forced_reply[0]
                forced = True
            else:
                continue

        t_ids, d_ids = _to_ids(eng, template_reply), _to_ids(eng, decoder_reply)
        # ── SHARED-REFERENCE CE ────────────────────────────────────────────
        # The old gate scored each path's NLL on ITS OWN surface forms. That
        # is not a comparison: `decoder_ce` measured how well the decoder
        # predicts the decoder, and `template_ce` how well it predicts the
        # template. A model always scores its own samples higher, so the
        # decoder was being penalised for not being the template.
        #
        # The honest version scores BOTH paths against the SAME reference: the
        # query's own content words. That is the target a reply is supposed to
        # be about, it is available for every probe, and it is path-independent
        # -- neither path can game it by choosing its own wording. Whichever
        # path stays closer to the query's content is the better reply.
        ref_ids = _reference_ids(eng, q)
        rows.append({
            "query": q,
            "template_reply": template_reply,
            "decoder_reply": decoder_reply,
            "decoder_ce": (dec.score_sequence(d_ids)
                           if d_ids else None),
            "template_ce": (dec.score_sequence(t_ids)
                            if t_ids else None),
            # Shared reference: lower is better, and both paths are measured
            # against the identical token sequence, each under its OWN
            # conditioning (the reply it actually produced).
            "decoder_ref_ce": (dec.score_sequence(
                ref_ids, conditioning_embs=_cond_for(eng, dec, d_ids))
                if (ref_ids and d_ids) else None),
            "template_ref_ce": (dec.score_sequence(
                ref_ids, conditioning_embs=_cond_for(eng, dec, t_ids))
                if (ref_ids and t_ids) else None),
            "decoder_coherence": _coherence(eng, q, decoder_reply),
            "template_coherence": _coherence(eng, q, template_reply),
            "decoder_forced": forced,
            # Which strategy actually produced each reply. Without this the
            # reachability numbers cannot be interpreted: a "decoder" reply that
            # came from a template fallback looks identical in the CE columns.
            "template_strategy": _strategy_of(eng, template_reply),
            "decoder_strategy": _strategy_of(eng, decoder_reply),
        })

    def _mean(vals):
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    decoder_ce = _mean([r["decoder_ce"] for r in rows])
    template_ce = _mean([r["template_ce"] for r in rows])
    # Shared-reference CE: the honest comparison. Both paths scored against the
    # SAME token sequence (the query's content words), so the number answers
    # "which reply is closer to what was asked", not "which reply is more like
    # itself".
    decoder_ref_ce = _mean([r["decoder_ref_ce"] for r in rows])
    template_ref_ce = _mean([r["template_ref_ce"] for r in rows])
    decoder_coh = round(sum(r["decoder_coherence"] for r in rows) / len(rows), 4)
    template_coh = round(sum(r["template_coherence"] for r in rows) / len(rows), 4)

    decoder_produced = sum(1 for r in rows
                           if r["decoder_reply"] and r["decoder_ce"] is not None)
    template_produced = sum(1 for r in rows
                            if r["template_reply"] and r["template_ce"] is not None)

    # A sampled-softmax model that has learned nothing sits at the uniform
    # baseline ln(K+1) for K negatives. Reporting it turns "both paths score
    # ~3.93, a near-tie" into the readable fact it is: the decoder has learned
    # nothing, so the CE comparison carries no evidence either way.
    uniform_ce = round(math.log(50 + 1), 4)

    ce_ok = (decoder_ce is not None and template_ce is not None
             and decoder_ce <= template_ce)
    coherence_ok = decoder_coh >= template_coh
    trained = int(getattr(dec, "_total_training_examples", 0) or 0)

    # The promotion decision now rests on the SHARED-REFERENCE comparison, not
    # on the self-scored one. Scoring each path on its own output is not a
    # comparison at all: a model always scores its own samples higher, so the
    # decoder was being penalised for not being the template. Requiring the
    # decoder to win on the shared reference AND on coherence is the honest
    # bar. The self-scored numbers are still reported for transparency.
    ref_ok = (decoder_ref_ce is not None and template_ref_ce is not None
              and decoder_ref_ce <= template_ref_ce)
    promote = bool(ref_ok and coherence_ok and trained > 0)

    result = {
        "N": len(probes),
        "N_scored": len(rows),
        "N_skipped_identical": skipped_identical,
        "method": ("per-path surface forms scored by the same decoder "
                   "(read-only sampled-softmax NLL); coherence is a "
                   "path-independent check"),
        "decoder_ce": decoder_ce,
        "template_ce": template_ce,
        "decoder_le_template": ce_ok,
        "decoder_ref_ce": decoder_ref_ce,
        "template_ref_ce": template_ref_ce,
        "decoder_le_template_shared_ref": ref_ok,
        "decoder_coherence": decoder_coh,
        "template_coherence": template_coh,
        "decoder_not_worse_coherence": coherence_ok,
        "decoder_training_examples": trained,
        "decoder_replies_produced": decoder_produced,
        "template_replies_produced": template_produced,
        "uniform_baseline_ce": uniform_ce,
        # Reachability: the fraction of real queries where the decoder path is
        # actually entered. If this is ~0 the promotion flag is inert no matter
        # what the CE numbers say.
        "decoder_path_calls": reach["calls"],
        "decoder_path_returned": reach["returned"],
        "decoder_reachability": (round(reach["returned"] / reach["calls"], 4)
                                 if reach["calls"] else None),
        "decoder_forced_count": sum(1 for r in rows if r.get("decoder_forced")),
        # Per-probe strategies, so the effect of graph growth on decoder
        # reachability is visible without re-deriving it.
        "per_probe": [
            {
                "query": r["query"],
                "template_strategy": r.get("template_strategy"),
                "decoder_strategy": r.get("decoder_strategy"),
                "decoder_forced": r.get("decoder_forced", False),
                "decoder_ref_ce": r.get("decoder_ref_ce"),
                "template_ref_ce": r.get("template_ref_ce"),
            }
            for r in rows
        ],
        # Paired differences with intervals. A mean alone could not separate
        # 3.3746 from 3.2885 at N=7; the interval is what makes "undetermined"
        # a state the report can express.
        "ref_ce_delta_ci": _bootstrap_ci(
            [r["decoder_ref_ce"] - r["template_ref_ce"]
             for r in rows
             if r.get("decoder_ref_ce") is not None
             and r.get("template_ref_ce") is not None], args.bootstrap),
        "coherence_delta_ci": _bootstrap_ci(
            [r["decoder_coherence"] - r["template_coherence"]
             for r in rows
             if r.get("decoder_coherence") is not None
             and r.get("template_coherence") is not None], args.bootstrap),
        "probes_file": args.probes_file,
        "promote_use_linggen": promote,
    }

    out = os.path.join(PROJ, "docs", "LINGGEN_CE_COMPARISON.md")
    with open(out, "w") as f:
        f.write("# LingGen CE comparison\n\n")
        f.write(f"N = {result['N']} (scored {result['N_scored']})\n\n")
        f.write(f"Method: {result['method']}\n\n")
        # The decision signals come FIRST. Writing the self-scored column as the
        # headline is what let a stale document justify keeping use_linggen off:
        # it showed decoder-CE 3.0897 > template 2.4257 (a metric this script
        # calls invalid) while the honest shared-reference numbers were absent.
        f.write("## Decision signals (these decide the flag)\n\n")
        f.write(f"decoder shared-reference CE = {decoder_ref_ce}\n\n")
        f.write(f"template shared-reference CE = {template_ref_ce}\n\n")
        f.write(f"decoder shared-ref CE <= template: {ref_ok}\n\n")
        f.write(f"decoder coherence = {decoder_coh}\n\n")
        f.write(f"template coherence = {template_coh}\n\n")
        f.write(f"decoder not worse on coherence: {coherence_ok}\n\n")
        f.write("### Paired differences with 95% intervals\n\n")
        f.write("CE delta is decoder minus template: POSITIVE means the decoder "
                "is worse. Coherence delta: NEGATIVE means the decoder is worse.\n\n")
        for _name, _ci in (
                ("shared-ref CE delta (decoder - template)",
                 result.get("ref_ce_delta_ci")),
                ("coherence delta (decoder - template)",
                 result.get("coherence_delta_ci"))):
            if _ci:
                f.write(f"{_name}: mean {_ci['mean']}, 95% CI {_ci['ci95']}, "
                        f"excludes zero: {_ci['excludes_zero']} "
                        f"(n={_ci['n']})\n\n")
            else:
                f.write(f"{_name}: not enough paired rows for an interval\n\n")
        f.write("## Transparency only — NOT a valid comparison\n\n")
        f.write("Both paths scored by the same decoder. A model always scores its\n"
                "own samples higher, so this column says which path the decoder\n"
                "happens to agree with, not which reply is better. Do not decide\n"
                "anything from these numbers.\n\n")
        f.write(f"decoder-CE (self-scored, invalid) = {decoder_ce}\n\n")
        f.write(f"template-CE (self-scored, invalid) = {template_ce}\n\n")
        f.write(f"decoder-CE <= template-CE (invalid): {ce_ok}\n\n")
        f.write(f"decoder training examples = {trained}\n\n")
        f.write(f"uniform baseline CE (ln 51) = {uniform_ce}\n\n")
        f.write(f"decoder path: calls {reach['calls']}, returned "
                f"{reach['returned']} (reachability "
                f"{result['decoder_reachability']})\n\n")
        f.write(f"replies produced: decoder {decoder_produced}/{len(probes)}, "
                f"template {template_produced}/{len(probes)}\n\n")
        f.write(f"Decision: use_linggen = {promote}. ")
        if promote:
            f.write("Decoder wins on shared-reference CE AND coherence.\n")
        elif trained == 0:
            f.write("Flag stays False. The decoder has never been trained "
                    "(0 examples), so there is no distribution to fit -- the "
                    "measurement is valid and the answer is genuinely no. "
                    "Run scripts/train.py first.\n")
        else:
            f.write("Flag stays False. Deciding signals: shared-reference CE "
                    f"{'pass' if ref_ok else 'FAIL'} "
                    f"({decoder_ref_ce} vs {template_ref_ce}), coherence "
                    f"{'pass' if coherence_ok else 'FAIL'} "
                    f"({decoder_coh} vs {template_coh}).\n")
            _rc = result.get("ref_ce_delta_ci") or {}
            _cc = result.get("coherence_delta_ci") or {}
            if _rc.get("excludes_zero") and _cc.get("excludes_zero"):
                f.write(f"\nNote: N_scored = {result['N_scored']} of "
                        f"{result['N']} probes. Both intervals exclude zero at "
                        "95%, so the DIRECTION is established. The magnitude is "
                        "small (see the deltas) -- a narrow but real deficit.\n")
            elif _rc or _cc:
                f.write(f"\nNote: N_scored = {result['N_scored']} of "
                        f"{result['N']} probes. At least one interval straddles "
                        "zero: UNDETERMINED at this sample size. Do not resolve "
                        "it in either direction.\n")
            else:
                f.write(f"\nNote: N_scored = {result['N_scored']} of "
                        f"{result['N']} probes -- too few paired rows for an "
                        "interval. No conclusion.\n")
    print(json.dumps(result, indent=2))
    # A measurement probe must leave no state behind. Saving here is what made
    # every subsequent run inherit this run's learning (MEASUREMENT_HYGIENE...).
    # The isolated per-run suffix already prevents inheritance; not saving
    # prevents the leak entirely.


if __name__ == "__main__":
    main()
