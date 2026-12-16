"""Auto-generated mixin module for CognitiveChatEngine."""
from __future__ import annotations
import sys, os, time, random, json, re, threading, hashlib
import urllib.request
import socket
socket.setdefaulttimeout(4.0)
from urllib.error import URLError
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple, Set
from collections import deque, Counter


from .constants import (STOP_WORDS, WEB_GARBAGE, INAPPROPRIATE_WORDS,
                         _is_question_phrase, junk_score)
from .response_gen import ResponseGenMixin

# Placeholder heads that carry no discriminating information. Used by
# _definition_quality: "X is a thing" must not outrank a real definition.
_DEFN_PLACEHOLDER = frozenset({
    "thing", "things", "stuff", "something", "anything", "nothing",
    "item", "items", "kind", "kinds", "sort", "sorts", "type", "types",
    "one", "ones", "way", "ways", "part", "parts", "form", "forms",
})
# Compute project root (same logic as engine.py)
_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from ravana.web.learner import SearchError

# Optional bs4 (same as engine.py)
try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False
    from ravana._import_guard import report_missing
    report_missing("bs4", "BeautifulSoup HTML parsing (web scraping)", kind="optional")


def _proj_root_corpora() -> str:
    """Path to data/corpora (LingGen grounded-descriptions output dir)."""
    return os.path.join(_proj_root, "data", "corpora")


def _clean_snippet(s: str) -> str:
    """Collapse whitespace and strip markup from a search snippet (verbatim text).

    No rephrasing — only whitespace normalization + tag removal so the stored
    grounding prose is clean plain text. Keeps the human wording intact.
    """
    if not s:
        return ""
    if HAS_BS4:
        try:
            s = BeautifulSoup(s, "html.parser").get_text(" ")
        except Exception:
            pass
    s = re.sub(r"<[^>]+>", " ", s)          # any residual tags
    # D3 (round 2026-08-16): strip markdown code fences (```lang ... ```) and
    # inline backticks from a snippet before it is surfaced as chat prose, so a
    # code/definition snippet does not render the raw fence markers as text.
    # morphological markup cleanup, not a content edit (inner code preserved).
    s = re.sub(r"```[^\n`]*\n?", " ", s)     # opening fence + optional lang
    s = re.sub(r"```", " ", s)             # closing fence
    s = s.replace("`", " ")                 # inline backticks
    s = re.sub(r"\s+", " ", s).strip()
    # Drop trailing ellipses / boilerplate markers.
    s = s.strip(" .…-").strip()
    return s


# ── Gap-driven targeted web learning: design constants ────────────────────────
# Every value below is the computational analogue of a cited human-brain
# mechanism, NOT an ad-hoc plumbing threshold. See
# docs/GAP_DRIVEN_WEB_LEARNING.md for the full argument and verbatim citations.
#
# Loewenstein, G. (1994), "The psychology of curiosity: A review and
#   reinterpretation", Psychological Bulletin 116(1), 75-98 — information-gap
#   theory: a perceived gap between what is known and what is wanted is a
#   cognitively induced deprivation that DRIVES curiosity. So the read is
#   TARGETED at the specific missing causal link (query template below), not a
#   generic "learn about X" sweep.
# Schacter, D. L. & Addis, D. R. (2007), "The cognitive neuroscience of
#   constructive memory: remembering the past and imagining the future",
#   Philosophical Transactions of the Royal Society B 362(1481), 773-786 —
#   constructive episodic simulation: a novel scenario is built by flexibly
#   RECOMBINING retrieved elements. One hop is recall; >=2 retrieved causal hops
#   recombined into a chain is a simulated mechanism. -> _GAP_MIN_HOPS = 2.
# Friston, K. (2010), "The free-energy principle: a unified brain theory?",
#   Nature Reviews Neuroscience 11(2), 127-138 — active inference: an
#   exploratory action is selected for its (bounded) epistemic value. -> hard
#   caps on sources/reads, RAVANA_OFFLINE short-circuit, fail-open on error.
# Gerstenberg, T. (2024), "Counterfactual simulation in causal cognition",
#   Trends in Cognitive Sciences 28(10), 924-936 — counterfactual simulation
#   model: a causal judgment needs a GENERATIVE model that supports
#   intervention, with traceable provenance and strength scaled by convergent
#   evidence. -> every edge stamped with source/method/converging_sources and
#   confidence increasing with corroboration.
_GAP_CAUSAL_QUERY = "{subject} causes mechanism why process explained"
_GAP_MAX_SOURCES = 2       # Friston 2010: bounded epistemic sampling
_GAP_MAX_READS = 4         # Friston 2010: bounded exploration per session
_GAP_MIN_HOPS = 2          # Schacter & Addis 2007: recombination, not recall
_GAP_BASE_CONF = 0.7       # Gerstenberg 2024: one source = provisional strength
_GAP_CONF_PER_SOURCE = 0.15  # Gerstenberg 2024: +strength per converging source



def _recency_penalty(step: int, stamp: int) -> float:
    """Multiplicative penalty for a topic selected `step - stamp` cycles ago.

    The penalty must never exceed 1: a stamp from another turn domain can be
    LATER than the current step, and ``0.2 ** -11`` is ~49 million -- that
    turned the diversity penalty into a reward and made the curiosity selector
    re-pick the same four concepts on every cycle.
    """
    recency = max(0, step - stamp)
    # +1 so that a topic picked in THIS cycle is already discouraged (0.2) and
    # the curve stays strictly decreasing.
    return 0.2 ** (recency + 1)


class _null_ctx:
    """No-op context manager for when _graph_lock is absent."""
    def __enter__(self): return self
    def __exit__(self, *a): return False


def _scan_books_for_concepts(corpus_dir: str, max_per_word: int = 1,
                             min_words: int = 4, max_words: int = 28) -> Dict[str, str]:
    """Build {lowercase_word: first_clean_sentence} from the seeded Gutenberg novels.

    Used by LingGen P6 local_books harvest: provides clean, deterministic human
    prose (no network, no LLM) keyed by concept. Only the first usable sentence
    per word is kept to bound memory; the harvest loop later filters to embodied
    concepts via the Binder ood gate.
    """
    gut = os.path.join(corpus_dir, "gutenberg")
    if not os.path.isdir(gut):
        return {}
    index: Dict[str, str] = {}
    word_re = re.compile(r"[a-z']{3,}")
    for fn in sorted(os.listdir(gut)):
        if not fn.lower().endswith(".txt"):
            continue
        path = os.path.join(gut, fn)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except Exception:
            continue
        # Split into sentences on terminal punctuation (keep it simple/offline).
        for raw in re.split(r"(?<=[.!?])\s+", text):
            s = _clean_snippet(raw)
            toks = word_re.findall(s.lower())
            if not (min_words <= len(toks) <= max_words):
                continue
            # Skip boilerplate / Project Gutenberg license lines.
            if any(k in s.lower() for k in ("project gutenberg", "copyright",
                                             "www.gutenberg", "license", "ebook")):
                continue
            for w in set(toks):
                if w not in index:
                    index[w] = s
                    if len(index) > 200000:
                        return index
    return index



class WebLearningMixin(ResponseGenMixin):
    """Mixin providing web search, background learning, and curiosity drive methods."""

    # Concepts that must NEVER be used as a definition store key. These are
    # closed-class pronouns / interrogatives whose web matches are almost
    # always unrelated fragments (e.g. "you" -> "the stronger player...").
    # Storing a definition under these keys makes every later mention of the
    # word produce an off-topic answer. Abstract attractor words
    # ("life/love/time/...") were removed from this hand-list: they are now
    # purged by the LEARNED definition-attraction score in
    # _derive_definition_purge (Phase 1, Track B) rather than a frozen list.
    # Definition-key blocklist, kept MINIMAL (closed-class pronouns only).
    # These mirror _UNIVERSAL_PURGE in engine.py — you cannot learn a
    # definition of "you"/"i". The previously-hardcoded abstract attractor
    # words ("life/love/time/death/...") were a frozen proxy for "concepts
    # that collect incoherent web fragments"; that signal is now LEARNED from
    # the actual _definitions store via _derive_definition_purge's
    # definition-attraction score (Phase 1, Track B). Dropping the hand-list
    # means abstract concepts are purged by data, not by a maintained list.
    _DEFINITION_CONCEPT_BLOCKLIST = {
        "you", "i", "we", "they", "he", "she", "it", "me", "my", "your",
        "our", "their", "us", "them", "him", "her", "this", "that", "these",
        "those", "what", "who", "when", "where", "why", "how", "which",
    }

    def _def_has_inappropriate(self, definition: str) -> bool:
        """Stage 7: learned social-inappropriateness gate.

        Replaces the hardcoded INAPPROPRIATE_WORDS exact-match with a
        distributional valence check (OFC-style): any token whose GloVe vector
        is near a profanity/slur anchor prototype is flagged (catches variants
        and misspellings the frozen list missed). A minimal hard-override set
        of canonical slurs is retained as the last-resort safety net. Falls
        back to the exact-list test if the learned model is unavailable.
        """
        try:
            _safety = getattr(self, "_safety", None)
        except Exception:
            _safety = None
        if _safety is not None and callable(self._glove_vector):
            return _safety.is_inappropriate(definition, self._glove_vector)
        # Fail-open fallback: exact list membership (legacy behavior).
        from .constants import INAPPROPRIATE_WORDS
        return any(w in INAPPROPRIATE_WORDS
                   for w in re.findall(r'[a-z]{3,}', (definition or "").lower()))


    def _definition_coherence_score(self, subject: str, definition: str) -> float:
        """OFC-inspired coherence score between a subject and its definition.

        Computes the semantic centroid of the definition's content words and
        measures its cosine similarity to the subject's GloVe vector.
        Low coherence (anti-correlated or orthogonal) → definition rejected.

        Returns 0.0 to 1.0 (coherent). Threshold for acceptance: > 0.15.
        """
        # Tolerant of missing embedding (test mocks / no-GloVe): treat as
        # unknown coherence (0.0) rather than raising AttributeError. The caller
        # already falls back to the cleanliness check when coherence is 0.0.
        glove_fn = getattr(self, "_glove_vector", None)
        if not callable(glove_fn):
            return 0.0
        subj_vec = glove_fn(subject)
        def_words = [w for w in re.findall(r'[a-z]{3,}', definition.lower())
                     if w not in STOP_WORDS]
        def_vecs = [glove_fn(w) for w in def_words if glove_fn(w) is not None]
        if not def_vecs or subj_vec is None:
            subj_stem = subject.lower().rstrip("s")
            if any(subj_stem in w or w.startswith(subj_stem) for w in def_words):
                return 0.5
            return 0.0
        def_centroid = np.mean(def_vecs, axis=0)
        norm = np.linalg.norm(def_centroid)
        if norm > 0:
            def_centroid /= norm
        coherence = float(np.dot(subj_vec, def_centroid))
        return max(0.0, coherence)  # Clamp to [0, 1]

    def _context_query_vector(self, subject: str, query: str) -> Optional[np.ndarray]:
        """Build a *context-augmented* subject vector (N400 predictive-coding analog).

        The bare-GloVe vector for an ambiguous noun ("trust", "humans") is a
        blend of ALL its senses, so the coherence gate in ``_definition_coherence_score``
        can't tell senses apart. The brain instead pre-activates the
        context-appropriate sense from the discourse (cloze/predictability). We
        emulate that by averaging the subject vector with the vectors of the
        other *content* words in the full query, so the resulting vector is
        biased toward the sense implied by the question framing
        ("what is trust" alone vs "why do people trust each other").

        Returns the mean vector, or the bare subject vector when no other
        content words have embeddings (falls back gracefully).
        """
        glove_fn = getattr(self, "_glove_vector", None)
        if not callable(glove_fn):
            return None
        subj_vec = glove_fn(subject)
        if subj_vec is None:
            return None
        vec = np.asarray(subj_vec, dtype=float)
        words = [w for w in re.findall(r"[a-z']{3,}", (query or "").lower())
                 if w not in STOP_WORDS and w != subject.lower()]
        vecs = []
        for w in words:
            v = glove_fn(w)
            if v is not None:
                vecs.append(np.asarray(v, dtype=float))
        if vecs:
            # Weight the subject 50% so context nudges rather than overrides.
            ctx = np.mean(vecs, axis=0)
            vec = 0.5 * vec + 0.5 * ctx
        return vec

    # ── LingGen P6: grounded-corpus harvest (web OR local books, no LLM) ──
    def harvest_grounded_corpus(self, max_concepts: int = 200,
                                out_path: Optional[str] = None,
                                local_only: bool = False,
                                local_books: bool = False,
                                force: bool = False) -> int:
        """Harvest short human descriptions for embodied concepts (LingGen P6).

        For each graph concept whose Binder 65-D signature is ON-manifold (not
        OOD — the dataset-derived ``ood_abstain`` floor), obtain ONE short,
        clean human sentence and store it VERBATIM as plain text. The alignment
        is vector->text: the concept's own Binder vector is the conditioning
        target; the human sentence is the grounding prose. NOTHING is rephrased
        by a model — no LLM in the path.

        Two sources (both offline-capable, no LLM):
          * local_books=True: extract a clean sentence containing the concept
            from the seeded Gutenberg novels (data/corpora/gutenberg/*.txt).
            High-quality, deterministic, reuses already-present corpus data.
          * else: pull a snippet via the already-wired SearchEngine (web, option
            b). Prefers the local search engine when local_only=True.

        The result feeds ``train.py``'s grounded-decoder training pass
        (LingGenConditioner.fit maps Binder vec -> 75-D dual-code embedding,
        supervised by these descriptions).

        Args:
            max_concepts: hard cap on concepts written (bounds cost; the
                training pass can be re-run later to grow the set online).
            out_path: where to write concept<TAB>description lines.
            local_only: prefer the local search engine only (no remote APIs).
            local_books: use the seeded Gutenberg corpus instead of web search.
            force: re-harvest even if the out file already exists.

        Returns the number of concepts written (-1 if already done & not force).
        """
        from ravana.ontology.attribute_calibration import ood_abstain
        out_path = out_path or os.path.join(_proj_root_corpora(), "grounded_descriptions.txt")
        if os.path.exists(out_path) and not force:
            return -1  # already harvested; signal "no-op"
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

        glove_fn = getattr(self, "_glove_vector", None)
        attr_enc = getattr(self, "_combined_attr_encoder", None)
        if glove_fn is None or attr_enc is None:
            return 0
        search = getattr(self, "search_engine", None)

        # Pre-scan the Gutenberg books for concept->clean-sentence when in
        # local_books mode (one pass over the corpus, then O(1) lookup).
        book_index = {}
        if local_books:
            book_index = _scan_books_for_concepts(_proj_root_corpora())

        # Collect candidate concepts: graph labels with embeddings, de-duped.
        cand = []
        with getattr(self, "_graph_lock", _null_ctx()):
            nodes = list(getattr(self.graph, "nodes", {}).values())
        for node in nodes:
            label = getattr(node, "label", None)
            if not label or " " in label or len(label) < 3:
                continue
            cand.append(label)
        seen = set()
        cand = [c for c in cand if not (c in seen or seen.add(c))]

        written = 0
        with open(out_path, "w", encoding="utf-8") as fh:
            for label in cand:
                if written >= max_concepts:
                    break
                gv = glove_fn(label)
                if gv is None:
                    continue
                # Distribution-derived gate: only embodied (on-manifold) concepts.
                if ood_abstain(attr_enc, np.asarray(gv, dtype=np.float64)):
                    continue
                snippet = ""
                if local_books:
                    snippet = book_index.get(label, "")
                elif search is not None:
                    try:
                        results = search.search(label, max_results=1,
                                                 local_only=local_only)
                    except Exception:
                        results = []
                    if results:
                        r0 = results[0] if isinstance(results, list) else None
                        if isinstance(r0, dict):
                            snippet = (r0.get("content") or r0.get("snippet")
                                       or r0.get("description") or r0.get("body")
                                       or r0.get("title") or "")
                snippet = _clean_snippet(snippet)
                if not snippet:
                    continue
                fh.write(f"{label}\t{snippet}\n")
                written += 1
        return written

    def _sense_biasing_framing(self, query: str, subject: str) -> str:
        """Return a better search term that biases toward the intended sense.

        Used for grounding web queries about ambiguous subjects. Instead of
        searching the bare noun (which returns the most-linked Wikipedia sense),
        we append a domain hint derived from the query framing, emulating the
        brain's context-conditioned predictive selection of word sense.

        Examples:
          "what is trust"                 -> "trust"
          "why do people trust each other"-> "trust psychology"
          "humans could photosynthesize"  -> "human biology"
          "what is square a circle"       -> "square circle geometry"

        M-D (plan Stage 4): this is the cold-start SEED of the learned
        sense-disambiguator. The brain picks the sense whose neighborhood best
        fits the *rest of the query* (context-modulated lexical access, N400
        literature). A full learned M-D needs a sense inventory (WordNet-style
        sense vectors) that is not yet in the repo, so we seed with small
        domain vocabularies keyed by co-occurring query terms and let the
        embedding-guided path (below) win when it has signal. This replaces the
        old 4-domain hardcoded list with a broader, geometry-aware seed that
        also fixes the "square a circle" -> payments-company collision.
        """
        q = (query or "").lower()
        s = (subject or "").lower()
        ctx_words = [w for w in q.split() if w != s and w not in STOP_WORDS]
        ctx_set = set(ctx_words)
        # Geometry / mathematics sense seed (M-D). Shape and math terms in the
        # query indicate the geometric sense; without this, "square a circle"
        # collides with the "Square Circle" company / jiu-jitsu school because
        # the subject phrase is a proper noun. Triggered when the query contains
        # >=2 geometry terms (the subject phrase may itself contain them, e.g.
        # "square circle", so we scan the FULL query, not just the context set).
        _GEOMETRY = {
            "square", "circle", "triangle", "sphere", "rectangle", "cube",
            "polygon", "angle", "radius", "diameter", "perimeter", "area",
            "volume", "geometry", "math", "mathematics", "shape", "line",
            "point", "curve", "ellipse", "cylinder", "cone", "pyramid",
            "rhombus", "trapezoid", "parallelogram", "quadrilateral", "sides",
            "degrees", "circumference", "hypotenuse", "theorem",
        }
        _geom_in_query = set(q.split()) & _GEOMETRY
        if len(_geom_in_query) >= 2:
            # Proper-noun collision guard (M-D): "square a circle" is also the
            # name of a NYC martial-arts school ("Square Circle®"), so a bare
            # "square circle geometry" query still ranks the company first. The
            # context-modulated lexical-access resolution of this construction is
            # the canonical lemma "squaring the circle" (the classical geometric
            # impossibility problem). Returning that lemma avoids the collision
            # and retrieves the correct mathematical sense.
            if {"square", "circle"} <= set(q.split()):
                return "squaring the circle"
            return f"{s} geometry"

        # Domain hints keyed by co-occurring query terms. The subject word
        # itself is excluded so "what is trust" (subject=trust, no other
        # context) does NOT bias to psychology — only genuine context words
        # (people, relationship, estate, ...) select a sense, mirroring the
        # brain's context-conditioned predictive sense selection.
        hints = []
        if any(w in ctx_set for w in ["company", "business", "legal", "law", "estate",
                                 "financial", "stock", "money", "invest"]):
            hints.append("finance")
        if any(w in ctx_set for w in ["people", "person", "relationship", "each other",
                                 "friend", "love", "society", "feel"]):
            hints.append("psychology")
        if any(w in ctx_set for w in ["body", "biology", "brain", "cell", "health",
                                 "medicine", "disease", "human"]):
            hints.append("science")
        if any(w in ctx_set for w in ["computer", "software", "ai", "tech", "data",
                                 "algorithm", "internet"]):
            hints.append("technology")
        if hints:
            return f"{s} {hints[0]}"
        return s

    def learn_from_web(self, query: str, max_results: int = 3,
                     train_decoder: bool = False) -> Tuple[str, str]:
        """Search the web, fetch articles, extract concepts, and learn from them.

        Phase 5: Auto offline fallback. If the network API fails (timeout, DNS,
        HTTP error), sets _network_available = False and falls back silently.
        No error messages leak to the user — just returns a short summary.

        D1 fix (round v-aug06): under RAVANA_OFFLINE=1 we must not attempt any
        web learning at all - not a real fetch, and not a phantom "learning"
        that increments the counter while doing nothing. Return the offline
        summary immediately so _learning_count stays 0 and the engine is fully
        offline-reproducible (the run otherwise counted 11 phantom learnings).
        No retraining, no new config surface.
        """
        if os.environ.get("RAVANA_OFFLINE") == "1":
            return "offline - web learning disabled", "offline"
        # ``train_decoder`` controls whether the (expensive, ~10-60s) neural
        # decoder training pass runs inline. It is OFF by default so the
        # synchronous user turn is never blocked on unsupervised LM training -
        # the graph + definition learning (cheap, needed for the response) still
        # happens. The background learning thread passes train_decoder=True so
        # the decoder still gets enriched, just not on the critical path.
        self._learned_this_turn = True
        self._learning_count += 1

        # Phase 5: When remote connectivity is down, the LOCAL search engine
        # (localhost:4000) may still be reachable — it must NOT be blocked by the
        # offline circuit breaker. Try a local-only search before giving up.
        if self._network_available is False:
            try:
                local_results = self.search_engine.search(query, max_results=max_results,
                                                         local_only=True)
                if local_results:
                    self._network_available = None  # local works; allow retry later
                    # Phase 19: snippet-first grounding for the offline path too.
                    # Feed snippets always; only deep-read the top relevant page.
                    snippets = []
                    def _rel(r):
                        subj = query
                        for suf in [" definition meaning explained", " definition meaning",
                                    " explained overview", " explained with examples", " explained"]:
                            if subj.endswith(suf):
                                subj = subj[:-len(suf)].strip()
                                break
                        return self._definition_coherence_score(subj, f"{r.get('title','')}. {r.get('content','')}")
                    ranked_local = sorted(local_results[:3], key=_rel, reverse=True)
                    gate_local = getattr(self, '_deep_read_relevance_gate', 0.12)
                    deep_local = [r for r in ranked_local if _rel(r) >= gate_local][:getattr(self, '_deep_read_max', 1)]
                    for r in ranked_local:
                        snippet = r.get("content", "") or ""
                        title = r.get("title", "") or ""
                        text = f"{title}. {snippet}"
                        url = r.get("url", "") or ""
                        if url and r in deep_local:
                            try:
                                art = self._fetch_article_text(url,
                                      timeout=getattr(self, '_deep_read_timeout', 6))
                                if art and len(art) > len(text):
                                    text = art[:5000]
                            except Exception:
                                pass
                        snippets.append(text)
                        if snippet:
                            self._extract_definitions(snippet, query)
                        if title:
                            self._extract_definitions(title, query)
                    combined = " ".join(snippets)
                    if combined:
                        self._extract_definitions(combined, query)
                    new_c = self._learn_from_text(combined, query,
                                                   source_url=local_results[0].get("url", "") or query)
                    if new_c > 0:
                        return f"learned {new_c} new things about {query}", combined
                    return f"read about {query} but already knew the words", combined
            except Exception:
                pass
            # Local engine also unavailable — fall back to GloVe-only learning.
            if self._network_retry_turn > 0 and self.turn_count >= self._network_retry_turn:
                self._network_available = None  # try again
                self._network_retry_turn = 0
            elif self._network_retry_turn == 0:
                # First time being offline — schedule a retry
                self._network_retry_turn = self.turn_count + 20
                known_count = self._learn_from_text(query + " " + query, query, source_url=query)
                if known_count > 0:
                    return f"learned {known_count} things about {query}", ""
                return f"offline - already knew about {query}", ""
            else:
                known_count = self._learn_from_text(query + " " + query, query, source_url=query)
                if known_count > 0:
                    return f"learned {known_count} things about {query}", ""
                return f"offline - already knew about {query}", ""

        query_clean = quote(query)

        try:
            # Step 1: Search with fallback engines (circuit breaker)
            try:
                results = self.search_engine.search(query, max_results=max_results)
                self._consecutive_network_failures = 0
                if self._network_available is not True:
                    self._network_available = True
            except SearchError:
                # All search engines failed
                raise URLError("All search APIs failed")

            if not results:
                return self._learn_from_snippets(query, [])

            # Phase 19: Snippet-first grounding.
            # Search snippets are cheap (already fetched) and are fed in
            # UNCONDITIONALLY — this is what answers the user turn fast.
            # Full-article fetches are expensive (timeout ~8s each, previously
            # done for ALL results[:3] synchronously) so we now gate them by
            # relevance/confidence and cap the count. Deep reads can also be
            # offloaded to the background thread so the user turn is never
            # blocked on an article that takes >search-latency to retrieve.
            topn = min(max_results, 3)
            snippets = []
            for r in results[:topn]:
                snippet = r.get("content", "") or ""
                title = r.get("title", "") or ""
                url = r.get("url", "") or ""
                # Snippet-only text (always retained for learning).
                snippets.append(f"{title}. {snippet}")
                if snippet:
                    self._extract_definitions(snippet, query)
                if title:
                    self._extract_definitions(title, query)

            # Rank results by subject relevance so we only deep-read the
            # most informative page(s). Reuses the existing OFC coherence
            # score between the query subject and the snippet text.
            def _relevance(r):
                subj = query
                for suf in [" definition meaning explained", " definition meaning",
                            " explained overview", " explained with examples", " explained"]:
                    if subj.endswith(suf):
                        subj = subj[:-len(suf)].strip()
                        break
                blob = f"{r.get('title','')}. {r.get('content','')}"
                return self._definition_coherence_score(subj, blob)

            ranked = sorted(results[:topn], key=_relevance, reverse=True)
            gate = getattr(self, '_deep_read_relevance_gate', 0.12)
            deep_candidates = [r for r in ranked if _relevance(r) >= gate][:getattr(self, '_deep_read_max', 1)]

            # WebLearningMixin IS the engine instance, so the Phase 19 knobs
            # live directly on `self` (set in CognitiveChatEngine.__init__).
            offload = getattr(self, '_deep_read_offload', True)

            def _deep_read_and_learn():
                deep_texts = []
                for r in deep_candidates:
                    url = r.get("url", "") or ""
                    if not url:
                        continue
                    try:
                        art = self._fetch_article_text(url,
                                  timeout=getattr(self, '_deep_read_timeout', 6))
                        if art:
                            deep_texts.append(art[:5000])
                    except Exception:
                        pass
                if deep_texts:
                    combined_deep = " ".join(deep_texts)
                    self._extract_definitions(combined_deep, query)
                    self._learn_from_text(combined_deep, query,
                                          source_url=deep_candidates[0].get("url", "") or query,
                                          train_decoder=train_decoder)

            if deep_candidates:
                if offload and self._bg_learning_active:
                    # Fire-and-forget: don't block the user turn.
                    with self._bg_lock:
                        self._bg_deep_read_tasks = getattr(self, '_bg_deep_read_tasks', []) + [
                            (query, deep_candidates[:])]
                    # Still learn from snippets now (synchronous, cheap).
                    pass
                else:
                    # Synchronous (used when background thread is off, e.g.
                    # --no-curiosity / deterministic batch without bg loop).
                    _deep_read_and_learn()

            # Step 3: Extract and learn concepts from snippet text (always).
            combined_text = " ".join(snippets)
            first_url = results[0].get("url", "") if results else ""
            new_concepts_added = self._learn_from_text(combined_text, query,
                                                       source_url=first_url if first_url else query,
                                                       train_decoder=train_decoder)
            if combined_text:
                self._extract_definitions(combined_text, query)

            # Falsification memory: a topic that yields nothing twice is not
            # worth a third cycle. Without this the drive re-researched "rain"
            # and "media" on every single cycle for the whole burst.
            try:
                _subj = query
                for _suf in (" definition meaning explained", " definition meaning",
                             " explained overview", " explained"):
                    if _subj.endswith(_suf):
                        _subj = _subj[:-len(_suf)].strip()
                        break
                _subj = (_subj or "").lower().strip()
                if _subj:
                    if not hasattr(self, "_barren_topics"):
                        self._barren_topics = {}
                    if new_concepts_added > 0:
                        self._barren_topics.pop(_subj, None)
                    else:
                        self._barren_topics[_subj] = int(
                            self._barren_topics.get(_subj, 0)) + 1
            except Exception:
                pass

            if new_concepts_added > 0:
                return f"learned {new_concepts_added} new things about {query}", combined_text
            else:
                return f"read about {query} but already knew the words", combined_text

        except (urllib.request.URLError, urllib.request.HTTPError,
                ConnectionError, TimeoutError, OSError, json.JSONDecodeError) as e:
            # Phase 5: Network failure — mark as unavailable, fall back silently
            if self._trace_enabled:
                print(f"  [bg] Network error in learn_from_web: {type(e).__name__}")
            self._consecutive_network_failures = getattr(self, '_consecutive_network_failures', 0) + 1
            if self._consecutive_network_failures >= 3:
                self._network_available = False
            # Still try GloVe-only learning from the query text
            known_count = self._learn_from_text(query + " " + query, query, source_url=query)
            if known_count > 0:
                return f"learned {known_count} things about {query}", ""
            return f"offline - already knew about {query}", ""
        except Exception as e:
            # Any other error — also fall back silently
            if self._trace_enabled:
                print(f"  [bg] Unexpected error in learn_from_web: {type(e).__name__}: {e}")
            self._consecutive_network_failures = getattr(self, '_consecutive_network_failures', 0) + 1
            if self._consecutive_network_failures >= 3:
                self._network_available = False
            return "offline", ""


    # ── Gap -> web -> graph -> answer ─────────────────────────────────────────
    def close_mechanism_gap(self, subject: str, query: str = "",
                            max_sources: Optional[int] = None) -> Dict[str, Any]:
        """Turn a recorded explanatory gap into a bounded, targeted web read.

        This is the action a detected information gap SELECTS (Friston 2010,
        active inference): read the specific missing causal link, write the
        retrieved causal hops into the typed graph with full provenance, and
        mark the gap resolved so a LATER turn can simulate the mechanism from
        the chain (Schacter & Addis 2007; Gerstenberg 2024).

        Fail-open and bounded by construction: offline short-circuit, per-session
        read cap, once-per-subject dedup, capped source count, and a swallow at
        the call site. No exception from this method may break a user turn.

        Returns a dict: status in {offline, budget, already_attempted,
        no_search, search_error, no_graph, no_chain, learned}, plus source and
        hop counts and the stamped edges. No eng.save() here — persistence is
        the caller's/engine's normal save path (graph -> pkl + db mirror).
        """
        result: Dict[str, Any] = {
            "status": "noop", "subject": subject, "sources": 0,
            "causal_hops": 0, "chain_hops": 0, "edges": [],
        }
        subj = (subject or "").strip().lower()
        if not subj:
            result["status"] = "no_subject"
            return result
        # Friston 2010: an action that cannot sample the environment has no
        # epistemic value — do not even attempt it (D1 offline contract).
        if os.environ.get("RAVANA_OFFLINE") == "1":
            result["status"] = "offline"
            return result

        cap = _GAP_MAX_SOURCES if max_sources is None else int(max_sources)
        cap = max(1, min(cap, _GAP_MAX_SOURCES))
        attempted = getattr(self, "_gap_read_subjects", None)
        if attempted is None:
            attempted = set()
            self._gap_read_subjects = attempted
        if subj in attempted:
            result["status"] = "already_attempted"
            return result
        reads = int(getattr(self, "_gap_read_count", 0) or 0)
        if reads >= _GAP_MAX_READS:
            result["status"] = "budget"
            return result
        attempted.add(subj)
        self._gap_read_count = reads + 1

        w2g = self._get_web_to_graph()
        if w2g is None:
            result["status"] = "no_graph"
            return result

        causal_query = _GAP_CAUSAL_QUERY.format(subject=subj)
        try:
            searcher = getattr(self, "search_engine", None)
            if searcher is None:
                result["status"] = "no_search"
                return result
            hits = searcher.search(causal_query, max_results=cap) or []
        except Exception as e:
            result["status"] = "search_error"
            result["error"] = f"{type(e).__name__}: {e}"
            return result

        # Snapshot existing causal edges so only newly written ones are stamped.
        before = {(s, t) for (s, t), e in self.graph.edges.items()
                  if (e.relation_type or "").lower() == "causal"}

        # Gerstenberg 2024: a causal claim is a generative-model commitment, so
        # record which DISTINCT sources state each relation and scale strength
        # by that convergence. Learn each source separately so provenance is
        # attributable to a real URL rather than a merged blob.
        sources_by_edge: Dict[Tuple[str, str], Set[str]] = {}
        conf_by_edge: Dict[Tuple[str, str], float] = {}
        read_sources: List[str] = []
        for hit in hits[:cap]:
            url = str(hit.get("url") or "").strip()
            text = f"{hit.get('title', '')}. {hit.get('content', '')}".strip()
            if not text or text == ".":
                continue
            read_sources.append(url or subj)
            try:
                facts = w2g.openie.extract(text)
            except Exception:
                facts = []
            for f in facts:
                if f.relation != "causes":
                    continue
                key = (f.subject.lower().strip(), f.obj.lower().strip())
                sources_by_edge.setdefault(key, set()).add(url or subj)
                conf_by_edge[key] = max(conf_by_edge.get(key, 0.0),
                                        float(f.confidence or _GAP_BASE_CONF))
            try:
                w2g.learn_text(text, source_url=url or subj, context=subj)
            except Exception as e:
                if getattr(self, "_trace_enabled", False):
                    print(f"  [gap->web] learn_text suppressed: {e}")
        result["sources"] = len(read_sources)

        # Stamp newly written causal edges with gap-driven provenance and
        # evidence-scaled strength. edge_kind stays "web_fact" so the existing
        # explanation-chain provenance gate (explanation.py:_hop_provenance)
        # and the emitter gate (response_gen.py:_edge_provenanced) still trust it.
        label_by_id = {nid: (n.label or "").lower().strip()
                       for nid, n in self.graph.nodes.items()}
        for (s, t), edge in self.graph.edges.items():
            if (s, t) in before or (edge.relation_type or "").lower() != "causal":
                continue
            key = (label_by_id.get(s, ""), label_by_id.get(t, ""))
            urls = sources_by_edge.get(key)
            if not urls:
                continue
            conf = conf_by_edge.get(key, _GAP_BASE_CONF)
            strength = min(1.0, conf + _GAP_CONF_PER_SOURCE * (len(urls) - 1))
            try:
                from ravana.chat.provenance import populate_provenance
                # Unpickled edges have source_metadata=None; _ensure_source_metadata
                # is the only safe way to get a writable dict on a reloaded edge.
                if hasattr(edge, "_ensure_source_metadata"):
                    md = edge._ensure_source_metadata()
                else:
                    md = (edge.source_metadata
                          if isinstance(getattr(edge, "source_metadata", None), dict)
                          else None)
                if md is not None:
                    first_url = sorted(urls)[0]
                    populate_provenance(
                        edge, edge_kind="web_fact",
                        source=first_url, source_url=first_url,
                        method="mechanism_gap_read", retrieval_conf=conf,
                        converging_sources=len(urls))
                    md["acquired_by"] = "mechanism_gap"
                    md["gap_subject"] = subj
                    md["gap_query"] = (query or causal_query)
                edge.confidence = strength
                edge.weight = max(edge.weight or 0.0, min(1.0, strength * 0.7))
            except Exception as e:
                if getattr(self, "_trace_enabled", False):
                    print(f"  [gap->web] provenance stamp suppressed: {e}")
            result["causal_hops"] += 1
            result["edges"].append({
                "from": key[0], "to": key[1],
                "converging_sources": len(urls), "confidence": round(strength, 3),
            })

        # Schacter & Addis 2007: a mechanism is a RECOMBINATION of >=2 retrieved
        # hops, not a single association. Close the gap only when the new edges
        # form a connected chain of at least _GAP_MIN_HOPS hops.
        result["chain_hops"] = self._gap_chain_hops(result["edges"], subj)
        if result["chain_hops"] >= _GAP_MIN_HOPS:
            result["status"] = "learned"
            self._mark_mechanism_gap_resolved(subj)
        else:
            result["status"] = "no_chain"
        return result

    @staticmethod
    def _gap_chain_hops(edges: List[Dict[str, Any]], subject: str) -> int:
        """Number of causal hops in the largest chain of newly sourced edges.

        Connected-component hop count over the new edges; the gap-subject
        component is preferred, with a fallback to the largest component when
        the retrieved chain names the cause rather than the subject surface.
        """
        if not edges:
            return 0
        adj: Dict[str, Set[str]] = {}
        for e in edges:
            a, b = e.get("from"), e.get("to")
            if a and b:
                adj.setdefault(a, set()).add(b)
                adj.setdefault(b, set()).add(a)
        components: List[Tuple[Set[str], int]] = []
        seen: Set[str] = set()
        for node in adj:
            if node in seen:
                continue
            comp, stack, hops = set(), [node], 0
            while stack:
                cur = stack.pop()
                if cur in comp:
                    continue
                comp.add(cur)
                for nxt in adj.get(cur, ()):
                    if nxt not in comp:
                        hops += 1
                        stack.append(nxt)
            seen |= comp
            components.append((comp, hops))
        if not components:
            return 0
        for comp, hops in components:
            if any(subject == lab or subject in lab or lab in subject for lab in comp):
                return hops
        return max(hops for _, hops in components)

    def _mark_mechanism_gap_resolved(self, subject: str) -> None:
        """Close the registry entry once the chain has actually been learned."""
        for iq in list(getattr(self, "_impossible_queries", []) or []):
            if (getattr(iq, "subject", "").lower().strip() == subject
                    and not getattr(iq, "resolved", False)):
                iq.resolved = True
        try:
            self._pending_learning_queue = [
                t for t in self._pending_learning_queue
                if (t or "").lower().strip() != subject]
        except Exception:
            pass


    def _fetch_article_text(self, url: str, timeout: int = 8) -> Optional[str]:
        """Fetch a URL and extract readable article text."""

        # Clear the previous page's title first: a definition must never inherit
        # provenance from a page it did not come from.
        self._last_article_title = ""
        # Skip video/social media URLs that don't have extractable article content
        skip_domains = ('youtube.com', 'youtu.be', 'facebook.com', 'twitter.com', 'x.com',
                        'instagram.com', 'tiktok.com', 'reddit.com', 'linkedin.com',
                        'pinterest.com', 'vimeo.com', 'dailymotion.com', 'twitch.tv')
        try:
            from urllib.parse import urlparse
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
            if any(skip_domain in domain for skip_domain in skip_domains):
                return None
        except Exception:
            pass

        try:
            req = urllib.request.Request(url, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            resp = urllib.request.urlopen(req, timeout=timeout)
            html = resp.read().decode('utf-8', errors='replace')

            if HAS_BS4:
                soup = BeautifulSoup(html, 'html.parser')
                # PROVENANCE: remember what the PAGE is about, before the DOM is
                # mutated. The definition writer needs it: a definition of a
                # common word is sometimes captured from a page about a named
                # entity ("global" <- a page titled "Global Cornell"), and the
                # title is the only reliable evidence of that.
                try:
                    _t = (soup.title.get_text(strip=True) if soup.title else "")
                    # STRIP THE SITE SUFFIX. Measured: a real page returns
                    # "Bee - Wikipedia" and "Cornell University - Wikipedia", so a
                    # head-of-title comparison read the head as "wikipedia" and
                    # refused a perfectly good definition of BEES. Take the title
                    # proper: the first segment before any site/section separator.
                    _t = re.split(r"\s+[|\u2014\u2013\u00b7-]\s+|\s+::\s+", _t)[0]
                    self._last_article_title = _t.strip()
                except Exception:
                    self._last_article_title = ""
                # Remove script/style elements
                for tag in soup(['script', 'style', 'nav', 'header', 'footer']):
                    tag.decompose()
                # Try to find main content
                main = soup.find('article') or soup.find('main') or soup.find('body')
                if not main:
                    main = soup
                # ── PARAGRAPHS, NOT A TEXT DUMP ──────────────────────────
                # get_text() over the whole body concatenates the infobox, the
                # IPA pronunciation, table cells and figure captions into one
                # stream. Measured on Osmium/Loess/Bee: 90-99% of the "words"
                # counted as prose, yet the first sentence read
                #   "Chemical element with atomic number 76 (Os) Osmium, 76 Os
                #    Osmium Pronunciation / ə s , ˈ l ɜː s / ..."
                # so no sentence began with its subject and every provenance
                # test failed. Prose lives in <p>; everything else is chrome.
                for tag in main.find_all(['table', 'figure', 'aside', 'sup',
                                          'style', 'script', 'nav', 'footer']):
                    tag.decompose()
                paras = []
                for node in main.find_all('p'):
                    txt = node.get_text(' ', strip=True)
                    if len(txt.split()) >= 8:      # captions / nav stubs
                        paras.append(txt)
                text = "\n".join(paras)
                if len(text) < 400:
                    # Some sites keep prose outside <p>. Fall back, but only
                    # after the structural attempt.
                    text = main.get_text(separator=' ', strip=True)
                text = re.sub(r'[ \t]+', ' ', text)
                # CUT ON A SENTENCE BOUNDARY, not at character 5000: the hard
                # cut severed a word ("mineralogy a", "their compo") and the
                # fragment then survived admission as a "target".
                if len(text) > 5000:
                    cut = text[:5000]
                    edge = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
                    text = cut[:edge + 1] if edge > 2000 else cut
                return text
            else:
                # Simple regex-based tag stripping
                text = re.sub(r'<[^>]+>', ' ', html)
                text = re.sub(r'\s+', ' ', text).strip()
                return text[:3000]
        except Exception:
            return None



    @staticmethod
    def _prefix_collision(concept: str, text: str) -> bool:
        """Is the concept present ONLY as the start of a longer word?

        Measured defect: "what is marl?" answered "a Jamaican reggae singer"
        because the fetched page was about Bob MARLEY -- the concept matched a
        PREFIX of a name. This is the precise condition to refuse, and only this
        one: 602 stored definitions do not name their concept at all because the
        subject was stripped ("cat -> the only domesticated species of Felidae"),
        and those are TRUE. Refusing "does not contain the word" would delete
        real knowledge; refusing "the word only appears inside a longer name"
        deletes nothing but the collision.
        """
        c = (concept or "").strip().lower()
        if not c or not text or " " in c:
            return False
        words = re.findall(r"[a-z0-9']+", text.lower())
        if c in words or (c + "s") in words or (c + "es") in words:
            return False
        return any(w.startswith(c) and len(w) > len(c) for w in words)

    @staticmethod
    def _names_word(phrase: str, evidence: str) -> bool:
        """Does `evidence` contain `phrase` as a standalone word or inflection?"""
        c = (phrase or "").strip().lower()
        if not c or not evidence:
            return False
        words = re.findall(r"[a-z0-9']+", evidence.lower())
        if " " in c:
            return c in " ".join(words)
        if c in words or (c + "s") in words or (c + "es") in words:
            return True
        # y -> ies: "estuary"/"estuaries", "city"/"cities".
        return c.endswith("y") and (c[:-1] + "ies") in words

    def _sentence_context(self, sentence: str):
        """Mean embedding of a sentence: the vector that identifies its SENSE.

        One context vector per stored definition is what lets two meanings of one
        word stay apart ("bank" financial vs river) and lets a question's own
        context choose between them. Measured leave-one-out on 19 polysemous
        words: 83% selection vs 51% for always answering the dominant sense.
        """
        try:
            import numpy as _np
            from ravana.language.semantic_check import SemanticSupport
            toks = [w for w in re.findall(r"[a-z]+", (sentence or "").lower())
                    if len(w) > 2]
            if not toks:
                return None
            sv = SemanticSupport.shared(toks)
            vs = [sv.vec(w) for w in toks]
            vs = [v for v in vs if v is not None]
            if not vs:
                return None
            m = _np.mean(_np.vstack(vs), axis=0)
            n = _np.linalg.norm(m)
            return (m / n).tolist() if n else None
        except Exception:
            return None

    def _write_definition(self, concept: str, text: str, source: str = "web",
                          evidence: str = "", title: str = "") -> None:
        """Record a definition, tolerating hosts that do not carry the full engine.

        `_record_definition` lives on GraphMixin and enforces provenance. A host
        without it (a test stub, a thin client) must still be able to learn a
        definition rather than raising AttributeError mid-page.
        """
        # THE EVIDENCE MUST NAME THE CONCEPT AS A WORD. Tested on the SOURCE
        # sentence, not the stored fragment: a fragment legitimately has its
        # subject stripped ("cat -> the only domesticated species of Felidae"),
        # so testing the fragment rejects 602 true definitions and accepting it
        # lets "marl" be answered from a page about Bob MARLEY. The source
        # sentence is the only place the difference is visible.
        _ev = evidence or text
        if not self._names_word(concept, _ev):
            # Two ways a sentence can legitimately name its topic without saying
            # the word: (a) its subject is a PRONOUN and the referent came from
            # the query ("It is a decentralized database." -> blockchain), or
            # (b) the concept appears only inside a longer name, which is the
            # collision this gate exists to refuse (marl <- "Bob Marley").
            if self._prefix_collision(concept, _ev):
                return
            if not re.match(r"^(?:it|this|these|they|that|he|she|its)\b",
                            _ev.strip().lower()):
                return
        ctx = None
        try:
            ctx = self._sentence_context(_ev)
        except Exception:
            ctx = None
        # DEFAULT PROVENANCE: the page most recently fetched. Definitions are
        # written immediately after the page they were extracted from, so the
        # last fetched title is the right one; a caller may pass it explicitly.
        _title = title or getattr(self, "_last_article_title", "") or ""
        rec = getattr(self, "_record_definition", None)
        if callable(rec):
            try:
                rec(concept, text, source=source, ctx=ctx, title=_title)
            except TypeError:
                try:
                    rec(concept, text, source=source, ctx=ctx)
                except TypeError:
                    rec(concept, text, source=source)
            return
        try:
            self._definitions[concept] = text
        except Exception:
            pass

    #: A definition question, optionally with a qualifying phrase ("river bank").
    _DEF_Q_RE = None

    def _definition_question_concept(self, text: str) -> str:
        import re as _re
        m = _re.match(r"\s*(?:what|who)\s+(?:is|are|was|were)\s+"
                      r"(?:(?:a|an|the)\s+)?([a-z][a-z'\- ]{1,60}?)\s*\??\s*$",
                      (text or "").strip(), _re.I)
        return (m.group(1).strip().lower() if m else "")

    #: A conjunction that joins two INTERROGATIVE clauses, not two noun phrases.
    _COMPOUND_RE = re.compile(
        r"\s+(?:and|also|,)\s+(?=(?:what|where|when|why|how|who|which|do|does|"
        r"did|is|are|was|were|can|tell)\b)", re.I)

    #: Which relation a question ASKS for, from its own surface form.
    _ASKED_REL = (
        (r"\bwhere\b.*\b(?:live|grow|found|located)\b|\bwhere\b.*\?$", "located",
         ("live", "lives", "lived", "grow", "grows", "grew", "found", "in ",
          "on ", "located", "habitat", "native", "range", "region")),
        # NOTE: "in " was in this cue list and matched "rich in magnesium",
        # which made a definition pass as a use-answer. A cue must be specific
        # enough that its presence MEANS the relation.
        (r"\bwhat\b.*\bused for\b|\bwhat\b.*\bfor\b$", "used_for",
         ("used ", "used to", "used for", "made into", "employed", "consumed")),
        (r"\bwhy\b|\bwhat causes\b", "causes",
         ("because", "cause", "causes", "due to", "leads to", "results in",
          "so that", "reason")),
        (r"\bwhat\b.*\beat\b|\bfood\b", "eats",
         ("eat", "eats", "feed", "feeds", "diet", "prey", "consume", "nectar",
          "pollen", "food")),
        (r"\bwhat\b.*\bmade of\b|\bwhat\b.*\bcomposed of\b", "made_of",
         ("made", "composed", "consists", "contains", "built", "formed")),
    )

    def _asked_relation(self, question: str):
        q = (question or "").lower()
        for pat, rel, cues in self._ASKED_REL:
            if re.search(pat, q):
                return rel, cues
        return None, ()

    #: Effect-side connectives, both directions. A cause answer states the EFFECT
    #: on one side of these; the other side is the cause.
    _EFFECT_AFTER = re.compile(r"\b(?:causes?|caused|makes?|made|leads?\s+to"
                               r"|led\s+to|results?\s+in|so\s+that)\b", re.I)
    _EFFECT_BEFORE = re.compile(r"\b(?:because(?:\s+of)?|due\s+to|since|owing\s+to"
                                r"|when|whenever|if)\b", re.I)

    #: Words that begin a why/how question but carry no event content.
    _Q_LEAD = {"why", "how", "what", "when", "where", "which", "who", "does",
               "do", "did", "is", "are", "was", "were", "can", "could", "would",
               "will", "should", "happen", "happens", "occur", "occurs", "matter",
               "the", "a", "an", "it", "they", "there", "this", "that"}

    def _question_event(self, question: str) -> str:
        """The EVENT a why-question names: its last content word ("flood")."""
        toks = [w for w in re.findall(r"[a-z][a-z'-]+", (question or "").lower())
                if w not in self._Q_LEAD]
        return toks[-1] if toks else ""

    def _causal_answer_relevant(self, subject: str, sent: str) -> bool:
        """Is this sentence about the EVENT the why-question named? (Phase 32/33)

        Measured: "why do rivers flood?" was answered with a sentence about
        DRAINAGE DIVIDES -- it contains "causes", so a cue-presence test passed it,
        but the thing it says gets caused is "upstream water within the confines",
        never flooding. Cue presence is not relevance.

        The bridge is the system's own knowledge: the subject's content words plus
        the head of its stored definition ("flood" -> "overflow"). Accept only if
        the EFFECT clause contains one, stem-insensitive. Measured on the
        pre-registered cases: 4/5 with ZERO false accepts.
        """
        ev = (subject or "").strip().lower()
        if not ev or not (sent or "").strip():
            return False
        _stop = {"the", "a", "an", "of", "in", "on", "for", "and", "or", "to",
                 "by", "is", "are", "was", "were", "does", "do"}
        bridges = {w for w in re.findall(r"[a-z][a-z'-]+", ev) if w not in _stop}
        try:
            _defs = getattr(self, "_definitions", {}) or {}
            for _key in (ev, *sorted(bridges, key=len, reverse=True)[:1]):
                _d = _defs.get(_key, "") or ""
                _m = (re.search(r"\b(?:is|are)\s+(?:a|an|the)\s+([a-z][a-z'-]+)", _d, re.I)
                      or re.search(r"\b(?:is|are)\s+([a-z][a-z'-]+)", _d, re.I))
                if _m:
                    bridges.add(_m.group(1).lower())
        except Exception:
            pass
        if not bridges:
            return False

        def _stem(w: str) -> str:
            w = w.lower()
            for suf in ("ing", "ed", "es", "s"):
                if w.endswith(suf) and len(w) - len(suf) >= 4:
                    return w[:-len(suf)]
            return w

        _want = {_stem(b) for b in bridges}
        for _s in re.split(r"(?<=[.!?])\s+", sent):
            _clauses = [_s[m.end():] for m in self._EFFECT_AFTER.finditer(_s)]
            _clauses += [_s[:m.start()] for m in self._EFFECT_BEFORE.finditer(_s)]
            for _c in _clauses:
                _toks = {_stem(w) for w in re.findall(r"[A-Za-z][A-Za-z'-]+", _c)}
                if _toks & _want:
                    return True
        return False

    def _answers_asked_relation(self, question: str, answer: str,
                                subject: str = "") -> bool:
        """Does the reply actually address the relation the question asked?

        Measured defect: "where do bees live?" and "what do bees eat?" were both
        answered with the IDENTITY sentence ("bees is the only extant members of
        the tribe Apini"), and "what is basalt used for?" with basalt's
        definition. The reply was topical but not an answer: it named the subject
        and asserted something else.

        A definition ("X is a Y") is never an answer to a where/why/used-for
        question, so the identity shape is disqualifying on its own.
        """
        rel, cues = self._asked_relation(question)
        if rel is None:
            return True
        text = (answer or "").lower()
        head = (subject or question or "").strip().lower().split()
        head = head[-1] if head else ""
        # SAME SENTENCE, SUBJECT FIRST. A long Britannica answer mentions "used"
        # somewhere, which made a containment test report the definition as an
        # answer -- the very fallacy this check exists to remove. The relation
        # cue has to occur AFTER the subject, inside one sentence.
        for sent in re.split(r"(?<=[.!?])\s+", text):
            body = " " + sent + " "
            if rel == "causes":
                # THE EVENT COMES FROM THE QUESTION, NOT THE PARSED SUBJECT.
                # Measured: "why do rivers flood?" parsed to subject "rivers", so
                # the bridge matched "alluvium flowing through RIVERS" -- an effect
                # clause that names rivers as a location, not the event -- and a
                # sentence about dams eliminating habitats was accepted. The
                # question's own event term ("flood") discriminates: bridges become
                # {flood, overflow} and that sentence fails while "a flood happens
                # when water overflows ..." passes.
                if self._causal_answer_relevant(
                        self._question_event(question) or head or subject, sent):
                    return True
                continue
            if rel == "located":
                m = re.search(r"\b(?:live|grow|found|occur|located)\w*\b"
                              r".{0,80}\b(?:in|on|near)\b", body)
                if m and (not head or body.find(head) <= m.start()):
                    return True
                continue
            for cue in cues:
                # WORD BOUNDARIES. "eat" is inside "sweat bees", which made a
                # sentence about identifying bees pass as an answer to
                # "what do bees eat?". A cue is a WORD.
                m = re.search(r"\b" + re.escape(cue.strip()) + r"\b", body)
                if m and (not head or body.find(head) <= m.start()):
                    return True
        return False

    _APPOSITIVE = re.compile(
        r",\s*(?:also\s+|sometimes\s+|commonly\s+|formerly\s+|now\s+)?"
        r"(?:called|known as|named|referred to as|or)\s+[^,.]{1,60}(?=,)", re.I)

    @staticmethod
    def _strip_appositives(sent: str) -> str:
        """Drop "X, also called Y, are Z" appositives so the predicate survives.

        Measured: the first sentence of the Pangolin article is
            "Pangolins , also called scaly anteaters , are mammals of the order
             Pholidota"
        and the extractor read it as `pangolins | called | scaly anteaters are
        mammals of the order Pholidota` -- the appositive consumed the predicate,
        so the is_a that would have taught "pangolin is a mammal" never appeared
        and the whole page yielded zero rows. This is a GRAMMAR rule (the English
        appositive construction), not topic knowledge.
        """
        out = re.sub(r"\s+", " ", sent or "").strip()
        # PARENTHETICALS ARE NOT PREDICATES. Measured: the Axolotl article opens
        # "The axolotl ( / IPA / ; from Classical Nahuatl: ... ; Ambystoma
        # mexicanum ) is a salamander ..." and nothing extracted. The bracket
        # content is pronunciation and synonymy, not the claim.
        out = re.sub(r"\([^()]{0,200}\)", " ", out)
        for _ in range(2):
            new = WebLearningMixin._APPOSITIVE.sub("", out)
            if new == out:
                break
            out = new
        # tidy the seam: a comma left immediately before a verb/auxiliary is
        # spurious -- "Pangolins, are mammals" must read "Pangolins are mammals".
        out = re.sub(r",\s+(?=(?:is|are|was|were|has|have|had|can|may|will|"
                     r"includes?|contains?|consists?|lives?|grows?)\b)", " ", out)
        out = re.sub(r"\s+([,.;:])", r"\1", out)
        out = re.sub(r"\s{2,}", " ", out)
        # a leading/trailing dangling comma from the removal
        out = re.sub(r"^\s*,\s*", "", out)
        out = re.sub(r"\s*,\s*(?=[A-Z])", ", ", out)
        return out.strip()

    _CLAIM_CUTS = (",", ";", " typically ", " which ", " that ", " that are ",
                   " often ", " usually ", " generally ", " and ", " by ")

    @classmethod
    def _claim_prefixes(cls, sent: str):
        """Yield progressively shorter prefixes of a sentence, longest first.

        Measured: "Salamanders are a group of amphibians typically characterized by
        their lizard-like appearance" extracts NOTHING, while "Salamanders are a
        group of amphibians." extracts `salamanders | is_a | group of amphibians`.
        The claim is complete at the copula phrase; everything after it is a
        modifier. Cutting at a structural boundary is grammar, not topic knowledge.
        """
        cur = re.sub(r"\s+", " ", (sent or "").strip())
        yield cur
        for _ in range(4):
            cut = len(cur)
            for marker in cls._CLAIM_CUTS:
                i = cur.find(marker)
                if i >= 12:
                    cut = min(cut, i)
            if cut >= len(cur):
                break
            cur = cur[:cut].strip().rstrip(",;")
            if len(cur) < 15:
                break
            yield cur

    def _learn_entity_hypernym(self, entity: str, max_per_turn: int = 1) -> int:
        """When the user names something unfamiliar, learn WHAT KIND of thing it is.

        Measured gap: the user says "i keep a quail named pip", RAVANA asks "you
        mentioned quail — what is it?", and nothing ever answers its own question.
        Later, "what is my bird called?" cannot resolve, because recall needs the
        taxonomy edge (quail is_a bird) that was never learned -- and cosine
        similarity cannot substitute for it (cos(quail,bird)=0.373 vs
        cos(hamster,quail)=0.354, indistinguishable).

        This closes the loop the curiosity question opens: read the entity's article
        and keep the is_a rows. Bounded deliberately -- one entity per turn, only
        when nothing is known about it, so the conversation is never held hostage to
        the network.
        """
        ent = (entity or "").strip().lower()
        if not ent or len(ent) < 3 or not getattr(self, "_allow_entity_learning", True):
            return 0
        # The per-turn budget applies to TOP-LEVEL learning; the one-hop recursion
        # is already bounded by _hypernym_depth and must not be starved by it.
        if (getattr(self, "_entity_learned_this_turn", 0) >= max_per_turn
                and not getattr(self, "_hypernym_depth", 0)):
            return 0
        # A FRESH ENGINE HAS NO PROP STORE YET. Measured: on a clean data
        # directory `_learned_props` did not exist, so every write below raised
        # AttributeError inside a bare except and the whole learning path was a
        # silent no-op exactly when it mattered most -- the first thing ever
        # learned.
        lp = getattr(self, "_learned_props", None)
        if lp is None:
            try:
                from ravana.language.learned_props import LearnedProps
                lp = LearnedProps()
                self._learned_props = lp
            except Exception:
                return 0
        try:
            if lp is not None:
                if lp.targets_for(ent, "is_a"):
                    return 0
                # a definite article / pronoun is not an entity
                if ent in ("this", "that", "they", "them", "there", "what",
                           "which", "something", "anything", "someone"):
                    return 0
        except Exception:
            pass
        try:
            url = ("https://en.wikipedia.org/wiki/"
                   + ent.replace(" ", "_").capitalize())
            text = self._fetch_article_text(url, timeout=8)
        except Exception:
            return 0
        if not text:
            return 0
        before = 0
        try:
            before = int(self._learned_props.count())
        except Exception:
            pass
        # TARGETED: the general admission pipeline is tuned to refuse prose that
        # might be misleading, and it refused this page entirely (0 rows). For the
        # ONE thing this method needs -- the entity's hypernym -- read the opening
        # sentences, strip appositives, and keep the row the extractor confirms is
        # an is_a. add_sentence still enforces every schema invariant (subject must
        # be named in the sentence, target must be a noun phrase, duplicates drop).
        _kept = 0
        # IMPORT LOCALLY: this module never imported extract_sentence at top level,
        # so the call below raised NameError and the surrounding bare except turned
        # the entire targeted path into a silent zero. Third time in this codebase
        # that a swallowed exception hid a missing name.
        from ravana.language.learned_props import extract_sentence as _extract
        try:
            _sents = re.split(r"(?<=[.!?])\s+", text)[:12]
            for _s in _sents:
                _clean = self._strip_appositives(_s.strip())
                if not (20 <= len(_clean) <= 400):
                    continue
                _kept_here = 0
                for _cand in self._claim_prefixes(_clean):
                    for _row in (_extract(_cand) or []):
                        _subj, _rel, _tgt = (_row[0] or "").lower(), _row[1], _row[2]
                        if _rel != "is_a" or not _tgt:
                            continue
                        if ent not in _subj and _subj not in ent:
                            continue
                        _kept_here += self._learned_props.add_sentence(
                            _cand, source="web")
                        break
                    if _kept_here or self._learned_props.targets_for(ent, "is_a"):
                        break
                _kept += _kept_here
        except Exception:
            _kept = 0
        # ALREADY KNOWN IS SUCCESS. add_sentence returns 0 for a duplicate key, so
        # a store that already holds the taxonomy looked like a failure and the
        # turn's budget was spent re-fetching the same page. What matters is
        # whether the edge is present, not whether this call created it.
        if not _kept:
            try:
                if self._learned_props.targets_for(ent, "is_a"):
                    _kept = 1
            except Exception:
                pass
        if _kept:
            self._entity_learned_this_turn = getattr(
                self, "_entity_learned_this_turn", 0) + 1
            # ONE HOP FURTHER. A taxonomy that stops at the nearest parent cannot
            # answer a question about the class above it: axolotl -> "species of
            # mole salamander" leaves "what is my amphibian called?" unanswerable.
            # Learning the parent's own parent (bounded: one extra fetch, depth 1)
            # is how a hierarchy becomes walkable instead of a single edge.
            if getattr(self, "_hypernym_depth", 0) < 1:
                heads = []
                try:
                    for _t in (self._learned_props.targets_for(ent, "is_a") or []):
                        _toks = [x for x in re.findall(r"[a-z']+", (_t or "").lower())
                                 if x not in ("a", "an", "the", "species", "kind",
                                              "type", "sort", "group", "member",
                                              "of", "small", "large", "mole")]
                        if _toks:
                            heads.append(_toks[-1])
                except Exception:
                    heads = []
                if heads:
                    _prev = getattr(self, "_hypernym_depth", 0)
                    self._hypernym_depth = _prev + 1
                    try:
                        self._learn_entity_hypernym(heads[-1])
                    finally:
                        self._hypernym_depth = _prev
            return _kept
        try:
            self._learn_propositions_from_text(text, url, topic=ent)
        except Exception:
            return 0
        try:
            after = int(self._learned_props.count())
        except Exception:
            after = before
        added = max(0, after - before)
        # Only a page that actually TAUGHT something consumes the turn's budget.
        # Measured: the user's pet NAME ("momo") was the first candidate, its page
        # fetch returned nothing useful, the budget was spent, and the species
        # ("pangolin") was never tried -- so the taxonomy never appeared.
        if added:
            self._entity_learned_this_turn = getattr(
                self, "_entity_learned_this_turn", 0) + 1
        return added

    def _fetch_relation_answer(self, subject: str, rel: str, cues,
                               question: str = "") -> Optional[str]:
        """Go and READ for the relation instead of admitting ignorance first.

        Measured: "where do bees live?" answered "bees is the only extant members
        of the tribe Apini" (identity, not location), because nothing was stored
        for live_in. A human does not switch to reciting the definition -- they go
        and find where bees live. So: fetch the subject's article, keep the
        sentence that REALISES the asked relation with the subject as its agent
        (the same test the attribution gate uses), and learn it on the way.

        Returns the answering sentence, or None. Nothing is invented: the sentence
        comes from the page and is stored with source="web" so it can be cited and
        later corrected.
        """
        subj = (subject or "").strip().lower()
        if not subj or not getattr(self, "_allow_relation_fetch", True):
            return None
        try:
            url = ("https://en.wikipedia.org/wiki/"
                   + subj.replace(" ", "_").capitalize())
            text = self._fetch_article_text(url, timeout=8)
        except Exception:
            return None
        if not text:
            return None
        try:
            sents = re.split(r"(?<=[.!?])\s+", text)
            sents = self._resolve_pronouns(sents) if hasattr(self, "_resolve_pronouns") else sents
        except Exception:
            sents = re.split(r"(?<=[.!?])\s+", text)
        head = subj.split()[-1]
        qwords = {w for w in re.findall(r"[a-z]{4,}", (question or "").lower())
                  if w not in ("what", "where", "when", "does", "they", "them",
                               "about", "have", "with", "that", "this", "which")}
        best, best_score = None, 0.0
        for sent in sents[:80]:
            sl = sent.lower()
            if head not in sl or len(sent) > 240 or len(sent) < 25:
                continue
            if not self._answers_asked_relation(question or f"where {subj}", sent, subj):
                continue
            # Prefer the sentence that talks about what the question talks about.
            hit = sum(1 for w in qwords if w[:5] in sl)
            pos = sl.find(head) / max(1, len(sl))
            score = hit * 2.0 - pos          # earlier subject mention is better
            if score > best_score:
                best, best_score = sent.strip(), score
        if not best:
            return None
        try:
            self._learned_props.add_sentence(best, source="web")
        except Exception:
            pass
        return best

    def _curiosity_intent_answer(self, user_input: str) -> Optional[str]:
        """Answer "what should we learn next?" from the drive's own state.

        Measured: this was answered "i don't have a definition for next yet — what i
        found is just a list of things the word can mean", because the question was
        parsed as a definition request for the word "next". It is not a definition
        question; it is a question about the system's CURIOSITY, and the system has a
        drive, a gap queue and a thin-knowledge pool to answer from.

        Fail-open: returns None when the utterance is not that question.
        """
        q = (user_input or "").lower().strip()
        if not re.search(
                r"\bwhat\s+(?:should|shall|can|could|do)\s+(?:we|you|i)\s+"
                r"(?:learn|study|read|look\s+into|explore)\b"
                r"|\bwhat\s+are\s+you\s+curious\s+about\b"
                r"|\b(?:do\s+you\s+feel|are\s+you|feel)\s+curious\s+about\b"
                r"|\bany(?:thing)?\s+you(?:'re|\s+are)?\s+curious\s+about\b"
                r"|\bwhat\s+do\s+you\s+want\s+to\s+learn\b"
                r"|\bwhat('?s| is)\s+next\s+to\s+learn\b", q):
            return None
        # 1) an explicit queue, if the drive has one
        _topics = []
        try:
            _topics = [str(t) for t in (getattr(self, "_curiosity_topics_queue", None) or [])]
        except Exception:
            _topics = []
        if not _topics:
            try:
                _topics = [str(t) for t in
                           (self._auto_select_curiosity_topics(3, force=True) or [])]
            except Exception:
                _topics = []
        # 2) an information gap is also something worth learning
        if not _topics:
            try:
                _tr = (self._curiosity_tracker()
                       if hasattr(self, "_curiosity_tracker") else None)
                _gaps = list((getattr(_tr, "gaps", {}) or {}).keys())
                _topics = _gaps[:3]
            except Exception:
                _topics = []
        if _topics:
            _first = _topics[0]
            if len(_topics) > 1:
                return f"curious about {_first} and {_topics[1]} — {_first} first?"
            return (f"{_first} keeps coming back — i know a little and it feels "
                    f"thin. shall we dig into that?")
        # 3) nothing queued: say so honestly and hand the choice back
        return ("nothing is queued right now — everything i've noticed lately is "
                "either settled or already learned. what are you curious about?")

    def _compound_answer(self, user_input: str):
        """Answer every question in a conjoined question, not just the first.

        Measured: "what is water made of and what is it used for?" returned only
        the definition, and "what do bees eat and where do they live?" returned
        only the identity. A human answers both, so this splits the utterance on a
        conjunction that is followed by an interrogative and answers each part.

        Only interrogative clauses split: "salt and pepper" is one topic, and a
        split there would answer two questions nobody asked.
        """
        if getattr(self, "_in_compound", False):
            return None
        text = (user_input or "").strip()
        _q_start = bool(re.match(
            r"^(?:what|where|when|why|how|who|which|do|does|did|is|are|"
            r"was|were|can|could|would|should|will|have|has|tell|please)\b",
            text.lower()))
        if not _q_start and not text.endswith("?"):
            return None
        if "?" in text[:-1]:
            text_parts = [p.strip() for p in re.split(r"\?\s*", text) if p.strip()]
        else:
            text_parts = [text]
        questions = []
        for t in text_parts:
            pieces = [x.strip(" ,;") for x in self._COMPOUND_RE.split(t) if x.strip()]
            if len(pieces) > 1:
                for _p in pieces:
                    if not re.match(
                            r"^(?:what|where|when|why|how|who|which|do|does|"
                            r"did|is|are|was|were|can|could|would|should|will|"
                            r"have|has|tell|please)\b", _p.lower()):
                        return None
                questions.extend(pieces)
            else:
                if re.match(r"^(?:i|my|our|we|the|a|an|he|she|it|they)\b", t.lower()):
                    return None
                questions.append(t)
        if len(questions) < 2:
            return None
        try:
            _sr = getattr(self, "_structured_recall", None)
            if callable(_sr):
                _sr_ans = _sr(user_input)
                if _sr_ans:
                    self._last_strategy = "structured_recall"
                    self._last_response_strategy = "structured_recall"
                    return _sr_ans
        except Exception:
            pass
        # PRONOUN RESOLUTION ACROSS THE CONJUNCTION: "what do bees eat and where
        # do they live?" -- the second part's "they" is the first part's topic.
        # Without this the second question was parsed as being about "live".
        try:
            _first = self._definition_question_concept(questions[0])
            if not _first:
                _words = [w for w in re.findall(r"[a-z]{3,}", questions[0].lower())
                          if w not in ("what", "where", "when", "why", "how",
                                       "does", "do", "did", "the", "and", "are",
                                       "is", "was", "were", "tell", "about")]
                _first = _words[-1] if _words else ""
            if _first:
                _ftoks = _first.split()
                _drop = {"called", "named", "known", "name", "do", "does",
                         "did", "like", "for", "part", "of", "made", "used"}
                while _ftoks and _ftoks[-1].lower().strip("?.,") in _drop:
                    _ftoks.pop()
                _ante = " ".join(_ftoks[-2:]) if len(_ftoks) >= 2 else (
                    _ftoks[-1] if _ftoks else _first.split()[-1])
                for _i in range(1, len(questions)):
                    questions[_i] = re.sub(
                        r"^\s*(?:what|where|when|why|how)\s+(?:do|does|did|is|"
                        r"are|was|were)?\s*\b(they|them|it|these|those|she|her|he|him|his)\b",
                        lambda m: m.group(0).replace(m.group(1), _ante),
                        questions[_i], flags=re.I)
                    questions[_i] = re.sub(
                        r"\b(they|them|it|these|those|she|her|he|him|his)\b",
                        _ante, questions[_i], flags=re.I)
        except Exception:
            pass
        answers = []
        self._in_compound = True
        try:
            for q in questions[:3]:
                try:
                    a = self.process_turn(q if q.endswith("?") else q + "?")
                except Exception:
                    a = ""
                a = (a or "").strip()
                if a and a not in answers:
                    answers.append(a)
        finally:
            self._in_compound = False
        if len(answers) < 2:
            return None
        return "  ".join(answers)

    def _sense_answer(self, user_input: str):
        """Answer a definition question from the SENSE the question is about.

        Two mechanisms, both measured before being wired in:
          * senses are separated by their evidence context (83% leave-one-out
            selection vs 51% for always answering the dominant sense);
          * when the question gives no context of its own and two senses are
            plausible, the honest reply is a question, not a guess.

        Returns a reply string when it should override the normal path, else None
        (having possibly pointed `_definitions` at the better sense).
        """
        concept = self._definition_question_concept(user_input)
        if not concept:
            return None
        st = getattr(self, "_definition_store", None)
        if st is None:
            return None
        cands = [c for c in st.alternatives(concept) if c.get("ctx")]
        if len(cands) < 2:
            # "river bank" -> the store holds "bank"
            head = concept.split()[-1]
            if head != concept:
                cands = [c for c in st.alternatives(head) if c.get("ctx")]
                concept = head
            if len(cands) < 2:
                return None
        # CONTENT WORDS ONLY. A short question is dominated by its frame and by
        # the ambiguous word itself ("what is a bass guitar?" -> mostly "what is
        # a bass"), which made the fish sense win over the guitar. Drop both.
        import re as _re
        _frame = {"what", "who", "which", "tell", "about", "the", "and", "for",
                  "does", "mean", "means", "define", "definition", "is", "are",
                  "was", "were", "of", "in", "on", "to", "a", "an", "you", "me",
                  "please", "explain", "describe", "meaning", "word", "term"}
        _cw = [x for x in _re.findall(r"[a-z]+", user_input.lower())
               if x not in _frame and x not in concept.split() and len(x) > 2]
        qctx = self._sentence_context(" ".join(_cw)) if _cw else None
        text, ambiguous = st.select_by_context(concept, qctx)
        if ambiguous:
            return (f"hmm, {concept} could mean a few different things "
                    f"— which one do you mean?")
        if text:
            try:
                dict.__setitem__(self._definitions, concept, text)
            except Exception:
                self._definitions[concept] = text
        return None

    _PRONOUNS_PL = ("they", "these", "those")
    _PRONOUNS_SG = ("it", "this", "that")

    def _resolve_pronouns(self, sentences):
        """Replace an anaphoric subject with its antecedent before extraction.

        Measured defect: "Since soil has a tremendous range of available niches
        and habitats, it contains a prominent part of the Earth's genetic
        diversity" was filed as `habitats | has_property | ...` -- the clause
        after the comma opened with "it", so the splitter took whatever noun
        preceded it as the subject and the FACT was attached to the wrong
        concept.

        Two structural cues, no knowledge: RECENCY (the most recently mentioned
        subject) and NUMBER (they/these -> plural antecedent, it/this ->
        singular). Within a sentence, the antecedent is the subject of the clause
        BEFORE the pronoun.
        """
        from ravana.language.learned_props import extract_sentence as _ext

        def _subject_of(text):
            try:
                rows = _ext(text)
            except Exception:
                return ""
            if not rows:
                return ""
            cand = rows[0][0]
            if not cand or cand.lower() in ("it", "this", "that", "they", "these"):
                return ""
            return cand

        out = []
        last_sg, last_pl = "", ""
        for sent in sentences:
            s2 = sent
            # (a) sentence-initial pronoun -> previous sentence's subject
            m = re.match(r"^\s*(It|This|That|These|They|Those)\b", s2)
            if m:
                tok = m.group(1).lower()
                repl = last_pl if tok in self._PRONOUNS_PL else last_sg
                if repl:
                    s2 = repl + s2[m.end():]
            # (b) medial pronoun after a comma -> subject of the clause before it
            for _pron in ("it", "they", "these", "this"):
                _pat = re.compile(r",\s*" + _pron + r"\s+", re.I)
                if _pat.search(s2):
                    before = _pat.split(s2, maxsplit=1)[0]
                    ante = _subject_of(before) or (
                        last_pl if _pron in ("they", "these") else last_sg)
                    if ante:
                        s2 = _pat.sub(f", {ante} ", s2, count=1)
            out.append(s2)
            subj = _subject_of(s2) or _subject_of(sent)
            if subj:
                if subj.lower().endswith("s") and not subj.lower().endswith("ss"):
                    last_pl = subj
                else:
                    last_sg = subj
        return out

    #: Page chrome that survives sentence splitting on real articles.
    #: Relation vocabulary that appears inside row tails: it is a predicate word,
    #: never a thing to research.
    _RELATION_WORD_TOKENS = frozenset({
        "used", "including", "included", "called", "known", "named", "made",
        "found", "forms", "formed", "refers", "means", "said", "given", "taken",
        "different", "right", "left", "same", "various", "certain", "other",
        "others", "many", "most", "some", "such", "each", "every",
    })

    #: PAGE CHROME. Web-navigation vocabulary is a closed class: it names parts
    #: of a document, never a thing in the world. Measured: the object-referent
    #: pool admitted "website", "site", "sources" straight out of page tails.
    _CHROME_TOKENS = frozenset({
        "website", "site", "sites", "web", "webpage", "page", "pages", "online",
        "internet", "http", "https", "www", "com", "org", "sources", "source",
        "archived", "google", "guides", "guide", "access", "wiktionary",
        "wikipedia", "months", "click", "here", "read", "more", "share",
        "privacy", "cookie", "cookies", "terms", "login", "subscribe",
    })

    #: Relations the composer can actually realise into a sentence. A row outside
    #: this vocabulary is stored knowledge that can never be said, so the web
    #: path does not store it.
    _SPEAKABLE_RELATIONS = frozenset({
        "is_a", "subclass_of", "instance_of", "kind_of", "type_of",
        "causes", "used_for", "has_part", "part_of", "located_in",
        "made_of", "has_property", "produces", "requires", "eats",
        "lives_in", "border_to", "grows_in", "composed_of",
    })

    #: Surface cue -> relation, mirroring what the composer can realise. Order
    #: matters: more specific cues first ("is made of" before "is").
    _REL_CUES = (
        (r"\bis (?:made|composed) of\b|\bconsists of\b", "made_of"),
        (r"\bis used (?:for|to|as)\b|\bused for\b", "used_for"),
        (r"\bcauses?\b|\bleads to\b|\bresults in\b", "causes"),
        (r"\bgrows? (?:in|on)\b", "grows_in"),
        (r"\blives? in\b|\binhabits\b", "lives_in"),
        (r"\bis (?:a|an)\b|\bare (?:a|an)?\b", "is_a"),
        (r"\bhas\b|\bhave\b|\bcontains?\b", "has_part"),
        (r"\bis (?:located|found) in\b|\blies in\b", "located_in"),
        (r"\bproduces?\b|\bgenerates?\b", "produces"),
        (r"\bborders?\b", "border_to"),
    )

    @classmethod
    def _cue_relation(cls, sentence: str):
        """The simplest relation this sentence actually realises, or None."""
        low = (sentence or "").lower()
        for pat, rel in cls._REL_CUES:
            if rel in cls._SPEAKABLE_RELATIONS and re.search(pat, low):
                return rel
        return None

    _NAV_NOISE = ("click here", "read more", "cookie", "privacy policy",
                  "terms of use", "all rights reserved", "subscribe",
                  "sign up", "log in", "advertisement", "share this",
                  "follow us", "download", "skip to", "copyright",
                  "javascript", "browser", "wikipedia", "wiktionary")

    def _learn_propositions_from_text(self, text: str, source_url: str = "",
                                      max_sentences: int = 15,
                                      topic: str = "") -> int:
        """Feed declarative sentences from a fetched page into the prop store.

        Written through `LearnedProps.add_sentence`, so every invariant that
        governs chat knowledge governs web knowledge too: subject must be named
        in the sentence's own evidence, targets must be noun phrases, and
        duplicate (subject, relation, target) keys are dropped.

        Returns the number of NEW rows stored (used as a yield signal, so a page
        that teaches nothing is not treated as a success).
        """
        store = getattr(self, "_learned_props", None)
        if store is None:
            try:
                from ravana.language.learned_props import LearnedProps
                store = LearnedProps()
                self._learned_props = store
            except Exception:
                return 0

        # NORMALISE BEFORE JUDGING. A wrapped article splits mid-sentence, so
        # 11 of 25 sentences failed only because they started with a lowercase
        # letter, and 6 failed on a typographic character (µ, dashes, curly
        # quotes). Neither is foreign language or bad content.
        text = text or ""
        for _src, _dst in (("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'),
                           ("\u201d", '"'), ("\u2013", "-"), ("\u2014", "-"),
                           ("\u2212", "-"), ("\u00a0", " "), ("\u2009", " "),
                           ("\u200b", ""), ("\u00b5", "u"), ("\u03bc", "u"),
                           ("\u00b0", " degrees "), ("\u00d7", " x ")):
            text = text.replace(_src, _dst)
        text = re.sub(r"\[\s*\d+\s*\]", "", text)     # citation markers
        # Fold accents instead of rejecting the page: NFKD splits "é" into "e"
        # plus a combining mark, and dropping the mark leaves the ASCII word.
        # Measured: 23 sentences of the Osmium article failed on "non-ascii"
        # alone, i.e. on typography, not on language.
        try:
            import unicodedata as _ud
            text = _ud.normalize("NFKD", text)
            text = "".join(ch for ch in text if not _ud.combining(ch))
        except Exception:
            pass
        text = re.sub(r"\s+", " ", text)
        # Sentence split that survives abbreviations well enough for prose.
        sents = re.split(r"(?<=[.!?])\s+", text)
        # RESOLVE ANAPHORA BEFORE EXTRACTION: a pronoun is not a subject, and
        # filing a clause under whatever noun preceded the pronoun attaches the
        # fact to the wrong concept (see _resolve_pronouns).
        try:
            sents = self._resolve_pronouns(sents)
        except Exception:
            pass
        src = f"web:{source_url}" if source_url else "web"
        added = 0
        looked = 0
        # Which gate refuses the page? Without counts, tuning admission is
        # guesswork -- measured, an entire article yielded one sentence and the
        # reason was invisible.
        from collections import Counter as _Counter
        reasons = _Counter()
        import os as _os
        for _si, sent in enumerate(sents):
            if looked >= max_sentences or added >= 25:
                break
            sent = sent.strip()
            # APPOSITIVE STRIPPING before any gate runs: "Pangolins , also called
            # scaly anteaters , are mammals" must be judged and extracted as
            # "Pangolins are mammals". Measured: without this the page yielded 0
            # rows and the appositive row was rejected as a bad relation.
            try:
                sent = self._strip_appositives(sent)
            except Exception:
                pass
            if _os.environ.get("RAVANA_WEB_ADMIT_DEBUG"):
                print(f"[web-admit-sent] {_si}/{len(sents)} len={len(sent)} {sent[:44]!r}")
            if not (20 <= len(sent) <= 400):
                reasons["length-chars"] += 1
                continue
            low = sent.lower()
            if "?" in sent or low in self._NAV_NOISE:
                reasons["question-or-nav"] += 1
                continue
            if any(n in low for n in self._NAV_NOISE):
                reasons["nav-noise"] += 1
                continue
            # PAGE METADATA, structurally. Measured leak: "according to
            # Britannica, Rocks Basalt By All About Geology - May 14, 2026 245 0
            # Pint" passed every earlier gate (ASCII, has function words, has a
            # cue). Metadata is recognisable by its SHAPE -- digits, dates,
            # bylines, view counts -- not by a list of site names.
            _digits = sum(ch.isdigit() for ch in sent)
            if _digits and _digits / max(1, len(sent)) > 0.08:
                reasons["digit-ratio"] += 1
                continue
            if re.search(r"\b(?:according to|posted (?:on|by)|updated|"
                         r"min read|read time|views?|share|comments?|"
                         r"published|author|written by|\u00a9|all rights)\b", low):
                reasons["metadata"] += 1
                continue
            if re.search(r"\b(?:january|february|march|april|may|june|july|"
                         r"august|september|october|november|december)\s+"
                         r"\d{1,2},?\s*\d{4}\b", low):
                reasons["date"] += 1
                continue
            # DISAMBIGUATION / SEE-ALSO pages are navigation, not knowledge.
            if any(n in low for n in ("disambiguation", "may refer to",
                                      "see also", "redirects here",
                                      "commonly refers to")):
                reasons["disambiguation"] += 1
                continue
            # ENGLISH ONLY. Measured: a French page produced
            # "bob | marley | commence sa carrière musicale en 1962" and
            # "les | gneiss | appartiennent généralement aux faciès".
            if any(ord(ch) > 127 for ch in sent):
                reasons["non-ascii"] += 1
                continue
            _eng = sum(1 for w in ("the", "of", "is", "are", "was", "were",
                                   "in", "on", "by", "from", "with", "and")
                       if f" {w} " in f" {low} ")
            if _eng < 2:
                reasons["not-english"] += 1
                continue

            # First/second person belongs to the page's voice, not to a fact
            # about the world ("you can also use..." is marketing, not knowledge).
            if re.search(r"\b(i|we|you|your|our)\b", low):
                reasons["first-person"] += 1
                continue
            words = sent.split()
            if not (5 <= len(words) <= 40):
                reasons["length-words"] += 1
                continue
            # Subject must not open with a preposition/conjunction: that is a
            # clause fragment ("for | other | uses see Savannah (disambiguation)").
            if words[0].lower() in ("for", "and", "or", "but", "with", "by",
                                    "from", "in", "on", "at", "to", "as", "if",
                                    "when", "while", "les", "des", "der", "la"):
                reasons["prep-opener"] += 1
                continue
            # A real declarative sentence starts with a capital and contains a
            # finite verb; page fragments ("has various uses and forms",
            # "Formation Textures & Identification") do not.
            if not sent[0].isupper():
                # A lowercase start after a split is a wrapped continuation,
                # not a defect: capitalise it and let the other gates judge.
                sent = sent[0].upper() + sent[1:]
                words = sent.split()
                low = sent.lower()
            try:
                _is_v = getattr(getattr(self, "comprehender", None), "_is_verb", None)
                # A copula IS a finite verb. The comprehender's verb test answers
                # False for "is", so this gate refused "Estuary is a partially
                # enclosed coastal body..." -- the same blind spot that made the
                # store ignore copulas, one layer up.
                _FINITE = {"is", "are", "was", "were", "has", "have", "had",
                           "can", "could", "will", "would", "may", "might",
                           "must", "does", "do", "did"}
                if _is_v is not None and not any(
                        _is_v(x.lower()) or x.lower() in _FINITE
                        for x in words[1:12]):
                    reasons["no-verb"] += 1
                    continue
            except Exception:
                pass
            # Headings and table rows: two or more capitalised words in a row
            # that are not the sentence start.
            caps_run = 0
            for w in words[1:8]:
                if w[:1].isupper():
                    caps_run += 1
                    if caps_run >= 2:
                        break
                else:
                    caps_run = 0
            if caps_run >= 2:
                reasons["heading-run"] += 1
                continue
            # SUBJECT PROVENANCE: a page about X mostly states things about X.
            # Measured, without this the store gained "has various | use | and
            # forms" and "planets, and | has_part | various uses and forms" --
            # fragments whose "subject" is whatever the splitter left in front.
            if topic:
                _t = topic.lower()
                for _suf in (" definition meaning explained", " definition meaning",
                             " explained"):
                    if _t.endswith(_suf):
                        _t = _t[:-len(_suf)].strip()
                        break
                _head = _t.split()[-1] if _t else ""
                _stem = _head[:4] if len(_head) >= 4 else _head
            # SPEAKABLE RELATIONS ONLY. `extract_sentence` on web prose invents
            # relations freely (measured: "Clastic rocks are composed of
            # fragments" stored as subject=clastic, relation=rocks), and a row
            # whose relation has no composer cue can never be spoken. Keep the
            # canonical relation vocabulary as the single source of truth.
            # CUE-BASED ADMISSION. `extract_sentence` is the store's own
            # parser, but on web prose it both misses simple copulas ("Basalt is
            # a volcanic rock" -> []) and invents relations ("Clastic rocks are
            # composed of fragments" -> relation "rocks"). Admission is decided
            # here by the relation CUES the composer uses to speak a row, so a
            # sentence is stored only if it contains a realizable relation.
            _rel = self._cue_relation(sent)
            if _rel is None:
                reasons["no-cue"] += 1
                continue
            # A page about X does not report "X Xs": if the extractor's verb is
            # the topic word itself it mis-read a plural subject as a predicate
            # (measured: "Research on loesses in China ... " -> relation
            # "loesse_in"). That is a capture error, not a fact.
            _rel_head = str(_rel).split("_")[0]
            if topic and _rel_head[:5] == topic.lower().split()[-1][:5]:
                reasons["topic-as-verb"] += 1
                continue
            # ADMISSION MUST MATCH STORAGE. The cue test says "this sentence
            # could state a relation"; the extractor decides what would actually
            # be written. Measured: six admitted plateau sentences produced zero
            # rows, i.e. the gates and the writer disagreed about what is
            # storable, and the mismatch shows up as silent work.
            try:
                from ravana.language.learned_props import extract_sentence as _ext
                _rows = _ext(sent)
            except Exception:
                _rows = []
            if not _rows:
                reasons["extract-empty"] += 1
                continue
            # PROVENANCE IS ABOUT THE SUBJECT, NOT A WINDOW. Requiring the topic
            # stem inside the first four tokens rejected sentences that are
            # plainly about the topic but name it after a fronted phrase
            # ("Derived from the German Löss, loess is ...", "In geology, loess
            # is ..."). Measured, this was the largest refusal bucket. Test the
            # clause's own subject instead: the row must be ABOUT the topic.
            if _stem and not any(_stem in str(r[0]).lower() for r in _rows):
                reasons["off-topic"] += 1
                continue
            if not all(r[1] in self._SPEAKABLE_RELATIONS for r in _rows):
                reasons["unspoken-relation"] += 1
                continue
            # TARGET SANITY: the object of a relation is a noun phrase. Measured
            # junk: "wetlands | has_part | unique characteristics: they are
            # generally d...". A colon, a semicolon, a bracket or a clause
            # pronoun means the splitter grabbed a clause, not an object.
            def _clean_target(t: str, rel: str = "") -> bool:
                if not t:
                    return True     # cue-based admission carries no target yet
                # An identity phrase is a noun phrase and can be long
                # ("partially enclosed coastal body of brackish water"); the
                # store trims it to a hypernym head when speaking. A 6-word cap
                # here silently refused the definitional sentence of a page.
                _cap = 12 if rel == "is_a" else 8
                if len(t.split()) > _cap:
                    return False
                if any(c in t for c in (":", ";", "(", ")", '"')):
                    return False
                if t.split()[0].lower() in ("they", "it", "which", "that", "this",
                                            "these", "those", "are", "is", "was"):
                    return False
                return True
            if not all(_clean_target(r[2], r[1]) for r in _rows):
                reasons["target-shape"] += 1
                continue
            looked += 1
            try:
                n = store.add_sentence(sent, source=src)
            except Exception:
                continue
            if isinstance(n, int) and n > 0:
                added += n
            else:
                reasons["store-refused"] += 1
        if _os.environ.get("RAVANA_WEB_ADMIT_DEBUG"):
            print("[web-admit]", dict(reasons), "looked", looked, "added", added)
        return added

    def _learn_from_text(self, text: str, topic: str, source_url: str = "",
                         train_decoder: bool = False) -> int:
        """Extract important keywords from text, add them as concepts, form connections.

        Returns number of new concepts added.
        """
        # Tokenize and count word frequencies
        words = re.findall(r"[a-zA-Z']{3,}", text.lower())
        word_counts = {}
        for w in words:
            wc = w.strip("'")
            if wc not in STOP_WORDS and wc not in WEB_GARBAGE and wc not in INAPPROPRIATE_WORDS and len(wc) >= 3:
                word_counts[wc] = word_counts.get(wc, 0) + 1

        if not word_counts:
            return 0

        # Sort by frequency, take top 30
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        important_words = [w for w, c in sorted_words[:30]]

        # ── PROPOSITIONS from the page ────────────────────────────────
        # This is the half that was missing: the web path added CONCEPTS (graph
        # nodes/edges) and definitions, but never propositions, so nothing it
        # read could be COMPOSED into an answer. Measured over a 4-minute burst:
        # nodes 1550 -> 1812, props rows +0. Facts read from a page have to
        # reach the same store chat writes to, through the same write-time
        # invariant (a row whose evidence does not name its subject is refused).
        try:
            self._learn_propositions_from_text(text, source_url,
                                               topic=topic)
        except Exception:
            pass

        # Always add the topic word
        topic_lower = topic.lower().strip()
        topic_words = [tw for tw in re.findall(r"[a-zA-Z']{3,}", topic_lower) if tw not in STOP_WORDS]
        
        # Clean query topic suffix to find base multi-word concept (LIFC Emulation)
        query_topic = topic_lower
        for suffix in [" definition meaning explained", " definition meaning", " explained overview", " explained with examples", " explained"]:
            if query_topic.endswith(suffix):
                query_topic = query_topic[:-len(suffix)].strip()
                break
        
        if ' ' in query_topic and query_topic not in STOP_WORDS:
            # Never treat a question/sentence frame as a multi-word concept
            # (e.g. "what causes the sun rise"). Such phrases wire back to their
            # own subject and produce self-referential output. Only mint a
            # composite node + topic word when it's a genuine concept phrase.
            if not _is_question_phrase(query_topic):
                self._add_composite_concept(query_topic)
                topic_words = [query_topic] + topic_words
        important_words = topic_words + [w for w in important_words if w not in topic_words]

        # Check which words are new vs known (lock graph reads)
        with self._graph_lock:
            existing_labels = set()
            for nid, node in list(self.graph.nodes.items()):
                if node.label:
                    existing_labels.add(node.label.lower())

            new_count = 0
            existing_labels_before = existing_labels.copy()
            label_to_id = {}
            for nid, node in self.graph.nodes.items():
                if node.label:
                    label_to_id[node.label] = nid

        # Phase 18c: Track source of this learning - use URL when available
        if source_url:
            source_id = hashlib.md5(source_url.encode()).hexdigest()[:16]
        else:
            source_id = hashlib.md5((source_url or topic).encode()).hexdigest()[:16]

        # Add new concepts (locked to prevent graph mutation during save iteration)
        _theta = getattr(self, "_junk_theta", 0.5)
        _k = getattr(self, "_promote_min_sources", 2)
        # The TOPIC of a harvested/ingested text is not a co-occurring token -- it
        # is the subject the text is ABOUT. Such a token arrives with its own
        # definition attached, which is the schema-consistent fast-mapping case
        # (Tse et al. 2011; Kumaran et al. 2016): the fact fills a slot that the
        # text itself supplies. Requiring k corroborating sources for it is a
        # corroboration heuristic standing in for the schema-consistency
        # judgement the fact gate already makes (intake.py:370 consistency()).
        # Measured: with a flat k=2 counter, 384 of 512 harvested subjects sat in
        # the provisional buffer forever and the grounding gate withheld them.
        _topic_lower = topic.lower().strip()
        _topic_words = set(w for w in re.findall(r"[a-zA-Z']{3,}", _topic_lower)
                           if w not in STOP_WORDS)
        for word in important_words:
            # Belt-and-suspenders: never mint a graph node for a question/
            # sentence frame, even if the phrase appeared verbatim in fetched
            # web text. Such nodes self-reference their own subject.
            if _is_question_phrase(word):
                self._concept_sources.setdefault(word, set()).add(source_id)
                continue
            if word in existing_labels:
                # Concept already exists - reinforce by tracking additional source
                self._concept_sources.setdefault(word, set()).add(source_id)
                # Boost edge confidence if concept confirmed by multiple sources
                if len(self._concept_sources[word]) >= 2:
                    nids = self._concept_keywords.get(word, [])
                    for nid in nids:
                        for tid, edge in self.graph.get_outgoing(nid):
                            edge.confidence = min(0.8, edge.confidence + 0.05)
                continue
            # Schema-consistent fast mapping: the text's own subject is admitted
            # on first sight, because the text supplies the slot it fills.
            # Corroboration remains the route for every other token.
            _fast_map = word.lower() in _topic_words
            # Round 4 (C1): write-time consolidation gate (hippocampal filter).
            # A scraped token is NOT admitted to the permanent graph on first
            # sight. It must clear the learned/structural junk_score AND be
            # reactivated across >= k DISTINCT sources (the provisional buffer
            # is the "hippocampus" — never read by the DMN weaver). This stops
            # one-shot junk (website names, POS-tag fragments, hash-vector OOV)
            # from polluting the concept graph that the creative weaver pulls.
            # GloVe vector if available, else hash-based random (used for the
            # junk_score magnitude signal and for promotion).
            vec = self._glove_vector(word)
            _mag = None
            if vec is None:
                h = hash(word) % 50000
                vr = np.random.RandomState(h + 100)
                vec = vr.randn(self.dim).astype(np.float32) * 0.1
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec /= norm
                _mag = float(norm) if norm > 0 else 0.0
            else:
                _mag = float(np.linalg.norm(vec))
            _js = junk_score(word, glove_mag=_mag)
            if _js >= _theta:
                # Clear junk: never integrate (not even provisionally tracked,
                # so it cannot accumulate fake reactivation counts).
                # Round 5 (D1): self-label this token as junk (decayed trace).
                try:
                    from ravana.chat.junk_scorer import record_label
                    record_label(word, "junk", glove_mag=_mag,
                                 meta={"degree": 0, "source_count": 1, "glove_mag": _mag})
                except Exception:
                    pass
                continue
            # Not junk -> route through the provisional buffer by distinct source.
            _prov = getattr(self, "_provisional_nodes", None)
            if _prov is None:
                self._provisional_nodes = _prov = {}
            if _fast_map:
                # Schema-consistent fast mapping (Tse et al. 2011): the token is
                # the subject this very text describes, so the slot it fills is
                # supplied by the text itself. Admit on first sight; the junk
                # pre-filter above still applies, so unambiguous junk is never
                # admitted by this route.
                with self._graph_lock:
                    node = self.graph.add_node(vector=vec, label=word)
                if node is None:
                    continue
                label_to_id[word] = node.id
                self._concept_keywords[word] = self._concept_keywords.get(word, []) + [node.id]
                self._concept_labels.add(word.lower())
                existing_labels.add(word)
                self._concept_sources.setdefault(word, set()).add(source_id)
                _prov.pop(word, None)
                new_count += 1
                try:
                    from ravana.chat.junk_scorer import record_label
                    record_label(word, "promoted", glove_mag=_mag,
                                 meta={"degree": 1, "source_count": 1,
                                       "glove_mag": _mag, "route": "fast_map"})
                except Exception:
                    pass
                continue
            if word in _prov:
                _prov[word].add(source_id)
                # Reactivation across >= k distinct sources -> promote to the
                # permanent graph (consolidation).
                if len(_prov[word]) >= _k:
                    with self._graph_lock:
                        node = self.graph.add_node(vector=vec, label=word)
                    if node is None:
                        continue
                    label_to_id[word] = node.id
                    self._concept_keywords[word] = self._concept_keywords.get(word, []) + [node.id]
                    self._concept_labels.add(word.lower())
                    existing_labels.add(word)
                    self._concept_sources[word] = set(_prov[word])
                    _prov.pop(word, None)
                    new_count += 1
                    # Round 5 (D1): self-label this token as promoted
                    # (consolidated trace -> positive oracle).
                    try:
                        from ravana.chat.junk_scorer import record_label
                        record_label(word, "promoted", glove_mag=_mag,
                                     meta={"degree": 1, "source_count": len(self._concept_sources[word]),
                                           "glove_mag": _mag})
                    except Exception:
                        pass
                continue
            else:
                # First sighting of a non-junk token: hold in provisional buffer.
                _prov[word] = {source_id}
                continue

        # Form connections between co-occurring important words
        # Words that appear together in the article get edges
        article_words_lower = [w for w in re.findall(r"[a-zA-Z']{3,}", text.lower())
                              if w not in STOP_WORDS and len(w.strip("'")) >= 3]
        # Get unique important words that appear in the text (scans for both single and multi-word concepts)
        present_important = []
        for w in important_words:
            if ' ' in w:
                if w in text.lower():
                    present_important.append(w)
            else:
                if w in article_words_lower:
                    present_important.append(w)
        present_important = list(set(present_important))

        with self._graph_lock:
            for i in range(len(present_important)):
                for j in range(i + 1, len(present_important)):
                    w1, w2 = present_important[i], present_important[j]
                    nid1 = label_to_id.get(w1)
                    nid2 = label_to_id.get(w2)
                    if nid1 is not None and nid2 is not None:
                        # Don't duplicate existing edges, just boost weight
                        existing = self.graph.get_edge(nid1, nid2)
                        if existing is None:
                            weight = max(0.3, min(0.7, 0.2 + word_counts.get(w1, 1) * word_counts.get(w2, 1) * 0.001))
                            self.graph.add_edge(nid1, nid2, weight=weight, relation_type="semantic")
                        else:
                            existing.weight = min(0.9, existing.weight + 0.05)

        # Connect new words to existing related concepts via vector similarity
        # Only do this for the topic word and first 2 important words (others
        # rely on co-occurrence edges, which are more topically coherent)
        with self._graph_lock:
            for word in important_words[:10]:
                nid = label_to_id.get(word)
                if nid is None:
                    continue
                node = self.graph.get_node(nid)
                if node is None:
                    continue
                edge_count = 0
                # FAISS/vectorized: matrix multiply instead of per-node loop
                if self.graph._vectors_dirty or self.graph._vector_matrix_normed is None:
                    self.graph._rebuild_vector_matrix()
                if self.graph._vector_matrix_normed is not None and len(self.graph._node_id_order) > 0:
                    vec_norm = node.vector / (np.linalg.norm(node.vector) + 1e-15)
                    # Issue 2: canonical-dimension guard before the matrix
                    # multiply. If the stored matrix is wider than this node
                    # (stale mixed-era graph), skip similarity instead of
                    # throwing matmul: size N != 64 and corrupting the thread.
                    if vec_norm.shape[0] == self.graph._vector_matrix_normed.shape[1]:
                        all_sims = self.graph._vector_matrix_normed @ vec_norm.astype(np.float32)
                    
                    # Find candidate nodes with similarity > 0.45
                    candidates = []
                    for idx in np.where(all_sims > 0.45)[0]:
                        existing_nid = self.graph._node_id_order[idx]
                        if existing_nid == nid or existing_nid not in self.graph.nodes:
                            continue
                        existing_node = self.graph.get_node(existing_nid)
                        if existing_node is None or existing_node.vector is None:
                            continue
                        if existing_node.label and existing_node.label in important_words:
                            continue
                        candidates.append((existing_nid, float(all_sims[idx]), existing_node.label))
                    
                    # Wire at most the top-8 candidates to avoid over-wiring
                    candidates.sort(key=lambda x: x[1], reverse=True)
                    for existing_nid, sim, label in candidates[:8]:
                        if self.graph.get_edge(nid, existing_nid) is None:
                            weight = max(0.25, min(0.5, sim * 0.5))
                            # DEPRECATED MEASUREMENT (docs/TYPING_ACCURACY_IS_CIRCULAR.md):
                            # `_infer_relation_type` is a semantic-direction proxy
                            # scored 0/32 on independent labels. It is kept here
                            # only so existing learned edges stay reproducible;
                            # the label it produces is not evidence and must not be
                            # treated as a committed relation. New typed edges
                            # should come from the definition text
                            # (docs/DEFINITION_PROPOSITION.md).
                            inf_type, _ = self._infer_relation_type(word, label, "semantic")
                            self.graph.add_edge(nid, existing_nid, weight=weight,
                                                relation_type=inf_type)
                            edge_count += 1
                # Guarantee at least one connection for the topic word
                if edge_count == 0 and word == important_words[0]:
                    best_sim = 0.0
                    best_nid = None
                    best_label = None
                    for existing_nid, existing_node in list(self.graph.nodes.items()):
                        if existing_nid == nid or existing_node.label in important_words:
                            continue
                        if existing_node.vector is not None and node.vector is not None:
                            sim = float(np.dot(node.vector, existing_node.vector))
                            if sim > best_sim:
                                best_sim = sim
                                best_nid = existing_nid
                                best_label = existing_node.label
                    if best_nid is not None and best_label is not None:
                        weight = max(0.25, min(0.4, best_sim * 0.5))
                        # DEPRECATED MEASUREMENT -- see the note above.
                        # Label is not evidence; kept for reproducibility.
                        inf_type, _ = self._infer_relation_type(word, best_label, "semantic")
                        self.graph.add_edge(nid, best_nid, weight=weight, relation_type=inf_type)

        # Train neural decoder on article text (unsupervised next-word prediction)
        # Gated by train_decoder: skipped on the synchronous turn's critical path
        # (Phase 19d) so a long article can't stall the user turn; the background
        # learning thread calls learn_from_web(train_decoder=True) to still enrich
        # the LM off the critical path.
        if train_decoder and self.neural_decoder is not None and self._decoder_vocab_built:
            with self._vocab_lock:
                # Build graph walk conditioning from the article's important words
                article_words = re.findall(r"[a-zA-Z']{3,}", text.lower())
                cond_embs = self._build_conditioning_for_text(topic, article_words)

                # Expand decoder vocab with newly added concepts (lock graph read)
                with self._graph_lock:
                    new_labels = [n.label for nid, n in list(self.graph.nodes.items())
                                  if n.label and n.label.lower() not in self._decoder_word_to_idx
                                  and n.label.lower() not in ('<pad>', '<unk>', '<bos>', '<eos>')]
                if new_labels:
                    self._expand_decoder_vocab(new_labels[:500])

                # FIX: Deduplicate web text before training — remove repeated sentences
                sentences = [s.strip() for s in text.split('.') if len(s.strip()) > 20]
                seen_sents = set()
                unique_sents = []
                for s in sentences:
                    key = s.lower().strip()[:60]
                    if key not in seen_sents:
                        seen_sents.add(key)
                        unique_sents.append(s)
                clean_text = '. '.join(unique_sents)

                # FIX: Expand vocab selectively — only add words appearing >=3 times
                with self._graph_lock:
                    new_labels_all = [n.label for nid, n in list(self.graph.nodes.items())
                                      if n.label and n.label.lower() not in self._decoder_word_to_idx
                                      and n.label.lower() not in ('<pad>', '<unk>', '<bos>', '<eos>')]
                    if new_labels_all:
                        # Only add words seen >=3 times in the original text
                        text_counts = {}
                        for w in re.findall(r"[a-zA-Z']{3,}", text.lower()):
                            wc = w.strip("'")
                            text_counts[wc] = text_counts.get(wc, 0) + 1
                        frequent_labels = [l for l in new_labels_all if text_counts.get(l.lower(), 0) >= 3]
                        self._expand_decoder_vocab(frequent_labels[:200])

                # FIX: Use freeze_core=True for web learning — only update word embeddings
                # and output_proj, not the core GRU/attention. This prevents web noise
                # from corrupting the core language model.
                err, trained = self.neural_decoder.train_on_text(
                    clean_text, self._decoder_word_to_embed, self._decoder_word_to_idx,
                    conditioning_embs=cond_embs, freeze_core=True)
                if trained > 0:
                    self._decoder_web_training_count += trained
                    self._decoder_training_count += trained
                # Single additional pass (was 30, already reduced to 2, now 1 with freeze_core)
                if trained > 0:
                    for _ in range(1):
                        err2, trained2 = self.neural_decoder.train_on_text(
                            clean_text, self._decoder_word_to_embed, self._decoder_word_to_idx,
                            conditioning_embs=cond_embs, freeze_core=True)
                        self._decoder_web_training_count += trained2
                        self._decoder_training_count += trained2
                    self.neural_decoder.sleep_cycle()

        # Extract definitional knowledge (ATL convergence zone)
        if text:
            self._extract_definitions(text, topic)

        # ---- Event Schema Discovery from Web Text (BEFORE return) ----
        # Check if we have an event_schema_lib and the topic text contains
        # process/event descriptions that can be extracted as event schemas
        if hasattr(self, 'event_schema_lib') and text and topic:
            try:
                discovered_schema = self.event_schema_lib.discover_from_text(text, topic)
                if discovered_schema is not None:
                    if self._trace_enabled:
                        print(f"  [schema] Discovered event schema for '{topic}' from web text")
            except Exception as e:
                if self._trace_enabled:
                    print(f"  [schema] Discovery error: {e}")

        # ---- C-lite: additive OpenIE fact-writing into the typed graph ----
        # Mirrors the ChatInterface/WebLearner C-lite path. ADDITIVE: lives
        # alongside the existing co-occurrence learning and can never break it
        # (any failure is swallowed). Writes typed 'web_fact' edges (is_a,
        # causes, has_property, ...) derived from the same text. No dimensionality
        # change — facts need a graph (which exists), not binding.
        try:
            if text:
                w2g = self._get_web_to_graph()
                if w2g is not None:
                    w2g.learn_text(text, source_url=source_url or topic)
                    # Triplet-inference feed (Phase 4): the same OpenIE facts
                    # also update the learned relational statistics
                    # (transitivity/symmetry/inverse). Additive + fail-safe.
                    if getattr(self, "triplet_op", None) is not None:
                        try:
                            for _f in w2g.openie.extract(text, max_facts=50):
                                self.triplet_op.ingest_openie_fact(_f)
                        except Exception:
                            pass
        except Exception as _e:
            if getattr(self, "_trace_enabled", False):
                print(f"  [C-lite] suppressed error: {_e}")

        return new_count


    def _learn_from_snippets(self, query: str, snippets: List[str]) -> str:
        """Learn from search snippet text when article fetch fails."""
        combined = f"{query} " + " ".join(snippets[:3])
        count = self._learn_from_text(combined, query, source_url=query)
        if count > 0:
            return f"learned {count} new things about {query} from search snippets"
        return f"read about {query} but already knew those words"

    # Phrases that mark a "definition" candidate as listicle / social-media junk
    # rather than a genuine encyclopedic definition (e.g. "Cleopatra: a brat?
    # These 5 women in history were the OG brat girls..."). Rejecting these keeps
    # the response generator from surfacing garbage as a learned fact.
    _DEFINITION_JUNK = (
        "brat", "og brat", "girls)", "women in history", "these 5", "these 10",
        "you won't believe", "you wont believe", "tiktok", "meme", "dumbass",
        "shut up", "get outta here", "watch the", "here's why", "here is why",
        "will blow your", "goes hard", "no cap", "bestie", "bestie,",
    )

    def _definition_acceptable(self, subject: str, definition: str, def_has_inappropriate: bool = False, pattern_matched: bool = False) -> bool:
        """Decide whether a candidate definition should be stored.

        Issue 1 (OFC Coherence Gating): for subjects present in GloVe we require
        a minimum semantic coherence between subject and definition. But many
        legitimate subjects (e.g. 'blockchain', 'cleopatra') are OUT OF VOCAB
        (OOV) — their GloVe vector is None, so the coherence score collapses to
        0.00 and every good definition gets wrongly rejected. In that case the
        relevance is already guaranteed by the extraction pattern (the subject
        literally appears in the definition sentence), so we fall back to the
        cleanliness check instead of the unmeasurable coherence gate.

        The same guarantee holds when the definition was extracted by a
        HIGH-CONFIDENCE structural pattern ("X is also known as Y" /
        "Y is called X"): the pattern itself asserts the relation, so the
        definition is relevant by construction even when GloVe cosine is ~0
        (e.g. "blockchain" vs "distributed ledger technology" are orthogonal in
        GloVe but the pattern match is authoritative). For such pattern-matched
        definitions we trust the cleanliness check and skip the strict coherence
        gate. The strict gate is still applied to free-floating web sentences
        that were NOT pattern-matched (those need the coherence check to avoid
        storing incoherent junk).
        """
        coherence = self._definition_coherence_score(subject, definition)
        # The engine always provides _glove_vector, but be tolerant: in stripped
        # harnesses (e.g. test mocks) or when embedding is unavailable, a missing
        # callable is equivalent to an OOV subject — fall back to the cleanliness
        # check rather than raising AttributeError.
        try:
            glove_fn = getattr(self, "_glove_vector", None)
            subj_vec = glove_fn(subject) if callable(glove_fn) else None
        except Exception:
            subj_vec = None
        if subj_vec is None:
            # OOV subject — cannot measure coherence; trust the pattern match
            # plus the inappropriate-word override.
            return not def_has_inappropriate
        if pattern_matched:
            # High-confidence structural pattern ("also known as" / "called"):
            # the relation is asserted by the match itself, so relevance is
            # guaranteed. Accept a clean (non-inappropriate) definition even when
            # GloVe coherence is ~0 (orthogonal synonyms). This closes the
            # pre-existing leak where canonical synonyms were wrongly rejected.
            if not def_has_inappropriate:
                return True
            return False
        return (coherence > 0.15 or (coherence > 0.05 and not def_has_inappropriate))

    # M7: a stored fact must ASSERT something — it needs a copula or defining
    # verb (is/are/was/were/means/refers/describes/occurs). A bare noun phrase
    # ("gravitational attraction between masses") is structurally not a
    # definition even though it is clean and coherent; the vmPFC/mPFC reality
    # monitor rejects it as not-asserted. The regex/heuristic extraction paths
    # already produce only copula-bearing text, so this is a backstop at the
    # store gate (NOT inside _definition_looks_clean, which is also called on
    # post-verb predicates that legitimately lack a copula).
    _DEFINITION_PREDICATE = re.compile(
        r"\b(is|are|was|were|be|been|being|means?|refers?\s+to|describes?|"
        r"occurs?|happens?|defined\s+as|represents?|signifies?|constitutes?|"
        r"denotes?)\b", re.IGNORECASE)

    def _definition_has_predicate(self, definition: str) -> bool:
        """True if `definition` asserts something (carries a copula/defining verb)."""
        if not definition:
            return False
        return bool(self._DEFINITION_PREDICATE.search(definition))

    def _definition_quality(self, definition: str) -> float:
        """Heuristic quality score (higher = better stand-alone definition).

        The extraction code tends to keep the *longest* match, which often
        overwrites a clean lead sentence ("a distributed ledger...") with a
        grammatically broken fragment ("not unalterable, since blockchain
        forks are possible..."). We down-rank fragments so the most
        self-contained, definition-like candidate is retained.
        """
        if not definition:
            return -1.0
        d = definition.lower()
        # MEASURED DEFECT: the extractor stored Wikipedia DISAMBIGUATION pages
        # as definitions. Measured in weights/ravana_weights.pkl:
        #   rains   -> "a Danish outerwear brand headquartered in Aarhus, Denmark"
        #   battery -> "Battery most often refers to:Electric battery, ..."
        #   moon    -> "the only natural satellite of Earth"
        # A disambiguation page lists OTHER topics that share the name; it says
        # nothing about the subject. These poisoned three of the thinking
        # probes, which then answered with a raw snippet instead of reasoning.
        #
        # Penalise the disambiguation markers so a real definition always
        # outranks them, and so a stored disambiguation value is repairable.
        for _marker in ("most often refers to", "topics referred to by the same",
                        "may refer to", "may also refer to", "disambiguation",
                        "is the name of", "are topics referred to"):
            if _marker in d:
                return -1.0
        # MEASURED: the first guard missed the value actually stored for
        # `rains` -- "a Danish outerwear brand headquartered in Aarhus, Denmark"
        # scored 1.500, HIGHER than the real definition (1.200), because it
        # opens with an article + noun and is short. It is a disambiguation
        # entry for a DIFFERENT topic that happens to share the name.
        #
        # A definition of the subject does not name a foreign place or a
        # company as its head. Reject a definition whose head is a proper-noun
        # organisation/place marker.
        for _marker in ("headquartered in", "brand headquartered",
                        "based in", "commonly known as", "also known as",
                        "trading as", "formerly known as"):
            if _marker in d:
                return -1.0
        # Start from a neutral baseline and reward canonical definition shape.
        score = 0.0
        # Canonical definitions open with an article + noun phrase ("a process",
        # "a mineral", "a distributed ledger") and are concise.
        if re.match(r"^(a|an|the)\s+[a-z]", d):
            score += 1.0
            if len(definition) <= 90:
                score += 0.5
        # MEASURED DEFECT: the article bonus is the ONLY positive term, so a
        # perfectly good definition that opens with the subject's own noun
        # ("water that falls from the sky as drops") scores 0.0 -- exactly the
        # same as a junk fragment. Because the overwrite guard requires
        # STRICTLY greater quality, an equal-score replacement never happens
        # and a bad stored value is permanent.
        #
        #   stored: "teeming with life for guests to discover..."   quality 0.0
        #   fresh : "water that falls from the sky as drops"        quality 0.0
        #   -> no overwrite, bad value survives every re-learn.
        #
        # Reward a self-contained noun-phrase start generally, so a
        # subject-headed definition is not tied with noise.
        #
        # The first version of this patch matched ANY short lowercase start and
        # gave "coming, hour by hour and day by day" the same 1.2 -- a trailing
        # fragment with no verb. Require a finite verb so a clause, not a
        # caption, is needed.
        elif (re.match(r"^[a-z][a-z\s'-]{2,60}\b", d)
              and re.search(r"\b(is|are|was|were|has|have|falls?|forms?|"
                            r"occurs?|happens?|consists?|means?|refers?|"
                            r"contains?|produces?|causes?|comes?|makes?|"
                            r"falling|fallen|formed|made|composed|"
                            r"descended|descending)\b", d)):
            score += 0.8
            if len(definition) <= 90:
                score += 0.4
        # GENUS-DIFFERENTIA is the canonical shape a human would call a
        # definition: "X is a KIND of thing". Measured: "quartz is formed by
        # crystallizing from molten magma" (a process note) outranked "Quartz is
        # a hard mineral composed of silica", so a re-learn replaced the better
        # one. Reward the categorical form explicitly.
        if re.search(r"\b(is|are)\s+(a|an)\s+[a-z]", d):
            score += 0.6
        # A definition PREDICATES ITS SUBJECT. Measured: "the reasons it is used
        # to create quartz countertops, which are a man-made product" scored 1.5
        # against a real quartz definition's 0.8, so a web-learning round
        # overwrote the good one. It opens with an article, which the shape bonus
        # rewards, but its copula is about "it", not about the head noun: the
        # sentence is a fragment of a discussion of something else.
        if re.search(r"\b(it|they|this|these|which|who|he|she)\s+"
                     r"(is|are|was|were|has|have)\b", d[:90]):
            score -= 1.2
        # Fragments that open with a conjunction / conjunctive adverb / pronoun
        # are run-on clauses, not self-contained definitions.
        if re.match(r"^(but|and|so|thus|therefore|hence|however|moreover|"
                    r"furthermore|consequently|in addition|for example|"
                    r"this|these|such|it is|they are|because|although|while|"
                    r"since|when|if|not)\b", d):
            score -= 1.0
        # History/etymology framings describe origin, not essence.
        if re.match(r"^(discovered|invented|founded|coined|introduced|"
                    r"developed|first|originally|initially)\b", d):
            score -= 0.8
        # Approximative / clause-laden fragments are rarely canonical.
        if re.search(r"whereas|however|~|\b\d+%|not just|\bwho showed\b", d):
            score -= 0.5
        # Overly long definitions tend to be run-on sentences.
        if len(definition) > 120:
            score -= 0.3
        # M7: low alphabetic ratio → the fragment is mostly symbols /
        # punctuation / numbers (a table cell, a LaTeX expression, a citation
        # list). A clean existing definition should beat a marginal fragment.
        _alpha = sum(1 for ch in definition if ch.isalpha())
        _ratio = _alpha / max(len(definition), 1)
        if _ratio < 0.5:
            score -= 1.0
        elif _ratio < 0.6:
            score -= 0.4
        # MEASURED DEFECT (P3 probe, 2026-12-08): the brevity bonus INVERTED
        # the ranking — "Basalt is a thing." scored 1.200 (short clause bonus)
        # while the real definition ("...a dark fine-grained volcanic rock
        # that forms from rapid cooling of lava...") scored 0.800. Because
        # every overwrite guard requires strictly greater quality, the
        # content-free value then beat every real replacement forever, and
        # the same inversion also let the rehydrator and the web-mirror path
        # keep the empty one.
        #
        # A definition must DISCRIMINATE (information, not shape): the
        # predicate has to say something beyond the subject. Score the
        # content words after the copula and penalise definitions that add
        # nothing — one content word or none ("is a thing", "is stuff").
        # Fail-open: if the clause cannot be parsed, leave the score alone.
        try:
            _post = re.split(r"\b(?:is|are|was|were|means?|refers?\s+to)\b", d,
                             maxsplit=1)
            if len(_post) == 2:
                _tails = [w for w in re.findall(r"[a-z][a-z'-]+", _post[1])
                          if len(w) > 2 and w not in STOP_WORDS
                          and w not in _DEFN_PLACEHOLDER]
                if len(_tails) <= 1:
                    score -= 0.6
        except Exception:
            pass
        return score

    # ── Structural reality-monitoring (OFC/mPFC source-monitoring) ──────────
    # The semantic coherence gate (Issue 1) only checks GloVe similarity, so a
    # fragment of *non-linguistic* text that happens to sit next to a coherent
    # definition ("Freestar.config.enabled_slots.push( ); Trust psychology is…")
    # sails through. Biology rejects this at the source-monitoring stage: the
    # vmPFC/mPFC reality monitor distinguishes a genuinely perceived utterance
    # from externally-derived junk before it is accepted as a "memory"
    # (Johnson, Hashtroudi & Lindsay 1993; Schnider spontaneous confabulation;
    # Hebscher et al. 2015 — monitoring vs control dissociation). We mirror that
    # with a STRUCTURAL check: code/script/CSS fragments are not language and
    # must be stripped or rejected outright.
    _CODE_CALL = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*){1,}\s*\([^)]*\)")
    _CODE_CHAIN = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*){2,}")
    # GTM/analytics IIFE loader: (function(w,d,s,l,i){...})(window,document,
    # 'script','dataLayer','GTM-XXXX'); — the single most common piece of junk
    # that rides in on a failed deep-read and must never be stored as a
    # "learned definition". Catches both the parenthesised-function-expression
    # call and the trailing ;-terminated invocation.
    _CODE_IIFE = re.compile(
        r"\(\s*function\s*\([^)]*\)\s*\{?.*?\}\s*\)\s*\("
        r"|\(function\s*\([^)]*\)\s*\)\s*\(\s*window",
        re.IGNORECASE | re.DOTALL)
    _CODE_PUNCT = re.compile(r"[;{}\[\]<>]")
    _CODE_KEYWORD = re.compile(
        r"\b(function|var|let|const|import|export|return|console|window|"
        r"document|enabled_slots|undefined|null|gtm|gtag|datalayer|"
        r"googletagmanager|_gaq|gtag\.js|analytics|addEventListener|"
        r"createElement|appendChild|getElementById|setTimeout)\b", re.IGNORECASE)
    # Literal tracking-ID / container tokens (GTM-XXXX, gtm_p3x3vt7, UA-XXXX-Y).
    _CODE_TRACKING = re.compile(
        r"\b(GTM-[A-Z0-9]{4,}|gtm_[a-z0-9]+|UA-\d{4,}-\d+|G-[A-Z0-9]{6,})\b",
        re.IGNORECASE)
    _HTML_TAG = re.compile(r"<[^>]+>")

    # ── M7: non-linguistic residue (brain-analog: vmPFC/mPFC source
    # monitoring must judge STRUCTURAL plausibility of a retrieved "memory",
    # not just semantic fit — Johnson, Hashtroudi & Lindsay 1993; Schnider
    # spontaneous confabulation; Hebscher et al. 2015). A Markdown table, a
    # LaTeX expression, a citation bracket [12], or a bullet/numbered list
    # artefact is NOT a linguistic proposition about the concept, yet the
    # semantic coherence gate would happily store it. ──
    _NONLING_TABLE_ROW = re.compile(r"^\s*\|[^\n]*\|[^\n]*\|\s*$", re.MULTILINE)
    _NONLING_TABLE_DIV = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]+\|?\s*$", re.MULTILINE)
    _NONLING_LATEX = re.compile(r"\$[^$\n]{0,80}\$|\\\(.*?\\\)|\\\[.*?\\\]")
    _NONLING_CITE = re.compile(r"\[\d+\]")          # [12] citation brackets
    _NONLING_BULLET = re.compile(r"^\s*[-*•·▪]\s+", re.MULTILINE)
    _NONLING_NUMPREFIX = re.compile(r"^\s*\d+[\.\)]\s+", re.MULTILINE)

    def _strip_code_fragments(self, text: str) -> str:
        """Remove non-linguistic code/script/CSS residue from a candidate
        definition, returning the cleaned remainder (empty string if nothing
        linguistic remains). Idempotent. This is the structural half of the
        OFC reality monitor: keep the perceived utterance, drop the junk that
        rode in with it (e.g. a leading ``Freestar.config…push( );``)."""
        if not text:
            return text
        s = text
        s = self._HTML_TAG.sub(" ", s)
        s = self._CODE_CALL.sub(" ", s)
        s = self._CODE_CHAIN.sub(" ", s)
        s = self._CODE_IIFE.sub(" ", s)
        s = self._CODE_TRACKING.sub(" ", s)
        s = s.replace("=>", " ")
        s = self._CODE_PUNCT.sub(" ", s)
        s = self._CODE_KEYWORD.sub(" ", s)
        # M7: drop other non-linguistic residue (Markdown tables, LaTeX,
        # citation brackets, bullet / numbered-list artefacts) so a retrieved
        # fragment that is structurally not a proposition can't masquerade as
        # a definition. Keep the linguistic remainder.
        s = self._NONLING_TABLE_ROW.sub(" ", s)
        s = self._NONLING_TABLE_DIV.sub(" ", s)
        s = self._NONLING_LATEX.sub(" ", s)
        s = self._NONLING_CITE.sub(" ", s)
        s = self._NONLING_BULLET.sub(" ", s)
        s = self._NONLING_NUMPREFIX.sub(" ", s)
        s = re.sub(r"\s{2,}", " ", s).strip().strip(".,;:- ")
        return s

    def _contains_code_fragment(self, text: str) -> bool:
        """True if `text` still carries non-linguistic code/script/structural residue."""
        if not text:
            return False
        return bool(
            self._HTML_TAG.search(text)
            or self._CODE_CALL.search(text)
            or self._CODE_CHAIN.search(text)
            or self._CODE_IIFE.search(text)
            or self._CODE_TRACKING.search(text)
            or self._CODE_PUNCT.search(text)
            or self._CODE_KEYWORD.search(text)
            or "=>" in text
            or self._NONLING_TABLE_ROW.search(text)
            or self._NONLING_TABLE_DIV.search(text)
            or self._NONLING_LATEX.search(text)
            or self._NONLING_CITE.search(text)
            or self._NONLING_BULLET.search(text)
            or self._NONLING_NUMPREFIX.search(text)
        )

    def _definition_looks_clean(self, text: str) -> bool:
        """Reject obviously non-definitional junk sentences."""
        if not text:
            return False
        low = text.lower()
        # Structural reality-monitoring: a definition that is actually a code
        # fragment, script residue, or HTML is not language — reject it so it
        # can never be surfaced as RAVANA's "knowledge" of a concept.
        if self._contains_code_fragment(text):
            return False
        if any(tok in low for tok in self._DEFINITION_JUNK):
            return False
        # A real definition predicate rarely opens with a conjunction or
        # first/second-person chatter.
        if re.match(r"^\s*(but|and|so|because|i |you |we |they )\b", low):
            return False
        # Reject history/etymology framings — these describe the subject's
        # origin, not what it fundamentally *is* (e.g. "discovered in 1779 by
        # Jan Ingenhousz...", "first coined in 1899...").
        if re.match(r"^\s*(discovered|invented|founded|coined|introduced|"
                    r"developed|first\b|originally\b|initially\b)\b", low):
            return False
        # M7: structural source-monitoring (vmPFC/mPFC reality monitor — a
        # retrieved "memory" must be structurally a proposition, not just
        # semantically coherent). Reject fragments that are mostly
        # punctuation / non-alphabetic, or that are a newline-heavy list of
        # artefacts (Markdown rows, bullet lines) with no real sentence.
        _alpha = sum(1 for ch in text if ch.isalpha())
        if len(text) > 0 and _alpha / len(text) < 0.6:
            return False
        if "\n" in text and len([ln for ln in text.splitlines()
                                 if ln.strip() and not ln.strip().startswith(("|", "-", "*", "•", "·", "▪", "#"))]) == 0:
            return False
        # A stored fact should assert something — require at least one
        # alphabetic token longer than 2 chars forming a real word. The
        # extraction regex patterns (is/are/refers to/means/...) already
        # enforce a copula/defining verb for the main store path; this is a
        # backstop so a bare symbol/list fragment can never be stored.
        if not re.search(r"[A-Za-z]{3,}", text):
            return False
        return True

    # ── Definition-text sanitiser ───────────────────────────────────────────
    # ROOT CAUSE of the "Add to word list / collocation" garbage leak (Q9-style):
    # WEB_GARBAGE is only used as a *concept-key* filter (chain_walker /
    # web_learning extractor), so it never touches the *text* of a stored
    # definition. Dictionary-learner pages (Cambridge, Oxford Learner's) ship
    # UI chrome ("Add to word list", "collocation", "Your browser doesn't...")
    # that survives into the emitted fact. This cleans the text and rejects a
    # definition that is fundamentally a UI fragment.
    _DEFINITION_UI_RESIDUE = (
        "add to word list", "word list", "collocation", "collocations",
        "browse thesaurus", "your browser doesn't", "britannica.com",
        "dictionary.com", "cambridge dictionary", "oxford learner",
        "learner's dictionary", "a1 b1 c1", "c2 b2", "translations of",
        "click to listen", "listen to", "play audio", "sign in",
        "your score", "multiple choice", "got it right", "example sentences",
        "examples of", "i.e.", "e.g.", "see more", "more example",
        "essential british", "essential american", "powered by",
        "learn more", "read more", "find out more", "see full entry",
        "full article", "continue reading", "show more", "view source",
        "this page is a", "was this page helpful", "did this help",
        # B6: high-precision SEO / UI chrome that leaks into raw snippets
        # as fragment residue (not content). These are structural UI
        # strings, so removing them is perceptual-buffer cleaning, not
        # fact editing.
        "foire aux questions", "table of contents", "related articles",
        "related posts", "you may also like", "popular articles",
        "at paris brain institute", "paris brain institute",
        "privacy policy", "terms of service", "cookie policy",
        "print this page", "subscribe to", "newsletter",
        "advertisement", " sponsored content", "all rights reserved",
        "last updated", "page last modified",
    )

    # B6-EXT (perceptual-buffer body cleaning): structural UI/section
    # boilerplate that appears EMBEDDED in a snippet body (not at the
    # leading edge like bylines/datelines). These match format/shape
    # signatures of SEO / section-heading chrome, NOT factual claims, so
    # removing them is predictive-coding buffer cleaning (Friston 2010),
    # never hardcoding knowledge. Applied globally so every caller
    # (direct-answer, decompose sub-answer, stored definition) benefits.
    _DEFINITION_BODY_BOILERPLATE = (
        # Bare byline/dateline signature embedded mid-body: "Greg Miller May
        # 2010", "Jane Doe July 8, 2025". A Capitalized "Firstname Lastname"
        # followed by a month name and a year is overwhelmingly author/date
        # metadata, not prose (you don't write "Greg Miller May 2010" as a
        # sentence). CASE-SENSITIVE so ordinary lowercase names in prose are
        # untouched.
        (r"[A-Z][a-z]+\s+[A-Z][a-z]+\s+(?:January|February|March|April|May|"
         r"June|July|August|September|October|November|December)\.?"
         r"(?:\s+\d{1,2},?)?\s+\d{4}", 0),
        # Institution-label shape mid-sentence ("Paris Brain Institute",
        # "Max Planck Institute"). Proper-noun phrases are fully capitalized, so
        # every word up to the keyword must be Capitalized -- no lowercase gap
        # words and CASE-SENSITIVE (re.IGNORECASE would let "centre" match the
        # keyword via a lowercase body word, deleting real content).
        (r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Institute|University|Foundation|"
         r"Laboratory|Clinic|Centre|Center|Academy)\b", 0),
        # Heading-stack artifact: a Title-Case phrase followed by a CAPITALIZED
        # past-participle verb then a prepositional tail ("Neural networks
        # Threatened by several factors"). The participle is the key: in normal
        # prose the verb is lowercase ("the brain stores", "gravity is the force
        # by which") so it never matches. CASE-SENSITIVE for the same reason as
        # the institution pattern.
        (r"[A-Z][a-z]+(?:\s+[a-z]+)+\s+(?:Threatened|Accompanied|Surrounded|"
         r"Wrapped|Paired|Coupled|Combined)\s+(?:by|with|to|in|for)\s+[a-z]", 0),
        # Embedded SEO section headers / helper chrome (case-insensitive is fine
        # -- these are specific phrases, never a structural capital signal).
        (r"(?:Related articles|Related posts|You may also like|Popular articles|Featured|Trending|"
         r"Recommended for you|More from|About the author|Disclosure|Sponsored content|Was this helpful|Was this page helpful)\b",
         re.IGNORECASE),
        # Social-share rail chrome embedded mid-body ("Share Copy link Email
        # SMS Facebook X Reddit LinkedIn Bluesky Print Add as preferred
        # source"). Match a RUN of >=2 consecutive UI/social-action tokens
        # (only whitespace/punctuation between) so it strips the whole rail but
        # never bridges real prose ("share this with you by email" has
        # non-UI words between, so it is not a run and survives).
        (r"\b(?:Share|Copy link|Email|SMS|Facebook|Twitter|X|Reddit|LinkedIn|"
         r"Bluesky|Print|Add as preferred source|Bookmark|Save|Cite)(?:\s+"
         r"(?:Share|Copy link|Email|SMS|Facebook|Twitter|X|Reddit|LinkedIn|"
         r"Bluesky|Print|Add as preferred source|Bookmark|Save|Cite))+\b",
         re.IGNORECASE),
        # "Share this" UI-chrome (imperative social button: "Share this
        # article / page / post / story / entry / link", or "Share this on
        # ..."). Must NOT match the ordinary verb phrase "I want to share this
        # with you" -- so anchor to the UI-chrome continuation (a content noun
        # or a share-target preposition), never to a prose continuation like
        # "with you". Precision over recall: dropping real prose is worse than
        # leaving one stray button label.
        (r"\bshare this (?:article|page|post|story|entry|link|on|via|—|:)\b",
         re.IGNORECASE),
        # Truncated parenthetical fragments anywhere in the body
        # (e.g. "(.", "(. )", "(. .)").
        (r"\(\s*[.\s)]*\s*\)", re.IGNORECASE),
    )

    def _sanitize_definition_text(self, text: str) -> Optional[str]:
        """Strip dictionary/UI chrome from a candidate definition; reject if
        the residue is all the snippet contained. Returns cleaned text, or None
        if nothing usable remains. Idempotent."""
        if not text:
            return None
        # First pass through the shared snippet cleaner so identifier/reference
        # residue (e.g. a truncated "doi: 10.") is removed here too — the store
        # path and the direct-answer path must share one sanitiser.
        clean_fn = getattr(self, "_clean_snippet", None)
        s = clean_fn(text) if callable(clean_fn) else _clean_snippet(text)
        if not s:
            return None
        # Trim a "SUBJECT definition:" / "SUBJECT:" title-echo prefix. Some
        # search hits are literally titled "TRUST definition: 1." — the head
        # word + the label "definition:" is article chrome, not the answer.
        # (Run this BEFORE the list-marker strip, because stripping the title
        # can expose a leading "1." that the marker strip must then catch.)
        s = re.sub(r"^\s*[A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*)?\s+definition:\s*", "", s,
                   flags=re.IGNORECASE)
        s = re.sub(r"^\s*[A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*)?:\s*", "", s)
        # Strip a leading copula + participle ("is described as", "are defined
        # as"). The `X is described as Y` pattern captures from the copula, so
        # without this the stored value begins "described as ...".
        # MEASURED: rain -> "described as drops of liquid water falling from the
        # sky" instead of "drops of liquid water falling from the sky".
        s = re.sub(r"^\s*(?:is|are|was|were)\s+"
                   r"(?:described|defined|known|understood)\s+as\s+", "",
                   s, flags=re.IGNORECASE).strip()
        # B2 (Round 3): strip the "Definition of <subject> in <locale>" title
        # prefix (e.g. "Definition of memory in English us.") — the POS-anchored
        # reject at the snippet level missed the *locale-tag* shape ("... in us."),
        # so the prefix leaked into the emitted answer. This is dictionary UI
        # chrome, not the payload; strip it here so the sanitiser and the
        # reject-shapes agree. Strip only the LEADING title (up to the first
        # period) so the real definition that follows is preserved. Covers
        # "in english us.", "... in us.", "... in english.", and bare
        # "Definition of X." (which becomes empty -> rejected upstream).
        s = re.sub(r"^\s*definition of [^.]*\.?\s*", "", s, flags=re.IGNORECASE)
        # Trim dateline / byline prefixes the search API prepends, e.g.
        # "Reviewed by Gary Drevitch on November 10, 2025 Trust—or the belief..."
        # or a bare "November 10, 2025 Trust—or...". Strip any leading
        # "Reviewed by <Name> on " and/or a date token before the real sentence.
        s = re.sub(r"^\s*reviewed by [^,]*? on\s+", "", s, flags=re.IGNORECASE)
        s = re.sub(r"^\s*(?:[A-Z][a-z]+\.? )?"
                   r"(?:[A-Z][a-z]+\.? \d{1,2},? \d{4}|"
                   r"\d{1,2} [A-Z][a-z]+ \d{4}|"
                   r"[A-Z][a-z]+\.? \d{1,2},? \d{4})\s*", "", s).strip()
        # B6 (perceptual-buffer gating): drop author bylines / contributor
        # boilerplate and residual datelines ANYWHERE in the snippet, not just
        # the leading edge. These are extrinsic context (authorship metadata),
        # not the predicted utterance (predictive coding). Structural regexes
        # over UI chrome -- not content, so no facts are hardcoded.
        s = re.sub(r"(?:written|authored|reviewed|edited|updated|published|reported|contributed)(?:\s+(?:by|on))?\s+"
                   r"(?:[A-Z][a-z]+(?:\s+[A-Z]\.?)?(?:\s+[A-Z][a-z]+){0,3})", " ", s, flags=re.IGNORECASE)
        s = re.sub(r"(?:contributing writer|staff writer|science writer|medical reviewer|fact(?:-| )checked)"
                   r"(?:\s+by\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})?", " ", s, flags=re.IGNORECASE)
        s = re.sub(r"(?:updated|published|posted|last reviewed)\s+"
                   r"(?:on\s+)?(?:[A-Z][a-z]+\.?\s+)?\d{1,2},?\s*\d{4}", " ", s, flags=re.IGNORECASE)
        # Truncated parenthetical / fragment residue from search snippets.
        s = re.sub(r"\(\s*[\.\)]\s*\)", " ", s)
        s = re.sub(r"\(\s*cont\.\s*\)", " ", s, flags=re.IGNORECASE)
        s = re.sub(r"\(\s*(?:read|see|learn|more|continue)[^)]{0,30}\)\.?", " ", s, flags=re.IGNORECASE)
        s = re.sub(r"\(\s*\.\.\.\s*\)", " ", s)
        s = re.sub(r"[\(\)]\s*$", " ", s).strip()

        # B6-EXT: strip body-embedded structural boilerplate (heading
        # stacks, institution labels, SEO section headers, truncated
        # parentheticals) anywhere in the snippet. Iterate so a chain of
        # stacked artifacts collapses fully. Fail-closed: if the whole
        # snippet is boilerplate, the length/UI reject below returns None.
        for _pat, _fl in self._DEFINITION_BODY_BOILERPLATE:
            _prev = None
            _guard = 0
            while _prev != s and _guard < 6:
                _prev = s
                s = re.sub(_pat, " ", s, flags=_fl)
                _guard += 1
        s = re.sub(r"\s{2,}", " ", s).strip()

        # Trim leading/trailing list markers like "1." / "a." that are artefacts
        # of numbered dictionary entries (the source of "TRUST definition: 1.").
        # Done last so a marker exposed by the title/dateline strips above is
        # still caught.
        s = re.sub(r"^\s*[\d]+[\.\)]\s*", "", s)
        s = re.sub(r"^\s*[a-z][\.\)]\s*", "", s)
        # Remove dictionary-UI fragments (case-insensitive, whole-phrase).
        for frag in self._DEFINITION_UI_RESIDUE:
            s = re.sub(re.escape(frag), " ", s, flags=re.IGNORECASE)
        # Remove leftover "X noun" / "X verb" POS tags and bracketed senses.
        s = re.sub(r"\b[A-Za-z][A-Za-z\- ]{0,20}?\b\s*(noun|verb|adjective|adverb|transitive|intransitive|uncountable|countable|singular|plural)\b", " ", s, flags=re.IGNORECASE)
        s = re.sub(r"\(\s*(of a|used to|especially|figurative|informal|formal|old-fashioned|humorous)\b", " (", s, flags=re.IGNORECASE)
        s = re.sub(r"\s{2,}", " ", s).strip().strip(".,;:- ")
        # Structural reality-monitoring: drop any non-linguistic code/script
        # residue that survived the chrome strips (e.g. a leading
        # "Freestar.config.enabled_slots.push( );"). Keep the perceived utterance.
        s = self._strip_code_fragments(s)
        # Reject if what's left is too short or still a pure UI fragment.
        low = s.lower()
        if not s or len(s) < 12:
            return None
        if any(tok in low for tok in ("add to word list", "collocation", "your browser")):
            return None
        return s

    def _extract_heuristic_definition(self, text: str, subject: str) -> Optional[str]:
        """Extract a definition sentence based on heuristics (Approach 2).
        
        Scans sentences containing the subject for defining verbs/copulas,
        and extracts the predicate after the verb.
        """
        # Split text into sentences using simple punctuation check
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|(?<=[.!?]["\'])\s+', text) if s.strip()]
        subject_lower = subject.lower().strip()
        subject_variants = self._subject_variants(subject)
        
        defining_verbs = [
            ("refers to", 2.0), ("refer to", 2.0),
            ("defined as", 2.0),
            ("means", 2.0), ("mean", 2.0),
            ("describes", 2.0), ("describe", 2.0),
            ("occurs when", 2.0), ("occur when", 2.0),
            ("is a", 1.5), ("is an", 1.5), ("is the", 1.5),
            ("are a", 1.5), ("are an", 1.5), ("are the", 1.5),
            ("was a", 1.2), ("was an", 1.2), ("was the", 1.2),
            ("were a", 1.2), ("were an", 1.2), ("were the", 1.2),
            ("is", 1.0), ("are", 1.0),
            ("was", 0.8), ("were", 0.8)
        ]
        
        candidates = []
        for sent in sentences:
            sent_lower = sent.lower()
            
            # Check if subject is in sentence (either exact phrase or all non-stop words)
            #
            # MEASURED DEFECT: `subject_lower in sent_lower` is a bare SUBSTRING
            # test, so the query `rain` matched "Upland Tropical Rain Forest"
            # and stored an aquarium marketing sentence as the definition of
            # rain:
            #   rain -> "teeming with life for guests to discover by following
            #            the pathway or climbing the stairs to the trees"
            # The word is present but the SENSE is wrong. Require a whole-word
            # match (word boundaries) so `rain` does not match inside
            # `rainforest` / `rain forest`, and so a compound noun cannot stand
            # in for the concept.
            has_subject = False
            subject_score = 0.0
            _subj_re = re.compile(r"\b" + re.escape(subject_lower) + r"\b")
            if _subj_re.search(sent_lower):
                has_subject = True
                subject_score = 3.0
            else:
                # Allow inflected/lemma variants (salty -> salt) so the local
                # engine's base-noun content still matches the user's term.
                matched_variant = None
                for v in subject_variants:
                    if re.search(r"\b" + re.escape(v) + r"\b", sent_lower):
                        matched_variant = v
                        break
                if matched_variant:
                    has_subject = True
                    subject_score = 3.0
                else:
                    sub_words = [w for w in re.findall(r'[a-z]{3,}', subject_lower) if w not in STOP_WORDS]
                    if sub_words and all(w in sent_lower for w in sub_words):
                        has_subject = True
                        subject_score = 1.5
            
            # Fallback to pronoun references
            if not has_subject:
                if sent_lower.startswith(("it is", "this is", "that is", "it refers", "this refers")):
                    has_subject = True
                    subject_score = 1.0
            
            if not has_subject:
                continue
                
            # Find defining verbs
            for verb, verb_weight in defining_verbs:
                search_start = 0
                if subject_lower in sent_lower:
                    search_start = sent_lower.find(subject_lower) + len(subject_lower)
                else:
                    for v in subject_variants:
                        if v in sent_lower:
                            search_start = sent_lower.find(v) + len(v)
                            break
                
                m = re.search(r'\b' + re.escape(verb) + r'\b', sent_lower[search_start:])
                if not m:
                    continue
                verb_idx = search_start + m.start()
                    
                # Skip verb to extract predicate
                skip_len = m.end() - m.start()
                if verb in ("is a", "is an", "is the", "are a", "are an", "are the",
                            "was a", "was an", "was the", "were a", "were an", "were the"):
                    # Keep the article (a/an/the)
                    space_idx = verb.find(" ")
                    if space_idx != -1:
                        skip_len = space_idx + 1
                
                predicate = sent[verb_idx + skip_len:].strip()
                predicate = predicate.rstrip('.').strip()
                # Strip a leading participle phrase ("described as", "defined
                # as"). The verb matched is the copula ("is"), so the predicate
                # begins with the participle rather than the definied content.
                # MEASURED: rain -> "described as drops of liquid water falling
                # from the sky" instead of "drops of liquid water falling...".
                predicate = re.sub(
                    r"^(?:described|defined|known|understood)\s+as\s+", "",
                    predicate, flags=re.IGNORECASE).strip()
                # Normalize leading article to lowercase
                pred_words = predicate.split()
                if pred_words and pred_words[0].lower() in ('a', 'an', 'the'):
                    pred_words[0] = pred_words[0].lower()
                    predicate = " ".join(pred_words)
                
                # Check length constraint
                if 10 <= len(predicate) <= 200 and self._definition_looks_clean(predicate):
                    score = subject_score + verb_weight
                    
                    if 20 <= len(predicate) <= 150:
                        score += 1.0
                        
                    if sent_lower.startswith(subject_lower) or any(sent_lower.startswith(v) for v in subject_variants):
                        score += 1.0
                        
                    candidates.append((predicate, score))
                    break
                    
        if candidates:
            # Sort by score descending and return the best one
            candidates.sort(key=lambda x: x[1], reverse=True)
            candidate = candidates[0][0]
            # Clean up common dictionary/web junk in definitions
            candidate_clean = re.sub(r'\s*-\s*(?:reverso|collins|oxford|merriam|cambridge|webster|english|french|spanish|german|italian|chinese|portuguese|russian|japanese|korean)?\s*dictionary\b.*', '', candidate, flags=re.IGNORECASE)
            candidate_clean = re.sub(r'\s*\|\s*(?:wikipedia|dictionary\.com|the\s*free\s*dictionary|britannica|investopedia|techopedia).*', '', candidate_clean, flags=re.IGNORECASE)
            candidate_clean = candidate_clean.strip()
            candidate_clean = self._sanitize_definition_text(candidate_clean)
            if candidate_clean and len(candidate_clean) >= 10:
                return candidate_clean[:200]
        return None

    def _subject_variants(self, topic: str) -> List[str]:
        """Generate inflection/lemma variants of a subject word.

        The local search engine often returns content about the base noun
        ("salt") while the user asked for an inflected/derived form ("salty",
        "salts"). Matching only the exact surface form leaves the learned
        definition stranded under the wrong key. We expand to a few cheap
        variants so the definition lands on the term the user actually used.
        """
        topic = topic.lower().strip()
        if not topic:
            return []
        variants = [topic]
        # trailing 'y' -> drop it (salty -> salt, rainy -> rain)
        if topic.endswith('y') and len(topic) > 3:
            variants.append(topic[:-1])
        # trailing plural 's' (blockchains -> blockchain, salts -> salt)
        if topic.endswith('s') and len(topic) > 3:
            variants.append(topic[:-1])
        # trailing 'ed' (learned -> learn)
        if topic.endswith('ed') and len(topic) > 3:
            variants.append(topic[:-2])
        # de-dup, keep order
        seen = set()
        out = []
        for v in variants:
            if v and v not in seen:
                seen.add(v)
                out.append(v)
        return out
    def _is_clean_concept_key(self, key: str) -> bool:
        """A definition should only be stored under a clean concept key.

        Reject possessive / quoted keys and keys that begin with a stopword
        (e.g. "the quokka's range", "fast facts quokkas") — these pollute
        the store and produce off-topic answers. Multi-word keys ARE allowed
        when they are clean (e.g. "dark energy", "quantum entanglement"),
        since the lookup subject for these queries is the multi-word phrase
        itself (Approach 6). We only reject a leading stopword, a possessive
        apostrophe, or embedded quotes — not space-separated compound keys.
        """
        if not key:
            return False
        if key in self._DEFINITION_CONCEPT_BLOCKLIST:
            return False
        # Reject quoted / possessive fragments — these are almost always
        # navigation or attribution junk, not a real concept to store under.
        if ("'" in key) or ('"' in key):
            return False
        first = key.split()[0] if key.split() else key
        if first in STOP_WORDS:
            return False
        return True

    def _extract_definitions(self, text: str, query: str):
        """Unified method to extract definitional knowledge from text (Approaches 1, 2, 6).

        Issue 1 (OFC Coherence Gating): Before storing any definition, computes
        a semantic coherence score between the subject and definition. Only
        definitions with coherence > 0.15 are stored. INAPPROPRIATE_WORDS is
        kept as a last-resort override only.
        """
        if not text:
            return
            
        query_lower = query.lower().strip()
        
        # Extract query topic by removing search suffix
        query_topic = query_lower
        for suffix in [" definition meaning explained", " definition meaning", " explained overview", " explained with examples", " explained"]:
            if query_topic.endswith(suffix):
                query_topic = query_topic[:-len(suffix)].strip()
                break
        
        # 1. Regex-based pattern matching (Approach 1 & 6)
        try:
            # We restrict concepts to 1-3 words to support multi-word subjects (Approach 6).
            defn_patterns = [
                # 1. X is/are/was/were [a/an/the/etc] Y
                re.compile(r'\b([a-zA-Z0-9\'-]{3,}(?:\s+[a-zA-Z0-9\'-]{3,}){0,2})\s+(?:is|are|was|were)\s+((?:a|an|the)?\s*.+?)\.', re.IGNORECASE),
                # 1b. X is described/defined/refers as Y -- a common encyclopedic
                # form that pattern 1 misses because of the intervening participle.
                # MEASURED: Met Office's "rain is described as drops of liquid
                # water falling from the sky" was the ONLY definition-shaped
                # sentence in IntentForge's top-6 results for `rain`, and it was
                # skipped, so the topic kept a junk value.
                # NOTE: the capture starts after the participle phrase, so
                #       "rain is described as X" yields X -- not "described as X".
                re.compile(r'\b([a-zA-Z0-9\'-]{3,}(?:\s+[a-zA-Z0-9\'-]{3,}){0,2})\s+(?:is|are|was|were)\s+(?:described|defined|known|understood)\s+as\s+((?:a|an|the)?\s*.+?)\.', re.IGNORECASE),
                # 2. X refers to Y / X means Y / X describes Y
                re.compile(r'\b([a-zA-Z0-9\'-]{3,}(?:\s+[a-zA-Z0-9\'-]{3,}){0,2})\s+(?:refers?\s+to|means?|describes?)\s+((?:a|an|the)?\s*.+?)\.', re.IGNORECASE),
                # 3. X, also known as Y (stop at comma or period)
                re.compile(r'\b([a-zA-Z0-9\'-]{3,}(?:\s+[a-zA-Z0-9\'-]{3,}){0,2}),\s+also\s+known\s+as\s+((?:a|an|the)?\s*[^,\.]+)', re.IGNORECASE),
                # 4. X occurs/happens when Y
                re.compile(r'\b([a-zA-Z0-9\'-]{3,}(?:\s+[a-zA-Z0-9\'-]{3,}){0,2})\s+(?:occurs?|happens?)\s+when\s+(.+?)\.', re.IGNORECASE),
                # 5. By definition, X is/are Y
                re.compile(r'\b[Bb]y\s+definition,\s+([a-zA-Z0-9\'-]{3,}(?:\s+[a-zA-Z0-9\'-]{3,}){0,2})\s+(?:is|are|was|were)\s+((?:a|an|the)?\s*.+?)\.', re.IGNORECASE),
            ]
            
            # Pattern 6: Y, called/termed/named X (groups are swapped: group 1 = definition, group 2 = concept)
            called_pattern = re.compile(r'\b((?:a|an|the)?\s*[a-zA-Z0-9\'-]+(?:\s+[a-zA-Z0-9\'-]+){0,5}),\s+(?:called|termed|named)\s+([a-zA-Z0-9\'-]{3,}(?:\s+[a-zA-Z0-9\'-]{3,}){0,2})\b', re.IGNORECASE)
            
            # Extract from defn_patterns
            for pat in defn_patterns:
                for m in pat.finditer(text):
                    concept = m.group(1).strip().lower()
                    definition = m.group(2).strip()
                    # Clean up common dictionary/web junk in definitions
                    definition_clean = re.sub(r'\s*-\s*(?:reverso|collins|oxford|merriam|cambridge|webster|english|french|spanish|german|italian|chinese|portuguese|russian|japanese|korean)?\s*dictionary\b.*', '', definition, flags=re.IGNORECASE)
                    definition_clean = re.sub(r'\s*\|\s*(?:wikipedia|dictionary\.com|the\s*free\s*dictionary|britannica|investopedia|techopedia).*', '', definition_clean, flags=re.IGNORECASE)
                    # MEASURED DEFECT: the generic `X is Y` pattern runs first and
                    # captures "described as drops of liquid water falling from
                    # the sky" for "rain is described as ...", so the more
                    # specific participle pattern never gets a turn and the
                    # stored value begins with the participle.
                    definition_clean = re.sub(
                        r"^(?:described|defined|known|understood)\s+as\s+", "",
                        definition_clean, flags=re.IGNORECASE).strip()
                    # Sanitise dictionary-UI chrome ("Add to word list", POS tags,
                    # numbered-list artefacts). If nothing usable remains, skip.
                    _san = self._sanitize_definition_text(definition_clean)
                    if _san is None:
                        continue
                    definition_clean = _san

                    # Normalize leading article to lowercase
                    def_words = definition_clean.split()
                    if def_words and def_words[0].lower() in ('a', 'an', 'the'):
                        def_words[0] = def_words[0].lower()
                        definition_clean = " ".join(def_words)
                    
                    if len(definition_clean) < 10 or len(definition_clean) > 200:
                        continue
                    
                    # Check relevance using overlapping matching
                    query_words = set(w for w in query_topic.split() if w not in STOP_WORDS and len(w) > 2)
                    concept_words = set(w for w in concept.split() if w not in STOP_WORDS and len(w) > 2)
                    # Require the matched concept to be the actual query subject,
                    # not just a stray shared word. "who is the president of
                    # france" must store under "france" (the subject), not under
                    # "president" (a generic role word) or "you".
                    concept_is_subject = (concept == query_topic
                                          or query_topic.endswith(concept)
                                          or query_topic.split()[-1] == concept)
                    has_word_overlap = bool(query_words & concept_words)
                    is_relevant = concept_is_subject or has_word_overlap
                    # Never store a definition keyed on a generic/pronoun word.
                    if concept in self._DEFINITION_CONCEPT_BLOCKLIST:
                        is_relevant = False

                    if is_relevant:
                        # ─── Issue 1: OFC Coherence Gating ───
                        # Compute semantic coherence between subject and definition.
                        # Only store if coherence > 0.15 (moderately coherent).
                        # This filters out gaming wiki definitions for "gravity"
                        # because "blox fruit" has near-zero overlap with physics vector.
                        coherence = self._definition_coherence_score(concept, definition_clean)
                        
                        # Check INAPPROPRIATE_WORDS as last-resort override
                        def_has_inappropriate = self._def_has_inappropriate(definition_clean)

                        if self._definition_acceptable(concept, definition_clean, def_has_inappropriate, pattern_matched=True) and self._definition_looks_clean(definition_clean):
                            existing = self._definitions.get(concept, '')
                            if self._is_clean_concept_key(concept) and (concept not in self._definitions or self._definition_quality(definition_clean) > self._definition_quality(existing)):
                                # M2-D: never overwrite a protected (authored/project) concept.
                                if concept not in getattr(self, "_PROTECTED_CONCEPTS", set()):
                                    self._write_definition(concept, definition_clean[:200], source="web", evidence=text)
                                if self._trace_enabled:
                                    print(f"  [definition] Regex match (coherence={coherence:.2f}): {concept} -> {definition_clean[:80]}...")
                            # Mirror to the user's actual term when the matched
                            # concept is an inflected/multi-word form of it
                            # (e.g. "cleopatra vii thea philopator" -> "cleopatra",
                            # "salt" -> "salty"). This also preempts the heuristic
                            # fallback, which would otherwise grab noisier text.
                            if concept != query_topic and is_relevant and self._is_clean_concept_key(query_topic) and query_topic not in self._DEFINITION_CONCEPT_BLOCKLIST:
                                eq = self._definitions.get(query_topic, '')
                                if query_topic not in self._definitions or self._definition_quality(definition_clean) > self._definition_quality(eq):
                                    # M2-D: protect project concepts from web collisions.
                                    if query_topic not in getattr(self, "_PROTECTED_CONCEPTS", set()):
                                        self._write_definition(query_topic, definition_clean[:200], source="web", evidence=text)
                        elif self._trace_enabled:
                            print(f"  [definition] OFC rejected (coherence={coherence:.2f}): {concept} -> {definition_clean[:60]}...")

            # Extract from called_pattern
            for m in called_pattern.finditer(text):
                # MEASURED DEFECT: this pattern reads "X, called Y" as
                # "Y is defined as X". For `rain` it matched an aquarium page
                # ("Upland Tropical Rain Forest ... called Rain") and stored a
                # proper-noun exhibit name as the concept with marketing copy as
                # the definition.
                #
                # A `called/termed/named` clause defines the NAME, not the
                # concept, so the concept must be a plausible common noun. Check
                # the SOURCE casing (group 2 before lowercasing): a fully
                # capitalised multi-word name is a proper noun, and a short
                # capitalised token like "Rain" in a title is too.
                _raw_concept = m.group(2).strip()
                _rc_words = _raw_concept.split()
                _is_proper = (
                    len(_rc_words) > 1
                    and all(w[:1].isupper() for w in _rc_words if w)
                ) or (len(_rc_words) == 1 and _rc_words[0][:1].isupper()
                      and not _raw_concept.islower())
                if _is_proper:
                    continue

                definition = m.group(1).strip()
                concept = _raw_concept.lower()

                # Clean up common dictionary/web junk in definitions
                definition_clean = re.sub(r'\s*-\s*(?:reverso|collins|oxford|merriam|cambridge|webster|english|french|spanish|german|italian|chinese|portuguese|russian|japanese|korean)?\s*dictionary\b.*', '', definition, flags=re.IGNORECASE)
                # MEASURED DEFECT: the generic `X is Y` pattern runs first and
                # captures "described as drops of liquid water falling from
                # the sky" for "rain is described as ...", so the more
                # specific participle pattern never gets a turn and the
                # stored value begins with the participle.
                definition_clean = re.sub(
                    r"^(?:described|defined|known|understood)\s+as\s+", "",
                    definition_clean, flags=re.IGNORECASE).strip()
                # Sanitise dictionary-UI chrome ("Add to word list", POS tags,
                # numbered-list artefacts). If nothing usable remains, skip.
                _san = self._sanitize_definition_text(definition_clean)
                if _san is None:
                    continue
                definition_clean = _san

                # Normalize leading article to lowercase
                def_words = definition_clean.split()
                if def_words and def_words[0].lower() in ('a', 'an', 'the'):
                    def_words[0] = def_words[0].lower()
                    definition_clean = " ".join(def_words)
                
                if len(definition_clean) < 10 or len(definition_clean) > 200:
                    continue
                
                # Check relevance using overlapping matching
                query_words = set(w for w in query_topic.split() if w not in STOP_WORDS and len(w) > 2)
                concept_words = set(w for w in concept.split() if w not in STOP_WORDS and len(w) > 2)
                # Require the matched concept to be the actual query subject,
                # not just a stray shared word. "who is the president of
                # france" must store under "france" (the subject), not under
                # "president" (a generic role word) or "you".
                concept_is_subject = (concept == query_topic
                                      or query_topic.endswith(concept)
                                      or query_topic.split()[-1] == concept)
                has_word_overlap = bool(query_words & concept_words)
                is_relevant = concept_is_subject or has_word_overlap
                # Never store a definition keyed on a generic/pronoun word.
                if concept in self._DEFINITION_CONCEPT_BLOCKLIST:
                    is_relevant = False

                if is_relevant:
                    # ─── Issue 1: OFC Coherence Gating ───
                    coherence = self._definition_coherence_score(concept, definition_clean)
                    def_has_inappropriate = self._def_has_inappropriate(definition_clean)

                    if self._definition_acceptable(concept, definition_clean, def_has_inappropriate, pattern_matched=True) and self._definition_looks_clean(definition_clean):
                        existing = self._definitions.get(concept, '')
                        if self._is_clean_concept_key(concept) and (concept not in self._definitions or self._definition_quality(definition_clean) > self._definition_quality(existing)):
                            # M2-D: never overwrite a protected (authored/project) concept.
                            if concept not in getattr(self, "_PROTECTED_CONCEPTS", set()):
                                self._write_definition(concept, definition_clean[:200], source="web", evidence=text)
                            if self._trace_enabled:
                                print(f"  [definition] Called pattern match (coherence={coherence:.2f}): {concept} -> {definition_clean[:80]}...")
                        if concept != query_topic and is_relevant and self._is_clean_concept_key(query_topic):
                            eq = self._definitions.get(query_topic, '')
                            if query_topic not in self._definitions or self._definition_quality(definition_clean) > self._definition_quality(eq):
                                # M2-D: protect project concepts from web collisions.
                                if query_topic not in getattr(self, "_PROTECTED_CONCEPTS", set()):
                                    self._write_definition(query_topic, definition_clean[:200], source="web", evidence=text)
                        elif self._trace_enabled:
                            print(f"  [definition] OFC rejected (coherence={coherence:.2f}): {concept} -> {definition_clean[:60]}...")

        except Exception as e:
            if self._trace_enabled:
                print(f"  [definition] Regex extraction error: {e}")

        # 2. Heuristic-based definition extraction (Approach 2) as a fallback for the query topic itself
        if query_topic not in self._definitions:
            heur_def = self._extract_heuristic_definition(text, query_topic)
            if heur_def:
                # Issue 1: OFC coherence check for heuristic definitions too
                coherence = self._definition_coherence_score(query_topic, heur_def)
                def_has_inappropriate = self._def_has_inappropriate(heur_def)
                if self._definition_acceptable(query_topic, heur_def, def_has_inappropriate) and self._definition_looks_clean(heur_def) and self._is_clean_concept_key(query_topic):
                    # MEASURED DEFECT: this path checked acceptability and
                    # cleanliness but never QUALITY, so a marketing snippet
                    # scored 0.0 and was stored anyway:
                    #   battery -> "designed for endurance athletes, outdoor
                    #               adventurers, and water sports enthusiasts..."
                    # The regex path already applies the quality floor; apply
                    # the same one here so the two paths agree.
                    #
                    # Fail-closed: a definition-shaped sentence that scores
                    # below the floor is not stored, so the topic stays
                    # honestly unknown rather than wrongly defined.
                    if self._definition_quality(heur_def) <= 0.0:
                        if self._trace_enabled:
                            print(f"  [definition] heuristic REJECTED "
                                  f"(quality 0.0): {query_topic} -> {heur_def[:60]!r}")
                    else:
                        self._write_definition(query_topic, heur_def[:200], source="web", evidence=text)

                    if self._trace_enabled:
                        print(f"  [definition] Heuristic match (coherence={coherence:.2f}): {query_topic} -> {heur_def[:80]}...")

    # ─── Core Response Pipeline ───



    def _bg_learn_loop(self):
        """Background learning thread: processes pending queue and related searches when idle."""
        while self._bg_learning_active or self._bg_learning_queue or self._pending_learning_queue:
            # Wake periodically (30s timeout) — event is set when user goes idle
            self._bg_idle_event.wait(timeout=30)
            self._bg_idle_event.clear()
            # Drain any pending queue even while shutting down, then exit.
            # (stop_background_learning sets _bg_learning_active=False and wakes
            # the thread, so we must still process queued items before exiting.)
            if not self._bg_learning_active and not self._bg_learning_queue and not self._pending_learning_queue:
                break

            # Periodic curiosity cycle reset for continuous exploration in background mode
            self._bg_idle_search_count += 1
            if self._bg_idle_search_count % 10 == 0:
                self._curiosity_cycles_this_session = 0
                if self._trace_enabled:
                    print('  [bg] curiosity budget refreshed for new exploration cycle')

            # Process pending queue items in background
            all_queries = []
            with self._bg_lock:
                queries_to_process = list(self._bg_learning_queue)
                self._bg_learning_queue.clear()
                deferred = list(self._pending_learning_queue)
                self._pending_learning_queue.clear()
                all_queries = queries_to_process + deferred
            # Phase 18: Autonomously select curiosity topics when queue runs low
            # Run curiosity selection if queue is small (<=3) or periodically every idle period
            queue_size = len(all_queries)
            should_run_curiosity = (not all_queries and self._curiosity_drive_enabled) or \
                                   (queue_size <= 3 and self._curiosity_drive_enabled and \
                         self._bg_idle_search_count % 2 == 0)  # Every other idle period
            
            if should_run_curiosity:
                if self._curiosity_cycles_this_session < 5:  # Increased from 3
                    self._curiosity_cycles_this_session += 1
                    self._bg_idle_search_count = 0
                    if self._trace_enabled:
                        reason = "queue empty" if not all_queries else "queue low"
                        print(f'  [bg] idle cycle {self._curiosity_cycles_this_session}/5 ({reason}) - selecting curiosity topics...')
                    self._auto_select_curiosity_topics(max_topics=2)
                    with self._bg_lock:
                        # APPEND curiosity topics to the existing queue — do NOT
                        # discard the user-queued items we were asked to learn.
                        curiosity_queries = list(self._bg_learning_queue)
                        self._bg_learning_queue.clear()
                    all_queries = all_queries + curiosity_queries
                elif self._trace_enabled:
                    if not all_queries:
                        print('  [bg] idle: waiting for more user input (curiosity budget used)')
                    else:
                        print(f'  [bg] idle: queue has {queue_size} items, processing...')
            # Phase 19: Drain offloaded deep-read tasks (relevance-gated article
            # fetches that were pushed from the synchronous turn to keep the user
            # turn fast). Run under the same graph lock as normal bg learning.
            _deep_tasks = []
            with self._bg_lock:
                _deep_tasks = getattr(self, '_bg_deep_read_tasks', [])
                if _deep_tasks:
                    self._bg_deep_read_tasks = []
            for _dq, _dcands in _deep_tasks:
                try:
                    _deep_texts = []
                    for _r in _dcands:
                        _u = _r.get("url", "") or ""
                        if not _u:
                            continue
                        try:
                            _a = self._fetch_article_text(_u,
                                  timeout=getattr(self, '_deep_read_timeout', 6))
                            if _a:
                                _deep_texts.append(_a[:5000])
                        except Exception:
                            pass
                    if _deep_texts:
                        _combined = " ".join(_deep_texts)
                        self._extract_definitions(_combined, _dq)
                        self._learn_from_text(_combined, _dq,
                                              source_url=_dcands[0].get("url", "") or _dq)
                        if self._trace_enabled:
                            print(f'  [bg] deep-read learned from {len(_deep_texts)} article(s) for {_dq}')
                except Exception as _de:
                    if self._trace_enabled:
                        print(f"  [bg] deep-read error for {_dq}: {type(_de).__name__}: {_de}")
            try:
                for query in all_queries:
                    # NOTE: do NOT `break` here when _bg_learning_active is False.
                    # The outer loop now keeps running while queued items remain,
                    # so we must finish draining the queue even during shutdown
                    # (otherwise queued learning is silently dropped).
                    self._bg_idle_search_count += 1
                    if self._trace_enabled:
                        print(f'  [bg] ({self._bg_idle_search_count}) researching: {query}')
                    self._bg_multi_search(query)
                # Save periodically after learning
                if all_queries:
                    try:
                        path = self.save()
                        if self._trace_enabled:
                            print(f'  [bg] saved to {os.path.basename(path)}')
                    except Exception:
                        pass
            except Exception as _e:
                # Prevent background thread from dying silently
                if self._trace_enabled:
                    print(f"  [bg] Unexpected error in learn loop: {type(_e).__name__}: {_e}")



    def _bg_multi_search(self, query: str):
        """Perform multiple related searches for a single query.
        1. Search the original query
        2. Extract related terms from results
        3. Search top 2-3 related terms
        All done synchronously within the background thread."""
        # Hold the graph lock for the whole background work unit. This prevents
        # the background-learning thread from mutating shared dicts (graph
        # nodes/edges, _definitions, _concept_keywords) while the main turn is
        # iterating them during generation — which is exactly what produced the
        # intermittent "dictionary changed size during iteration" crash. The
        # main turn already holds this same RLock during generation, so the bg
        # thread simply blocks until the turn finishes (no deadlock: RLock is
        # reentrant and the two never nest).
        with self._graph_lock:
            try:
                result_summary = self.learn_from_web(query, train_decoder=True)
            except Exception:
                if self._trace_enabled:
                    print(f'  [bg]   ! failed to research: {query}')
                return
            self._bg_search_count += 1
            if self._trace_enabled:
                print(f'  [bg]   + {result_summary}')
            # Step 2: Extract related search terms from the query itself
            related = self._extract_related_queries(query)
            # Step 3: Search top related terms
            for related_query in related[:self._bg_multi_search_max]:
                if not self._bg_learning_active:
                    break
                time.sleep(1)  # polite delay between searches
                try:
                    result_summary = self.learn_from_web(related_query, train_decoder=True)
                    self._bg_search_count += 1
                    if self._trace_enabled:
                        print(f'  [bg]   + {result_summary}')
                except Exception:
                    continue



    def _extract_related_queries(self, query: str) -> List[str]:
        """Extract related search queries from the original query.
        Uses graph knowledge and word associations to generate related searches."""
        related = []
        words = [w for w in query.lower().split() if w not in STOP_WORDS and len(w) >= 3]
        # Strategy 1: Individual word deep-dives
        for w in words:
            if w not in self._concept_labels and w not in related:
                related.append(w)
        # Strategy 2: Graph neighbors - what concepts are linked to the query concepts?
        for w in words:
            nids = self._concept_keywords.get(w, [])
            for nid in nids:
                for tid, edge in self.graph.get_outgoing(nid):
                    tn = self.graph.nodes.get(tid)
                    if tn and tn.label:
                        neighbor = tn.label.lower()
                        if neighbor not in STOP_WORDS and len(neighbor) >= 3 and neighbor not in related:
                            related.append(f'{w} {neighbor}')
                for src, edge in self.graph.get_incoming(nid):
                    sn = self.graph.nodes.get(src)
                    if sn and sn.label:
                        neighbor = sn.label.lower()
                        if neighbor not in STOP_WORDS and len(neighbor) >= 3 and neighbor not in related:
                            related.append(f'{neighbor} {w}')
        # Strategy 3: Compound queries from multi-word topics
        if len(words) >= 2:
            related.append(f'{words[0]} explained')
            related.append(f'how does {words[0]} work')
        return related[:self._bg_multi_search_max + 2]



    def queue_background_search(self, query: str):
        """Queue a query for background research. Thread-safe."""
        with self._bg_lock:
            if query not in self._bg_learning_queue:
                self._bg_learning_queue.append(query)
        self._bg_idle_event.set()  # Wake the background thread



    def notify_user_active(self):
        """Signal that the user is actively chatting (pause background learning)."""
        self._bg_idle_event.clear()  # thread will block on wait



    def notify_user_idle(self):
        """Signal that the user is idle (resume background learning)."""
        self._bg_idle_event.set()  # thread will wake and process
        self._curiosity_cycles_this_session = 0  # fresh curiosity budget per idle period
        # AgentReplyStore capture (round 2026-08-16, D1 source-monitoring fix).
        # This is the SINGLE chokepoint all early conversational replies pass
        # through (called at every reply-return site). Recording the last emitted
        # reply here guarantees the store is populated regardless of which
        # handler produced it. The post-generation path in process_turn also
        # calls _record_own_reply directly, so the _generate_response route is
        # covered too. Topic is derived from the grounded subject / user query by
        # the helper; replies to self-recall queries are skipped. The stored text
        # is the REAL generated reply (never authored prose), and RAVANA can
        # revise it at runtime, so it is seed-like state, not frozen code.
        try:
            _ui = getattr(self, "_last_user_input", None)
            _replies = getattr(self, "_last_responses", None)
            # STALE-REPLY GUARD (round 2026-11-10).
            #
            # `_last_responses[-1]` is the most recent reply IN THE BUFFER, not
            # necessarily the reply to `_last_user_input`. When a turn appends
            # its reply and then calls notify_user_idle, the two agree. But a
            # turn that calls notify_user_idle BEFORE appending (several early
            # return sites do) records the PREVIOUS turn's reply against the
            # CURRENT user input, keyed by the current subject.
            #
            # Measured corruption: after "i think board games are a great way
            # to bond with friends", the store gained
            #     key='friends'  text="i said: good to know -- you love the
            #                            autumn season..."
            # -- the autumn reply filed under a board-games topic. That entry
            # then won the topical-overlap tie against the real board-games
            # reply, so "remind me what you said about board games" recalled
            # the autumn text.
            #
            # Only record when the reply actually belongs to this turn. The
            # post-generation path in process_turn calls _record_own_reply
            # directly with the correct pairing, so skipping a stale one here
            # loses nothing.
            if _replies:
                # Only record when the buffered reply actually belongs to this
                # turn. `_record_own_reply` stamps `_own_reply_turn` when it
                # stores, so a mismatch means the buffer still holds the
                # PREVIOUS turn's reply -- recording it would file that reply
                # under the current turn's topic.
                #
                # The stamp is compared against the turn that PRODUCED the
                # reply, not the current turn: `_last_reply_turn` is set by
                # process_turn right after the reply is generated, so a
                # notify_user_idle call from anywhere in the same turn agrees.
                if getattr(self, "_last_reply_turn", None) == int(
                        getattr(self, "turn_count", 0) or 0):
                    self._record_own_reply(_ui, _replies[-1],
                                           getattr(self, "_last_subject", None))
        except Exception:
            pass

    # --- Phase 18: Curiosity Drive - Autonomous Topic Selection ---
    # Based on: Berlyne epistemic curiosity, Loewenstein information-gap theory,
    # Friston Active Inference (prediction error minimization), Oudeyer learning progress.



    def _update_concept_learning_progress(self):
        """Aggregate edge-level prediction error to concept-level learning progress.

        Uses EWMA with rolling window to track PE delta per concept.
        Positive delta = genuine learning (PE dropping).
        Flat/negative delta = stuck (curiosity should spike).
        """
        if not self._curiosity_drive_enabled:
            return

        # Build concept -> incident edges map
        concept_edges: Dict[str, List[float]] = {}
        for (src, tgt), edge in list(self.graph.edges.items()):
            src_node = self.graph.get_node(src)
            tgt_node = self.graph.get_node(tgt)
            pe = getattr(edge, 'prediction_free_energy', 0.0)
            if src_node and src_node.label:
                concept_edges.setdefault(src_node.label.lower(), []).append(pe)
            if tgt_node and tgt_node.label:
                concept_edges.setdefault(tgt_node.label.lower(), []).append(pe)

        alpha = 0.3  # EWMA smoothing factor
        for label, pe_list in concept_edges.items():
            if not pe_list:
                continue
            mean_pe = sum(pe_list) / len(pe_list)
            prev = self._concept_learning_progress.get(label, mean_pe)
            # Compute delta: positive = PE dropping = genuine learning
            # Negative = PE rising = getting more confused = curiosity spike
            delta = prev - mean_pe  # positive = improvement
            # Store smoothed PE value for next comparison
            smoothed = (1 - alpha) * prev + alpha * mean_pe
            # Store delta as learning progress (positive = learning, negative = stuck/confused)
            self._concept_learning_progress[label] = smoothed
            # Also track the delta separately for curiosity scoring

            self._concept_pe_delta[label] = delta



    def _compute_curiosity_urgency(self) -> float:
        """Compute overall curiosity urgency from multiple signals.

        Returns (0-1) urgency score. High urgency = strong drive to explore."""
        if not self._curiosity_drive_enabled:
            self._curiosity_urgency = 0.0
            return 0.0

        urgency = 0.0

        # 1. Prediction error urgency (Active Inference: surprise drives exploration)
        if self._prediction_error_count > 5:
            pe_factor = min(0.4, self._mean_prediction_error * 2.0)
            urgency += pe_factor

        # 2. Information gap urgency (unresolved impossible queries)
        unresolved = sum(1 for iq in self._impossible_queries if not iq.resolved)
        if unresolved > 0:
            gap_urgency = min(0.5, unresolved * 0.05)
            urgency += gap_urgency

        # 3. Arousal modulation (multiplicative, coupling dopamine and norepinephrine)
        # Neuroscience: arousal amplifies exploration non-linearly
        # Even at minimal arousal (0.1), 55% of curiosity remains
        # At max arousal (1.0), curiosity is at 100%
        arousal_gain = 0.5 + 0.5 * self.emotion.state.arousal
        urgency *= arousal_gain

        # 4. Identity uncertainty (low identity = more exploration)
        identity_curiosity = (1.0 - self.identity.state.strength) * 0.15
        urgency += identity_curiosity

        # 5. Low-confidence concepts in the graph
        low_conf_count = sum(1 for c in self._concept_confidence.values() if c < 0.3)
        if low_conf_count > 0:
            urgency += min(0.2, low_conf_count * 0.01)

        self._curiosity_urgency = min(1.0, urgency)
        return self._curiosity_urgency



    def _get_concept_confidence(self, concept_label: str) -> float:
        """Get the confidence level of a concept from its incident edges."""
        nids = self._concept_keywords.get(concept_label.lower(), [])
        if not nids:
            return 0.0
        confidences = []
        for nid in nids:
            for tid, edge in self.graph.get_outgoing(nid):
                confidences.append(getattr(edge, 'confidence', 0.0))
            for src, edge in self.graph.get_incoming(nid):
                confidences.append(getattr(edge, 'confidence', 0.0))
        if not confidences:
            return 0.0
        return sum(confidences) / len(confidences)

    # Phase C: Epistemic hedging - produce hedges based on concept confidence and prediction error




    def _compute_dormant_edge_ratio(self) -> Dict[str, float]:
        """Compute dormant edge ratio per concept.

        Returns dict mapping concept label -> dormant_ratio (0-1).
        High ratio = most edges are dormant = high novelty.
        """
        ratios: Dict[str, float] = {}
        for nid, node in list(self.graph.nodes.items()):
            if not node.label:
                continue
            total = 0
            dormant = 0
            for tid, edge in self.graph.get_outgoing(nid):
                total += 1
                if (nid, tid) in self._dormant_edges:
                    dormant += 1
            for src, edge in self.graph.get_incoming(nid):
                if src == nid:
                    continue
                pair = (src, nid)
                total += 1
                if pair in self._dormant_edges:
                    dormant += 1
            if total > 0:
                ratios[node.label.lower()] = dormant / total
        return ratios




    def _generate_curiosity_query(self, topic: str, source_type: str = "general", antonym: str = "") -> str:
        """Generate a targeted search query for a curiosity-driven topic.

        Transforms a plain topic into a more specific search query based on
        the source type of the curiosity signal.

        Args:
            topic: The base topic to research.
            source_type: The kind of curiosity signal.
            antonym: For 'contradiction' source, the opposing concept.

        Returns:
            A targeted search query string.
        """
        topic_clean = topic.lower().strip()
        if source_type == "contradiction" and antonym:
            ant = antonym.lower().strip()
            targeted = f"{topic_clean} versus {ant} comparison explained"
            if targeted == topic_clean:
                return topic_clean
            return targeted
        elif source_type == "prediction_error":
            return f"{topic_clean} what is it explained"
        elif source_type == "unknown":
            return f"{topic_clean} definition meaning"
        else:
            return f"{topic_clean} explained overview"


    def _queue_weak_concept_for_learning(self, subject: str, quality_score: float):
        """
        Immediately queue a weak-response concept for learning.
        Bypasses the normal idle-cycle delay -- pushes directly into learning queue.
        """
        if not self._bg_learning_active or not subject:
            return
        topic = subject.lower().strip()
        if not topic or len(topic) < 3:
            return

        # Generate a targeted search query
        query = self._generate_curiosity_query(topic, source_type="unknown")

        # Queue it with high priority (front of queue)
        with self._bg_lock:
            if query not in self._bg_learning_queue:
                # Prepend to front
                self._bg_learning_queue.insert(0, query)

        # Wake the background thread immediately
        self._bg_idle_event.set()

        if self._trace_enabled:
            print(f"  [curiosity] Emergency queue: '{query}' (quality={quality_score:.2f})")


    def _auto_select_curiosity_topics(self, max_topics: int = 3,
                                      force: bool = False) -> List[str]:

        """Autonomously select topics for background research based on curiosity signals.

        Priority order:
        1. Unresolved impossible queries (direct knowledge gaps) - weight 5x
        2. High prediction error concepts (surprising) - weight 3x
        3. Contradiction pairs (cognitive dissonance) - weight 3x
        4. Least-visited concepts (novelty) - weight 1x
        5. Random graph walk from high-degree hubs (serendipity) - weight 1x

        Returns list of topic strings to research."""
        # `_bg_learning_active` gates SPENDING BUDGET on a research cycle, not
        # GENERATING a candidate list. Measured: a user asking "what should we learn
        # next?" got "nothing is queued" even though the drive had thin topics to
        # offer, because the background thread had not started. `force=True` (an
        # explicit question) reads the same selector without the budget gate.
        if not self._curiosity_drive_enabled:
            return []
        if not self._bg_learning_active and not force:
            return []

        # ── QUALITY GATE on candidates ────────────────────────────────
        # Measured over a 5-minute burst: 149 topics tried, and the list was
        # dominated by scraped page chrome and foreign-language tokens
        # ("sources", "archived", "google", "site", "guides", "zijn", "het")
        # plus "philosophy" every single cycle. A curiosity drive that spends
        # its budget on web boilerplate learns nothing and looks busy; this gate
        # is what makes the choice of WHAT to learn meaningful.
        _BOILERPLATE = frozenset("""
            sources source archive archived google site site map access access
            guides guide allowed require requires permits permission years year
            events event data analysis problem problems types type people person
            science biology philosophy psychology rules rule single utterance
            definition definitions meaning meanings explained explanation
            overview summary overviews search results result page pages here
            click home menu login sign contact privacy terms cookie cookies
            index main content article read more share print email
        """.split())

        def _worth_learning(label: str) -> bool:
            w = (label or "").strip().lower()
            if len(w) < 4 or w in _BOILERPLATE:
                return False
            # A TOPIC IS A THING. Measured proposals: 'early' (an adverb),
            # 'response' and 'structure' (this system's own vocabulary). The shared
            # closed-class test is the same one node creation uses.
            try:
                from ravana.language.comprehension import _ADVERBIALS
                if w in _ADVERBIALS:
                    return False
            except Exception:
                pass
            if w.endswith("ly") and w not in ("family", "ally", "supply", "reply",
                                              "july", "italy", "monopoly"):
                return False
            # Adjectives are descriptions, not things to research: measured
            # proposals included 'global' and 'north'. Morphology plus the seeded
            # adjective list, the same test the extraction path uses.
            try:
                from ravana.chat.constants import KNOWN_ADJS
                if w in KNOWN_ADJS:
                    return False
            except Exception:
                pass
            if w.endswith(("ous", "ful", "ive", "ical", "ary", "ish", "less",
                           "able", "ible", "al", "ic")):
                return False
            if w in ("response", "responses", "output", "input", "token", "tokens",
                     "concept", "concepts", "node", "nodes", "edge", "edges",
                     "graph", "label", "labels", "value", "values", "string",
                     "text", "result", "results", "system", "systems", "user",
                     "users", "thing", "things", "example", "examples"):
                return False
            if not w.isalpha():
                return False
            # A topic must be a word the language model of this system knows:
            # a token outside the embedding vocabulary is page noise, not a
            # concept ("zijn", "het" from a Dutch page).
            try:
                if self._glove_vector(w) is None:
                    return False
            except Exception:
                return False
            # "Already has a definition" is NOT "already known": measured, every
            # sampled label in the graph had one, so this test rejected the whole
            # candidate set and the selector returned nothing at all. A concept
            # is well covered only when the description is substantial AND the
            # node has a real typed neighbourhood; a thin one-liner plus two
            # edges is exactly the gap worth researching.
            try:
                _d = ((self._definitions or {}).get(w) or "").strip()
            except Exception:
                _d = ""
            # A NAMED GAP, not an unknown unknown: there must already be
            # something to attach new knowledge to. Measured, without this the
            # drive researched "behind", "below", "called", "including",
            # "months" -- words with no conceptual structure at all.
            _is_subject = False
            _is_object = False
            try:
                _lp = getattr(self, "_learned_props", None)
                if _lp is not None:
                    _keys = list(getattr(_lp, "_keys", ()))
                    _is_subject = any(k[0] == w for k in _keys)
                    if not _is_subject:
                        # A referent the system has USED as an object is known:
                        # it named a category in a relation it asserted.
                        _is_object = any(
                            w in str(k[2]).lower().replace(",", " ").split()
                            for k in _keys[:4000])
            except Exception:
                _is_subject = False
                _is_object = False
            # MEASURED SEPARATOR (no word list): a research target must be
            # something the system has already asserted a proposition ABOUT --
            # i.e. it appears as a SUBJECT in its own store. Measured counts:
            #   junk  found 0, next 0, outside 0, parts 0, feature 0
            #   good  estuary 1, marl 1, wetland 1, basalt 4, lichen 2
            # This is the information-gap condition stated operationally: a gap
            # requires a KNOWN referent, so an unknown unknown is not researchable
            # and a bare label is not a concept. Nothing here is authored -- the
            # learnable set is derived from what the system already believes.
            # A REFERENT counts if the system has USED it -- as the subject of
            # something it asserted, or as the object (a category it named in a
            # relation). Measured: 2318 target tokens have no proposition of
            # their own, and after the closed-class filters that is thousands of
            # real referents ("capital", "state", "region") the drive never
            # looked at. This is the same information-gap condition, one hop out.
            if not (_is_subject or _is_object):
                return False
            # Relation vocabulary and participles are grammar, not referents:
            # "including", "used", "different" entered the pool as OBJECT tokens
            # because every row's tail contains them.
            if w.endswith("ing") or w in self._RELATION_WORD_TOKENS \
                    or w in self._CHROME_TOKENS:
                return False
            # Adjectives are a closed morphological class, not knowledge.
            if re.search(r"(ous|ful|ive|ical|ary|ish|less|able|ible)$", w):
                return False
            # Closed-class words that reached the store as "subjects" through
            # sloppy earlier extraction are not concepts either.
            try:
                from .curiosity import _SKIP as _FUNC_WORDS
                if w in _FUNC_WORDS:
                    return False
            except Exception:
                pass
            # Don't keep pouring cycles into a topic that has never paid off.
            try:
                if int((getattr(self, "_barren_topics", {}) or {}).get(w, 0)) >= 2:
                    return False
            except Exception:
                pass
            if len(_d) >= 60:
                _deg = 0
                try:
                    for nid in (self._concept_keywords or {}).get(w, [])[:2]:
                        _deg += len(list(self.graph.get_outgoing(nid))[:20])
                        _deg += len(list(self.graph.get_incoming(nid))[:20])
                except Exception:
                    _deg = 0
                if _deg >= 3:
                    return False
            return True

        candidates: List[Tuple[str, float]] = []
        seen_topics = set()

        # Source 1: Unresolved impossible queries (weight 5x)
        for iq in self._impossible_queries:
            if iq.resolved:
                continue
            topic = iq.subject.lower().strip()
            if topic and topic not in seen_topics and len(topic) >= 3:
                candidates.append((topic, 5.0))
                seen_topics.add(topic)

        # Source 2: High prediction error concepts (weight 3x, targeted query)
        high_pe_nodes = []
        for nid, node in list(self.graph.nodes.items()):
            if node.label and node.prediction_free_energy > 0.3:
                label = node.label.lower()
                if label not in seen_topics and len(label) >= 3:
                    high_pe_nodes.append((label, node.prediction_free_energy))
        high_pe_nodes.sort(key=lambda x: -x[1])
        for label, pe in high_pe_nodes[:5]:
            candidates.append((label, 3.0 * min(1.0, pe)))
            seen_topics.add(label)

        # Source 3: Contradiction pairs with confidence-mismatch scoring
        # Higher confidence mismatch = more uncertain = more curious to resolve
        for concept, antonyms in self._contradiction_map.items():
            # Look up edge confidence for both sides of contradiction
            concept_conf = self._get_concept_confidence(concept)
            for ant in antonyms:
                ant_conf = self._get_concept_confidence(ant)
                # Mismatch score: how uncertain are we which side is correct?
                mismatch = abs(concept_conf - ant_conf) * 2.0  # 0 if equal, up to 2.0
                # Base weight: higher for high-mismatch (ambiguity) AND low-mismatch (both confident but opposing)
                # This captures both "don't know which is right" and "both sides claim truth"
                conf_level = (concept_conf + ant_conf) / 2.0
                if conf_level > 0.6:
                    # Both confident but contradictory - interesting!
                    weight = 3.0 + mismatch * 0.5
                else:
                    # At least one side uncertain - knowledge gap
                    weight = 2.0 + mismatch * 0.75
                if concept not in seen_topics and len(concept) >= 3:
                    candidates.append((concept, max(2.0, weight)))
                    seen_topics.add(concept)
                if ant not in seen_topics and len(ant) >= 3:
                    candidates.append((ant, max(1.5, weight * 0.8)))
                    seen_topics.add(ant)

        # Source 4: Novel concepts via dormant edge ratio (high dormant = unexplored)
        all_labels = set()
        dormant_ratios = self._compute_dormant_edge_ratio()
        for nid, node in list(self.graph.nodes.items()):
            if node.label:
                all_labels.add(node.label.lower())
        unvisited = [l for l in all_labels if l not in seen_topics and len(l) >= 3]
        # Sort by dormant ratio descending (most unexplored first)
        unvisited.sort(key=lambda l: dormant_ratios.get(l, 0), reverse=True)
        for label in unvisited[:3]:
            dr = dormant_ratios.get(label, 0)
            novelty_weight = 0.5 + dr * 0.5  # range: 0.5 (fully explored) to 1.0 (fully dormant)
            candidates.append((label, novelty_weight))
            seen_topics.add(label)

        # Source 6: THIN-KNOWLEDGE SUBJECTS -- the direct operationalisation of
        # "what I know least about among things I know exist". Measured pool:
        # 232 subjects with no definition, 587 with a single proposition, 748 with
        # either. Without this source the selector starved to zero candidates,
        # because every other source samples the GRAPH while the gap lives in the
        # proposition store.
        try:
            _lp = getattr(self, "_learned_props", None)
            if _lp is not None:
                _supp = {}
                for _k in getattr(_lp, "_keys", ()):
                    _supp[_k[0]] = _supp.get(_k[0], 0) + 1
                _defs = getattr(self, "_definitions", {}) or {}
                _thin = []
                for _sub, _n in _supp.items():
                    if _sub in seen_topics or len(_sub) < 4:
                        continue
                    _d = (_defs.get(_sub) or "").strip()
                    if _n <= 1 or len(_d) < 60:
                        # least-known first: fewest rows, shortest description
                        _thin.append((_sub, (1.0 / (1 + _n)) + (1.0 if len(_d) < 60 else 0.0)))
                # OBJECT-ONLY REFERENTS: named in a relation, never described.
                # This is the largest untapped pool (2318 target tokens) and it
                # is exactly what the information-gap condition asks for -- known
                # referent, zero knowledge of its own.
                _obj_only = []
                for _key in getattr(_lp, "_keys", ()):
                    for _tok in str(_key[2]).lower().replace(",", " ").split():
                        if (len(_tok) >= 4 and _tok.isalpha() and _tok not in _supp
                                and _tok not in seen_topics):
                            _obj_only.append(_tok)
                for _tok in dict.fromkeys(_obj_only):
                    if len(_obj_only) > 4000:
                        break
                    _thin.append((_tok, 1.4))
                _thin.sort(key=lambda kv: -kv[1])
                for _sub, _w in _thin[:200]:
                    candidates.append((_sub, min(2.5, 1.0 + _w * 0.5)))
                    seen_topics.add(_sub)
        except Exception:
            pass

        # Generate targeted queries for top contradiction candidates
        # Skip already-explored pairs to prevent "good vs bad debate" repetition
        contradiction_queries = []
        for topic, _ in candidates:
            if topic in self._contradiction_map:
                for ant in self._contradiction_map[topic]:
                    pair = (topic, ant) if topic < ant else (ant, topic)
                    if pair in self._explored_contradictions:
                        continue
                    targeted = self._generate_curiosity_query(
                        topic, source_type="contradiction", antonym=ant)
                    if targeted != topic:
                        contradiction_queries.append((targeted, pair))
        # Queue contradiction-specific queries directly
        for cq, pair in contradiction_queries[:2]:
            if self._bg_learning_active and cq not in self._bg_learning_queue:
                self.queue_background_search(cq)
                self._explored_contradictions.add(pair)

        # Source 5: Random graph walk from high-degree hubs (serendipity)
        if len(self.graph.nodes) > 0:
            degree_counts: Dict[int, int] = {}
            for src, tgt in list(self.graph.edges):
                degree_counts[src] = degree_counts.get(src, 0) + 1
                degree_counts[tgt] = degree_counts.get(tgt, 0) + 1
            if degree_counts:
                top_hub_id = max(degree_counts, key=degree_counts.get)
                hub_node = self.graph.get_node(top_hub_id)
                if hub_node and hub_node.label:
                    current_id = top_hub_id
                    for _ in range(2):
                        edges = list(self.graph.get_outgoing(current_id))
                        if not edges:
                            break
                        next_id = self.rng.choice([e[0] for e in edges]) if len(edges) > 1 else edges[0][0]
                        next_node = self.graph.get_node(next_id)
                        if next_node and next_node.label:
                            lbl = next_node.label.lower()
                            if lbl not in seen_topics and len(lbl) >= 3:
                                candidates.append((lbl, 0.8))
                                seen_topics.add(lbl)
                            current_id = next_id

        # Phase 18b: Boost candidates matching user's recent interests (priming)
        if self._user_query_topics:
            for i in range(len(candidates)):
                topic, weight = candidates[i]
                # Check if topic or any part matches user's recent queries
                for uq in self._user_query_topics[-3:]:  # last 3 topics
                    if uq in topic or topic in uq:
                        candidates[i] = (topic, min(2.0, weight * 1.5))  # 1.5x boost (capped at 2.0)
                        break
                    # Also check if the topic is connected to user's interests via graph
                    uq_nids = self._concept_keywords.get(uq, [])
                    topic_nids = self._concept_keywords.get(topic, [])
                    if uq_nids and topic_nids:
                        for un in uq_nids:
                            for tn in topic_nids:
                                if self.graph.get_edge(un, tn) or self.graph.get_edge(tn, un):
                                    candidates[i] = (topic, min(1.5, weight * 1.3))  # 1.3x boost (capped at 1.5)
                                    break

        # Initialize diversity tracking
        if not hasattr(self, '_recent_curiosity_selections'):
            self._recent_curiosity_selections = []  # list of (topic, turn_count)
        if not hasattr(self, '_curiosity_selection_cooldown'):
            self._curiosity_selection_cooldown = 10  # suppress selected topics for N turns (increased from 5)
        if not hasattr(self, '_bg_learning_cycles'):
            self._bg_learning_cycles = 0
        # Clear old selections from different turn domains (chat vs background)
        # This prevents old chat turns from permanently blocking background selections
        current_domain_turn = self._bg_learning_cycles if self._bg_learning_cycles > 0 else self.turn_count
        if self._recent_curiosity_selections:
            # Check if we're in a different turn domain than existing entries
            latest_turn = self._recent_curiosity_selections[-1][1]
            # If the latest turn is in the "other" domain (e.g., chat turns 40+ vs background 0+),
            # clear the history to allow fresh selections
            domain_threshold = 20  # turns threshold to consider different domains
            if latest_turn > domain_threshold and current_domain_turn <= domain_threshold:
                self._recent_curiosity_selections = []

        # ----- DIVERSITY: Penalize recently selected topics -----
        # ONE monotonic stage counter for selections. Mixing chat turns with
        # background cycles made `recency` NEGATIVE whenever the two domains
        # disagreed (a stamp of 12 chat turns read against cycle 1), and
        # 0.2 ** -11 is a multiplier of ~49 million -- the "penalty" became a
        # reward, so the selector re-picked the same four concepts every cycle
        # forever. Measured before the fix: 4 cycles x 4 picks returned
        # life/substance/water/philosophy all 16 times.
        if not hasattr(self, "_curiosity_step"):
            self._curiosity_step = 0
        self._curiosity_step += 1
        current_turn = self._curiosity_step
        self._bg_learning_cycles += 1
        # Clean old entries
        self._recent_curiosity_selections = [
            (t, turn) for t, turn in self._recent_curiosity_selections
            if max(0, current_turn - turn) < self._curiosity_selection_cooldown
        ]
        recently_selected = {t for t, _ in self._recent_curiosity_selections}
        
        # Penalize recently selected topics
        penalized_candidates = []
        for topic, weight in candidates:
            if topic in recently_selected:
                # Decay weight exponentially based on recency
                for t, turn in self._recent_curiosity_selections:
                    if t == topic:
                        weight = weight * _recency_penalty(current_turn, turn)
                        break
            penalized_candidates.append((topic, weight))
        # HARD ROTATION. The exponential penalty scaled weights but left the
        # ORDER unchanged when every top candidate had been selected before, so
        # the same five concepts were re-picked deterministically (measured:
        # 'structure, drugs, depressurization' three picks in a row). A topic
        # selected within the cooldown is excluded outright -- one rule, testable.
        # A COOLDOWN, not a permanent ban: excluding everything ever selected
        # emptied the pool after two cycles ("no topics selected; stopping").
        _now_turn = int(getattr(self, "_curiosity_step", 0))
        _too_recent = {t for t, _turn in self._recent_curiosity_selections
                       if _now_turn - _turn <= 8}
        candidates = [(t, w) for t, w in penalized_candidates
                      if t not in _too_recent and _worth_learning(t)]

        # EPSILON-GREEDY: 35% chance to pick random unvisited concept (pure exploration)
        epsilon = 0.35
        # The random pick was the largest single source of junk requests; the
        # same gate applies to it, so "explore" means explore CONCEPTS.
        unvisited_labels = [l for l in all_labels
                            if l not in seen_topics and len(l) >= 3
                            and _worth_learning(l)]
        if unvisited_labels and self.rng.random() < epsilon:
            random_topic = self.rng.choice(unvisited_labels)
            candidates.append((random_topic, 0.5))  # low weight but could be picked
            if self._trace_enabled:
                print(f"  [curiosity] epsilon-exploration: {random_topic}")

        # ── NAMEABILITY BAND ──────────────────────────────────────────────
        # A research target has to be a NAMED gap, not an unknown unknown. Both
        # extremes waste a background cycle: a concept with no structure at all
        # is a bare label, so whatever comes back has nothing to attach to
        # (this is where the "no_chain" / "already knew the words" statuses came
        # from — the selector was pointing the crawler at the least-structured
        # nodes), and a fully-known concept has no gap to close.
        # Lower bound = the point below which a node has essentially no edges;
        # upper bound = the point above which nothing is unknown about it.
        import os as _os
        _NAME_MIN_CONF, _NAME_MAX_CONF = 0.15, 0.85
        if _os.environ.get("RAVANA_NAMEABILITY", "1") == "0":
            _NAME_MIN_CONF, _NAME_MAX_CONF = 0.0, 1.0
        try:
            # A label is only NAMEABLE if it names something. Function words and
            # their inflections ("called", "made", "first") reached the selector
            # as graph nodes and were researched as if they were concepts; the
            # closed class is a legitimate constant, so it is filtered here
            # rather than trusted to the learner.
            try:
                from ravana.learn.dialogue_memory import _STOPWORDS as _FUNC
            except Exception:
                _FUNC = frozenset()

            def _lemmas(w: str):
                yield w
                for suf, cut in (("ing", 3), ("ed", 2), ("es", 2), ("s", 1)):
                    if len(w) > len(suf) + 2 and w.endswith(suf):
                        yield w[:-cut]
                if w.endswith("ied"):
                    yield w[:-3] + "y"

            # `_STOPWORDS` covers 176 function words and stops at the
            # prepositions: measured, the selector went on to research "often",
            # "much", "known", "important", "three", "found", "early". Those are
            # still closed-class (adverb / quantifier / numeral / participle),
            # not concepts, so the class is extended here rather than trusting
            # the learner to filter them.
            _FUNC_EXTRA = frozenset("""
                often much very many few several most more less least only
                just also too even still yet again almost quite rather really
                three four five six seven eight nine ten first second third
                important different similar various common general specific
                known found made given taken seen called early late long short
                big small large little good bad best worst new old same other
                global local general basic main whole part whole overall
                view type kind sort form way thing things something anything
                much little enough such what which whose when where while
                """.split())

            def _nameable_label(w: str) -> bool:
                if not w or len(w) < 3:
                    return False
                if w in _FUNC_EXTRA:
                    return False
                if _FUNC and any(l in _FUNC for l in _lemmas(w)):
                    return False
                # Ordinals / determiners are closed-class too.
                if w in {"first", "second", "third", "last", "next", "other",
                         "same", "many", "most", "some", "such", "very",
                         "something", "anything", "nothing", "everything",
                         "someone", "anyone", "everyone", "thing", "stuff",
                         "itself", "myself", "yourself", "there", "here"}:
                    return False
                return True

            _band, _outside = [], []
            for _topic, _w in candidates:
                if not _nameable_label(_topic):
                    _outside.append((_topic, _w))
                    continue
                _c = self._get_concept_confidence(_topic)
                (_band if _NAME_MIN_CONF <= _c <= _NAME_MAX_CONF else _outside).append(
                    (_topic, _w))
            if _band:
                candidates = _band + _outside[:max(0, max_topics - len(_band))]
                if self._trace_enabled:
                    print(f"  [curiosity] nameability band "
                          f"{_NAME_MIN_CONF}-{_NAME_MAX_CONF}: "
                          f"{len(_band)} in band, {len(_outside)} excluded")
        except Exception:
            pass

        candidates.sort(key=lambda x: -x[1])
        selected = [topic for topic, _ in candidates[:max_topics]]

        # Track selections
        for topic in selected:
            self._recent_curiosity_selections.append((topic, current_turn))

        # For sync mode (max_topics=0), still track the top candidate for diversity
        if max_topics == 0 and candidates:
            top_topic = candidates[0][0]
            self._recent_curiosity_selections.append((top_topic, current_turn))

        if selected and self._trace_enabled:
            weights_str = ", ".join(f"{t}({w:.1f})" for t, w in candidates[:max_topics])
            print(f"  [curiosity] auto-selected: {weights_str} (urgency={self._curiosity_urgency:.2f})")

        self._last_auto_learn_turn = self.turn_count
        return selected

    # ─── C-lite / E: additive active-inference curiosity (engine path) ───
    # Mirrors ravana.web.learner.WebLearner.knowledge_gap / curiosity_e_step
    # (the ChatInterface path). The engine uses ConceptGraph (not a GraphEngine
    # wrapper), so we adapt the engine's graph + label index into the
    # GraphEngine-shaped interface WebToGraph / ActiveInferenceController expect.
    # Fully additive: existing mixin behaviour is untouched; these are opt-in
    # helpers driven by the live learning loop.

    def _get_web_to_graph(self):
        """Lazily build (and cache) a WebToGraph over the engine's own graph.

        Returns None if the dependencies are unavailable so callers stay safe.
        """
        if getattr(self, "_web_to_graph", None) is not None:
            return self._web_to_graph
        try:
            from ravana.web.web_to_graph import WebToGraph
            from ravana.learn.intake import KnowledgeIntake
            shim = _EngineGraphShim(self)
            # Route ingestion through the schema-consistency gate when the
            # host exposes one (CognitiveChatEngine does; ChatInterface does
            # not, and simply keeps the legacy unconditional write).
            _getter = getattr(self, "_get_knowledge_intake", None)
            _intake = _getter() if callable(_getter) else None
            self._web_to_graph = WebToGraph(
                shim, source="engine",
                intake=_intake if isinstance(_intake, KnowledgeIntake) else None)
        except Exception:
            self._web_to_graph = None
        return self._web_to_graph

    def knowledge_gap(self, topic: str):
        """EFE proxy for a topic via the engine's own graph (C-lite/E bridge)."""
        w2g = self._get_web_to_graph()
        if w2g is None:
            # graceful fallback: no signal
            from ravana.web.web_to_graph import KnowledgeGap
            return KnowledgeGap(topic=topic, known_edges=0, efe=0.0)
        return w2g.knowledge_gap(topic)

    def curiosity_e_step(self, candidate_topics: Optional[List[str]] = None) -> Optional[str]:
        """E: one active-inference curiosity step over the engine's graph.

        Picks the argmax-EFE topic (sparse neighbourhood = most uncertain) and
        returns it — the epistemic action. Additive to _auto_select_curiosity_topics.
        """
        if candidate_topics is None:
            # default pool: all known concept labels
            candidate_topics = list(getattr(self, "_concept_keywords", {}).keys())
        if not candidate_topics:
            return None
        try:
            from ravana.core.active_inference import ActiveInferenceController
            w2g = self._get_web_to_graph()
            if w2g is None:
                return candidate_topics[0]
            def _pfe(t):
                nid = self._concept_keywords.get(t.lower().strip(), [None])[0]
                if nid is None:
                    return 0.0
                node = self.graph.get_node(nid)
                return float(getattr(node, "prediction_free_energy", 0.0) or 0.0)
            # Triplet-inference epistemic signal (Phase 4): relational-
            # structure uncertainty about a topic = mean epistemic value of
            # the predicates observed in triples about it (predicates with
            # little evidence -> high value -> curiosity drive). Rides the
            # controller's third uncertainty slot; 0.0 when no data (purely
            # additive, never swamps gap/pfe).
            _t_op = getattr(self, "triplet_op", None)
            def _rel_ev(t):
                if _t_op is None:
                    return 0.0
                try:
                    from ravana.core.triplet_inference import (
                        InferenceCuriosityHook)
                    hook = InferenceCuriosityHook(_t_op.memory)
                    preds = {tr.predicate
                             for tr in _t_op.memory.triples_about(t)}
                    if not preds:
                        return 0.0
                    return sum(hook.epistemic_value(pr)
                               for pr in preds) / len(preds)
                except Exception:
                    return 0.0
            ctrl = ActiveInferenceController(
                gap_fn=w2g.knowledge_gap, pfe_fn=_pfe,
                contradiction_fn=_rel_ev)
            return ctrl.select_target(candidate_topics)
        except Exception:
            return candidate_topics[0]


class _EngineGraphShim:
    """Adapt CognitiveChatEngine's ConceptGraph + label index to the
    GraphEngine-shaped interface WebToGraph expects (_all_labels, graph,
    _glove_vector, dim). Read-only view; WebToGraph mints nodes via graph.add_node.
    """

    def __init__(self, engine):
        self._engine = engine
        self.graph = engine.graph
        self.dim = engine.dim
        self._glove_vector = engine._glove_vector
        self._safety_valence = None  # built lazily (needs GloVe)

    @property
    def _safety(self):
        """Learned distributional safety gate (Stage 7): replaces the hardcoded
        INAPPROPRIATE_WORDS list with OFC-style valence proximity to profanity
        anchors. Loaded from data/safety_valence.json if present, else seeded
        from INAPPROPRIATE_WORDS (fail-open, no regression)."""
        if self._safety_valence is None:
            try:
                from .safety_valence import SafetyValence, _HARD_OVERRIDE
                _loaded = SafetyValence.load()
                if _loaded is not None and (_loaded._anchors or _loaded.hard_override):
                    self._safety_valence = _loaded
                elif callable(self._glove_vector):
                    self._safety_valence = SafetyValence.from_seed(
                        self._glove_vector, _HARD_OVERRIDE)
            except Exception:
                self._safety_valence = None
        return self._safety_valence

    @property
    def _all_labels(self):
        # engine maps label -> list of nids; WebToGraph wants label -> first nid
        kw = self._concept_keywords
        graph = getattr(self._engine, "graph", None)
        # Live-only resolution: a stale id (node pruned but index not cleaned)
        # would make writers attach edges to a dead node, leaving a coherent
        # chain in the edge table that no enumeration can reach. Omit such
        # labels so _ensure_node mints a fresh, live node instead.
        out = {}
        for lab, nids in kw.items():
            for nid in (nids or []):
                if graph is None or getattr(graph, "get_node", lambda _i: None)(nid) is not None:
                    out[lab] = nid
                    break
        return out

    @_all_labels.setter
    def _all_labels(self, value):
        # WebToGraph's _ensure_node assigns into this mapping. The engine's
        # authoritative index is _concept_keywords (label -> [nids]); without
        # this setter the assignment lands on a temporary dict and is lost,
        # so every label minted through this shim was invisible to anything
        # that later resolves it by name.
        if isinstance(value, dict):
            kw = getattr(self._engine, "_concept_keywords", None)
            if isinstance(kw, dict):
                for lab, nid in value.items():
                    nids = kw.setdefault(lab, [])
                    if nid not in nids:
                        nids.append(nid)

    @property
    def _concept_keywords(self):
        """Proxy the engine's authoritative label index."""
        return getattr(self._engine, "_concept_keywords", {})


