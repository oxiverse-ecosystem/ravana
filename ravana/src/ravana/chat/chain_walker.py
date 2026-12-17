"""Auto-generated mixin module for CognitiveChatEngine."""
from __future__ import annotations
import sys, os, time, random, json, re, threading, hashlib
import urllib.request
import socket
socket.setdefaulttimeout(4.0)
from urllib.error import URLError
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple, Set
from collections import deque, Counter


from .constants import TEEN_CONCEPTS, WEB_GARBAGE, STOP_WORDS, INAPPROPRIATE_WORDS, _is_keyboard_mash, _is_question_phrase
# Research item E: provenance-favoring admission (TGComplete-style)
from .provenance import (
    provenance_class, admit_as_fact, provenance_adjusted_confidence, surface_cue,
    is_verifiable,
)
from .models import ChainHop, ChainTrace, CognitiveResponseContext
from ravana.graph.engine import DOMAIN_CONCEPTS
from ravana.language.surface_realizer import DiscourseState
from ravana.bootstrap.pmi_seeder import PMISeeder, load_corpus, compute_pmi_from_corpus
from ravana.chat.synaptic_dynamics import (
    relevance_suppression_dual, degree_suppression,
    recency_modulation, task_relevance_gate,
    post_hoc_relevance_filter, rlm_confidence_modulation,
    valence_modulation, dominance_modulation,
    edge_strength_suppression, repetition_penalty,
    dormant_edge_modulation, self_penalty_gate,
    sigmoid_gate,
)

# Compute project root (same logic as engine.py)
_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


class ChainWalkerMixin:
    """Mixin providing graph traversal, relation inference, and chain walking methods."""

    def _seed_concepts(self):
        """Seed the graph using corpus-driven PMI bootstrapping.
        Replaces all hardcoded TEEN_CONCEPTS, semantic_edges, causal_edges,
        contrastive_edges, etc. with data-driven PMI statistics from corpus."""
        self._concept_labels = set()
        
        # PMI-driven seeding from corpus
        corpus_path = os.path.join(_proj_root, "data", "corpora", "teen_seeds.txt")
        import math
        
        # Load sentences from corpus or use fallback
        pmi_sentences = load_corpus(corpus_path)
        concepts, pmi_edges = compute_pmi_from_corpus(
            pmi_sentences, min_freq=2, min_pmi=0.3, max_concepts=200,
            stop_words=STOP_WORDS
        )
        
        # Supplement with essential fallback if corpus too small
        if len(concepts) < 20:
            fallback = PMISeeder().get_fallback_concepts()
            existing = set(concepts)
            for fc in fallback:
                if fc not in existing:
                    concepts.append(fc)
        
        # Add concepts to graph
        label_to_id = {}
        for word in concepts:
            vec = self._glove_vector(word)
            if vec is None:
                h = hash(word) % 10000
                vr = np.random.RandomState(h + 42)
                vec = vr.randn(self.dim).astype(np.float32) * 0.15
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec /= norm
            node = self.graph.add_node(vector=vec, label=word)
            self._concept_labels.add(word.lower())
            self._concept_keywords.setdefault(word, []).append(node.id)
            label_to_id[word] = node.id
        
        # Apply PMI edges
        auto_count = min(len(pmi_edges), 300)
        for w1, w2, pmi in pmi_edges[:300]:
            nid1 = label_to_id.get(w1)
            nid2 = label_to_id.get(w2)
            if nid1 is not None and nid2 is not None:
                if self.graph.get_edge(nid1, nid2) is None and self.graph.get_edge(nid2, nid1) is None:
                    weight = 0.15 + 0.6 * (1.0 / (1.0 + math.exp(-pmi + 1.0)))
                    weight = min(0.75, max(0.15, weight))
                    self.graph.add_edge(nid1, nid2, weight=weight + self.rng.uniform(0, 0.08),
                                       relation_type="semantic")
        
        # Minimal hub wiring (self -> cognitive action) - irreducible primitives
        for word in ["i", "you", "we", "think", "feel", "know", "want", "like", "say"]:
            if word not in label_to_id:
                vec = self._glove_vector(word)
                if vec is None:
                    h = hash(word) % 10000
                    vr = np.random.RandomState(h + 42)
                    vec = vr.randn(self.dim).astype(np.float32) * 0.15
                    norm = float(np.linalg.norm(vec))
                    if norm > 0:
                        vec /= norm
                node = self.graph.add_node(vector=vec, label=word)
                self._concept_labels.add(word.lower())
                self._concept_keywords.setdefault(word, []).append(node.id)
                label_to_id[word] = node.id
        
        hub_edges = [
            ("i", "think", 0.45), ("i", "feel", 0.45),
            ("i", "know", 0.45), ("i", "want", 0.45),
            ("think", "knowledge", 0.35), ("feel", "love", 0.35),
            ("know", "learn", 0.35), ("know", "understand", 0.35),
        ]
        for src, tgt, bw in hub_edges:
            sid = label_to_id.get(src)
            tid = label_to_id.get(tgt)
            if sid is not None and tid is not None and self.graph.get_edge(sid, tid) is None:
                self.graph.add_edge(sid, tid, weight=bw + self.rng.uniform(0, 0.1),
                                   relation_type="causal")
        
        # Auto-wire GloVe-similar concepts
        nids = list(label_to_id.values())
        gwired = 0
        for i in range(min(len(nids), 100)):
            ni = self.graph.get_node(nids[i])
            if ni is None or ni.vector is None:
                continue
            for j in range(i + 1, min(len(nids), i + 50)):
                if self.graph.get_edge(nids[i], nids[j]) is not None or self.graph.get_edge(nids[j], nids[i]) is not None:
                    continue
                nj = self.graph.get_node(nids[j])
                if nj is None or nj.vector is None:
                    continue
                sim = float(np.dot(ni.vector, nj.vector))
                if sim > 0.65:
                    weight = min(0.5, sim * 0.5)
                    edge = self.graph.add_edge(nids[i], nids[j], weight=weight, relation_type="semantic")
                    edge.confidence = 0.02
                    self._dormant_edges.add((nids[i], nids[j]))
                    gwired += 1
        
        self._all_labels = label_to_id
        # Build contradiction map from antipodal GloVe pairs
        contrastive_pairs = []
        for i in range(min(len(nids), 80)):
            ni = self.graph.get_node(nids[i])
            if ni is None or ni.vector is None or not ni.label:
                continue
            for j in range(i + 1, min(len(nids), 80)):
                nj = self.graph.get_node(nids[j])
                if nj is None or nj.vector is None or not nj.label:
                    continue
                cos = float(np.dot(ni.vector, nj.vector))
                if cos < -0.15:
                    contrastive_pairs.append((ni.label, nj.label))
        self._build_contradiction_map(contrastive_pairs)
        
        migrated = self._correct_relation_types()
        self._build_concept_pos()
        if hasattr(self, 'cerebellar_ngram') and hasattr(self, '_concept_pos'):
            self.cerebellar_ngram.seed_from_pos(self._concept_pos)
        if hasattr(self, 'syntactic_assembly') and hasattr(self, '_concept_pos'):
            self.syntactic_assembly.seed_from_pos(self._concept_pos)
            # Keep the assembly's POS view in sync with the engine's learned map
            # (it is rebuilt by _build_concept_pos, so a stale copy would let
            # `_determine_article` mis-classify common nouns as proper).
            self.syntactic_assembly._concept_pos = self._concept_pos
        extra = f", {migrated} reclassified" if migrated else ""
        print(f"  [PMI] Seeded {len(self.graph.nodes)} concepts, {len(self.graph.edges)} connections"
              f" ({auto_count} PMI-wired, {gwired} GloVe-wired){extra}")

    def _build_concept_pos(self):
        """Build POS tags for seeded concepts based on word characteristics."""
        from ravana.chat.constants import KNOWN_VERBS, KNOWN_ADJS, FUNCTION_WORDS, FUNCTION_POS

        verb_suffixes = ['ing', 'ed', 'ize', 'ify', 'ate', 'en', 'ish']
        adj_suffixes = ['able', 'ible', 'ful', 'less', 'ous', 'al', 'ic', 'ive']

        # Iterate over all graph node labels, not just _concept_labels
        for node in list(self.graph.nodes.values()):
            if node.label:
                ll = node.label.lower()
                is_verb = ll in KNOWN_VERBS
                if not is_verb:
                    # Check third person singular -s (e.g. happens, differs, leads)
                    if ll.endswith('s'):
                        if ll[:-1] in KNOWN_VERBS:
                            is_verb = True
                        elif ll.endswith('es') and ll[:-2] in KNOWN_VERBS:
                            is_verb = True
                
                if is_verb:
                    self._concept_pos[ll] = 'verb'
                elif ll in KNOWN_ADJS:
                    self._concept_pos[ll] = 'adj'
                elif any(len(ll) > len(s) + 1 and ll.endswith(s) for s in verb_suffixes):
                    self._concept_pos[ll] = 'verb'
                elif any(len(ll) > len(s) + 1 and ll.endswith(s) for s in adj_suffixes):
                    self._concept_pos[ll] = 'adj'
                elif ll in FUNCTION_WORDS:
                    self._concept_pos[ll] = FUNCTION_POS.get(ll, 'adv')
                else:
                    self._concept_pos[ll] = 'noun'


    def _bootstrap_domain_concepts(self):
        """Seed domain-specific concepts (oxiverse, intentforge, ravana) with rich structure."""
        domain_relation_type_map = {
            "is_a": "semantic",
            "causal": "causal",
            "contrastive": "contrastive",
            "part_of": "contextual",
        }

        def _ensure_concept(label):
            for n in list(self.graph.nodes.values()):
                if n.label == label:
                    return n.id
            vec = self._glove_vector(label)
            if vec is None:
                h = hash(label) % 50000
                vr = np.random.RandomState(h + 100)
                vec = vr.randn(self.dim).astype(np.float32) * 0.1
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec /= norm
            n = self.graph.add_node(vector=vec, label=label)
            n.stability = 0.8
            self._concept_labels.add(label.lower())
            self._concept_keywords.setdefault(label, []).append(n.id)
            for part in label.split():
                if len(part) >= 3 and part not in self._concept_labels:
                    self._concept_keywords.setdefault(part, []).append(n.id)
            return n.id

        created = []
        for concept_name, meta in DOMAIN_CONCEPTS.items():
            if any(node.label == concept_name for node in list(self.graph.nodes.values())):
                continue
            node_id = _ensure_concept(concept_name)
            for kw in meta["keywords"].split():
                if kw not in self._concept_labels:
                    self._concept_keywords.setdefault(kw, []).append(node_id)
            for (src, tgt, rel_type, weight) in meta["relations"]:
                src_id = node_id if src == concept_name else _ensure_concept(src)
                tgt_id = node_id if tgt == concept_name else _ensure_concept(tgt)
                mapped_rel = domain_relation_type_map.get(rel_type, "semantic")
                if self.graph.get_edge(src_id, tgt_id) is None:
                    self.graph.add_edge(src_id, tgt_id, weight=weight, confidence=0.9, relation_type=mapped_rel)
            created.append(concept_name)
        if created:
            print(f"  [Domain] Bootstrapped {len(created)} domain concepts: {', '.join(created)}")
            # Record these as AUTHORED-seed concepts so the seeded-relation
            # answer path may surface their hand-authored edges (and ONLY
            # theirs — not the noisy web associations of ordinary concepts).
            for _c in created:
                self._seeded_domain_concepts.add(_c.lower())

        # NOTE: the previous hardcoded 6-entry default_definitions seed
        # (ravana / oxiverse / intentforge / hebbian learning / cognitive
        # architecture / privacy) has been REMOVED to stay consistent with the
        # M3–M6 "learned-replaces-hardcoded" direction. Self/ecosystem facts are
        # now acquired the same way as any other fact — via the Wikipedia /
        # Wikidata summary path (kb_describe) and the live web learner — so no
        # propositional claim about the world is hand-authored. The domain
        # CONCEPT NODES + typed edges above are still bootstrapped (they are
        # graph structure, not authored natural-language definitions).

        # Dynamically seed proper nouns from DOMAIN_CONCEPTS
        for concept_name in DOMAIN_CONCEPTS.keys():
            self._proper_nouns.add(concept_name.lower())

        # Dynamically seed proper nouns from teen_seeds.txt (by checking capitalized words inside sentences)
        corpus_path = os.path.join(_proj_root, "data", "corpora", "teen_seeds.txt")
        if os.path.exists(corpus_path):
            try:
                import re
                with open(corpus_path, "r", encoding="utf-8") as f:
                    corpus_text = f.read()
                # Split by sentence boundary
                sentences = re.split(r'[.!?]\s+', corpus_text)
                for sent in sentences:
                    words = sent.strip().split()
                    if len(words) > 1:
                        for w in words[1:]:
                            clean_w = w.strip(".,!?\"'()[]{}*:;")
                            if clean_w and clean_w[0].isupper() and clean_w.lower() not in STOP_WORDS:
                                self._proper_nouns.add(clean_w.lower())
            except Exception:
                pass


    _NONCONCEPT_SUFFIX_EXCEPTIONS = {"family", "ally", "supply", "reply", "fly",
                                     "only", "early", "holy", "ugly", "silly",
                                     "jelly", "belly", "rally", "tally", "folly",
                                     "monopoly", "anomaly", "italy", "july"}

    def _glove_word_is_nonconcept(self, word: str) -> bool:
        """True when a word is structurally not a CONCEPT (verb, adverb, preposition).

        Used at node creation. Nothing here is a topic list: the tests are the
        shared verb detector, English adverb morphology, and the closed-class
        preposition/conjunction sets from the parser.
        """
        w = (word or "").lower().strip("'")
        if not w:
            return True
        try:
            from ravana.language.comprehension import (
                _PREPOSITIONS, _CONJUNCTIONS, _ADVERBIALS)
        except Exception:
            _PREPOSITIONS, _CONJUNCTIONS, _ADVERBIALS = set(), set(), set()
        if w in _ADVERBIALS:
            return True
        if w in _PREPOSITIONS or w in _CONJUNCTIONS:
            return True
        if w.endswith("ly") and w not in self._NONCONCEPT_SUFFIX_EXCEPTIONS:
            return True
        _comp = getattr(self, "comprehender", None)
        _isv = getattr(_comp, "_is_verb", None)
        if _isv is not None:
            try:
                if _isv(w, ""):
                    return True
            except Exception:
                pass
        return False

    def _auto_expand_concepts(self, text: str) -> int:
        """Phase 1.1+1.2: Auto-expand graph from user input.

        For each meaningful word in input that is not yet a graph concept:
        - If word has a GloVe vector: add as concept node, wire to top-5 GloVe
          nearest neighbors (Phase 1.1), then auto-wire to ALL existing concepts
          with cosine > 0.5 (Phase 1.2).
        - If word has no GloVe vector: skip (web search handles later).

        Returns number of new concepts added.
        """
        # Extract meaningful words from input
        words = re.findall(r"[a-zA-Z']{3,}", text.lower())
        meaningful = set()
        for w in words:
            wc = w.strip("'")
            # A CONCEPT IS A THING, NOT A PART OF SPEECH. Measured: every word
            # with a GloVe vector became a permanent graph node, so "next" became
            # a concept -- and then steered topic continuity ("hello. we were on
            # next."). The verb test and the closed-class lists already know the
            # difference, so creation uses them rather than a new stoplist.
            try:
                if self._glove_word_is_nonconcept(wc):
                    continue
            except Exception:
                pass
            if wc not in STOP_WORDS and wc not in WEB_GARBAGE and wc not in INAPPROPRIATE_WORDS and len(wc) >= 3:
                # Never auto-expand keyboard-mashed gibberish (e.g. 'asdf',
                # 'qwer') into permanent graph concepts.
                if _is_keyboard_mash(wc):
                    continue
                meaningful.add(wc)
        if not meaningful:
            return 0

        # Build set of existing graph labels for fast lookup
        existing_labels = set()
        for nid, node in list(self.graph.nodes.items()):
            if node.label:
                existing_labels.add(node.label.lower())

        new_count = 0
        new_nodes: Dict[str, int] = {}  # word -> node_id

        # Phase 1.1: Add each new word as a concept (GloVe only, skip non-GloVe)
        for word in meaningful:
            if word in existing_labels:
                continue
            vec = self._glove_vector(word)
            if vec is None:
                # OOV fallback: build composite vector from constituent words.
                # Without this, OOV words (e.g., 'blockchain') are never added to
                # _concept_keywords, making subject_ids empty and disabling the
                # topic relevance gate (primary_ids = set() -> falsy -> no gating).
                part_vecs = []
                for split_pos in range(3, len(word) - 2):
                    sub1, sub2 = word[:split_pos], word[split_pos:]
                    v1 = self._glove_vector(sub1)
                    v2 = self._glove_vector(sub2)
                    if v1 is not None and v2 is not None:
                        part_vecs = [v1, v2]
                        break
                if len(part_vecs) >= 2:
                    composite = np.mean(part_vecs, axis=0).astype(np.float32)
                    norm = float(np.linalg.norm(composite))
                    if norm > 0:
                        vec = composite / norm
                if vec is None:
                    # Skip completely OOV words in auto-expansion to let web search discover them
                    continue
            node = self.graph.add_node(vector=vec, label=word)
            self._concept_keywords[word] = self._concept_keywords.get(word, []) + [node.id]
            self._concept_labels.add(word.lower())
            existing_labels.add(word)
            new_nodes[word] = node.id
            new_count += 1

        if not new_nodes:
            return 0

        # Phase 1.1+1.2: Wire new concepts to existing graph concepts via vector similarity
        for word, nid in new_nodes.items():
            node = self.graph.get_node(nid)
            if node is None or node.vector is None:
                continue

            # FAISS/vectorized: matrix multiply instead of per-node Python loop
            similarities = []
            # Ensure vector matrix is rebuilt if dirty (nodes may have been recently added)
            if self.graph._vectors_dirty or self.graph._vector_matrix_normed is None:
                self.graph._rebuild_vector_matrix()
            if self.graph._vector_matrix_normed is not None and len(self.graph._node_id_order) > 0:
                vec_norm = node.vector / (np.linalg.norm(node.vector) + 1e-15)
                all_sims = self.graph._vector_matrix_normed @ vec_norm.astype(np.float32)
                for idx in np.where(all_sims > 0.3)[0]:
                    other_nid = self.graph._node_id_order[idx]
                    if other_nid == nid:
                        continue
                    other_node = self.graph.get_node(other_nid)
                    if other_node is None or other_node.label is None or other_node.vector is None:
                        continue
                    if other_node.label.lower() in new_nodes:
                        continue
                    similarities.append((other_nid, float(all_sims[idx])))

            if not similarities:
                continue

            # Phase 2.4: Use np.argpartition for O(N) top-5 selection
            # instead of O(N log N) full sort
            sim_array = np.array([s[1] for s in similarities], dtype=np.float32)
            nid_array = np.array([s[0] for s in similarities], dtype=np.int32)

            # Phase 9b: Wire using prediction-error-based learning
            # Initial weight = raw GloVe similarity (no arbitrary cap)
            # Then one gradient step refines the weight toward accurate prediction
            k_top = min(5, len(sim_array))
            if k_top > 0:
                top_idx = np.argpartition(sim_array, -k_top)[-k_top:]
                top_order = np.argsort(-sim_array[top_idx])
                top_idx = top_idx[top_order]
                wired_11 = 0
                for idx in top_idx:
                    if wired_11 >= 5:
                        break
                    sim = float(sim_array[idx])
                    other_nid = int(nid_array[idx])
                    if sim > 0.4 and self.graph.get_edge(nid, other_nid) is None:
                        weight = min(0.6, sim * 0.6)
                        other_node = self.graph.get_node(other_nid)
                        other_label = other_node.label if other_node else word
                        # DEPRECATED MEASUREMENT (docs/TYPING_ACCURACY_IS_CIRCULAR.md):
                        # this label is a semantic-direction proxy scored 0/32 on
                        # independent labels. Kept so existing wiring stays
                        # reproducible; it is NOT evidence and must not be
                        # asserted as a committed relation.
                        inf_type, _ = self._infer_relation_type(word, other_label, "semantic")
                        # MEASURED (docs/TYPING_ACCURACY_IS_CIRCULAR.md): this
                        # proxy scores 0/32 on independent labels, and writing
                        # its output as the edge's relation_type made a
                        # GloVe-proximity edge assert as CAUSAL -- measured as
                        # `rain -> heat` (w=0.35) surfacing in "Rain leads to
                        # heat, and that in turn leads to climate". The comment
                        # above already said the label "must not be asserted as a
                        # committed relation"; the write contradicted it.
                        #
                        # Write `semantic` (what the edge actually is: a
                        # co-occurrence/similarity link) and stamp the provenance
                        # so the explanation gate can decline it. The inferred
                        # type is kept in metadata for the record.
                        _e = self.graph.add_edge(
                            nid, other_nid, weight=weight,
                            relation_type="semantic")
                        if _e is not None and hasattr(_e, "_ensure_source_metadata"):
                            _m = _e._ensure_source_metadata()
                            _m["edge_kind"] = "co_occurrence"
                            _m["inferred_relation"] = inf_type
                            _m["source"] = "glove_proximity"
                        wired_11 += 1

            # Phase 1.2 + 9b: Auto-wire to ALL existing concepts where sim > 0.5
            for idx in range(len(similarities)):
                sim = float(sim_array[idx])
                other_nid = int(nid_array[idx])
                if sim > 0.5 and self.graph.get_edge(nid, other_nid) is None:
                    weight = min(0.6, sim * 0.6)
                    other_node = self.graph.get_node(other_nid)
                    other_label = other_node.label if other_node else word
                    # DEPRECATED MEASUREMENT (docs/TYPING_ACCURACY_IS_CIRCULAR.md):
                    # this label is a semantic-direction proxy scored 0/32 on
                    # independent labels. Kept so existing wiring stays
                    # reproducible; it is NOT evidence and must not be
                    # asserted as a committed relation.
                    inf_type, _ = self._infer_relation_type(word, other_label, "semantic")
                    # Same fix as Phase 1.1 above: the inferred type is a
                    # deprecated 0/32 proxy, so it must not become the edge's
                    # relation_type. See the note there.
                    _e = self.graph.add_edge(
                        nid, other_nid, weight=weight,
                        relation_type="semantic")
                    if _e is not None and hasattr(_e, "_ensure_source_metadata"):
                        _m = _e._ensure_source_metadata()
                        _m["edge_kind"] = "co_occurrence"
                        _m["inferred_relation"] = inf_type
                        _m["source"] = "glove_proximity"

            # ── INHIBITORY GATE on auto-wiring ──────────────────────────────
            # The two passes above wire a new concept to every graph node with
            # cosine > 0.4/0.5, all labelled from a flat similarity cloud. For
            # 'rumour' that produced edges to systems, journal, physics and
            # include -- GloVe neighbours of OTHER words in the conversation,
            # not facts about rumour. The decoder then composes from that noise,
            # which is why its output was 'water and light'.
            #
            # The brain does not do this. Fast mapping integrates a novel
            # concept against a SPECIFIC contrast set -- it "promotes rapid
            # integration of new associations into existing neocortical semantic
            # networks by activating related, nonoverlapping conceptual
            # knowledge" (Carey & Bartlett 1978; PMC4519547). And uncontrolled
            # association is a FAILURE MODE the prefrontal cortex exists to
            # prevent: disrupting PFC "increased associative intrusions" and
            # impairs the "proactive inhibitory control that normally prevents
            # irrelevant memory activations from entering working memory"
            # (Badre & Wagner 2002; PMC13065103; PMC6867558).
            #
            # So auto-wiring is gated on EVIDENCE OF RELATEDNESS beyond raw
            # similarity. A new concept keeps its high-similarity edges (those
            # are genuine semantic neighbours) but the long tail of weak,
            # incidental similarities is dropped rather than stored as if it
            # were structure. Thresholds here are deliberately conservative:
            # this removes noise, it does not decide what is true.
            self._prune_incidental_edges(nid, word)

        return new_count

    def _prune_incidental_edges(self, nid: int, word: str) -> int:
        """Drop auto-minted edges that carry no evidence beyond weak similarity.

        Measured on the auto-wiring sweep for 'rumour': 37 edges with weights
        0.32-0.41 (similarities 0.53-0.68). Those are GENUINE neighbours, not
        noise -- the sweep already thresholds at 0.4/0.5 similarity. What makes
        the resulting structure useless is not that the edges are weak but that
        there are too many of them and they are all the same type, so the
        decoder has no way to prefer the informative ones.

        So the gate is on COUNT and TYPE, not on weight:
          * keep at most KEEP_TOP edges, strongest first -- the brain's
            inhibitory control limits how many candidates enter working memory
            at all, not just which ones;
          * always keep a TRAVERSED edge (rehearsals > 0): use is evidence;
          * always keep a TYPED edge (not the default 'semantic'): a typed
            relation means something specific was inferred.

        Everything past that cap was minted by the similarity sweep alone and
        is the incidental tail.

        Returns the number of edges removed.
        """
        KEEP_TOP = 6
        try:
            outs = list(self.graph._outgoing.get(nid, []) or [])
        except Exception:
            return 0
        if len(outs) <= KEEP_TOP:
            return 0
        # Rank: typed/traversed edges first, then by weight.
        def rank(item):
            _tgt, edge = item
            try:
                w = float(getattr(edge, "weight", 0.0) or 0.0)
            except Exception:
                w = 0.0
            rel = (getattr(edge, "relation_type", "semantic") or "semantic")
            rehearsals = int(getattr(edge, "rehearsals", 0) or 0)
            typed = 1 if rel != "semantic" else 0
            used = 1 if rehearsals > 0 else 0
            return (used, typed, w)

        ranked = sorted(outs, key=rank, reverse=True)
        # Reserve at least half the slots for the strongest SEMANTIC edges:
        # typed relations are informative but few, and a node with only typed
        # edges loses its ordinary semantic neighbourhood. Measured on 'rumour'
        # the first cut kept 3 typed edges and dropped every semantic one,
        # including genuine neighbours like 'spread'.
        typed_kept = [x for x in ranked if rank(x)[1] == 1][:KEEP_TOP]
        sem_kept = [x for x in ranked if rank(x)[1] == 0][:KEEP_TOP - len(typed_kept)]
        keep = set(id(x) for x in typed_kept + sem_kept)
        removed = 0
        for item in ranked:
            if id(item) in keep:
                continue
            tgt = item[0]
            try:
                if self.graph.remove_edge(nid, tgt):
                    removed += 1
            except Exception:
                continue
        return removed


    def _init_causal_detection(self):
        """Precompute causal seed vectors for semantic causal detection.

        Uses GloVe semantic similarity: ANY input word whose vector is close to
        known causal seeds (because, therefore, cause, trigger, if, when, etc.)
        is treated as a causal connector. This generalizes to novel phrasings
        without hardcoded pattern matching for each specific sentence structure.
        """
        seeds = [
            "cause", "causes", "lead", "leads", "led", "trigger", "triggers",
            "produce", "produces", "result", "results", "resulted",
            "generate", "generates", "induce", "induces", "create", "creates",
            "spark", "sparks", "provoke", "provokes",
            "because", "therefore", "hence", "thus", "consequently",
            "since", "when", "whenever", "if", "unless", "once", "so",
            "make", "makes", "force", "forces", "enable", "enables",
        ]
        self._causal_seed_vecs = []
        for w in seeds:
            v = self._glove_vector(w)
            if v is not None:
                self._causal_seed_vecs.append(v)
        if self._causal_seed_vecs:
            proto = np.mean(self._causal_seed_vecs, axis=0).astype(np.float32)
            norm = np.linalg.norm(proto)
            self._causal_proto = proto / norm if norm > 0 else None
        else:
            self._causal_proto = None


    def _word_causal_score(self, word: str) -> float:
        """Return max GloVe similarity between word and any causal seed vector.

        Score >0.30 indicates the word carries causal connective semantics
        (like 'because', 'if', 'triggers', 'so'), making it suitable for
        splitting a sentence into cause and effect clauses.
        """
        if not self._causal_seed_vecs:
            return 0.0
        v = self._glove_vector(word)
        if v is None:
            return 0.0
        best = 0.0
        for sv in self._causal_seed_vecs:
            sim = float(np.dot(v, sv))
            if sim > best:
                best = sim
        return best


    def _canonicalise_vector(self, vec):
        """Return ``vec`` at the graph's canonical width.

        The graph enforces one width (``self.dim``) and the stacked similarity
        matrix is built at that width, so every vector compared against a node
        vector must match it. ``_glove_vector`` normally honours that, but a
        fallback path can return the cache's native width; this normalises it.

        Uses the graph's own ``_deterministic_projection`` when available (the
        same fallback ``add_node`` uses), else a plain resize. Never pads with
        zeros silently -- the projection is deterministic and unit-norm.
        """
        try:
            v = np.asarray(vec, dtype=np.float32).reshape(-1)
        except Exception:
            return vec
        dim = int(getattr(self.graph, "dim", 0) or 0)
        if dim <= 0 or v.shape[0] == dim:
            return v.astype(np.float32)
        fn = getattr(self.graph, "_deterministic_projection", None)
        if callable(fn):
            try:
                return fn(v, "relation_prototype")
            except Exception:
                pass
        # Last resort: deterministic fold without the graph helper.
        out = np.zeros(dim, dtype=np.float32)
        idx = np.arange(v.shape[0]) % dim
        for k in range(dim):
            sel = v[idx == k]
            if sel.size:
                out[k] = sel.mean()
        n = float(np.linalg.norm(out))
        if n > 0:
            out /= n
        return out

    def _init_relation_prototypes(self):
        """Precompute prototype vectors for ALL relation types.

        Each prototype is the mean GloVe vector of seed words representing
        a relation type (causal, contrastive, temporal, analogical, semantic).
        Used by the PFC to compute top-down attentional bias: the similarity
        between the discourse intent's relation and each prototype determines
        how much to boost or discount edges of that type during chain walking.

        Neuroscience basis: Miller & Cohen (2001) — the PFC maintains a task-set
        that biases posterior processing toward goal-relevant dimensions.
        Here, vector similarity (not rules) determines which relation dimensions
        are relevant for the current discourse intent.
        """
        proto_map = {
            "causal": ["cause", "lead", "trigger", "produce", "result",
                       "because", "therefore", "hence", "consequently", "effect",
                       "causal"],
            "contrastive": ["but", "however", "unlike", "opposite", "differ",
                            "contrast", "instead", "although", "yet", "versus"],
            "temporal": ["when", "after", "before", "during", "while", "then",
                         "until", "since", "sequence", "subsequent"],
            "analogical": ["like", "similar", "analogous", "metaphor", "compare",
                           "parallel", "resemble", "likewise", "correspond"],
            "semantic": ["relate", "connect", "associate", "refer", "meaning",
                         "define", "describe", "denote", "signify"],
        }
        # MEASURED AND REJECTED: adding the graph's typed vocabulary
        # (isa / has_property / capable_of / used_for / part_of) to this
        # inventory made independent accuracy 0/32, because every prototype is
        # unit-normalized and mutually correlated 0.44-0.85 -- with ten
        # near-parallel directions the argmax is noise and 'semantic' (the
        # mean of ten words, i.e. the average direction) wins everything.
        #
        # Estimating the prototypes from the graph's own typed edges instead
        # (docs/TYPING_ACCURACY_IS_CIRCULAR.md) gives near-orthogonal
        # prototypes (cosines -0.64..+0.47) but only 2/31 = 6.5% accuracy on
        # independent labels -- worse than chance. Vector-direction relation
        # typing does not work on this graph. Reverted to the original five.
        self._relation_prototypes = {}
        for rel_type, seeds in proto_map.items():
            vecs = [self._glove_vector(w) for w in seeds
                    if self._glove_vector(w) is not None]
            if vecs:
                proto = np.mean(vecs, axis=0).astype(np.float32)
                # CANONICAL WIDTH (round 2026-11-10).
                #
                # `_glove_vector` returns the GloVe cache's NATIVE width, which
                # is not necessarily the graph's `dim` -- the cache is
                # projected to `dim` on load, but a fallback path can still
                # yield the raw width. At dim=64 the two coincide and this was
                # invisible; at any other dim the prototype is a different
                # width from `rel_vec` and `np.dot(rel_vec, proto_vec)`
                # raises "shapes (32,) and (64,) not aligned".
                #
                # Measured: CognitiveChatEngine(dim=32) could not construct at
                # all. Project to the graph's dim so the comparison is always
                # well-defined.
                proto = self._canonicalise_vector(proto)
                norm = np.linalg.norm(proto)
                if norm > 0:
                    proto /= norm
                self._relation_prototypes[rel_type] = proto


    def _relation_modulation_for_word(self, word: str
                                      ) -> Optional[Dict[str, float]]:
        """Compute relation modulation from a single word using GloVe semantics.

        Uses z-score normalization across all relation prototype similarities so
        the most relevant relation type gets the strongest boost, less relevant
        types get neutral or slight discount, and unrelated types get clear
        discount. No hardcoded thresholds — the distribution of similarities
        determines the modulation naturally.

        Used by both the PFC discourse planner (per-intent) and the association
        spread (pre-computed from question type).

        Returns dict of {relation_type: multiplier} or None if word not found.
        """
        if not hasattr(self, '_relation_prototypes') or not self._relation_prototypes:
            self._init_relation_prototypes()
        if not self._relation_prototypes:
            return None

        target_vec = self._glove_vector(word)
        if target_vec is None:
            return None
        # CANONICAL WIDTH (round 2026-11-10) -- see `_canonicalise_vector`.
        # `_glove_vector` can return the cache's native width, which only
        # coincides with the graph's dim at dim=64.
        target_vec = self._canonicalise_vector(target_vec)

        sims = {}
        for rt, proto_vec in self._relation_prototypes.items():
            sims[rt] = float(np.dot(target_vec, proto_vec))

        arr = np.array(list(sims.values()))
        mean = float(arr.mean())
        std = float(arr.std()) if arr.std() > 0.01 else 0.15

        out = {}
        for rt, sim in sims.items():
            z = (sim - mean) / std
            out[rt] = 1.0 + min(0.5, z * 0.15)
        return out


    def _compute_relation_modulation(self, plan, intent
                                     ) -> Optional[Dict[str, float]]:
        """PFC top-down modulation: which relation types to bias for this intent.

        Uses the intent's primary_relation (e.g. 'causal' for hypotheticals)
        or the plan's question_type as fallback. Delegates to the shared
        _relation_modulation_for_word for the actual vector computation.

        Neuroscience basis: Miller & Cohen (2001) — PFC task-set biases.
        """
        rel_type = intent.primary_relation or ""
        out = self._relation_modulation_for_word(rel_type)
        if out is None:
            qtype = getattr(plan, 'question_type', "") or ""
            if qtype:
                out = self._relation_modulation_for_word(qtype)
        return out


    # ── Episodic teaching -> semantic/causal consolidation ──────────────────
    # A user's declarative causal assertion is an EPISODE. The hippocampus
    # binds it fast; reusable cause/effect structure is extracted into the
    # neocortical graph (McClelland, McNaughton & O'Reilly 1995, Psychological
    # Review 102(3):419-457; Squire & Zola 1996, PNAS 93(24):13515-13522). Source memory is an ATTRIBUTION computed
    # from the record (Johnson & Raye 1981, Psychological Review 88(1):67-85), so the edge must carry a real source record -- it is not allowed
    # to appear out of nowhere. We therefore write asserted propositions
    # through the SAME schema-consistency gate web facts use, tagged with a
    # user-source provenance. The provenance gate is NOT weakened: an
    # associative/question-derived edge stays untrusted and cannot be
    # asserted as a mechanism.
    _ASSERTED_CAUSAL_RE = re.compile(
        r"\b(?P<cause>[a-z][a-z\-]+)\s+"
        r"(?:causes?|leads?\s+to|results?\s+in|triggers?|produces?|"
        r"generates?|creates?|makes?|drives?)\s+"
        r"(?P<effect>[a-z][a-z\-]+)\b", re.I)

    def _asserted_causal_propositions(self, text: str) -> List[Tuple[str, str]]:
        """Precise (cause, effect) propositions stated in a declarative turn.

        The legacy `_create_causal_edge` takes a cross product of every content
        word on either side of a causal connective, which mints junk such as
        `causes -> condensation` and `fog -> condensation`. Consolidation must
        use the STATED propositions, not that cross product, or the graph
        would "learn" a mechanism nobody asserted.
        """
        out: List[Tuple[str, str]] = []
        seen = set()
        for clause in re.split(r"[.;,\n]|\s+and\s+", (text or "").lower()):
            clause = clause.strip(" \t;,-\n")
            if not clause:
                continue
            hits = [(m.group("cause").lower(), m.group("effect").lower())
                    for m in self._ASSERTED_CAUSAL_RE.finditer(clause)]
            if not hits:
                # Broader process verbs ("rain forms clouds") via the shared
                # OpenIE lexicon. Keep only single head nouns; a multiword
                # scrape fragment is not a proposition.
                try:
                    from ravana.web.openie import OpenIEExtractor
                    from ravana.web.web_to_graph import WebToGraph
                    extractor = getattr(self, "_assertion_openie", None)
                    if extractor is None:
                        extractor = self._assertion_openie = OpenIEExtractor()
                    for f in extractor.extract(clause):
                        if WebToGraph.RELATION_TO_EDGE.get(
                                f.relation) != "causal":
                            continue
                        cw = re.findall(r"[a-z]+", (f.subject or "").lower())
                        ew = re.findall(r"[a-z]+", (f.obj or "").lower())
                        if cw and ew:
                            hits.append((cw[-1], ew[-1]))
                except Exception:
                    pass
            for cause, effect in hits:
                cause, effect = cause.strip(), effect.strip()
                if (not cause or not effect or cause == effect
                        or cause in STOP_WORDS or effect in STOP_WORDS
                        or cause in WEB_GARBAGE or effect in WEB_GARBAGE):
                    continue
                key = (cause, effect)
                if key not in seen:
                    seen.add(key)
                    out.append(key)
        return out

    def _ensure_assertion_node(self, label: str) -> Optional[int]:
        """Admit a label named in an assertion into the concept graph/index."""
        lbl = (label or "").strip().lower()
        if not lbl:
            return None
        index = getattr(self, "_concept_keywords", None)
        if index is None:
            index = {}
            self._concept_keywords = index
        for key in (lbl, label):
            ids = index.get(key)
            if ids:
                return ids[0]
        g = self.graph
        if g is None:
            return None
        for nid, node in g.nodes.items():
            if (getattr(node, "label", "") or "").strip().lower() == lbl:
                index.setdefault(lbl, []).append(nid)
                return nid
        try:
            vec = self._glove_vector(lbl)
        except Exception:
            vec = None
        node = g.add_node(vector=vec, label=lbl)
        if node is None:
            return None
        labels = getattr(self, "_concept_labels", None)
        if isinstance(labels, set):
            labels.add(lbl)
        index.setdefault(lbl, []).append(node.id)
        return node.id

    def _consolidate_asserted_causal_facts(self, text: str) -> int:
        """Consolidate the causal mechanisms a declarative turn asserts.

        Returns the number of facts the schema-consistency gate wrote. Each
        write carries a computed user-source record, so the resulting edge is
        provenance-trusted and can be walked into an assertable chain.
        Questions assert nothing: an interrogative is a retrieval cue, not a
        source, so it is never consolidated (Johnson & Raye 1981).
        """
        if not text or text.strip().endswith("?"):
            return 0
        propositions = self._asserted_causal_propositions(text)
        if not propositions:
            return 0
        getter = getattr(self, "_get_knowledge_intake", None)
        if not callable(getter):
            return 0
        try:
            intake = getter()
        except Exception:
            return 0
        if intake is None:
            return 0
        written = 0
        try:
            from ravana.learn.intake import Fact, Provenance
            for cause, effect in propositions:
                try:
                    sid = self._ensure_assertion_node(cause)
                    oid = self._ensure_assertion_node(effect)
                    if sid is None or oid is None or sid == oid:
                        continue
                    fact = Fact(subject=cause, relation="causes", obj=effect,
                                confidence=0.9, source_sentence=text)
                    prov = Provenance(
                        source="conversation", source_type="user", url="",
                        extractor="conversational-assertion",
                        operations=("taught-in-conversation",))
                    verdict = intake.intake(fact, prov, salience=1.0)
                    if verdict.route in ("fast_merge", "novel_write", "revise"):
                        written += 1
                    if getattr(self, "_trace_enabled", False):
                        print("  [consolidate] %s causes %s -> %s (%s)" % (
                            cause, effect, verdict.route, verdict.reason),
                            flush=True)
                except Exception:
                    if getattr(self, "_trace_enabled", False):
                        import traceback
                        traceback.print_exc()
                    continue
        except Exception:
            return written
        return written

    # ── ALL RSI relation families: declarative assertions -> provenanced edges ──
    # EVIDENCE: the turn pipeline calls ONLY `_consolidate_asserted_causal_facts`
    # (engine.py:10850-10858), whose extractor `_ASSERTED_CAUSAL_RE`
    # (chain_walker.py:790-794) recognises causal verbs only. PART_OF /
    # PRECEDES / RESEMBLES demos therefore never reach `intake.intake` and are
    # stored (if at all) by the unprovenanced associative route
    # (`_extract_and_store_causal_relations`, engine.py:10859-10862, and
    # `_create_causal_edge`, which never stamps a source record). The schema
    # hook reads `source_metadata` (schema_induction.py:96-115, 316-351), so it
    # cannot form a hypothesis for those families. FIX THE WRITE, not the gate.
    # Surface phrases mirror the four families of measure_learn5_rsi.RELATIONS
    # (PART_OF / PRECEDES / RESEMBLES, plus inverse forms). A +1 phrase is
    # S R O; -1 is O R^-1 S and the roles are swapped on canonicalisation.
    # SUPPORTS / OPPOSITE are deliberately absent: this fix is narrow.
    _ASSERTED_RELATION_PHRASES: Dict[str, Tuple[Tuple[str, int], ...]] = {
        "PART_OF": (("is part of", 1), ("belongs to", 1),
                    ("is a component of", 1), ("contains", -1),
                    ("includes", -1), ("is composed of", -1)),
        "PRECEDES": (("comes before", 1), ("precedes", 1),
                     ("happens before", 1), ("comes after", -1),
                     ("follows", -1), ("happens after", -1)),
        "RESEMBLES": (("resembles", 1), ("is similar to", 1),
                      ("is akin to", 1)),
    }
    # A hedged or negated utterance is an uncertain attribution, not a source
    # for a trusted edge (Johnson, Hashtroudi & Lindsay 1993, Psychol Bull
    # 114(1):3-28). Counterexample demos ("s not R o") must induce nothing.
    _ASSERTION_HEDGE_RE = re.compile(
        r"\b(might|may|maybe|perhaps|possibly|probably|arguably|allegedly|"
        r"seems?|appears?|could|i think|i guess|not sure|unclear)\b", re.I)
    _ASSERTION_NEGATION_RE = re.compile(
        r"\b(not|never|no)\b|[a-z]n['\u2019]?t\b", re.I)
    _ASSERTION_QUESTION_RE = re.compile(
        r"^(what|who|where|why|how|which|whose|whom|when|do(es|id)?|is|are|"
        r"was|were|can|could|will|would|shall|should)\b", re.I)
    _ASSERTION_PHRASE_RE = re.compile(
        r"\b(" + "|".join(re.escape(p) for _fam, _phs in
                          _ASSERTED_RELATION_PHRASES.items()
                          for p, _pol in sorted(
                              _phs, key=lambda x: -len(x[0]))) +
        r")\b", re.I)
    # Fact.relation values fed to the SAME gate. Intake's canonical relation
    # map (intake.py:262-288, web_to_graph.py:52-67) maps part_of -> part_of,
    # but has no entry for precedes/resembles (both fall back to semantic).
    _ASSERTION_FACT_RELATION = {
        "PART_OF": "part_of", "PRECEDES": "precedes",
        "RESEMBLES": "resembles",
    }
    # After the gate writes the provenanced edge, give each family a distinct
    # relation_type so schema induction groups demonstrations by relation
    # instead of collapsing three families into "semantic". These are existing
    # ConceptEdge relation types (temporal, analogical); trust is unchanged.
    _ASSERTION_EDGE_TYPE = {
        "PART_OF": "part_of", "PRECEDES": "temporal",
        "RESEMBLES": "analogical",
    }

    # TRA typed role-slot assertion (default-OFF behind RAVANA_TRA_SLOTS=1).
    # Ported verbatim from the POSITIVE scratch parser
    # (scratch/tra_slot_write_read_experiment.py IS_A_RE). Only a declarative
    # "X is a/an [kind|type|sort|form of] Y" statement mints a typed slot;
    # hedged, negated and interrogative clauses are refused by the shared
    # assertion predicates below. No trust threshold is widened.
    _TYPED_IS_A_RE = re.compile(
        r"^\s*(?:(?:a|an|the)\s+)?(?P<s>[a-z][a-z\-]+)\s+is\s+(?:a|an)\s+"
        r"(?:(?:kind|type|sort|form)\s+of\s+)?"
        r"(?P<o>[a-z][a-z\-]+(?:\s+[a-z][a-z\-]+)?)\s*[.!?]?\s*$", re.I)
    # The shared _ASSERTION_NEGATION_RE uses `[a-z]n['\u2019]?t\b`, which also
    # matches ordinary words like "event"/"went". The scratch parser used a
    # word-boundary contraction form instead; port that exact semantics here
    # so a taught "civic event" is not silently refused as a negation.
    _TYPED_REFUSE_RE = re.compile(
        r"\b(not|never|no|might|may|maybe|perhaps|possibly|probably|arguably|"
        r"seems?|appears?|could|i think|i guess|not sure|unclear)\b|"
        r"\bn['\u2019]t\b", re.I)

    def _typed_slot_assertions(self, text: str) -> List[Tuple[str, str, str, str, str]]:
        """-> list of (FAMILY, subject, object, type_label, slot_label)."""
        out: List[Tuple[str, str, str, str, str]] = []
        t = str(text or "").strip()
        if not t or t.endswith("?") or self._TYPED_REFUSE_RE.search(t):
            return out
        m = self._TYPED_IS_A_RE.match(t)
        if not m:
            return out
        subject = m.group("s").lower()
        obj = " ".join(m.group("o").lower().split())
        if subject and obj and subject != obj:
            # type_label is the domain-general slot, slot_label its role name.
            out.append(("IS_A", subject, obj, obj, "type"))
        return out

    def _asserted_relation_propositions(self, text: str) -> List[Tuple[str, str, str]]:
        """Canonical (FAMILY, subject, object) triples stated declaratively.

        Only the three non-causal RSI families are handled here; the CAUSE
        path above is deliberately left byte-identical. Questions, hedges,
        negation, unknown phrases and multiword/garbage arguments admit no
        trusted write.
        """
        out: List[Tuple[str, str, str]] = []
        seen = set()
        phrase_to_family = {p.lower(): (fam, pol)
                            for fam, phs in self._ASSERTED_RELATION_PHRASES.items()
                            for p, pol in phs}
        for clause in re.split(r"[.;,\n]|\s+and\s+", (text or "").lower()):
            clause = clause.strip(" \t;,-\n")
            if not clause or clause.endswith("?") \
                    or self._ASSERTION_QUESTION_RE.match(clause):
                continue
            if self._ASSERTION_HEDGE_RE.search(clause) \
                    or self._ASSERTION_NEGATION_RE.search(clause):
                continue
            for m in self._ASSERTION_PHRASE_RE.finditer(clause):
                fam, polarity = phrase_to_family[m.group(1).lower()]
                left = self._extract_content_words(clause[:m.start()])
                right = self._extract_content_words(clause[m.end():])
                if not left or not right:
                    continue
                subject, obj = left[-1], right[0]
                if (subject == obj or len(subject) < 3 or len(obj) < 3
                        or subject in STOP_WORDS or obj in STOP_WORDS
                        or subject in WEB_GARBAGE or obj in WEB_GARBAGE
                        or subject in INAPPROPRIATE_WORDS
                        or obj in INAPPROPRIATE_WORDS):
                    continue
                if polarity == -1:
                    subject, obj = obj, subject
                key = (fam, subject, obj)
                if key not in seen:
                    seen.add(key)
                    out.append(key)
        return out

    def _declarative_assertion_text(self, text: str) -> str:
        """Keep only declarative clauses for the legacy CAUSE extractor.

        The CAUSE extractor is left byte-identical, but a hedged clause such
        as "gale probably causes rainbow" otherwise yields the junk fact
        "probably causes rainbow". Filter at the call site; a clean CAUSE
        sentence is passed through unchanged (clauses are re-joined with the
        same separators the extractor itself splits on).
        """
        out: List[str] = []
        for raw in re.split(r"[.;,\n]|\s+and\s+", (text or "").lower()):
            clause = raw.strip(" \t;,-\n")
            if not clause or clause.endswith("?") \
                    or self._ASSERTION_QUESTION_RE.match(clause):
                continue
            if self._ASSERTION_HEDGE_RE.search(clause) \
                    or self._ASSERTION_NEGATION_RE.search(clause):
                continue
            out.append(clause)
        return (". ".join(out) + ".") if out else ""

    def _consolidate_asserted_relations(self, text: str) -> int:
        """Consolidate EVERY declarative RSI assertion through the write gate.

        CAUSE keeps its proven, unchanged extractor + write path; the other
        families use the same intake + Provenance(source='conversation',
        source_type='user') path. No confidence/trust threshold is touched,
        no item metadata or gold answer enters this path, and a turn with no
        assertion writes nothing (default behaviour byte-identical).
        """
        written = 0
        try:
            written += int(self._consolidate_asserted_causal_facts(
                self._declarative_assertion_text(text)) or 0)
        except Exception:
            if getattr(self, "_trace_enabled", False):
                import traceback
                traceback.print_exc()
        written += self._consolidate_asserted_non_causal_relations(text)
        return written

    def _consolidate_asserted_non_causal_relations(self, text: str) -> int:
        """Write PART_OF / PRECEDES / RESEMBLES assertions as trusted edges."""
        if not text or text.strip().endswith("?"):
            return 0
        propositions = self._asserted_relation_propositions(text)
        if not propositions:
            return 0
        getter = getattr(self, "_get_knowledge_intake", None)
        if not callable(getter):
            return 0
        try:
            intake = getter()
        except Exception:
            return 0
        if intake is None:
            return 0
        written = 0
        try:
            from ravana.learn.intake import Fact, Provenance
            for family, subject, obj in propositions:
                try:
                    sid = self._ensure_assertion_node(subject)
                    oid = self._ensure_assertion_node(obj)
                    if sid is None or oid is None or sid == oid:
                        continue
                    fact = Fact(subject=subject,
                                relation=self._ASSERTION_FACT_RELATION[family],
                                obj=obj, confidence=0.9, source_sentence=text)
                    prov = Provenance(
                        source="conversation", source_type="user", url="",
                        extractor="conversational-assertion",
                        operations=("taught-in-conversation",
                                    "asserted-relation:" + family))
                    verdict = intake.intake(fact, prov, salience=1.0)
                    edge = self.graph.get_edge(sid, oid) if self.graph else None
                    meta = getattr(edge, "source_metadata", None)
                    if not isinstance(meta, dict) and edge is not None \
                            and hasattr(edge, "_ensure_source_metadata"):
                        meta = edge._ensure_source_metadata()
                    if edge is None or not isinstance(meta, dict):
                        continue
                    # Defensive: intake.py:79-85 maps source_type 'user' to
                    # 'curated'; restore it if an unpickled edge skipped the
                    # stamp. This never broadens the trust set.
                    if not meta.get("edge_kind"):
                        meta["edge_kind"] = "curated"
                    prev = meta.get("asserted_relation")
                    if prev in (None, family):
                        meta["asserted_relation"] = family
                        edge.relation_type = self._ASSERTION_EDGE_TYPE[family]
                    written += 1
                    if getattr(self, "_trace_enabled", False):
                        print("  [consolidate] %s %s %s -> %s (%s)" % (
                            subject, family, obj, verdict.route, verdict.reason),
                            flush=True)
                except Exception:
                    if getattr(self, "_trace_enabled", False):
                        import traceback
                        traceback.print_exc()
                    continue
        except Exception:
            return written
        return written

    def _consolidate_asserted_typed_slots(self, text: str) -> int:
        """Write declarative is_a assertions as provenanced typed slot edges.

        NARROW, DEFAULT-OFF primitive (RAVANA_TRA_SLOTS=1). Uses the SAME
        ``KnowledgeIntake.intake(Fact, Provenance, salience)`` API and a real
        user-source ``Provenance`` as the relation families; only the post-write
        ``type_label`` / ``slot_label`` / ``relation_type`` stamp is new. No
        item metadata, gold answer or world_model enters this path, no trust
        gate is widened, and no state is kept between turns. With the flag off
        this returns 0 before touching the graph, so default behavior is
        byte-identical.
        """
        try:
            from .schema_induction import slots_enabled, _is_trusted_edge
        except Exception:
            return 0
        if not slots_enabled():
            return 0
        parsed = self._typed_slot_assertions(text)
        if not parsed:
            return 0
        getter = getattr(self, "_get_knowledge_intake", None)
        if not callable(getter):
            return 0
        try:
            intake = getter()
        except Exception:
            return 0
        if intake is None:
            return 0
        written = 0
        try:
            from ravana.learn.intake import Fact, Provenance
            for family, subj, obj, typelabel, slotlabel in parsed:
                try:
                    sid = self._ensure_assertion_node(subj)
                    oid = self._ensure_assertion_node(obj)
                    if sid is None or oid is None or sid == oid:
                        continue
                    fact = Fact(subject=subj, relation="is_a", obj=obj,
                                confidence=0.9, source_sentence=text)
                    prov = Provenance(
                        source="conversation", source_type="user", url="",
                        extractor="tra-typed-slot-assertion",
                        operations=("taught-in-conversation",
                                    "asserted-relation:" + family))
                    verdict = intake.intake(fact, prov, salience=1.0)
                    edge = self.graph.get_edge(sid, oid) if self.graph else None
                    if edge is None:
                        continue
                    meta = getattr(edge, "source_metadata", None)
                    if not isinstance(meta, dict) and hasattr(edge, "_ensure_source_metadata"):
                        meta = edge._ensure_source_metadata()
                    if not isinstance(meta, dict):
                        continue
                    # Defensive restore of the earned stamp (intake maps
                    # source_type 'user' -> 'curated'); never broadens the gate.
                    if not meta.get("edge_kind"):
                        meta["edge_kind"] = "curated"
                    if not _is_trusted_edge(edge):
                        continue
                    edge.relation_type = "is_a"
                    meta["asserted_relation"] = family
                    meta["type_label"] = typelabel
                    meta["slot_label"] = slotlabel
                    meta["slot_writer"] = "tra_typed_slot"
                    written += 1
                    if getattr(self, "_trace_enabled", False):
                        print("  [typed-slot] %s is a %s -> %s (%s)" % (
                            subj, obj, verdict.route, verdict.reason), flush=True)
                except Exception:
                    if getattr(self, "_trace_enabled", False):
                        import traceback
                        traceback.print_exc()
                    continue
        except Exception:
            return written
        return written

    def _extract_and_store_causal_relations(self, text: str,
                                            weak_associations: bool = False) -> int:
        """Extract causal relations from user input using GloVe vector semantics.

        Instead of hardcoded regex patterns for "when X, Y" / "if X, then Y" /
        "X causes Y" etc., this uses GloVe semantic similarity to detect ANY
        word with causal connective semantics. It then splits the sentence at
        the causal word and creates cause→effect edges between content words
        on each side.

        Neuroscience basis: the brain's causal reasoning network (prefrontal-
        parietal) uses semantic integration (Hagoort's MUC framework) rather
        than pattern matching to detect cause-effect structure in language.
        This method mirrors that semantic approach.

        Returns number of causal edges created or strengthened.
        """
        if not hasattr(self, '_causal_seed_vecs') or not self._causal_seed_vecs:
            self._init_causal_detection()
        if not self._causal_seed_vecs:
            return 0

        text_lower = text.lower().strip()
        if not text_lower:
            return 0

        edges_created = 0
        # Split text into sentences using standard punctuation first
        sentences = [s.strip() for s in re.split(r'[.!?\n]+', text_lower) if s.strip()]

        for sentence in sentences:
            # Skip individual interrogative sentences (questions), but process assertions!
            #
            # MEASURED DEFECT: this skipped EVERY interrogative, so a user
            # asking "why does it rain" taught the graph nothing. A question is
            # not noise -- it is an explicit signal of the relation the user
            # wants, and the wh-word itself names it. Skipping it meant the
            # online learner could only ever learn from statements, which is
            # the opposite of "learns as the conversation goes on".
            #
            # Now a question is converted to its declarative content before the
            # skip test: the wh-word and auxiliary are dropped, leaving the
            # asserted clause ("why does it rain" -> "it rain", "what causes
            # rain" -> "rain"). The causal-verb scan below then sees the same
            # evidence it would see in a statement.
            _q = sentence
            _is_question = _q.endswith("?") or bool(re.match(
                r'^(what|who|where|why|how|which|whose|whom|'
                r'do(es|id)?|is|are|was|were|can|could|will|would|'
                r'shall|should)\b', _q))
            if _is_question:
                _decl = re.sub(
                    r'^(?:why|what|who|where|when|which|whose|whom|how)\s+'
                    r'(?:do(?:es)?|did|is|are|was|were|can|could|will|would|'
                    r'shall|should|happens?|causes?|makes?)\s+', '', _q)
                _decl = re.sub(
                    r'^(?:do(?:es)?|did|is|are|was|were|can|could|will|would|'
                    r'shall|should)\s+', '', _decl).rstrip('?').strip()
                if _decl and _decl != _q:
                    sentence = _decl
                else:
                    continue
            if not sentence:
                continue
            words = list(re.finditer(r'[A-Za-z]+', sentence))
            for match in words:
                word = match.group()
                if len(word) < 3:
                    continue
                if self._word_causal_score(word) < 0.30:
                    continue

                if match.start() == 0:
                    # Connector at start: "connector cause, effect"
                    rest = sentence[match.end():].strip().lstrip(",;").strip()
                    split_pos = len(rest)
                    for delim in [",", ";"]:
                        idx = rest.find(delim)
                        if 0 <= idx < split_pos:
                            split_pos = idx
                    then_m = re.search(r'\bthen\b', rest)
                    if then_m and then_m.start() < split_pos:
                        split_pos = then_m.start()
                    if 0 < split_pos < len(rest):
                        before = rest[:split_pos].strip()
                        after = rest[split_pos + 1:].strip()
                        after = re.sub(r'^then\s+', '', after)
                    else:
                        continue
                else:
                    # Connector in middle: "cause connector effect"
                    before = sentence[:match.start()].strip().rstrip(",;").strip()
                    after = sentence[match.end():].strip().lstrip(",;").strip()

                if not before or not after:
                    continue

                before_words = self._extract_content_words(before)
                after_words = self._extract_content_words(after)
                # A causal connective is a RELATIONAL OPERATOR, not a concept:
                # do(X) in the do-calculus (Pearl) / the function-word skeleton
                # of a proposition. The GloVe seed detector already identifies
                # these words above (score >= 0.30); letting the same words back
                # into the argument cross-product makes "causes"/"happens"
                # concept nodes wired causally to every mentioned entity. Those
                # unprovenanced junk chains fill the 64-path traversal budget and
                # crowd out the taught chain (measured: CLI criterion_rate).
                # Filter them from BOTH argument lists; the connective is still
                # used to split the clauses, it just cannot become an argument.
                before_words = [w for w in before_words
                                if self._word_causal_score(w) < 0.30]
                after_words = [w for w in after_words
                               if self._word_causal_score(w) < 0.30]

                if before_words and after_words:
                    for bw in before_words:
                        for aw in after_words:
                            if bw != aw and self._create_causal_edge(
                                    bw, aw, text, weak=weak_associations):
                                edges_created += 1

        if edges_created > 0 and self._trace_enabled:
            print(f"  [trace]   created/strengthened {edges_created} causal edges from input")
        return edges_created


    def _extract_content_words(self, text: str) -> List[str]:
        """Extract meaningful content words from text, filtering stop/garbage words."""
        words = re.findall(r"[a-zA-Z']{3,}", text.lower())
        meaningful = []
        for w in words:
            wc = w.strip("'")
            # A CONCEPT IS A THING, NOT A PART OF SPEECH. Measured: every word
            # with a GloVe vector became a permanent graph node, so "next" became
            # a concept -- and then steered topic continuity ("hello. we were on
            # next."). The verb test and the closed-class lists already know the
            # difference, so creation uses them rather than a new stoplist.
            try:
                if self._glove_word_is_nonconcept(wc):
                    continue
            except Exception:
                pass
            if wc not in STOP_WORDS and wc not in WEB_GARBAGE and wc not in INAPPROPRIATE_WORDS and len(wc) >= 3:
                meaningful.append(wc)
        return meaningful


    def _create_causal_edge(self, cause_word: str, effect_word: str,
                            source_text: str = "", weak: bool = False) -> bool:
        """Create or strengthen a causal edge between two words in the graph.

        If the edge already exists, boost its weight and set relation to causal.
        Otherwise create a new causal edge with weight sufficient for chain walking.
        """
        cause_nids = self._concept_keywords.get(cause_word, [])
        effect_nids = self._concept_keywords.get(effect_word, [])

        if not cause_nids or not effect_nids:
            return False

        cause_nid = cause_nids[0]
        effect_nid = effect_nids[0]

        existing = self.graph.get_edge(cause_nid, effect_nid)
        if existing:
            was_already_causal = existing.relation_type == "causal"
            # Associative traces are WEAK: a cross-product of content words
            # is an episodic co-activation, not an asserted mechanism. Give
            # it a small boost so it cannot outrank a provenance-backed
            # fact in score_chain (provenance governs assertability; a
            # strong unprovenanced edge would crowd trusted chains out of
            # enumerate_chains' limit). McClelland, McNaughton & O'Reilly
            # (1995): fast hippocampal binding is labile; slow neocortical
            # consolidation is what becomes durable.
            # An unstated association must NEVER rewrite an edge the gate
            # already consolidated: capping its confidence would silently
            # DE-strengthen a trusted fact. Leave incumbents untouched.
            if not weak:
                existing.weight = min(0.85, existing.weight + 0.3)
                if existing.relation_type != "causal":
                    existing.relation_type = "causal"
                existing.confidence = min(0.95, existing.confidence + 0.2)
            if not was_already_causal and self._trace_enabled:
                print(f"  [trace]   boosted edge {cause_word} -> {effect_word} to causal")
        else:
            self.graph.add_edge(
                cause_nid, effect_nid,
                weight=(0.25 if weak else 0.75),
                relation_type="causal",
                confidence=(0.30 if weak else 0.7),
            )
        # Mark as user-stated belief
        if source_text:
            self._belief_assertions.append((cause_word, "causal", effect_word))

        return True

    # ─── Phase 9b: Active Inference / Prediction Error ───
    # Based on: Friston's Free Energy Principle & Active Inference
    # (Friston, Parr, Pezzulo 2022; Bogacz 2017 tutorial)
    #
    # Each edge weight is a PREDICTION: "from concept A, you can reach concept B
    # with this expected similarity." When the actual GloVe vector similarity differs
    # from the edge weight, prediction error drives learning — not additive increments.


    def _get_graph_plasticity(self):
        """Lazily construct the graph-plasticity wiring.

        The ConceptGraph's own structural rules (inhibitory edges, splitting,
        vector consolidation, path compression) lived unreachable from the
        chat engine. This is the handle the per-turn path uses.
        """
        gp = getattr(self, 'graph_plasticity', None)
        if gp is None:
            try:
                from ravana.learn.plasticity import GraphPlasticity
                gp = self.graph_plasticity = GraphPlasticity()
            except Exception:
                return None
        return gp

    def _plasticity_salience(self) -> float:
        """Neuromodulatory gain for the current turn (VAD arousal).

        Gating plasticity by arousal is the cheap online version of the
        LC-NE / dopamine modulatory signal (Aston-Jones & Cohen 2005;
        Schultz, Dayan & Montague 1997): a low-arousal turn should barely move
        a weight, a high-arousal one may.
        """
        try:
            a = float(getattr(self.emotion.state, 'arousal', 0.5))
        except Exception:
            a = 0.5
        return 0.0 if a < 0.0 else (1.0 if a > 1.0 else a)

    def _prediction_error(self, src_vec: np.ndarray, tgt_vec: np.ndarray,
                           current_weight: float) -> Tuple[float, float]:
        """Compute prediction error and gradient for an edge weight.

        Prediction: edge weight predicts cosine similarity between vectors.
        Error: MSE between predicted similarity and actual cosine similarity.
        Gradient: d(error)/d(weight) = 2 * (weight - cosine) * (-1)

        Returns (error, gradient).
        """
        actual_sim = float(np.dot(src_vec, tgt_vec))
        error = (current_weight - actual_sim) ** 2
        gradient = 2.0 * (current_weight - actual_sim)
        return error, gradient


    def _update_edge_from_error(self, edge, src_vec: np.ndarray,
                                 tgt_vec: np.ndarray, learning_rate: float = 0.15):
        """Update edge weight using gradient descent on prediction error.

        Low error → weight stays (prediction is accurate)
        High error → weight moves toward actual similarity (prediction improves)
        Confidence adjusts inversely to error (low error → high confidence)
        """
        error, gradient = self._prediction_error(src_vec, tgt_vec, edge.weight)
        # Gradient descent: move weight toward reducing error
        edge.weight -= learning_rate * gradient * 0.5
        edge.weight = np.clip(edge.weight, 0.01, 0.99)
        # Confidence: inverse of error (squashed to 0-1)
        edge.confidence = max(0.05, 1.0 - np.tanh(error * 3.0))
        # Track edge-level prediction free energy (for curiosity drive)
        # Exponential moving average of prediction error on this edge
        alpha = 0.1
        edge.prediction_free_energy = (1 - alpha) * edge.prediction_free_energy + alpha * error
        edge.prediction_count += 1
        # Track running mean prediction error (surprise signal)
        alpha_global = 0.05
        self._mean_prediction_error = (1 - alpha_global) * self._mean_prediction_error + alpha_global * error
        self._prediction_error_count += 1
        return error


    def _build_contradiction_map(self, contrastive_edges: List[Tuple[str, str]]):
        """Build a map of concept → set of antonym concepts from contrastive edges."""
        for a, b in contrastive_edges:
            al, bl = a.lower(), b.lower()
            self._contradiction_map.setdefault(al, set()).add(bl)
            self._contradiction_map.setdefault(bl, set()).add(al)


    def _rebuild_contradiction_map(self):
        """Rebuild contradiction map from graph edges (used after load)."""
        for (src, tgt), edge in list(self.graph.edges.items()):
            if edge.relation_type != "contrastive":
                continue
            sn = self.graph.nodes.get(src)
            tn = self.graph.nodes.get(tgt)
            if sn and sn.label and tn and tn.label:
                al, bl = sn.label.lower(), tn.label.lower()
                self._contradiction_map.setdefault(al, set()).add(bl)
                self._contradiction_map.setdefault(bl, set()).add(al)


    def _is_contradictory(self, source_label: str, target_label: str,
                          relation_type: str) -> bool:
        """Check if asserting (source, relation, target) contradicts a logged belief.

        A contradiction occurs when source already asserted about concept X,
        and target is a known antonym of X (from the contradiction map).
        """
        tl = target_label.lower()
        sl = source_label.lower()
        for bel_src, bel_rel, bel_tgt in self._belief_assertions:
            if bel_src.lower() != sl:
                continue
            # Check if target is an antonym of the previously asserted object
            bel_antonyms = self._contradiction_map.get(bel_tgt.lower(), set())
            if tl in bel_antonyms:
                return True
        return False


    def _log_assertions(self, chains: List[str], subject: str):
        """Extract and log (subject, relation, object) triples from generated chains."""
        starter_values = self._get_connector_set()
        for chain_str in chains:
            parts = chain_str.strip(".").split()
            # Skip discourse starter if present (e.g. "but", "then", "like")
            start = 1 if parts and parts[0] in starter_values else 0
            if len(parts) - start < 3:
                continue
            if start == 0:
                cur_subj = parts[0]
            else:
                cur_subj = parts[1]
            # Walk (connector, object) pairs
            i = start + 1 if start == 0 else start + 2
            actual_start = start + 1 if start == 0 else start + 1
            for j in range(actual_start, len(parts) - 1, 2):
                connector = parts[j]
                obj = parts[j + 1]
                rel_type = "semantic"
                rel_type = self._get_relation_for_connector(connector)
                self._belief_assertions.append((cur_subj, rel_type, obj))
                cur_subj = obj


    def _add_composite_concept(self, phrase: str) -> Optional[int]:
        """Add a multi-word phrase as a composite concept node in the graph.

        For phrases like 'dark energy' or 'quantum computing', composites the
        GloVe vectors of the individual words into a single node, then wires
        it to the constituent word nodes with strong semantic edges.

        Returns the node ID, or None if the phrase is already known or
        cannot be composited.
        """
        phrase_lower = phrase.lower().strip()
        if not phrase_lower or ' ' not in phrase_lower:
            return None
        # Never mint a graph node for a question/sentence frame (e.g.
        # "what causes the sun rise"). Such nodes wire back to their own
        # subject and produce self-referential output. The brain stores the
        # CONCEPT (sun rise), not the question about it.
        if _is_question_phrase(phrase_lower):
            return None

        # Check if already exists as a graph node
        existing_nids = self._concept_keywords.get(phrase_lower, [])
        if existing_nids:
            return existing_nids[0]  # Already known

        # Split into individual words, filter stop words
        words = [w for w in re.findall(r'[a-zA-Z]+', phrase_lower)
                 if len(w) >= 3 and w not in STOP_WORDS]
        if len(words) < 2:
            return None

        # Get GloVe vectors for constituent words
        vecs = []
        for w in words:
            v = self._glove_vector(w)
            if v is not None:
                vecs.append(v)

        if len(vecs) < 2:
            return None

        # Composite: average + normalize
        composite = np.mean(vecs, axis=0).astype(np.float32)
        norm = float(np.linalg.norm(composite))
        if norm > 0:
            composite /= norm

        # Add the composite node to the graph
        node = self.graph.add_node(vector=composite, label=phrase_lower)
        self._concept_keywords[phrase_lower] = [node.id]
        self._concept_labels.add(phrase_lower)

        # Wire to constituent words
        for w in words:
            w_nids = self._concept_keywords.get(w, [])
            for wn in w_nids:
                if self.graph.get_edge(node.id, wn) is None and self.graph.get_edge(wn, node.id) is None:
                    self.graph.add_edge(node.id, wn, weight=0.55,
                                       relation_type="semantic", confidence=0.6)

        return node.id


    def _sanitize_graph(self):
        """Prune degenerate nodes/edges accumulated in saved weights.

        Two classes of poison are removed so they can never be retrieved or
        self-referenced during generation:
        1. Self-loop edges (source == target) — already prevented at add_edge
           time, but legacy weights may contain them (e.g. the real 'oxiverse'
           self-loop found in the deployed checkpoint).
        2. Question/sentence-phrase concept nodes (e.g. "what causes the sun
           rise") — whole questions that were wrongly minted as graph concepts
           and then wired back to their own subject, producing self-referential
           output ("the sun rise is what causes the sun rise").

        Removing a poison node also removes its incident edges and clears its
        keyword/label bookkeeping. This is a pure cleanup; no real concept is lost.
        """
        # 1. Remove self-loop edges.
        for (sid, tid) in list(self.graph.edges.keys()):
            if sid == tid:
                self.graph.remove_edge(sid, tid)

        # 2. Remove question-phrase nodes.
        poison_nids = []
        for nid, node in list(self.graph.nodes.items()):
            if node.label and _is_question_phrase(node.label):
                poison_nids.append(nid)
        for nid in poison_nids:
            node = self.graph.nodes.get(nid)
            if node is None:
                continue
            lbl = node.label
            # Drop incident edges both directions.
            for (src, tgt) in list(self.graph.edges.keys()):
                if src == nid or tgt == nid:
                    self.graph.remove_edge(src, tgt)
            # Remove from keyword/label indexes.
            if lbl:
                ll = lbl.lower()
                self._concept_labels.discard(ll)
                nids = self._concept_keywords.get(ll, [])
                if nid in nids:
                    nids.remove(nid)
                    if not nids:
                        self._concept_keywords.pop(ll, None)
            # Remove the node itself.
            self.graph.nodes.pop(nid, None)

        if poison_nids:
            print(f"  [Sanitize] Pruned {len(poison_nids)} question-phrase nodes "
                  f"and any self-loops from loaded weights.")


    def _apply_edges(self, label_to_id, edge_list, rel_type, base_weight):
        """Apply a list of (src, tgt) edges to the graph with a relation type."""
        for src, tgt in edge_list:
            sid = label_to_id.get(src)
            tid = label_to_id.get(tgt)
            if sid is not None and tid is not None and self.graph.get_edge(sid, tid) is None:
                self.graph.add_edge(sid, tid, weight=base_weight + self.rng.uniform(0, 0.15),
                                   relation_type=rel_type)

    # ─── Web Learning ───


    def _spread_and_collect(self, seed_ids: List[int],
                             primary_ids: Optional[Set[int]] = None,
                             relation_preference: Optional[Dict[str, float]] = None,
                             ) -> List[Tuple[str, float]]:
        """Propagate activation through graph edges (3 hops).

        Only concepts in primary_ids (or all seed_ids if not specified)
        serve as activation sources. Other seed_ids get context activation
        (0.3) but don't propagate — they only prevent their neighbors from
        being collected as novel associations.

        relation_preference: optional {relation_type: multiplier} from the PFC's
            top-down task-set bias (Miller & Cohen 2001). When set, edges of
            task-relevant types are amplified during propagation — e.g. causal
            edges get boosted when answering "what happens if" questions,
            without hardcoding which concepts to prefer.
        """
        if not seed_ids:
            return []
        all_seed_set = set(seed_ids)
        spread_set = primary_ids if primary_ids else all_seed_set
        # Only the primary spread sources block propagation — other seeds
        # (P600-propagated neighbor concepts) should remain collectable.
        # If we block them, high-value causal targets like "occurs" and
        # "explosion" (activated as neighbors of "lamp" during P600) become
        # invisible to the spread, defeating causal reasoning.
        block_set = spread_set

        # Pattern separation gate (dentate gyrus analog): compute subject vector
        # for semantic relevance filtering. During spread, candidate associations
        # that are too semantically distant from the primary subject are suppressed,
        # preventing cross-topic knowledge bleeding (Yassa & Stark 2011).
        subject_vec = None
        if primary_ids:
            # ATL semantic hub analog: average ALL primary vectors to create a
            # unified composite for multi-word subjects (e.g., 'dark' + 'energy'
            # = 'dark energy'). The anterior temporal lobe binds individual word
            # meanings into a holistic concept (Pylkkanen 2019, Lambon Ralph 2017).
            vecs = []
            for pid in primary_ids:
                pnode = self.graph.get_node(pid)
                if pnode and pnode.vector is not None:
                    vecs.append(pnode.vector)
            if len(vecs) >= 2:
                composite = np.mean(vecs, axis=0).astype(np.float32)
                norm = float(np.linalg.norm(composite))
                if norm > 0:
                    subject_vec = composite / norm
            elif len(vecs) == 1:
                subject_vec = vecs[0]
            # Composite vector fallback: when the subject concept isn't in GloVe
            # vocabulary (e.g., 'blockchain', 'quantum entanglement'), build a
            # composite vector from the label's constituent words. This prevents
            # the entire topic relevance gate from being silently disabled for
            # out-of-vocabulary concepts (Yassa & Stark 2011 - pattern separation
            # should work even for novel stimuli).
            if subject_vec is None:
                for pid in primary_ids:
                    pnode = self.graph.get_node(pid)
                    if pnode and pnode.label:
                        label_parts = re.findall(r'[a-z]+', pnode.label.lower())
                        part_vecs = []
                        for part in label_parts:
                            pv = self._glove_vector(part)
                            if pv is not None:
                                part_vecs.append(pv)
                        # Compound word splitting: for words not in GloVe (e.g.,
                        # 'blockchain'), try all possible splits at internal positions
                        # to find constituent sub-words that DO have vectors.
                        if len(part_vecs) < 2:
                            for part in label_parts:
                                if self._glove_vector(part) is not None:
                                    continue  # Already handled above
                                for split_pos in range(3, len(part) - 2):
                                    sub1, sub2 = part[:split_pos], part[split_pos:]
                                    v1 = self._glove_vector(sub1)
                                    v2 = self._glove_vector(sub2)
                                    if v1 is not None and v2 is not None:
                                        part_vecs = [v1, v2]
                                        break
                                if len(part_vecs) >= 2:
                                    break
                        if len(part_vecs) >= 2:
                            composite = np.mean(part_vecs, axis=0).astype(np.float32)
                            norm = float(np.linalg.norm(composite))
                            if norm > 0:
                                subject_vec = composite / norm
                        elif len(part_vecs) == 1:
                            # Single constituent vector: use directly as fallback
                            subject_vec = part_vecs[0]
                        break

        
        # GloVe phrase fallback: if primary_ids is empty, try the subject label phrase.
        # Without this, unknown concepts (e.g. "quantum computing" with no graph nodes)
        # have no subject_vec, which disables the entire topic relevance gate.
        if subject_vec is None and primary_ids and seed_ids:
            # Try using the subject label from the engine's extracted topic
            subj_label = getattr(self, '_last_extracted_topic', None)
            if subj_label:
                subj_vec = self._glove_vector(subj_label)
                if subj_vec is not None:
                    subject_vec = subj_vec
        # Base activation: context (0.3) for all seeds, full (1.0) for spread sources
        for nid in seed_ids:
            self.graph.activate(nid, 1.0 if nid in spread_set else 0.3)

        # Edges that actually carried signal this turn. Collected so the
        # graph's own prediction-error rule can correct them afterwards: the
        # edge's weight is its prediction of how related its endpoints are,
        # the endpoint cosine is the observation, and the residual drives a
        # bounded, salience-gated correction. Edges that carry no signal are
        # not learned from -- plasticity is gated by use and by surprise.
        _traversed = []

        for hop in range(3):
            new_acts: Dict[int, float] = {}
            decay = 0.7 ** (hop + 1)
            for nid in list(self.graph._active_nodes):
                node = self.graph.nodes.get(nid)
                if node is None or node.activation <= 0.01:
                    continue
                # Only propagate from primary spread sources
                if nid not in spread_set:
                    continue
                # Follow outgoing edges
                for tid, edge in self.graph.get_outgoing(nid):
                    if tid in block_set:
                        continue
                    signal = node.activation * edge.weight * edge.confidence * decay
                    if relation_preference:
                        signal *= relation_preference.get(edge.relation_type, 1.0)
                    
                    # Issue 4: LIFG Task-Set Biasing (pre-filter before topic gate)
                    # Left Inferior Frontal Gyrus exerts top-down control that biases
                    # semantic retrieval toward task-relevant associations (Zhang 2021).
                    if subject_vec is not None and edge.relation_type != 'causal':
                        tgt_node = self.graph.get_node(tid)
                        if tgt_node and tgt_node.vector is not None:
                            if primary_ids and tid not in primary_ids:
                                task_relevance = float(np.dot(subject_vec, tgt_node.vector))
                                signal *= task_relevance_gate(task_relevance)
                    
                    # Semantic neighborhood dynamic threshold:
                    # High-degree concepts (e.g. 'thing', 'way') have higher thresholds.
                    if subject_vec is not None and edge.relation_type != 'causal':
                        tgt_node = self.graph.get_node(tid)
                        if tgt_node and tgt_node.vector is not None:
                            tgt_degree = len(list(self.graph.get_outgoing(tid))) + len(list(self.graph.get_incoming(tid)))
                            all_nids = list(self.graph.nodes.keys())[:100] if self.graph.nodes else [tid]
                            max_degree = 1
                            for n in all_nids:
                                if n in self.graph.nodes:
                                    d = len(list(self.graph.get_outgoing(n))) + len(list(self.graph.get_incoming(n)))
                                    max_degree = max(max_degree, d)
                            if primary_ids and tid not in primary_ids:
                                sim = float(np.dot(subject_vec, tgt_node.vector))
                                signal *= degree_suppression(tgt_degree, max_degree, sim)
                    
                    # Topic relevance gate (pattern separation analog):
                    # Suppress associations that are semantically distant from the subject.
                    # This prevents 'water' (learned from love search) from bleeding into
                    # 'blockchain' responses. Skip for causal edges (causality often links
                    # semantically unrelated concepts like 'lamp'â†’'explosion').
                    if subject_vec is not None and edge.relation_type != 'causal':
                        tgt_node = self.graph.get_node(tid)
                        if tgt_node and tgt_node.vector is not None:
                            if primary_ids and tid not in primary_ids:
                                semantic_sim = float(np.dot(subject_vec, tgt_node.vector))
                                signal *= relevance_suppression_dual(semantic_sim)
                    
                    # Context-bound recency boost: only boost recently learned concepts
                    # that are semantically related to the current subject (event boundary).
                    # The brain's LPFC gates irrelevant recent knowledge (Pitts & Nee 2022).
                    if hasattr(self, '_recently_learned_labels') and self._recently_learned_labels:
                        tgt_node = self.graph.get_node(tid)
                        if tgt_node and tgt_node.label and tgt_node.label.lower() in self._recently_learned_labels:
                            # Only boost if semantically related to subject (same context)
                            if subject_vec is not None and tgt_node.vector is not None:
                                ctx_sim = float(np.dot(subject_vec, tgt_node.vector))
                                signal *= recency_modulation(ctx_sim)
                            else:
                                signal *= 1.0  # No subject vector available: neutral
                    
                    if signal > 0.01:
                        new_acts[tid] = new_acts.get(tid, 0.0) + signal
                        _traversed.append((nid, tid, edge))
                # Follow incoming edges (semantic network is effectively undirected)
                for src, edge in self.graph.get_incoming(nid):
                    if src in block_set:
                        continue
                    signal = node.activation * edge.weight * edge.confidence * decay
                    if relation_preference:
                        signal *= relation_preference.get(edge.relation_type, 1.0)
                    
                    # Topic relevance gate for incoming edges too
                    if subject_vec is not None and edge.relation_type != 'causal':
                        src_node = self.graph.get_node(src)
                        if src_node and src_node.vector is not None:
                            if primary_ids and src not in primary_ids:
                                semantic_sim = float(np.dot(subject_vec, src_node.vector))
                                signal *= relevance_suppression_dual(semantic_sim)
                    
                    # Context-bound recency boost for incoming edges
                    if hasattr(self, '_recently_learned_labels') and self._recently_learned_labels:
                        src_node = self.graph.get_node(src)
                        if src_node and src_node.label and src_node.label.lower() in self._recently_learned_labels:
                            if subject_vec is not None and src_node.vector is not None:
                                ctx_sim = float(np.dot(subject_vec, src_node.vector))
                                signal *= recency_modulation(ctx_sim)
                            else:
                                signal *= 1.5
                    
                    if signal > 0.01:
                        new_acts[src] = new_acts.get(src, 0.0) + signal
                        _traversed.append((src, nid, edge))
            for nid, sig in new_acts.items():
                if nid in self.graph.nodes:
                    self.graph.activate(nid, sig)

        collected = []
        for nid, node in list(self.graph.nodes.items()):
            if nid not in block_set and node.activation > 0.05:
                # Post-hoc topic relevance filter: remove concepts too semantically
                # distant from the subject, even if they accumulated activation through
                # multiple edge paths. This catches bleeding that slips through the
                # per-edge gate (e.g., a concept activated from multiple intermediate nodes).
                if subject_vec is not None and node.vector is not None and node.label:
                    if primary_ids and nid not in primary_ids:
                        final_sim = float(np.dot(subject_vec, node.vector))
                        if post_hoc_relevance_filter(final_sim) < 0.2:
                            continue  # Only skip if gate output is very low
                collected.append((node.label or f"c{nid}", float(node.activation)))

        collected.sort(key=lambda x: x[1], reverse=True)
        for node in list(self.graph.nodes.values()):
            node.activation = 0.0

        # Surprise-gated Hebbian correction on the edges that carried signal.
        # Only edges whose weight poorly predicts the observed endpoint
        # similarity are corrected, and only up to the per-pass budget;
        # predictable edges are untouched. This is the graph's own
        # prediction-error rule, reached from the live retrieval path for the
        # first time.
        if _traversed:
            _gp = self._get_graph_plasticity()
            if _gp is not None:
                _gp.reset_budget()
                _sal = self._plasticity_salience()
                for _a, _b, _e in _traversed:
                    _na = self.graph.get_node(_a)
                    _nb = self.graph.get_node(_b)
                    if _na is None or _nb is None:
                        continue
                    if _na.vector is None or _nb.vector is None:
                        continue
                    _gp.on_edge_traversed(self.graph, _e, _na.vector,
                                          _nb.vector, _sal)
                    _gp.record_successful_path(self.graph, _a, _b)
                    # A traversed edge was just reactivated: stamp it so the
                    # sleep down-selection spares it. This is the "rehearsal
                    # rescue" half of SHY -- use is what protects a trace.
                    try:
                        self.graph.mark_rehearsed(_a, _b)
                    except Exception:
                        pass
        return collected[:12]


    def _find_bridge(self, assoc: List[Tuple[str, float]], subj: str) -> str:
        if not assoc:
            return subj if subj else ""
        best = assoc[0][0]
        if best.lower() == subj.lower() and len(assoc) > 1:
            return assoc[1][0]
        return best


    def _infer_relation_type(self, src_label: str, tgt_label: str,
                              current_type: str = "semantic") -> Tuple[str, float]:
        """Infer nearest relation type using relational direction vector.

        .. deprecated:: 2026-11-14
            MEASURED AS NOT RELIABLE -- do not use this to type an edge you are
            about to assert. See `docs/TYPING_ACCURACY_IS_CIRCULAR.md`.

            On 32 hand-labelled (subject, target, relation) pairs it scores
            0/32. An earlier 75.5% figure was circular: `_correct_relation_types`
            produced the labels using this same mechanism. Two attempted fixes
            also failed (0/32 with an expanded inventory; 2/31 = 6.5% with
            graph-estimated prototypes).

            WHY IT FAILS: every prototype is unit-normalized and mutually
            correlated 0.44-0.85, so with ten near-parallel directions the
            argmax is noise and `semantic` (the mean of ten words, i.e. the
            average direction) wins everything. More fundamentally, a
            relation's DIRECTION is a semantic-similarity proxy, and the
            evidence says relational categories are defined by fit to a
            relational structure, not by feature or direction overlap
            (Popov et al. 2020, cited in docs/BRAIN_RELATION_TYPING_SPEC.md).

            KEPT, NOT REMOVED: it is retained for research reproducibility and
            because two call sites still use it (`web_learning.py` when typing
            a newly learned edge, `chain_walker.py` during chain walking). New
            code should read the relation from the DEFINITION text instead --
            see `docs/DEFINITION_PROPOSITION.md`, which recovers a proposition
            from a stored definition at on-topic 0.944 / unsupported 0.000.

        Relation types are purely DESCRIPTIVE labels, not functional categories.
        Edge weight (learned from prediction error) determines strength.
        Returns (inferred_type, confidence).
        """
        sl = src_label.lower()
        tl = tgt_label.lower()
        src_nids = self._concept_keywords.get(sl, [])
        tgt_nids = self._concept_keywords.get(tl, [])
        if not src_nids or not tgt_nids:
            return (current_type, 0.3)
        src_node = self.graph.get_node(src_nids[0])
        tgt_node = self.graph.get_node(tgt_nids[0])
        if src_node is None or tgt_node is None or src_node.vector is None or tgt_node.vector is None:
            return (current_type, 0.3)
        # Relational direction: vector from source toward target
        rel_vec = tgt_node.vector - src_node.vector
        rel_norm = np.linalg.norm(rel_vec)
        if rel_norm < 0.01:
            return ("semantic", 0.5)
        rel_vec = rel_vec / rel_norm
        if not hasattr(self, '_relation_prototypes') or not self._relation_prototypes:
            self._init_relation_prototypes()
        if not self._relation_prototypes:
            return (current_type, 0.3)
        best_type = current_type
        best_conf = 0.0
        for rtype, proto_vec in self._relation_prototypes.items():
            conf = float(np.dot(rel_vec, proto_vec))
            if conf > best_conf:
                best_conf = conf
                best_type = rtype
        confidence = 0.2 + 0.7 * max(0.0, best_conf)
        return (best_type, confidence)


    def _rank_relations(self, source_label: str, target_label: str,
                        default_type: str) -> List[Tuple[str, float]]:
        """Score relation types by prototype-vector alignment.
        No hardcoded formulas or predefined pair lookups.
        Pure vector-based: compares relational direction to prototypes."""
        src_nids = self._concept_keywords.get(source_label.lower(), [])
        tgt_nids = self._concept_keywords.get(target_label.lower(), [])
        if not src_nids or not tgt_nids:
            return [(default_type, 0.5)]
        src_node = self.graph.get_node(src_nids[0])
        tgt_node = self.graph.get_node(tgt_nids[0])
        if src_node is None or tgt_node is None or src_node.vector is None or tgt_node.vector is None:
            return [(default_type, 0.5)]
        
        rel_vec = tgt_node.vector - src_node.vector
        rel_norm = np.linalg.norm(rel_vec)
        if rel_norm < 0.01:
            return [(default_type, 0.5)]
        rel_vec = rel_vec / rel_norm
        
        if not hasattr(self, '_relation_prototypes') or not self._relation_prototypes:
            self._init_relation_prototypes()
        if not self._relation_prototypes:
            return [(default_type, 0.3)]
        
        scores = {}
        for rtype, proto_vec in self._relation_prototypes.items():
            score = float(np.dot(rel_vec, proto_vec))
            scores[rtype] = max(0.0, score)
        return sorted(scores.items(), key=lambda x: -x[1])


    def _correct_relation_types(self) -> int:
        """Re-label edges using relational direction prototypes.
        Relation types are descriptive labels only - edge WEIGHT determines
        functional behavior. This assigns the most appropriate label."""
        migrated = 0
        for (sid, tid), edge in list(self.graph.edges.items()):
            src_node = self.graph.get_node(sid)
            tgt_node = self.graph.get_node(tid)
            if src_node is None or tgt_node is None or not src_node.label or not tgt_node.label:
                continue
            if edge.confidence >= 0.8:
                continue
            inferred_type, inferred_conf = self._infer_relation_type(
                src_node.label, tgt_node.label, edge.relation_type)
            if inferred_type != edge.relation_type:
                edge.relation_type = inferred_type
                edge.confidence = max(edge.confidence, inferred_conf * 0.8)
                migrated += 1
        return migrated


    def _get_edge_info(self, src_label: str, tgt_label: str) -> Optional[Dict]:
        """Get edge information between two concept labels from the graph."""
        src_ids = self._concept_keywords.get(src_label.lower(), [])
        tgt_ids = self._concept_keywords.get(tgt_label.lower(), [])
        for sid in src_ids:
            for tid in tgt_ids:
                edge = self.graph.get_edge(sid, tid)
                if edge:
                    return {'weight': edge.weight, 'confidence': edge.confidence,
                            'relation_type': edge.relation_type, 'reversed': False}
                edge = self.graph.get_edge(tid, sid)
                if edge:
                    return {'weight': edge.weight, 'confidence': edge.confidence,
                            'relation_type': edge.relation_type, 'reversed': True}
        return None


    def _group_associations(self, subject: str, assocs: List,
                             seen_labels: Set[str],
                             max_total: int = 5) -> Dict[str, List[str]]:
        """Group associations by their relation type to subject."""
        groups: Dict[str, List[str]] = {}
        for concept, _ in assocs:
            if len(seen_labels) > max_total:
                break
            key = concept.lower()
            if key in seen_labels:
                continue
            seen_labels.add(key)
            edge_info = self._get_edge_info(subject, concept)
            rel = edge_info['relation_type'] if edge_info else "semantic"
            groups.setdefault(rel, []).append(concept)
        return groups


    def _rel_clause(self, subject: str, rel: str, concepts: List[str]) -> str:
        """Build a clause like 'subject cause concept1 concept2'."""
        connector = self._pick_connector(rel, 0.5, 1.0, 0.25)
        concepts = [c for c in concepts if c.lower() != connector]
        if not concepts:
            return ""
        if connector:
            return f"{subject} {connector} {' '.join(concepts)}"
        return f"{subject} {' '.join(concepts)}"


    def _build_phrase(self, subject: str, groups: Dict[str, List[str]]) -> str:
        """Build a phrase from grouped associations: subject connector group1 group2..."""
        parts = [subject]
        for rel, concepts in groups.items():
            connector = self._pick_connector(rel, 0.5, 1.0, 0.25)
            if connector:
                if parts[-1] != connector:
                    parts.append(connector)
                concepts = [c for c in concepts if c.lower() != connector]
            parts.extend(concepts)
        return " ".join(parts)
    # --- Phase 4: Connector Selection (Learned from GloVe) ---

    def _pick_connector(self, rel_type: str, weight: float = 0.5,
                         confidence: float = 0.5, temperature: float = 0.25) -> str:
        """Pick a connector word for a relation type using learned probabilities."""
        if hasattr(self, '_connector_learner') and self._connector_learner is not None:
            return self._connector_learner.get_connector(
                rel_type, weight, confidence, temperature, rng=self.rng
            )
        fallback = {
            "causal": "because", "contrastive": "but", "semantic": "and",
            "temporal": "then", "analogical": "like", "episodic": "when",
        }
        return fallback.get(rel_type, "and")

    def _get_connector_set(self) -> set:
        if hasattr(self, '_connector_learner') and self._connector_learner is not None:
            return self._connector_learner.get_connector_set()
        return {"because", "but", "and", "then", "like", "when", "so", "yet", "although"}

    def _get_relation_for_connector(self, word: str) -> str:
        """Deterministic reverse lookup: get relation type for a connector word."""
        if hasattr(self, '_connector_learner') and self._connector_learner is not None:
            return self._connector_learner.get_relation_for_connector(word)
        static_map = {
            "because": "causal", "since": "causal", "therefore": "causal",
            "so": "causal", "thus": "causal", "hence": "causal",
            "but": "contrastive", "however": "contrastive", "yet": "contrastive",
            "although": "contrastive", "though": "contrastive", "unlike": "contrastive",
            "and": "semantic", "also": "semantic", "connect": "semantic",
            "like": "analogical", "similar": "analogical", "resemble": "analogical",
            "then": "temporal", "after": "temporal", "before": "temporal",
            "when": "temporal", "remember": "episodic", "recall": "episodic",
        }
        return static_map.get(word.lower(), "semantic")


    # ─── VAD Modulation ───


    def _get_temperature(self, sentence_idx: int,
                         base_temps: Optional[List[float]] = None) -> float:
        """Return temperature for sentence, scaled by current arousal.

        High arousal → more exploration (higher temp).
        Low arousal → more focused (lower temp).

        P2 Emotional Mirroring: also mirrors user's arousal — when the user
        is excited, RAVANA's language becomes more varied too.
        """
        if not getattr(self, 'use_vad', True):
            base = (base_temps or [0.08, 0.15, 0.25])[min(sentence_idx, 2)]
            return base
        base_temps = base_temps or [0.08, 0.15, 0.25]
        base = base_temps[min(sentence_idx, 2)]
        arousal = self.emotion.state.arousal  # 0..1
        arousal_factor = 0.7 + (arousal * 0.6)  # [0.7, 1.3]
        temp = base * arousal_factor
        # Phase 12.2: Brain state modulation of temperature
        state = getattr(self, '_cognitive_state', 'default')
        if state == "heteromodal":
            temp *= 1.3  # more exploration
        elif state == "unimodal":
            temp *= 0.7  # more precision
        # Phase 14.3: Dopamine tone modulation of temperature
        dt = getattr(self, '_dopamine_tone', 0.5)
        dt_factor = 0.7 + (dt - 0.5) * 1.0  # [0.7, 1.1] at [0.1, 0.9]
        temp *= dt_factor
        # P2 Emotional Mirroring: mirror user's arousal into temperature
        if hasattr(self, 'user_model') and self.user_model is not None:
            user_arousal = self.user_model.emotional_state.get('arousal', 0.3)
            # User arousal modulates temp by ±20%: calm user → tighter, excited user → looser
            user_arousal_factor = 0.8 + (user_arousal * 0.4)  # [0.8, 1.2]
            temp *= user_arousal_factor
        return temp


    def _vad_decay(self, rate: float = 0.95):
        """Return VAD toward neutral each turn."""
        if not getattr(self, 'use_vad', True):
            return
        s = self.emotion.state
        s.valence *= rate
        s.arousal = 0.3 + (s.arousal - 0.3) * rate
        s.dominance = 0.5 + (s.dominance - 0.5) * rate

    # ─── Relation Verifier (lightweight RLMv2 wrapper) ───


    # ── Gates used by _walk_chain ───────────────────────────────────────────
    # P5 (BRAIN_GAP_PLAN.md): these four were CALLED but never DEFINED, so the
    # walk raised AttributeError on its first hop. Implemented here as scoring
    # gates with no authored content.
    def _classify_triple(self, src_label: str, tgt_label: str,
                         relation: str) -> Dict[str, Any]:
        """RLMv2 confidence for a candidate triple, read from the stored edge.

        Lookup only (never creates nodes — this runs inside scoring). Missing
        edge -> neutral 0.5, so an unclassified transition is neither
        rewarded nor hidden.
        """
        _ANALOGICAL = {"analogical", "analogy", "analogous"}
        out = {"confidence": 0.5, "is_analogical": relation in _ANALOGICAL}
        try:
            _sids = self._concept_keywords.get(str(src_label).lower(), [])
            _tids = self._concept_keywords.get(str(tgt_label).lower(), [])
            for _sid in _sids:
                for _tid in _tids:
                    _e = self.graph.get_edge(_sid, _tid)
                    if _e is not None:
                        out["confidence"] = float(
                            getattr(_e, "confidence", 0.5) or 0.5)
                        return out
        except Exception:
            pass
        return out

    def _thalamic_gate(self, candidates):
        """Soft salience filter: keep candidates within a band of the best.

        Never returns an empty list — a walk that has candidates must not be
        starved by its own gate (fail-open, same as the arousal-free default).
        """
        try:
            if not candidates:
                return candidates
            _best = max(float(c[0]) for c in candidates)
            if _best <= 0:
                return candidates
            _kept = [c for c in candidates if float(c[0]) >= 0.35 * _best]
            return _kept or candidates
        except Exception:
            return candidates

    def _apply_activation_fatigue(self, candidates):
        """Penalise candidates whose target was recently over-activated."""
        try:
            _fat = getattr(self, "_activation_fatigue", None) or {}
            if not _fat:
                return candidates
            _out = []
            for c in candidates:
                _lbl = str(c[1]).lower()
                _nids = self._concept_keywords.get(_lbl, [])
                _f = sum(_fat.get(nid, 0.0) for nid in _nids)
                _out.append((float(c[0]) * (1.0 - min(0.6, _f)),) + tuple(c[1:]))
            return _out
        except Exception:
            return candidates

    def _prefrontal_gate_candidates(self, candidates, gate_subject=None):
        """dlPFC-style goal maintenance: bias (never replace) the walk.

        Candidates matching a maintained topic move to the front; the rest
        stay, so no overlap can starve the walk. The buffer was previously
        never populated and this method did not exist, so the call site was
        a latent AttributeError.
        """
        try:
            _buf = {str(p).lower() for p in
                    (getattr(self, "_prefrontal_buffer", None) or [])}
            if gate_subject:
                _buf.add(str(gate_subject).lower())
            if not _buf:
                return candidates

            def _rank(c):
                _lbl = str(c[1]).lower()
                for _b in _buf:
                    if _lbl == _b or _b in _lbl or _lbl in _b:
                        return 0
                return 1

            return sorted(candidates, key=_rank)  # stable within groups
        except Exception:
            return candidates

    def _modulate_vector(self, node_id: int):
        """Context-gated copy of a node's vector (P5).

        Multiplicative gating of the stored vector by the current context
        vector, renormalised. Returns None when the node has no vector.
        """
        try:
            node = self.graph.get_node(node_id)
            if node is None or node.vector is None:
                return None
            _ctx = getattr(self, "_current_context_vector", None)
            if _ctx is None or len(_ctx) != len(node.vector):
                return node.vector
            _v = node.vector * (1.0 + _ctx)
            _n = float(np.linalg.norm(_v))
            return (_v / _n) if _n > 0 else node.vector
        except Exception:
            return None

    def _compute_hop_prediction_error(self, cur_vec, subj_vec, pfc_centroid,
                                      tgt_vec) -> float:
        """Surprise of a hop: 1 - cosine(target, context prediction).

        The prediction is the mean of the current node, the subject and the
        maintained prefrontal goal — the three sources the walk has at that
        moment. Returns 0.0 (no surprise) when vectors are unusable, so a
        missing signal can never drive a spurious dopamine burst.
        """
        try:
            _parts = [v for v in (cur_vec, subj_vec) if v is not None]
            _pfc = pfc_centroid if pfc_centroid is not None else None
            if _pfc is not None and float(np.linalg.norm(_pfc)) > 0:
                _parts.append(_pfc)
            if not _parts or tgt_vec is None:
                return 0.0
            _pred = np.mean(_parts, axis=0)
            _pn = float(np.linalg.norm(_pred))
            _tn = float(np.linalg.norm(tgt_vec))
            if _pn <= 0 or _tn <= 0:
                return 0.0
            _cos = float(np.dot(_pred / _pn, tgt_vec / _tn))
            return float(max(0.0, 1.0 - _cos))
        except Exception:
            return 0.0

    def _td_learn(self, src_label: str, tgt_label: str, edge,
                  hop_pe: float) -> None:
        """TD(0)-style update on the traversed edge, using the hop surprise.

        A surprising hop moves the weight toward its observed similarity
        (the existing gradient rule); a predictable one leaves it alone.
        """
        try:
            if edge is None:
                return
            _src_ids = self._concept_keywords.get(str(src_label).lower(), [])
            _tgt_ids = self._concept_keywords.get(str(tgt_label).lower(), [])
            if not _src_ids or not _tgt_ids:
                return
            _sn = self.graph.get_node(_src_ids[0])
            _tn = self.graph.get_node(_tgt_ids[0])
            if _sn is None or _tn is None or _sn.vector is None or _tn.vector is None:
                return
            self._update_edge_from_error(edge, _sn.vector, _tn.vector,
                                         learning_rate=0.15 * float(hop_pe))
        except Exception:
            pass

    def _update_dopamine_tone(self) -> None:
        """Exponential average of recent prediction error → dopamine tone.

        Phasic surprise drives the tone up, a run of predictable hops lets it
        decay back toward baseline. Clamped to [0, 1].
        """
        try:
            _pe = float(getattr(self, "_mean_sentence_pe", 0.0) or 0.0)
            _tone = float(getattr(self, "_dopamine_tone", 0.5) or 0.5)
            _tone = 0.95 * _tone + 0.05 * min(1.0, _pe)
            self._dopamine_tone = float(np.clip(_tone, 0.0, 1.0))
        except Exception:
            pass

    def _update_concept_confidence(self, label: str, hop_pe: float) -> None:
        """Confidence trace on the concept just traversed.

        Low surprise corroborates the concept (confidence up), high surprise
        weakens it (confidence down). Stored on the node when the graph
        model exposes it; otherwise a no-op.
        """
        try:
            _ids = self._concept_keywords.get(str(label).lower(), [])
            if not _ids:
                return
            _node = self.graph.get_node(_ids[0])
            if _node is None or not hasattr(_node, "confidence"):
                return
            _delta = 0.02 * (0.5 - float(hop_pe))
            _node.confidence = float(np.clip(
                float(_node.confidence) + _delta, 0.0, 1.0))
        except Exception:
            pass

    def _walk_chain(self, label: str, seen: Set[str], max_hops: int,
                    temperature: float = 0.25,
                    contradiction_penalty: float = 0.6,
                    activation_boost: Optional[Dict[str, float]] = None,
                    subject_proximity: Optional[str] = None,
                    episodic_first: bool = False,
                    relation_modulation: Optional[Dict[str, float]] = None) -> Optional[str]:
        import sys
        """Walk a path through the graph from label, temperature-weighted.
        temperature=0 → greedy (always strongest), temperature=1 → near-uniform.
        Each hop adds `connector concept` to the chain. Returns None if no path.

        Applies contradiction_penalty to edges whose target contradicts a
        previously asserted belief about the source concept.
        activation_boost: {target_label: multiplier} from user model preferences.

        When episodic_first=True, only episodic edges are considered for the
        first hop, falling through to all edge types if none exist.

        Records detailed hop info in self._chain_traces when self._trace_enabled."""
        # P5: the prefrontal buffer is within-turn scratch that the decomposer
        # clears before it walks, so a write at grounding time never survives to
        # here. Seed it at the point of use from the walk's own subject -- the
        # goal the walk is maintaining -- so the PFC gate and the basal-ganglia
        # prefrontal boost are fed instead of permanently reading an empty list.
        try:
            _pbuf = getattr(self, "_prefrontal_buffer", None)
            if isinstance(_pbuf, list) and label and not _pbuf:
                self._prefrontal_buffer = [str(label).strip().lower()]
        except Exception:
            pass
        if getattr(self, 'reasoning_mode', 'stochastic') == 'deterministic':
            self._consistency_trace = [label]

        nids = self._concept_keywords.get(label.lower(), [])
        if not nids:
            return None
        chain = [label]
        chain_labels = {label.lower()}  # path-level cycle detection
        cur_nid = nids[0]
        cur_label = label
        hops = 0
        local_hops: List[Tuple[str, str]] = []
        trace = ChainTrace(max_hops=max_hops) if self._trace_enabled else None
        while hops < max_hops:
            candidates = []
            for tid, edge in self.graph.get_outgoing(cur_nid):
                tn = self.graph.nodes.get(tid)
                if tn is None or tn.label is None or tn.label.lower() in seen:
                    continue
                if tn.label.lower() in chain_labels:
                    continue  # cycle detected within this chain
                # Filter: skip function words (closed-class items that add noise to chains)
                if self._is_function_word(tn.label):
                    continue
                # Filter: continuous suppression for weak edges (below auto-wire minimum)
                if edge_strength_suppression(edge.weight) < 0.35:
                    continue
                # Self-penalty: penalize edges to concepts too semantically different from subject
                # SKIP for causal edges: causality often links semantically unrelated
                # concepts (lamp → explosion), so the penalty is always wrong here.
                score = edge.weight * edge.confidence
                if label and tn.label and label.lower() != tn.label.lower() and edge.relation_type != "causal":
                    src_node = self.graph.get_node(nids[0])
                    tgt_node = tn
                    if src_node and src_node.vector is not None and tgt_node and tgt_node.vector is not None:
                        semantic_sim = float(np.dot(src_node.vector, tgt_node.vector))
                        # Continuous self-penalty for semantically distant concepts
                        if score > 0.1:
                            score *= self_penalty_gate(semantic_sim)
                candidates.append((score, tn.label, edge, "out"))
            for src, edge in self.graph.get_incoming(cur_nid):
                sn = self.graph.nodes.get(src)
                if sn is None or sn.label is None or sn.label.lower() in seen:
                    continue
                if sn.label.lower() in chain_labels:
                    continue  # cycle detected within this chain
                # Filter: skip function words
                if self._is_function_word(sn.label):
                    continue
                # Filter: skip weak edges
                if edge.weight < 0.35:
                    continue
                candidates.append((edge.weight * edge.confidence, sn.label, edge, "in"))
            # Phase 15.4: Blend candidates from episodic + semantic dual stores
            # Build dedup set from main graph candidates already gathered
            _main_concepts = {c[1].lower() for c in candidates}
            # Semantic edges (stable knowledge) - O(1) src-indexed
            for dtgt, dedge in self._semantic_by_src.get(cur_nid, []):
                dnode = self.graph.nodes.get(dtgt)
                if (dnode and dnode.label and dnode.label.lower() not in seen
                    and dnode.label.lower() not in chain_labels
                    and dnode.label.lower() not in _main_concepts
                    and not self._is_function_word(dnode.label)):
                    candidates.append((dedge.weight * dedge.confidence, dnode.label, dedge, "out"))
            # Episodic edges (conversation memory) - O(1) src-indexed, decay-modulated
            for dtgt, dedge in self._episodic_by_src.get(cur_nid, []):
                decay_mod = dedge.weight / 0.3 if dedge.weight > 0 else 1.0
                dnode = self.graph.nodes.get(dtgt)
                if (dnode and dnode.label and dnode.label.lower() not in seen
                    and dnode.label.lower() not in chain_labels
                    and dnode.label.lower() not in _main_concepts
                    and not self._is_function_word(dnode.label)):
                    candidates.append((dedge.weight * dedge.confidence * 0.7 * decay_mod, dnode.label, dedge, "out"))
            if not candidates:
                break
                        # ── Fused score accumulation (12 modifier loops fused into 1 pass) ──
            # Compute all multiplicative modifiers in a single O(candidates) iteration
            # instead of 12 sequential list-building loops (O(stages * candidates)).

            # Precompute global stats used by modifiers
            _recent_set = set(self._recent_traversals[-10:]) if self._recent_traversals else set()
            _use_vad = getattr(self, 'use_vad', True)
            if _use_vad:
                _valence = self.emotion.state.valence
                _dominance = self.emotion.state.dominance
            else:
                _valence = 0.0; _dominance = 0.5
            _max_w = max((c[0] for c in candidates), default=0.001)
            _prox_nids = self._concept_keywords.get(subject_proximity.lower(), []) if subject_proximity is not None else []
            _prox_node = self.graph.get_node(_prox_nids[0]) if _prox_nids else None
            _prox_vec = _prox_node.vector if _prox_node and _prox_node.vector is not None else None
            _ctx_mod_avail = self._current_context_vector is not None and not np.all(self._current_context_vector == 0)
            rlm_data = {}

            _fused = []
            for _sig, _tgt_lbl, _edge, _d in candidates:
                _pair = (cur_nid, _edge.target) if _d == "out" else (_edge.source, cur_nid)

                # 1. Dormant edge boost (continuous modulation)
                if self._dormant_edges and _pair in self._dormant_edges:
                    _key = (cur_label.lower(), _tgt_lbl.lower())
                    _vc = self.user_model.edge_reactivations.get(_key, 0)
                    new_conf, sig_factor = dormant_edge_modulation(_edge.confidence, _vc)
                    if sig_factor > 0.1:
                        self._dormant_edges.discard(_pair)
                        _edge.confidence = new_conf
                        _sig = _edge.weight * sig_factor

                # 2. Contradiction penalty
                if contradiction_penalty > 0 and self._contradiction_map and                    self._is_contradictory(cur_label, _tgt_lbl, _edge.relation_type):
                    _sig *= (1.0 - contradiction_penalty)

                # 3. Preference boost (user model)
                if self.user_model.edge_reactivations:
                    _cnt = self.user_model.edge_reactivations.get((cur_label.lower(), _tgt_lbl.lower()), 0)
                    if _cnt > 0:
                        _sig *= (1.0 + (_cnt / (_cnt + 1.0)) * 0.3)

                # 4. Activation boost
                if activation_boost:
                    _sig *= activation_boost.get(_tgt_lbl.lower(), 1.0)

                # 5. Edge repetition penalty (continuous recovery)
                if self._recent_traversals and _pair in _recent_set:
                    _turn_idx = self._recent_traversal_map.get(_pair, 0)
                    _dist = len(self._recent_traversals) - _turn_idx
                    _sig *= repetition_penalty(_dist)

                # 6. VAD Edge Preference (continuous sigmoid modulation)
                if _use_vad:
                    _sig *= valence_modulation(_valence, _edge.weight, _max_w)
                    _sig *= dominance_modulation(_dominance, _edge.weight, _max_w)

                # 7. Context-Dependent Vector Modulation
                if _ctx_mod_avail:
                    _tgt_nids_m = self._concept_keywords.get(_tgt_lbl.lower(), [])
                    if _tgt_nids_m:
                        _mod_vec = self._modulate_vector(_tgt_nids_m[0])
                        if _mod_vec is not None:
                            _ctx_sim = float(np.dot(_mod_vec, self._current_context_vector))
                            _sig *= (1.0 + 0.1 * max(0.0, _ctx_sim))

                # 8. Subject Proximity Bonus
                if _prox_vec is not None:
                    _tgt_nids_c = self._concept_keywords.get(_tgt_lbl.lower(), [])
                    if _tgt_nids_c:
                        _tgt_node_c = self.graph.get_node(_tgt_nids_c[0])
                        if _tgt_node_c is not None and _tgt_node_c.vector is not None:
                            _cos = float(np.dot(_tgt_node_c.vector, _prox_vec))
                            _sig *= (1.0 + 0.15 * max(0.0, _cos))

                # 9. RLMv2 Confidence Modulation
                if getattr(self, 'use_rlm', True):
                    _triple = self._classify_triple(cur_label, _tgt_lbl, _edge.relation_type)
                    _rlm_conf = _triple['confidence']
                    rlm_data[_tgt_lbl.lower()] = _rlm_conf
                    _sig *= rlm_confidence_modulation(_rlm_conf)
                    if _triple['is_analogical']:
                        _sig *= 0.85

                # 10. BeliefStore Confidence Weighting
                if getattr(self, 'use_beliefs', True):
                    _belief = self.belief_store.query_belief(cur_label, _edge.relation_type)
                    if _belief:
                        _value, _bconf, _ = _belief
                        if _value == _tgt_lbl:
                            _sig *= (1.0 + 0.2 * _bconf)
                        else:
                            _sig *= (1.0 - 0.4 * _bconf)

                # 11. PFC Relation Type Modulation — top-down attentional bias
                # Based on Miller & Cohen (2001): PFC maintains task-set that
                # biases processing toward goal-relevant information. Here the
                # intent's target relation type modulates edge selection so
                # causal edges are amplified for hypothetical queries.
                if relation_modulation:
                    _sig *= relation_modulation.get(_edge.relation_type, 1.0)

                _fused.append((_sig, _tgt_lbl, _edge, _d))
            candidates = _fused
            if not candidates:
                break
            # ── Filtering stages (keep separate — they remove candidates) ──
            # Episodic-first mode (recall)
            if episodic_first:
                _episodic_cands = [(s, l, e, d) for (s, l, e, d) in candidates if e.relation_type == "episodic"]
                if _episodic_cands:
                    candidates = _episodic_cands
            if not candidates:
                break
            # Prefrontal Gating
            if getattr(self, '_pfc_gating_enabled', True) and self._prefrontal_buffer:
                _gate_subject = subject_proximity if subject_proximity else label
                candidates = self._prefrontal_gate_candidates(candidates, _gate_subject)
            # Thalamic Gate
            candidates = self._thalamic_gate(candidates)
# Phase 13.3: Apply activation fatigue to penalize recently overused concepts
            if candidates and self._activation_fatigue:
                candidates = self._apply_activation_fatigue(candidates)

            # Phase B: Basal Ganglia Gate selection (replaces temperature-weighted softmax)
            # The 15+ modulators are reframed as inputs that set the gate's Go/NoGo parameters.
            
            # Build candidate list for BG Gate: (label, raw_score, confidence, relation_type)
            bg_input = []
            cerebellar_bias = 0.0
            for c in candidates:
                score = c[0]
                label_c = c[1]
                edge_c = c[2]
                conf_c = getattr(edge_c, 'confidence', 0.5)
                rel_c = getattr(edge_c, 'relation_type', 'semantic')
                cereb_str = self.cerebellar_ngram.get_transition_strength(label, label_c) if hasattr(self, "cerebellar_ngram") else 0.0
                cerebellar_bias = max(cerebellar_bias, cereb_str)
                bg_input.append((label_c, score + cereb_str * 0.15, conf_c, rel_c))
            
            # Set BG Gate parameters from the system's current modulators
            # All 15+ existing modulators are reframed as gate parameter inputs, not additive bonuses.
            arousal = float(self.emotion.state.arousal) if hasattr(self.emotion, 'state') and hasattr(self.emotion.state, 'arousal') else 0.3
            identity_str = float(self.identity.state.strength) if hasattr(self.identity, 'state') and hasattr(self.identity.state, 'strength') else 0.5
            # Exploration drive: computed from available fields (no ctx dependency)
            exploration_drive = 0.3 * (1.0 - identity_str) + 0.2 * arousal
            # Novelty: inline approximation from visited concepts
            n_visited = len([v for v in self._visited_concepts if v.lower() == label.lower()]) if hasattr(self, '_visited_concepts') else 0
            novelty = min(1.0, 1.0 - (n_visited / max(1, len(self._visited_concepts)))) if self._visited_concepts else 0.5
            # Fatigue: inline lookup into _activation_fatigue
            label_node_ids = self._concept_keywords.get(label.lower(), [])
            fatigue = sum(self._activation_fatigue.get(nid, 0.0) for nid in label_node_ids) if hasattr(self, '_activation_fatigue') else 0.0
            fatigue = min(1.0, fatigue)
            
            self.basal_ganglia.set_arousal(arousal)
            self.basal_ganglia.set_novelty(novelty)
            self.basal_ganglia.set_exploration_drive(exploration_drive)
            self.basal_ganglia.set_prediction_error(self._mean_prediction_error)
            self.basal_ganglia.set_identity_strength(identity_str)
            self.basal_ganglia.set_fatigue(fatigue)
            pfc_labels = [p.lower() for p in getattr(self, '_prefrontal_buffer', [])]
            self.basal_ganglia.set_prefrontal_boost(0.5 if label.lower() in pfc_labels else 0.0)
            self.basal_ganglia.set_thalamic_salience(0.5)
            if subject_proximity:
                self.basal_ganglia.set_subject_proximity_bonus(0.3)
            self.basal_ganglia.set_contradiction_penalty(contradiction_penalty)
            self.basal_ganglia.set_dopamine_tone(getattr(self, '_dopamine_tone', 0.5))
            
            # Phase C: Cerebellar n-gram transition bias — prefer grammatically-proven transitions
            # Phase C: cerebellar bias is applied per-candidate above (not post-hoc)
            # If cerebellar predicts this transition, boost the selection; if not, slight penalty
            self.basal_ganglia.set_subject_proximity_bonus(max(0.0, cerebellar_bias * 0.5))
            
            # Select via BG Gate
            bg_label, bg_rel, bg_go_score = self.basal_ganglia.select_concept(bg_input, self.rng)
            
            if bg_label:
                found_idx = -1
                for ci, (_, cl, _, _) in enumerate(candidates):
                    if cl.lower() == bg_label.lower():
                        found_idx = ci
                        break
                if found_idx >= 0:
                    idx = found_idx
                else:
                    idx = max(range(len(candidates)), key=lambda i: candidates[i][0])
            else:
                # Gate returned no winner — fallback to greedy
                idx = max(range(len(candidates)), key=lambda i: candidates[i][0])
            best_sig, best_label, best_edge, direction = candidates[idx]
            # Fix 2: Awaken dormant edge when first traversed
            if self._dormant_edges:
                be_pair = (cur_nid, best_edge.target) if direction == "out" else (best_edge.source, cur_nid)
                if be_pair in self._dormant_edges:
                    self._dormant_edges.discard(be_pair)
                    best_edge.confidence = 0.3  # awakened to normal level
            # Phase 10.1: Per-hop prediction error
            _cur_node_walk = self.graph.get_node(cur_nid)
            _tgt_node_walk = self.graph.get_node(best_edge.target) if best_edge.target is not None else self.graph.get_node(best_edge.source)
            _hop_pe = 0.0
            if _cur_node_walk is not None and _cur_node_walk.vector is not None and _tgt_node_walk is not None and _tgt_node_walk.vector is not None:
                _sn_walk = None
                if subject_proximity:
                    _snids_walk = self._concept_keywords.get(subject_proximity.lower(), [])
                    if _snids_walk:
                        _sn_node = self.graph.get_node(_snids_walk[0])
                        if _sn_node is not None and _sn_node.vector is not None:
                            _sn_walk = _sn_node.vector
                _subj_vec_walk = _sn_walk if _sn_walk is not None else _cur_node_walk.vector
                _pfc_vecs_walk = []
                for _bl in self._prefrontal_buffer:
                    _bn = self._concept_keywords.get(_bl, [])
                    if _bn:
                        _bnnode = self.graph.get_node(_bn[0])
                        if _bnnode is not None and _bnnode.vector is not None:
                            _pfc_vecs_walk.append(_bnnode.vector)
                _pfc_centroid_walk = np.mean(_pfc_vecs_walk, axis=0) if _pfc_vecs_walk else np.zeros(self.dim)
                _hop_pe = self._compute_hop_prediction_error(
                    _cur_node_walk.vector, _subj_vec_walk, _pfc_centroid_walk, _tgt_node_walk.vector)
                _alpha_pe = 0.05
                self._mean_sentence_pe = (1 - _alpha_pe) * self._mean_sentence_pe + _alpha_pe * _hop_pe
                self._sentence_pe_count += 1
            # Phase 14.1: TD learning on traversed edge
            if _hop_pe > 0:
                self._td_learn(cur_label, best_label, best_edge, _hop_pe)
            # Phase 14.2: Update dopamine tone from recent TD errors
            self._update_dopamine_tone()
            # Phase 17.1: Update per-concept confidence (only when PE computed)
            if _hop_pe > 0:
                self._update_concept_confidence(best_label, _hop_pe)
            # Phase 13.1: Synaptic depression for traversed nodes (continuous STP)
            for _nid in [cur_nid, best_edge.source, best_edge.target]:
                if _nid is not None and _nid >= 0:
                    self._activation_fatigue[_nid] = self._activation_fatigue.get(_nid, 0.0) + 0.15
            # Apply synaptic depression to traversed nodes (fractional depletion)
            if hasattr(self, '_synaptic_depression'):
                for _dep_nid in [cur_nid, best_edge.source, best_edge.target]:
                    if _dep_nid is not None and _dep_nid >= 0:
                        self._synaptic_depression.activate(_dep_nid)
            # Phase 13.2: Track recent traversals
            if best_edge.source is not None and best_edge.target is not None:
                pair = (best_edge.source, best_edge.target)
                self._recent_traversals.append(pair)
                if len(self._recent_traversals) > 30:
                    self._recent_traversals = self._recent_traversals[-30:]
                # Rebuild map from pruned list (correct positions)
                self._recent_traversal_map = {p: len(self._recent_traversals) - i
                                               for i, p in enumerate(reversed(self._recent_traversals))}
            connector = self._pick_connector(best_edge.relation_type, best_edge.weight,
                                             best_edge.confidence, temperature)
            # Retry same hop if best neighbor IS the connector word
            if best_label.lower() == connector.lower():
                seen.add(best_label.lower())
                continue
            if connector and chain[-1] != connector:
                chain.append(connector)
            chain.append(best_label)
            chain_labels.add(best_label.lower())
            if connector:
                chain_labels.add(connector.lower())
            seen.add(best_label.lower())
            # Phase 13.3/16.1: Track visited concepts for novelty scoring
            self._visited_concepts.add(best_label.lower())
            # Record belief assertion BEFORE ChainHop creation (contradiction_detail needed for trace)
            self._belief_assertions.append((cur_label, best_edge.relation_type, best_label))
            contradiction_detail: str = ""
            if getattr(self, 'use_beliefs', True):
                # Check for contradiction BEFORE asserting (detect overwrite)
                c = self.belief_store.detect_contradiction(
                    cur_label, best_edge.relation_type, best_label)
                if c is not None:
                    (old_val, old_conf, old_turn), new_val, _ = c
                    contradiction_detail = (
                        f"{cur_label} -> {old_val} (turn {old_turn}) vs "
                        f"{cur_label} -> {new_val} @ conf {best_edge.weight:.3f}")
                    if self._trace_enabled:
                        print(f"  [trace]     contradiction: {contradiction_detail}")
                self.belief_store.assert_belief(
                    cur_label, best_edge.relation_type, best_label,
                    confidence=best_edge.weight)
                self.belief_store.advance_turn()
            # RLM confidence for the selected edge
            rlm_hop_conf = rlm_data.get(best_label.lower(), 0.0) if rlm_data else 0.0
            if trace is not None:
                trace.hops.append(ChainHop(
                    from_label=cur_label, to_label=best_label,
                    relation_type=best_edge.relation_type,
                    weight=best_edge.weight, confidence=best_edge.confidence,
                    temperature=temperature, candidates=len(candidates),
                    rlm_confidence=rlm_hop_conf,
                    contradiction=contradiction_detail))
            local_hops.append((cur_label, best_label))
            if getattr(self, 'reasoning_mode', 'stochastic') == 'deterministic':
                self._consistency_trace.append(best_label)
            cur_label = best_label
            cur_nid = self._concept_keywords.get(best_label.lower(), [None])[0]
            if cur_nid is None:
                break
            hops += 1
        if trace is not None:
            trace.completed = hops >= max_hops
            self._chain_traces.append(trace)
        if local_hops:
            self._last_hops.append(local_hops)
        if len(chain) <= 1:
            return None
        return chain


    @staticmethod
    def _looks_like_definition_string(text: str) -> bool:
        """True when `text` is prose (a definition/sentence), not a short
        concept label suitable as a SurfaceRealizer noun-phrase object.

        The realizer binds its target as a noun phrase. Feeding it a whole
        definition sentence makes it treat the definition's head noun as the
        object of the current subject, yielding tautologies such as
        "Rivers give rise to a river." from the definition "A river is a
        natural stream ...". Detect the two hallmarks of prose: sentence
        punctuation ('.', multi-word "is/are" copula) or excessive length.
        Short labels like "water", "ocean current", "new job" pass through.
        """
        if not text:
            return False
        t = text.strip()
        if len(t) > 60 or len(t.split()) > 10:
            return True
        if re.search(r"[.!?;]", t):
            return True
        # "X is ..." / "X are ...": a proposition, not a noun label
        if re.search(r"\b(is|are|was|were|means|refers to)\b", t, re.I):
            return True
        return False

    def _try_surface_realize(self, subject: str, target: str,
                              relation: str = "semantic",
                              discourse_type: str = "explain",
                              free_energy: float = 0.3,
                              min_len: int = 8) -> Optional[str]:
        """Try to generate a sentence using SurfaceRealizer.
        
        Returns the sentence string on success, None on failure.
        Centralizes the SR try/except pattern to eliminate code duplication
        across all fallback paths in _graph_fallback_response.
        """
        # SurfaceRealizer binds `target` as a NOUN PHRASE — a short concept
        # label. Several callers pass a raw definition sentence here (e.g. the
        # full "A river is a natural stream of fresh water..." string). Realizing
        # that as the object of "rivers ... [semantic] ..." produced the measured
        # tautology "Rivers give rise to a river." (a web-tagged self-relation).
        # A prose definition is not a concept: refuse it so callers fall back to
        # surfacing the definition verbatim (which is grounded, not confabulated).
        if self._looks_like_definition_string(target):
            return None

        try:
            if hasattr(self, 'syntactic_assembly') and hasattr(self, 'surface_realizer'):
                frame = self.syntactic_assembly.bind_to_sentence(
                    subject=subject, relation=relation, target=target,
                    pos_map=getattr(self, '_concept_pos', {}))
                disc_ctx = DiscourseState(
                    sentence_index=0, discourse_type=discourse_type,
                    total_sentences=1, free_energy=free_energy)
                s = self.surface_realizer.realize(frame=frame, discourse_context=disc_ctx,
                    dopamine_tone=getattr(self, '_dopamine_tone', 0.5),
                    cerebellar_ngram=getattr(self, 'cerebellar_ngram', None))
                # Defect A: the realizer's Broca's forward-model monitor returns
                # "" when the realized clause is an incomplete fragment (bare NP,
                # no predicate). Treat that as realization failure and fall back
                # to honest uncertainty instead of surfacing the fragment. Log a
                # monitor fire so --trace-monitors can prove the gate fired.
                if not s:
                    _inc = getattr(self.surface_realizer, '_last_realize_incomplete', None)
                    if _inc and getattr(self, '_trace_enabled', False):
                        self._log_monitor_fire("utterance_incomplete",
                                               f"fragment:{_inc}", "incomplete_clause")
                    return None
                if s and len(s) > min_len:
                    return s
        except Exception:
            pass
        return None


    # ─── Phase 7: Multi-Strategy Reasoning ───


    # --- Issue 7: Hippocampal Scene Construction (A* causal chain search) ---
    # Neuroscience: Schacter & Addis (2007) - hippocampus supports mental time travel
    # by recombining past experience fragments to simulate novel causal sequences.
    # The DMN (hippocampal-PFC loop) enables counterfactual simulation.

    def _causal_chain_search(self, start_concept: str, end_concept: str, max_steps: int = 5) -> List[str]:
        """Hippocampal scene construction: find a causal path from A to B.
        Uses A* search over causal edges with semantic coherence heuristic."""
        start_ids = self._concept_keywords.get(start_concept.lower(), [])
        end_ids = self._concept_keywords.get(end_concept.lower(), [])
        if not start_ids or not end_ids:
            return []

        start_id = start_ids[0]
        end_id = end_ids[0]
        end_node = self.graph.get_node(end_id)
        if end_node is None or end_node.vector is None:
            return []

        from heapq import heappush, heappop
        open_set = [(0, start_id, [start_concept])]
        visited = {start_id: 0}

        while open_set:
            cost, current_id, path = heappop(open_set)
            if current_id == end_id:
                return path
            if len(path) >= max_steps:
                continue

            for neighbor_id, edge in self.graph.get_outgoing(current_id):
                if neighbor_id in visited and visited[neighbor_id] <= cost:
                    continue
                neighbor = self.graph.get_node(neighbor_id)
                if neighbor and neighbor.label:
                    if neighbor.vector is not None and end_node.vector is not None:
                        heuristic = 1.0 - float(np.dot(neighbor.vector, end_node.vector))
                    else:
                        heuristic = 1.0
                    edge_cost = 0.2 if edge.relation_type == 'causal' else 1.0
                    new_cost = cost + edge_cost
                    heappush(open_set, (new_cost + heuristic, neighbor_id, path + [neighbor.label]))
                    visited[neighbor_id] = new_cost
        return []

    def _causal_forward_simulate(self, start_concept: str, max_steps: int = 4,
                                 top_k: int = 3) -> List[str]:
        """DMN + hippocampus generative counterfactual simulator (open-ended).

        Revived from the dead-code ``_causal_chain_search`` (which required a
        pre-specified end node and so always bailed at ``if not end_ids``). The
        brain does not need a target outcome to simulate — given an intervention
        do(X) it forward-chains along causal edges to *discover* consequences
        (Schacter & Addis constructive episodic simulation; Gerstenberg 2024
        Counterfactual Simulation Model).

        Returns an ordered list of consequence concept labels reachable from
        ``start_concept`` via causal edges (cost 0.2 — cheap, so the walk
        branches widely), or [] if the start concept isn't in the graph or has
        no causal out-edges.
        """
        start_ids = self._concept_keywords.get((start_concept or "").lower(), [])
        if not start_ids:
            return []
        start_id = start_ids[0]
        start_label = self.graph.get_node(start_id).label if self.graph.get_node(start_id) else start_concept

        # B5 (constructive-simulation stability): simulate on a STABLE snapshot
        # of the causal subgraph, not the live graph. The background web-learner
        # mutates self.graph concurrently, so a live walk can drift between runs
        # ("share would lead to cambridge") — brains run simulation on a
        # consolidated model (post hippocampal replay), not the online plasticity
        # stream. Snapshot the causal adjacency reachable from start_id into a
        # frozen local dict ONCE, then walk on that. Nodes/labels are copied by
        # value (ints/strings) so the snapshot is immune to later mutation.
        _SNAP_BUDGET = 400  # bound the BFS so a huge component can't explode memory
        _snap_adj: Dict[int, List[Tuple[int, str]]] = {}
        _snap_label: Dict[int, str] = {start_id: start_label}
        _frontier = [start_id]
        _snapped = 0
        while _frontier and _snapped < _SNAP_BUDGET:
            _cur = _frontier.pop()
            if _cur in _snap_adj:
                continue
            _snap_adj[_cur] = []
            for _nid, _edge in self.graph.get_outgoing(_cur):
                if _edge.relation_type != "causal":
                    continue
                _nlabel = self.graph.get_node(_nid)
                if _nlabel and _nlabel.label:
                    _snap_label[_nid] = _nlabel.label
                    _snap_adj[_cur].append((_nid, _nlabel.label))
                    if _nid not in _snap_adj and _nid not in _frontier:
                        _frontier.append(_nid)
                _snapped += 1

        from heapq import heappush, heappop
        open_set = [(0.0, 0, [start_label])]
        visited = {start_id: 0.0}
        consequences: List[Tuple[float, List[str]]] = []

        while open_set:
            cost, depth, path = heappop(open_set)
            if depth >= max_steps:
                continue
            current_id = self._concept_keywords.get(path[-1].lower(), [None])[0]
            if current_id is None:
                if depth == 0:
                    current_id = start_id
                else:
                    continue
            for neighbor_id, _nlabel in _snap_adj.get(current_id, []):
                if neighbor_id in visited and visited[neighbor_id] <= cost + 0.2:
                    continue
                visited[neighbor_id] = cost + 0.2
                npath = path + [_nlabel]
                ncost = cost + 0.2
                heappush(open_set, (ncost, depth + 1, npath))
                consequences.append((ncost, npath))

        seen = set()
        out = []
        for _cost, path in sorted(consequences, key=lambda x: x[0]):
            tail = path[-1].lower()
            if tail in seen:
                continue
            seen.add(tail)
            out.append(" → ".join(path))
            if len(out) >= top_k:
                break
        return out

    def _evidence_precision(self, subject: str, relation: str = "is_a"):
        """How well is this claim sourced? None when unknown.

        The realizer's free energy measures how surprising the WORDS are, not
        how good the EVIDENCE is, so a fact the user asserted a second ago was
        hedged ("it seems to me that zorblat relates to a green bird") while a
        bare guess and a testimony came out with the same stance. Precision is a
        property of the source; this returns it.
        """
        s = (subject or "").strip().lower()
        if not s:
            return None
        try:
            lp = getattr(self, "_learned_props", None)
            if lp is not None and hasattr(lp, "_keys"):
                for (k_s, k_r, k_t) in list(getattr(lp, "_keys", ())):
                    if k_s == s and (relation is None or k_r == relation):
                        ev = lp.evidence_for(k_s, k_r, k_t) if hasattr(
                            lp, "evidence_for") else ""
                        if ev:
                            return 0.85   # a sentence backs it
                        return 0.6
        except Exception:
            pass
        try:
            if s in getattr(self, "_concept_sources", {}):
                return 0.6                # web-sourced
        except Exception:
            pass
        return None

    @staticmethod
    def _definition_as_sentence(subject: str, definition: str):
        """Render a stored definition as ONE well-formed sentence, or None.

        The store holds two shapes: a noun phrase ("a domesticated descendant of
        the wolf") and a full sentence that already carries its subject
        ("photosynthesis leads to plants"). Prefixing a copula to the second
        shape produced "photosynthesis is photosynthesis leads to plants" --the
        subject duplicated, with a clause sitting where a noun phrase belongs.

        Rules (deterministic, no content added):
          * definition already opens with the subject -> use it verbatim;
          * definition opens with a determiner -> "{subject} is {definition}";
          * otherwise it is not a nominal predicate -> None, and the caller must
            not fabricate a copula frame around it.
        """
        d = (definition or "").strip().rstrip(".")
        subj = (subject or "").strip()
        if not d or not subj:
            return None
        dl = d.lower()
        sl = subj.lower()
        if dl.startswith(sl) or dl.startswith(f"a {sl}") or dl.startswith(f"the {sl}"):
            return d[:1].upper() + d[1:] + "."
        first = d.split()[0].lower() if d.split() else ""
        if first in ("a", "an", "the"):
            # The definition may itself be a CLAUSE whose subject is the
            # hypernym ("A metasyntactic variable is a specific word ...").
            # Prefixing the copula then produced "quux is A metasyntactic
            # variable is a specific word ...". The clause's own subject IS the
            # predicate `is_a` asserts, so it is the noun phrase to use.
            _m = re.match(
                r"(?:(?P<det>a|an|the)\s+)?"
                r"(?P<np>[A-Za-z][\w\-']*(?:\s+[A-Za-z][\w\-']*){0,4})"
                r"\s+(?:is|are|was|were)\s+\S", d, re.I)
            if _m and not _m.group("np").lower().startswith(sl):
                return (f"{subj.capitalize()} is {_m.group('det').lower()} "
                        f"{_m.group('np')}.")
            return f"{subj.capitalize()} is {d}."
        return None

    def _graph_fallback_response(self, ctx: CognitiveResponseContext) -> Tuple[str, str]:
        """Graph-walk fallback when decoder / syntactic pipeline are not enough.

        No hardcoded templates. Every utterance is generated through the
        free-energy-driven SurfaceRealizer with Hebbian verb selection.
        The PFC discourse type and free energy modulate epistemic stance,
        hedging, and sentence structure dynamically.

        Neuroscience basis:
        - Brouwer Retrieval-Integration: the N400/P600 cycle generates
          each sentence through retrieval + integration, not templates
        - Friston Free Energy Principle: epistemic stance emerges from
          confidence (inverse free energy), not hardcoded frames
        - Hebbian VerbLexicon: verb phrases are composed from morphemic
          primitives, not retrieved from a phrase list
        - PFC Discourse Planning: discourse markers emerge from the
          intent type, not from random selection
        """
        subject = ctx.subject
        # Publish this subject's provenance for the turn so every DiscourseState
        # built downstream (composer, association sentences) inherits it.
        try:
            _prec = self._evidence_precision(subject)
            if hasattr(self, "surface_realizer"):
                self.surface_realizer.default_evidence_precision = _prec
            # The composed/collision paths build their OWN SurfaceRealizer (a
            # fresh SyntacticAssembly), so an instance attribute does not reach
            # them. Measured: with the precision set only on the instance the
            # answer stayed "it seems to me that ... relates to ...", and with
            # the class attribute it became "Zorblat is connected to ...".
            # The class default is therefore published for the turn and reset
            # by the engine at the end of it.
            from ravana.language.surface_realizer import SurfaceRealizer
            SurfaceRealizer.default_evidence_precision = _prec
        except Exception:
            pass
        assocs = ctx.associated_concepts

        if not subject:
            # Follow-up fallback: use last topic if available
            topic_list = getattr(self, '_topic_list', None)
            if topic_list:
                last_topic = topic_list[-1]
                ctx.subject = last_topic
                subject = last_topic
            else:
                # Issue 2: DMN Gist Generation (PCC/Precuneus analog)
                try:
                    gist = self._generate_dmn_gist(ctx)
                    if gist:
                        return (gist, 'dmn_gist')
                    s = self._try_surface_realize('i', 'feel', 'semantic', 'reflect', free_energy=0.6)
                    if s:
                        return (s, 'dmn_self')
                except Exception:
                    pass
                return ('...', 'associative')
        subj_lower = subject.lower()

        # --- Priority 1: Definitional knowledge with SurfaceRealizer ---
        with self._vocab_lock:
            _has_local_defn = subj_lower in self._definitions
        if _has_local_defn:
            defn = self._definitions[subj_lower]
            try:
                # Route through surface realizer for the definition sentence
                if hasattr(self, 'syntactic_assembly') and hasattr(self, 'surface_realizer'):
                    # DEFINITION, so the relation is is_a (a `copula` frame),
                    # not `semantic`. Bound as semantic, a stored definition was
                    # realized as a vague association -- measured: "zorblat
                    # connects with a green bird" for a row the store holds as
                    # is_a. A speaker describing what something IS uses the
                    # copula; "relates to" is what you say when you only know
                    # that two things are connected.
                    frame = self.syntactic_assembly.bind_to_sentence(
                        subject=subject,
                        relation="is_a",
                        target=defn,
                        pos_map=getattr(self, '_concept_pos', {}),
                    )
                    disc_ctx = DiscourseState(
                        sentence_index=0,
                        discourse_type="explain",
                        total_sentences=min(3, 1 + len(assocs)),
                        free_energy=0.2,
                        evidence_precision=self._evidence_precision(subj_lower),
                    )
                    sentence = self.surface_realizer.realize(
                        frame=frame,
                        discourse_context=disc_ctx,
                        dopamine_tone=getattr(self, '_dopamine_tone', 0.5),
                        cerebellar_ngram=getattr(self, 'cerebellar_ngram', None),
                    )
                # Composition first: the composer builds from propositions, while
                # this branch otherwise realises the stored SENTENCE. Measured
                # symptom: consult_internal printed COMPOSED, then the reply was
                # the raw definition with a hedge and a stale source tag.
                _composed_cw = None
                try:
                    _composed_cw = self._composed_answer(subject, "")
                except Exception:
                    _composed_cw = None
                if _composed_cw:
                    response = _composed_cw
                elif sentence and len(sentence) > 10 and (not subj_lower or subj_lower in sentence.lower()):
                    response = sentence
                else:
                    response = (self._definition_as_sentence(subject, defn)
                                or sentence or "")

                # Add association sentences via surface realizer
                seen_assoc = {subj_lower}
                for label, score in assocs[:2]:
                    if label and label.lower() not in seen_assoc and label.lower() not in self._GRAMMATICAL_CONCEPTS:
                        try:
                            if hasattr(self, 'syntactic_assembly') and hasattr(self, 'surface_realizer'):
                                frame2 = self.syntactic_assembly.bind_to_sentence(
                                    subject=subject,
                                    relation="semantic",
                                    target=label,
                                    pos_map=getattr(self, '_concept_pos', {}),
                                )
                                disc_ctx2 = DiscourseState(
                                    sentence_index=1,
                                    discourse_type="elaborate",
                                    total_sentences=3,
                                    free_energy=0.3,
                                )
                                s2 = self.surface_realizer.realize(
                                    frame=frame2,
                                    discourse_context=disc_ctx2,
                                    dopamine_tone=getattr(self, '_dopamine_tone', 0.5),
                                    cerebellar_ngram=getattr(self, 'cerebellar_ngram', None),
                                    discourse_marker="also",
                                )
                                if s2 and len(s2) > 5:
                                    response += " " + s2
                                    seen_assoc.add(label.lower())
                        except Exception:
                            pass
                return (response, "definition_with_assoc")
            except Exception:
                # Generative fallback via SurfaceRealizer
                s = self._try_surface_realize(
                    subject=subject, target=defn[:60],
                    discourse_type="explain", free_energy=0.25, min_len=10)
                if s:
                    return (s, "definition_with_assoc")
                _fallback_sentence = self._definition_as_sentence(subject, defn)
                if _fallback_sentence:
                    return (_fallback_sentence, "definition_with_assoc")
                return (sentence or "", "definition_with_assoc")

        # --- Priority 2: Known concept without definition ---
        if not assocs:
            if subj_lower in self._concept_keywords or subj_lower in self._concept_labels:
                # Generate via SurfaceRealizer
                s = self._try_surface_realize(
                    subject=subject, target=subject,
                    discourse_type="acknowledge", free_energy=0.4, min_len=8)
                if s:
                    return (s, "associative")
                return (f"i know about {subject}.", "associative")
            
            # For truly unknown concepts, generate based on the question type
            q_lower = ctx.raw_input.lower()
            # Generative response for unknown concepts via SurfaceRealizer
            disc_type = "explore" if ("why" in q_lower or q_lower.strip().endswith('?')) else "reflect"
            s = self._try_surface_realize(
                subject=subject, target=subject,
                discourse_type=disc_type, free_energy=0.6, min_len=8)
            if s:
                return (s, "conversational_fallback")
            if "why" in q_lower or q_lower.strip().endswith('?'):
                return (f"that is an interesting question.", "conversational_fallback")
            else:
                return (f"i am still learning about that.", "conversational_fallback")

        # --- Priority 3: Associative response via SurfaceRealizer ---
        try:
            if hasattr(self, 'syntactic_assembly') and hasattr(self, 'surface_realizer'):
                seen: Set[str] = {subject.lower()}
                
                # Filter out function words from associations (they leak through spreading activation
                # because graph edges like "why"→"because" exist. The chain walker filters them via
                # _GRAMMATICAL_CONCEPTS, but _graph_fallback_response iterates associations directly.)
                filtered_assocs = []
                for l, s in assocs:
                    ll = l.lower()
                    if ll in self._GRAMMATICAL_CONCEPTS:
                        continue
                    # Skip anything that isn't a noun (verbs, adjs, conj, prep, det, pron, adv)
                    pos = getattr(self, '_concept_pos', {}).get(ll, 'noun')
                    if pos != 'noun':
                        continue
                    filtered_assocs.append((l, s))
                # If all assocs were filtered out (e.g. only function words remain), skip to last-resort
                if not filtered_assocs:
                    raise StopIteration("all assocs were function words")

                # NoGo gate: if associations are too weak (GloVe noise, not real knowledge),
                # don't generate meaningless "it traces back to X" output.
                # The brain's BG NoGo pathway inhibits prepotent responding when evidence is weak.
                max_score = max(s for _, s in filtered_assocs)
                if max_score < 0.15:
                    if subj_lower in self._concept_keywords:
                        return (f"i know a little about {subject}, but not enough to explain it well.", "associative")
                    return (f"i don't have enough knowledge about {subject} to give a meaningful answer.", "conversational_fallback")
                
                # Build discourse context
                num_sentences = min(3, len(filtered_assocs))
                disc_ctx = DiscourseState(
                    sentence_index=0,
                    discourse_type="explain",
                    total_sentences=num_sentences,
                    free_energy=self._free_energy if hasattr(self, '_free_energy') else 0.3,
                )
                # Provenance (item E): converging independent sources = the other
                # filtered associations that also link this subject to something.
                _converging = max(0, len(filtered_assocs) - 1)
                
                utterances = []
                for i, (label, score) in enumerate(filtered_assocs[:3]):
                    if label.lower() in seen:
                        continue
                    seen.add(label.lower())
                    
                    # Determine relation from graph edge
                    nid_subj = self._concept_keywords.get(subj_lower, [None])[0]
                    nid_label = self._concept_keywords.get(label.lower(), [None])[0]
                    relation = "semantic"
                    edge = None
                    if nid_subj is not None and nid_label is not None:
                        edge = self.graph.get_edge(nid_subj, nid_label)
                        if edge is None:
                            edge = self.graph.get_edge(nid_label, nid_subj)
                        if edge is not None:
                            relation = edge.relation_type or "semantic"
                    
                    # Build syntactic frame
                    frame = self.syntactic_assembly.bind_to_sentence(
                        subject=subject,
                        relation=relation,
                        target=label,
                        pos_map=getattr(self, '_concept_pos', {}),
                    )
                    
                    # Set discourse context for this sentence
                    disc_ctx.sentence_index = i
                    disc_ctx.previous_subject = (frame.subject_concept if getattr(frame, 'subject_concept', None) else (utterances[-1].split()[0] if utterances else None))
                    disc_ctx.previous_object = getattr(frame, 'object_concept', None) or None
                    disc_ctx.previous_verb = getattr(frame, 'verb_concept', None) or getattr(frame, 'verb_phrase', None) or None
                    if i == 0:
                        discourse_marker = ""
                    elif relation == "contrastive":
                        discourse_marker = ""
                    else:
                        discourse_marker = ""
                    
                    # Realize through free-energy-driven surface realizer
                    sentence = self.surface_realizer.realize(
                        frame=frame,
                        discourse_context=disc_ctx,
                        dopamine_tone=getattr(self, '_dopamine_tone', 0.5),
                        cerebellar_ngram=getattr(self, 'cerebellar_ngram', None),
                        discourse_marker=discourse_marker,
                    )
                    
                    if sentence and len(sentence) > 5:
                        # Provenance-favoring (item E, TGComplete): a single bare
                        # edge is stated as fact only with verifiable provenance or
                        # >=2 converging sources. Verifiable web facts get a
                        # citation cue ("(per source)"); unprovenanced edges get a
                        # hedge cue so they never read as established fact.
                        if is_verifiable(edge) and not sentence.rstrip().endswith(")"):
                            sentence = sentence.rstrip(". ") + " (per source)."
                        elif not admit_as_fact(edge, converging=_converging) \
                                and not sentence.rstrip().endswith(")"):
                            cue = surface_cue(edge, converging=_converging)
                            if cue:
                                sentence = sentence.rstrip(". ") + f" — {cue}."
                        utterances.append(sentence)
                        from ravana.language.verb_lexicon import VerbLexicon
                        VerbLexicon.reinforce(relation, frame.verb_phrase, success=1.0)
                    
                    if len(utterances) >= num_sentences:
                        break
                
                if utterances:
                    response = " ".join(utterances)
                    return (response, "graph_fallback")
        except Exception:
            pass
        
        # Last-resort: bare minimum if everything fails
        # Filter function words even in last-resort path
        filtered_assocs_lr = [
            (l, s) for l, s in (assocs or [])
            if l.lower() not in self._GRAMMATICAL_CONCEPTS
        ]
        if filtered_assocs_lr:
            # Find the first non-function-word association for a SurfaceRealizer call
            try:
                if hasattr(self, 'syntactic_assembly') and hasattr(self, 'surface_realizer'):
                    _lr_label = filtered_assocs_lr[0][0]
                    _lr_nid_s = self._concept_keywords.get(subj_lower, [None])[0]
                    _lr_nid_l = self._concept_keywords.get(_lr_label.lower(), [None])[0]
                    _lr_edge = None
                    if _lr_nid_s is not None and _lr_nid_l is not None:
                        _lr_edge = self.graph.get_edge(_lr_nid_s, _lr_nid_l)
                        if _lr_edge is None:
                            _lr_edge = self.graph.get_edge(_lr_nid_l, _lr_nid_s)
                    frame = self.syntactic_assembly.bind_to_sentence(
                        subject=subject,
                        relation="semantic",
                        target=_lr_label,
                        pos_map=getattr(self, '_concept_pos', {}),
                    )
                    disc_ctx = DiscourseState(
                        sentence_index=0,
                        discourse_type="explain",
                        total_sentences=1,
                        free_energy=0.4,
                    )
                    s = self.surface_realizer.realize(
                        frame=frame,
                        discourse_context=disc_ctx,
                        dopamine_tone=getattr(self, '_dopamine_tone', 0.5),
                        cerebellar_ngram=getattr(self, 'cerebellar_ngram', None),
                    )
                    if s and len(s) > 5:
                        # Provenance-favoring (item E) on the last-resort path too.
                        if is_verifiable(_lr_edge) and not s.rstrip().endswith(")"):
                            s = s.rstrip(". ") + " (per source)."
                        elif not admit_as_fact(_lr_edge, converging=0) \
                                and not s.rstrip().endswith(")"):
                            _cue = surface_cue(_lr_edge, converging=0)
                            if _cue:
                                s = s.rstrip(". ") + f" — {_cue}."
                        return (s, "associative")
            except Exception:
                pass
        # If even filtered assocs fail, return minimal response without function words
        if assocs:
            first_content = filtered_assocs_lr[0][0].lower() if filtered_assocs_lr else subject.lower()
            s = self._try_surface_realize(
                subject=subject, target=first_content,
                discourse_type="connect", free_energy=0.35, min_len=8)
            if s:
                # Provenance-favoring (item E) on the minimal fallback too.
                if is_verifiable(edge) and not s.rstrip().endswith(")"):
                    s = s.rstrip(". ") + " (per source)."
                elif not admit_as_fact(edge, converging=0) and not s.rstrip().endswith(")"):
                    _cue = surface_cue(edge, converging=0)
                    if _cue:
                        s = s.rstrip(". ") + f" — {_cue}."
                return (s, "associative")
            return (f"i see. {subject.lower()} and {first_content} are linked.", "associative")
        s = self._try_surface_realize(
            subject=subject, target=subject,
            discourse_type="reflect", free_energy=0.5, min_len=8)
        if s:
            return (s, "associative")
        return (f"i see. {subject.lower()} is something i am still exploring.", "associative")


    # ─── Phase 3: Correction Edge Weakening (Hippocampal Reconsolidation analog) ───

    def _weaken_edges_for_correction(self, subject: str, weaken_factor: float = 0.5):
        """Weaken graph edges associated with an incorrect response.

        Called by _weaken_edges_for_response in engine.py.
        This is the chain_walker-level implementation that identifies and weakens
        the specific edges that were traversed during the incorrect response.

        Hippocampal reconsolidation: retrieve the memory trace, destabilize (weaken),
        prepare for reconsolidation with corrected information.

        Args:
            subject: The concept label that was the subject of the incorrect response
            weaken_factor: How much to weaken edges (0.0 = no weakening, 1.0 = complete)
        """
        subj_lower = subject.lower()
        subj_ids = self._concept_keywords.get(subj_lower, [])
        if not subj_ids:
            return 0

        weakened = 0
        for nid in subj_ids:
            # Weaken outgoing edges from the subject
            for tgt_nid, edge in list(self.graph.get_outgoing(nid)):
                edge.weight *= (1.0 - weaken_factor * 0.5)
                weakened += 1
            # Weaken incoming edges to the subject
            for src_nid, edge in list(self.graph.get_incoming(nid)):
                edge.weight *= (1.0 - weaken_factor * 0.5)
                weakened += 1

        # Also weaken recent chain hop edges that were traversed
        if hasattr(self, '_last_chain_hops') and self._last_chain_hops:
            for hops_list in self._last_chain_hops:
                for from_label, to_label in hops_list:
                    from_nids = self._concept_keywords.get(from_label.lower(), [])
                    to_nids = self._concept_keywords.get(to_label.lower(), [])
                    if from_nids and to_nids:
                        edge = self.graph.get_edge(from_nids[0], to_nids[0])
                        if edge:
                            edge.weight *= (1.0 - weaken_factor * 0.3)
                            weakened += 1

        return weakened

    def _mark_edges_as_incorrect(self, subject: str, hops_list: List[Tuple[str, str]]):
        """Mark edges used in an incorrect response for future pruning.

        Tags edges with a 'correction_mark' attribute so sleep consolidation
        can identify and prune them.

        Args:
            subject: The concept that was the subject
            hops_list: The chain hops that generated the response
        """
        marked = 0
        subj_lower = subject.lower()
        subj_ids = self._concept_keywords.get(subj_lower, [])

        # Mark subject's edges
        for nid in subj_ids:
            for tgt_nid, edge in list(self.graph.get_outgoing(nid)):
                edge.correction_mark = getattr(edge, 'correction_mark', 0) + 1
                marked += 1

        # Mark traversed edges
        for from_label, to_label in hops_list:
            from_nids = self._concept_keywords.get(from_label.lower(), [])
            to_nids = self._concept_keywords.get(to_label.lower(), [])
            if from_nids and to_nids:
                edge = self.graph.get_edge(from_nids[0], to_nids[0])
                if edge:
                    edge.correction_mark = getattr(edge, 'correction_mark', 0) + 1
                    marked += 1

        return marked


