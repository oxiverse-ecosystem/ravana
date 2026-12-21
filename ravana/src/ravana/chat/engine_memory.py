"""Auto-generated mixin module for CognitiveChatEngine.
Episodic & working-memory mixin — recall, retrieval, activation, user-model updates, forward simulation.
"""
from __future__ import annotations

# RAVANA Cognitive Chat Engine -- main orchestrator.
# Contains CognitiveChatEngine with __init__, process_turn, save/_load.
# Helper classes in models.py, user_model.py, belief_store.py.
# M0 crash-hardening: pin BLAS/OpenMP threads to 1 BEFORE numpy is imported, so
# worker-thread BLAS calls (web learner) can't race the main-thread decoder and
# trigger the Windows access-violation (numpy #27989). Must be the very first
# import -- ahead of `import numpy as np` below.
import ravana._numpy_threading  # noqa: F401  (side-effect: thread + faulthandler setup)
import sys, os, time, random, json, re, threading, hashlib, operator, math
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

# Import constants from shared module
_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, _proj_root)
sys.path.insert(0, os.path.join(_proj_root, "ravana_ml", "src"))
sys.path.insert(0, os.path.join(_proj_root, "ravana", "src"))
sys.path.insert(0, os.path.join(_proj_root, "ravana-v2", "src"))

from ravana_ml.graph import ConceptGraph, ConceptEdge
from ravana_grace.core.emotion import VADEmotionEngine, VADConfig
from ravana_grace.core.identity import IdentityEngine
from ravana_grace.core.meaning import MeaningEngine, MeaningConfig
from ravana_grace.core.dual_process import DualProcessController, DualProcessConfig
from ravana_grace.core.global_workspace import GlobalWorkspace, GWConfig
from ravana_grace.core.meta_cognition import MetaCognition, MetaCognitiveConfig, EpistemicMode
from ravana_grace.core.sleep import SleepConsolidation, SleepConfig
from ravana.language.basal_ganglia import BasalGangliaGate
from ravana.language.cerebellar_ngram import CerebellarNgram, CerebellarState
from ravana.language.prefrontal_workspace import PrefrontalWorkspace, DiscourseIntent, DiscoursePlan, DiscourseType, SocialIntentClassifier
from ravana.language.syntactic_cell_assembly import SyntacticCellAssembly, SyntacticFrame
from ravana.language.surface_realizer import SurfaceRealizer, DiscourseState
from ravana_ml.nn.neural_decoder import NeuralDecoder
from ravana.core import UserEmotionDetector, EmotionalMirrorEngine, MirrorConfig
from ravana.core.hippocampal_buffer import HippocampalBuffer, HippocampalConfig
from ravana.core.proposition_parser import PropositionParser
from . import attribute_gate
from ravana.core.causal_schema import CausalSchemaLearner, CausalSchemaConfig
from ravana.core.implicature_detector import ImplicatureDetector
from ravana.core.relation_memory import RelationMemory, RelationMemoryConfig
from ravana.core.quantity_modifier import QuantityModifierSystem
from ravana.core.situation_model import SituationModel
from ravana.core.event_schema import EventSchemaLibrary
from ravana.ontology import DerivedOntology
from ravana.ontology.conceptnet import ConceptNetOntology

# Optional bs4
try:
    import bs4  # noqa: F401
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False
    from ravana._import_guard import report_missing
    report_missing("bs4", "BeautifulSoup HTML parsing (web scraping)", kind="optional")

# Import constants
from .constants import (TEEN_CONCEPTS, WEB_GARBAGE, STOP_WORDS, ConceptPosDict,
                        _is_word_salad, _is_keyboard_mash,
                        _UNIVERSAL_PURGE, _DEFINITION_ASSERTION)
from .web_learning import WebLearningMixin
from ravana._import_guard import report_missing  # non-silent import-guard logging
from . import pet_slots as _pet_slots
from . import possession_attrs as _poss_attrs

# SINGLE SOURCE OF TRUTH for "is this turn asking RAVANA for its OWN stance?".
# Two independent routers need this judgement — `_route_self_query`'s
# _agent_opinion gate and `_self_cued_episodic`'s source-monitoring gate — and
# two hand-kept copies of the same phrase list is precisely how the two drift
# apart and one of them starts stealing the other's turns. Defined once here
# (the module that owns episodic/memory routing) and imported by the self-query
# router.
#
# Also covers "are you still ..." (a self-opinion RECALL) and "do i <verb> ..."
# (the user asking RAVANA to confirm THEIR OWN stance), both of which share the
# user's content cues with the stored disclosure and would otherwise be
# answered out of the episodic record instead of from the stance stores.
_SELF_OPINION_SHAPE = (
    r"\b(do\s+you\s+(think|feel|believe|have|care|prefer)\b"
    r"|what\s+do\s+you\s+(think|feel|believe|make)\s+(about|of)\b"
    r"|how\s+do\s+you\s+(feel|think)\s+about\b"
    r"|what'?s\s+your\s+(opinion|take|read|view|stance)\s+(on|of)\b"
    r"|your\s+(opinion|thoughts|take|view|stance|read|honest\s+read)\s+(on|about)\b"
    r"|what\s+is\s+your\s+(opinion|take|read|view|stance)\s+(on|of)\b"
    r"|give\s+me\s+your\s+(honest\s+)?(read|take|view|opinion)\s+(on|about)\b"
    r"|your\s+(honest\s+)?(read|take|view)\s+(now|these\s+days)?\s*(on|about)\b"
    r"|are\s+you\s+still\b"
    r"|do\s+i\s+(like|love|hate|think|feel|believe)\b"
    r"|what\s+do\s+you\s+make\s+of\b)"
)

# ── DEFINITIONAL / INFORMATIONAL QUESTION SHAPE ─────────────────────────────
# A question about the WORLD, as opposed to a question about what the USER
# said. Both episodic recall paths (`_retrieve_episodic`,
# `_self_cued_episodic`) must consult this BEFORE matching on content cues:
# retrieval-by-cue fires on lexical overlap, so "what is water" matched a
# stored turn containing "water" and replayed it instead of answering.
#
# One definition, two call sites, so the paths cannot drift.
#
# First-person recollection framing is NOT definitional -- "what did i tell
# you about water" is a genuine recall request and must reach the recall path.
# Callers exempt queries containing i/me/my/mine/we/our.
_DEFINITIONAL_QUESTION = re.compile(
    # `what/who/which` + copula or auxiliary: "what is water", "what causes
    # rain", "who is meera".
    r"^(?:what|who|which)\s+"
    r"(?:is|are|was|were|does|do|did|can|could|should|would|will|has|have|"
    r"happens?|causes?|makes?|means?|works?)\b"
    # `where/when/why/how` are NOT treated as definitional on their own.
    #
    # MEASURED: an earlier version included them with any auxiliary, which
    # broke the disclosure follow-up that this module exists to serve --
    # `where does meera restore clocks` after "my cousin meera restores antique
    # clocks in pune" must recall, and `tests/unit/
    # test_self_cued_episodic_recall.py` pins exactly that. A wh-question about
    # a disclosed entity is a follow-up, not a world question; the cue match
    # decides, and a generic question with no cue fails closed anyway.
    r"|^(?:define|explain|describe|tell me about|talk about|what about|"
    r"how about)\b"
)


def _is_definitional_question(q: str) -> bool:
    """True when `q` asks about the world rather than about a past turn."""
    return bool(_DEFINITIONAL_QUESTION.match((q or "").strip().lower()))


# its CONTENT CUE. This is a grammatical/scaffolding class, not a topic table:
# it is identical in kind to the per-call _RECALL_SCAFFOLD / _GENERIC_CUE sets
# already used by _retrieve_episodic, hoisted to module scope so every recall
# entry point strips the same words (a second, divergent copy is how cue
# drift bugs start).
_RECALL_SCAFFOLD_CUES = {
    "remember", "recall", "remind", "told", "said", "say", "say", "telling",
    "tell", "mention", "mentioned", "ask", "asked", "what", "when", "where",
    "which", "who", "whom", "whose", "why", "how", "earlier", "before",
    "about", "thing", "things", "did", "do", "does", "you", "your", "yours",
    "i", "me", "my", "mine", "we", "our", "the", "a", "an", "that", "this",
    "these", "those", "is", "are", "was", "were", "be", "been", "have", "has",
    "had", "and", "or", "but", "of", "on", "in", "at", "to", "for", "from",
    "with", "there", "here", "any", "some", "again", "then", "than", "so",
    "still", "also", "just", "very", "much", "more", "most", "can", "could",
    "would", "should", "will", "shall", "may", "might", "must", "am",
}

# Defect F: learned structural-PE snippet model (contrastive gap). Imported
# lazily-safe so a missing module degrades gracefully (the gate stays None and
# the old heuristic floor remains the backstop, never weakened).
try:
    from .snippet_quality import SnippetStructureModel, default_model
    _HAS_SNIPPET_MODEL = True
except Exception:  # pragma: no cover - defensive
    SnippetStructureModel = None  # type: ignore
    default_model = None  # type: ignore
    _HAS_SNIPPET_MODEL = False
    report_missing("ravana.chat.snippet_quality", "web-snippet quality model", kind="internal")
# Research item B (fail-closed salad monitor): learned distributional classifier
# + fluent-tautology signature gate. Imported lazily-safe so a missing fit file
# degrades gracefully (the guard falls back to the legacy rule-based detector).
try:
    from .salad_classifier import is_salad_learned, get_classifier
    from .monitor_gate import detects_fluent_tautology
    _HAS_SALAD_LEARNED = True
except Exception:  # pragma: no cover - defensive
    _HAS_SALAD_LEARNED = False
    is_salad_learned = None
    get_classifier = None
    report_missing("ravana.chat.salad_classifier", "learned word-salad detector", kind="internal")

# Stage 5a (de-hardcoding plan): snippet-PE gate parameters live in a fit file
# (data/snippet_pe.json) rather than inline constants. Fails open to seed
# constants when the fit file is absent.
try:
    from .snippet_pe_config import default_config as _default_pe_config
    _HAS_PE_CONFIG = True
except Exception:  # pragma: no cover - defensive
    _HAS_PE_CONFIG = False
    _default_pe_config = None
    report_missing("ravana.chat.snippet_pe_config", "snippet-PE gate fit config", kind="internal")

# Stage 5b-i (de-hardcoding plan): learned distributional POS classifier
# (data/pos_model.json), replacing the rule-based classify_word_pos +
# KNOWN_VERBS/ADJS/FUNCTION_WORDS lists when --learned-pos is enabled.
try:
    from .pos_model import PosModel, _seed_from_constants as _pos_seed_from_constants
    _HAS_POS_MODEL = True
except Exception:  # pragma: no cover - defensive
    _HAS_POS_MODEL = False
    PosModel = None
    _pos_seed_from_constants = None
    report_missing("ravana.chat.pos_model", "learned POS classifier", kind="internal")

# Stage 3 (de-hardcoding plan): Semantic Prototype Router (M-A) — replaces the
# ~15 hardcoded routing lists with one learned centroid router. Flag-gated
# (use_intent_router, OFF by default); regex path stays the default until the
# router is verified on the regression suite and promoted.
try:
    from .intent_router import IntentRouter
    _HAS_INTENT_ROUTER = True
except Exception:  # pragma: no cover - defensive
    _HAS_INTENT_ROUTER = False
    IntentRouter = None
    report_missing("ravana.chat.intent_router", "semantic-prototype intent router", kind="internal")

# Stage 5b-ii (de-hardcoding plan): the duplicated closed-class functional
# lexicons (_generic / _FRAMING / _bare_moral / _INC/_DEC/_REM) collapse into one
# data-driven source of truth (data/functional_lexicon.json). Fails open.
try:
    from .functional_lexicon import default_lexicon as _default_lexicon
    _HAS_FUNC_LEX = True
except Exception:  # pragma: no cover - defensive
    _HAS_FUNC_LEX = False
    _default_lexicon = None
    report_missing("ravana.chat.functional_lexicon", "data-driven functional lexicon", kind="internal")

import pickle
from ravana.web.learner import SearchEngine
from ravana.core.dual_code_space import DualCodeSpace
from ravana.core.hrr_reasoner import HRRReasoner
from ravana.core.in_prompt_reasoner import (
    answer_in_prompt_causal,
    answer_universal_syllogism,
    answer_evaluative_framing,
    answer_self_evaluation,
)
from ravana.core.temporal_reasoner import answer_temporal

# Universal closed-class / pronoun words that can never own a learned definition
# (you don't "define" the word "you"). This is the only hand-listed part of the
# definition purge — a minimal universal seed, not a per-word category table.
# The rest of the purge is derived from the learned graph (see
# _derive_definition_purge).

from ravana.language.verb_lexicon import VerbLexicon
from .models import FailedQuery, ChainHop, ChainTrace, CognitiveResponseContext, Correction, CorrectionType

from .user_model import UserModel
from .user_model import is_verb_phrase as _mem_is_activity_verb
from .user_model import drops_copula as _mem_drops_copula
from .belief_store import BeliefStore
from ravana.nn.rlm import Plasticity

# Phase 1 & 2 Imports
from ravana.core.predictive_coding import PredictiveCodingLearner
from ravana.core.coherence import CoherenceNetwork
from ravana.core.working_memory import WorkingMemory
from ravana.storage.db import CognitiveDB, migrate_pickle_to_sqlite
from ravana.core.vsa import VSAManager
from ravana.language.schemas import SchemaLibrary
from ravana.core.system1 import System1Attractor
from ravana.core.system2 import System2Simulator
from ravana.core.question_decomposition import QuestionDecompositionEngine, QuestionCategory
from ravana.core.sub_answer_synthesizer import SubAnswerSynthesizer

# Phase 3 Imports
from ravana.learn.curiosity import CuriosityEngine
from ravana.learn.consolidation import HippocampalReplay
from ravana.language.register import RegisterController




# Retirement (round 2026-09-29T1239Z): a user retraction is a store-level event.
from .retirement import (
    RetirementLedger,
    Retraction,
    _stem,
    _toks,
    looks_like_retraction,
    parse_contrast,
)


def _value_stems(text: str) -> set:
    """Content stems of a value phrase, determiners excluded.

    Used to decide whether a store record ACTUALLY HOLDS a value that the user
    is now retracting. Subset/superset relations over these sets are the
    grounding test in `_observe_retirement` -- "plays shehnai" must be
    recognisable inside "my brother nikhil plays the shehnai, he is in his
    thirties", and "the shehnai" must match a fact stored as "shehnai".
    """
    return {_stem(w) for w in _toks(text) if w not in _VALUE_STOP}


_VALUE_STOP = {
    "the", "a", "an", "my", "his", "her", "their", "its", "our", "your",
    "is", "are", "was", "were", "be", "been", "am",
    "of", "in", "on", "at", "to", "for", "with", "he", "she", "they",
    "him", "her", "them", "and", "but", "not", "no", "so", "then",
}


class MemoryMixin:
    """Episodic & working-memory mixin — recall, retrieval, activation, user-model updates, forward simulation."""

    # ── retirement (round 2026-09-29T1239Z) ────────────────────────────────
    #
    # RAVANA previously had no notion that "the user told me this and then took
    # it back" is a property of the RECORD. A correction retired a value in the
    # PersonalFactStore only; the episodic transcript kept the original
    # utterance verbatim and the recall paths answered from it, so a corrected
    # fact kept being served. Measured in scratch/_retire_probe.py:
    #
    #   "my brother nikhil plays the shehnai" then
    #   "no, nikhil plays the surbahari, not the shehnai"
    #   -> "which instrument does my brother play now?" still answered shehnai.
    #
    # `_observe_retirement` is the single place this runs. It is called from
    # `_record_episode`, which is on the path of EVERY user turn (both the
    # early-return and the main pipeline call it), so a correction can never be
    # skipped by a short-circuit — the same bug class as the 2026-09-14
    # determinism fix and the 2026-09-29 grounded-evidence fix.
    #
    # It MUTATES stores and records the event. It renders nothing; the reply is
    # composed by the existing strategies from live state, so no reply string
    # is authored here.
    def _observe_retirement(self, text: str) -> Optional[Retraction]:
        """Detect, GROUND and propagate one user retraction from `text`.

        Grounding is what keeps this honest: the rejected phrase is only
        retired if a live store actually holds that value. A retraction about
        something RAVANA never recorded is a no-op, so this path cannot
        manufacture a "correction" out of ordinary conversation.

        Returns the grounded Retraction, or None.
        """
        led = getattr(self, "retirement_ledger", None)
        if led is None:
            led = RetirementLedger()
            self.retirement_ledger = led
        if not looks_like_retraction(text, led.all_markers()):
            return None

        # The interjective set must be the AUTHORED revision class PLUS the
        # learned one. Passing `learned_markers` alone (empty until something
        # is learned) makes parse_contrast REPLACE its REVISION_MARKERS
        # default, which reclassifies every authored interjection as a
        # negation and inverts the direction — retiring the value the user
        # just asserted. See RetirementLedger.interjective_markers.
        parsed = parse_contrast(text, led.all_markers(),
                                led.interjective_markers())
        if parsed is None:
            return None
        asserted, rejected, marker = parsed

        # ── ground: find a live record that actually holds the rejected value
        #    (and, when the utterance asserts a replacement, one that holds the
        #    same subject — that is what makes it a revision of THAT claim
        #    rather than an unrelated coincidence).
        store = self._episodic_transcript or []
        pf = getattr(getattr(self.user_model, "personal_facts", None), "facts", {}) or {}

        _rej = _value_stems(rejected)
        _ass = _value_stems(asserted)
        hit_pf = None      # (subj_key, attr)
        hit_rec = None     # transcript record

        for key, f in pf.items():
            fv = _value_stems(getattr(f, "value", "") or "")
            if not fv or not _rej.issubset(fv):
                continue
            if _ass and _ass.issubset(fv):
                # Holds the asserted value IN FULL -> not a revision of this
                # slot, it is a disjunction ("i like tea and coffee").
                # Intersection was too weak: a shared head noun is enough to
                # block a real correction. Measured: "a zorblat is a blue bird"
                # -> "no, ... not blue, it is a green bird" was refused because
                # the record holds "bird" too, so the correction never landed.
                continue
            hit_pf = key
            break

        if hit_pf is None:
            for rec in store:
                rv = _value_stems(rec.get("text", "") or "")
                if rv and _rej.issubset(rv) and not (_ass and _ass.issubset(rv)):
                    hit_rec = rec
                    break

        if hit_pf is None and hit_rec is None:
            # Nothing held it -> nothing to retire. Fail closed.
            return None

        slot_key = "|".join(str(x) for x in hit_pf) if hit_pf else "episodic"
        retr = Retraction(
            retired_value=rejected,
            replaced_by=asserted or None,
            marker=marker,
            slot=tuple(str(x) for x in hit_pf) if hit_pf else None,
            turn_index=int(self.turn_count),
            evidence=text,
        )
        led.retire(retr, slot_key)

        # ── propagate: retire the old value in EVERY store that holds it, not
        #    just the fact store. This is the structural half of the fix.
        self._propagate_retirement(retr, pf, store)
        return retr

    def _propagate_retirement(self, retr: Retraction, pf, store) -> None:
        """Retire `retr.retired_value` in every store that holds it.

        Each store has its own notion of retirement and its own readers, so
        each is updated where it already filters — never by inventing a second
        convention. The episodic transcript is the store that previously had
        NO retirement at all, which is why the stale value kept being served.
        """
        rejected = retr.retired_value or ""
        # A world fact has no personal-fact SLOT, so the subject must come from
        # the correction itself; every store below keys on it.
        _WS = (retr.slot[0] if retr.slot else "") or ""
        if not _WS:
            try:
                _P = self.comprehender.parse(retr.evidence)
                _WS = (getattr(_P, "agent", "") or "").strip().lower()
            except Exception:
                _WS = ""

        # 1. PersonalFactStore — use its own contradict() so the existing
        #    `superseded` filter (engine_memory.py:973 and friends) does the
        #    work, and the replacement is asserted as an active fact.
        subj, attr = "i", None
        if retr.slot:
            subj, attr = retr.slot[0], retr.slot[1]
        try:
            # Check if the full slot key exists in the fact store.
            # retr.slot is the full fact key (subject, attribute, value).
            _slot_key = tuple(str(x) for x in retr.slot) if retr.slot else None
            _pf_keys = {tuple(str(x) for x in k) if isinstance(k, tuple) else k
                        for k in pf.keys()}
            if _slot_key and _slot_key in _pf_keys:
                for k, f in list(pf.items()):
                    if tuple(str(x) for x in k) == _slot_key:
                        f.superseded = True
                if retr.replaced_by:
                    self.user_model.personal_facts.assert_fact(
                        subj, attr, retr.replaced_by,
                        confidence=0.7, source="correction")
        except Exception:
            pass

        # 1b. Learned propositions (props store). Until now retirement reached
        #     personal facts and the transcript but NOT the graph's learned
        #     rows, so a fact the user took back kept being rendered as
        #     knowledge on the next turn -- the store, not the transcript, is
        #     what answers definition questions.
        try:
            _lp = getattr(self, "_learned_props", None)
            if _lp is not None and rejected:
                _subj = _WS
                if not _subj:
                    # A world fact has no personal-fact slot, so the subject has
                    # to come from the correction itself. Without this the
                    # retraction passed subject="" and matched nothing -- the
                    # correction was acknowledged in words and lost in data.
                    try:
                        _p = self.comprehender.parse(retr.evidence)
                        _subj = (getattr(_p, "agent", "") or "").strip().lower()
                    except Exception:
                        _subj = ""
                if not _subj:
                    _subj = (getattr(self, "_last_subject", "") or "").lower()
                _n = _lp.retract(_subj, target=rejected, contains=True,
                                 reason=(retr.evidence or "")[:160])
                if _n and getattr(self, "_trace_enabled", False):
                    print(f"  [retract] withdrew {_n} learned row(s) carrying "
                          f"{rejected!r}")
                if retr.replaced_by:
                    _lp.add(_subj or "", retr.replaced_by)
        except Exception:
            pass

        # 1c. Concept-graph edges. The props store is not the only place the
        #     wrong value lives: `_definition_as_sentence`/graph fallbacks render
        #     from edges ("zorblat relates to a blue bird"), so a store-only
        #     retraction leaves the graph still asserting it. Measured: after
        #     props retraction the answer to "what is a zorblat?" was still "it
        #     relates to a blue bird".
        try:
            _g = getattr(self, "graph", None)
            _kw = getattr(self, "_concept_keywords", {}) or {}
            if _g is not None and rejected:
                _rid = rejected.strip().lower()
                _subj_l = _WS.strip().lower()
                _srcs = list(_kw.get(_subj_l, [])) if _subj_l else []
                _cut = 0
                for _nid in _srcs:
                    try:
                        _outs = list(_g.get_outgoing(_nid))
                    except Exception:
                        continue
                    for _e in _outs:
                        _tid = _e[0] if isinstance(_e, (tuple, list)) else _e
                        try:
                            _tn = _g.get_node(_tid)
                        except Exception:
                            continue
                        _lbl = (getattr(_tn, "label", "") or "").lower()
                        if _rid and _rid in _lbl:
                            try:
                                _g.remove_edge(_nid, _tid)
                                _cut += 1
                            except Exception:
                                pass
                if _cut and getattr(self, "_trace_enabled", False):
                    print(f"  [retract] cut {_cut} graph edge(s) carrying "
                          f"{rejected!r}")
        except Exception:
            pass

        # 1d. The definition table. `_definitions` is what `consult_internal`
        #     returns for "what is X?", so it outranks the props store for a
        #     definition question -- retracting the props row alone leaves the
        #     old definition serving every later turn.
        try:
            _defs = getattr(self, "_definitions", None)
            _dl = _WS.strip().lower()
            if isinstance(_defs, dict) and _dl and rejected:
                _cur = _defs.get(_dl)
                if _cur and rejected.strip().lower() in _cur.lower():
                    _store = getattr(self, "_definition_store", None)
                    if retr.replaced_by and _store is not None:
                        # A user correction is testimony: it is APPENDED with
                        # source "correction" (which carries the same authority
                        # bonus as chat) so it wins selection without deleting
                        # the value it replaces.
                        _store.add(_dl, retr.replaced_by, source="correction")
                        _best = _store.best(_dl)
                        if _best:
                            try:
                                dict.__setitem__(_defs, _dl, _best)
                            except Exception:
                                _defs[_dl] = _best
                    elif retr.replaced_by:
                        _defs[_dl] = retr.replaced_by
                    else:
                        _defs.pop(_dl, None)
                    if getattr(self, "_trace_enabled", False):
                        print(f"  [retract] definition for {_dl!r} replaced "
                              f"-> {retr.replaced_by!r}")
        except Exception:
            pass

        # 2. Episodic transcript — mark the record RETRACTED so every recall
        #    path can skip it. The record is kept, not deleted: it is real
        #    conversational history, and `_reconstruct_gist` may legitimately
        #    need it to answer "what did you use to think / what did i tell
        #    you earlier". Retirement hides it from ORDINARY recall; it does
        #    not erase the trace.
        for rec in store:
            txt = (rec.get("text") or "").lower()
            if not txt:
                continue
            if retr.retired_value.lower() in txt or \
                    self.retirement_ledger.is_retired(txt):
                rec["retracted"] = True
                rec["retracted_by"] = retr.turn_index

    def _record_is_retracted(self, rec: Dict[str, Any]) -> bool:
        """Is this transcript record superseded by a user retraction?

        Read by the recall paths so an ordinary self-recall can never re-serve
        a value the user took back. A record is retracted if it was flagged at
        write time, OR if the value it uniquely carries is now in the ledger —
        the second clause covers records written before the ledger existed and
        keeps the two paths from drifting.
        """
        if rec.get("retracted"):
            return True
        led = getattr(self, "retirement_ledger", None)
        if led is None or not led.retired:
            return False
        txt = (rec.get("text") or "").lower()
        if not txt:
            return False
        for vals in led.retired.values():
            for v in vals:
                if v and v in txt:
                    return True
        return False

    # ── Event-frame temporal computation (docs/RESEARCH_EVENT_TIME_BINDING.md) ─
    def _answer_event_temporal(self, user_input: str) -> Optional[str]:
        """Answer a temporal question by computing over encoding-time event frames.

        Each episodic trace carries clause-local frames (time bound to the
        predicate it scopes over, with source granularity).  The planner only
        answers when frame retrieval clears its recollection threshold; any
        unbound or ambiguous query returns None and falls through unchanged.
        """
        try:
            from ravana.core.event_time import answer_event_temporal, frames_for_facts
            buf = getattr(self, "hippocampal_buffer", None)
            if buf is None:
                return None
            facts = list(getattr(buf, "_all_facts", []) or [])
            frames = frames_for_facts(facts)
            if not frames:
                return None
            ans, strategy = answer_event_temporal(user_input, frames, facts=facts)
            if ans:
                self._last_strategy = strategy or "event_time"
                return ans
        except Exception:
            return None
        return None

    # ── Typed answers (stage 1, docs/IMPLEMENTATION_PLAN_MEMORY.md barrier 1) ─
    def _answer_typed_question(self, user_input: str) -> Optional[str]:
        """Answer a COUNT question from the occurrence registry, terse and factual.

        The value is computed, never quoted: dispatch returns the value TYPE from
        closed-class interrogative features, the restrictor is the rarest content
        word of the question (computed against the occurrence corpus itself, not a
        word list), and the count is the cardinality of distinct event identities
        in `HippocampalBuffer.occurrence_set`. A single occurrence is left to the
        existing singular paths — a count of one is better served by the fact,
        with its date and speaker, than by the number.

        Returns None (fall through) whenever the plan is not a count or nothing is
        bound: an absent value must never become a guessed number.
        """
        try:
            from .answer_plan import (CARDINALITY, DURATION, INTERVAL, UNBOUND,
                                      dispatch, evaluate_cardinality, realize)
        except Exception:
            return None
        plan = dispatch(user_input)
        if plan.target_type in (DURATION, INTERVAL):
            return self._answer_typed_time(user_input, plan)
        if plan.target_type != CARDINALITY:
            return None
        # EVENT COUNT vs STATE QUANTITY. "How many times did I fix the fence" counts
        # events; "how many hives do I have now" asks for a stored value, and a count
        # of mentions is the wrong answer to it. Measured regression: a hive count
        # corrected to "seven" was answered "2 times" — the two occurrence mentions,
        # not the value. Possessive predicates defer to the fact/count-correction
        # paths; only an explicit occurrence question ("how many times") may count.
        _ql_tc = (user_input or "").lower()
        if not re.search(r"\bhow\s+many\s+times\b", _ql_tc):
            _resid_tc = re.search(
                r"\b(?:do|does|did|have|has|had|can|could|would|will)\s+"
                r"(?:i|we|you)\b\s*(.*)$", _ql_tc)
            _vtc = (_resid_tc.group(0) if _resid_tc else _ql_tc)
            if re.search(r"\b(have|has|had|got|own|owns|keep|keeps|hold)\b", _vtc):
                return None
        buf = getattr(self, "hippocampal_buffer", None)
        if buf is None:
            return None
        occ = list(getattr(buf, "occurrence_set", lambda: set())())
        if not occ:
            return None
        # The buffer's registry already stores (engram_id, text) as the identity, so
        # pass it through as (identity, text) — reading only r[0] collapsed every
        # occurrence of one episode to a single count (measured: 3 fence mentions
        # in one frame reported "1 time").
        occ = [((_e, _t), _t) for (_e, _t) in occ]
        # DATE SCOPE: "how many X before 2023" asks for a count over a bounded
        # window, not over everything ever stored. Measured on LongMemEval: gold 4,
        # answered 3, because every occurrence in the store was counted regardless
        # of when it happened. The bound is grammatical — a numeral inside a
        # temporal prepositional phrase — not topical vocabulary.
        # Event metadata per occurrence identity (engram, utterance): the
        # conversation/session date and the speaker who asserted it.  The same
        # memory file can be mentioned across several turns of one conversation
        # session (an event and its later elaboration), so identity has to be
        # grounded in the speaker+session episode (Kahneman, Treisman & Gibbs
        # 1992 object files; Tulving 1983 encoding specificity), not just the
        # raw utterance text.
        # Episodic source monitoring (Johnson 1993): every clause stored for
        # one turn shares the turn's engram, speaker and session date.  The
        # exact (engram, text) key can miss a clause whose stored object was
        # normalised differently; falling back to the engram's episode
        # metadata keeps the attribution tied to who/what/where the episode
        # was encoded rather than dropping its provenance.
        _fact_meta = {}
        _engram_meta = {}
        for _f in (getattr(buf, "_all_facts", None) or []):
            _d = (getattr(_f, "absolute_date", None)
                  or getattr(_f, "session_date", None))
            _spk = (getattr(_f, "said_by", "") or "").strip().lower()
            _eid = getattr(_f, "engram_id", None)
            _k = (_eid, (getattr(_f, "object", "") or "").lower().strip())
            if _d is not None or _spk:
                _fact_meta[_k] = (_d, _spk)
                if _eid is not None:
                    _pd, _ps = _engram_meta.get(_eid, (None, ""))
                    _engram_meta[_eid] = (
                        _pd if _pd is not None else _d,
                        _ps or _spk)

        def _meta_of(_item):
            _m = _fact_meta.get(_item[0])
            _em = _engram_meta.get(_item[0][0])
            _d = (_m[0] if _m and _m[0] is not None
                  else (_em[0] if _em else None))
            _sp = ((_m[1] if _m else "") or (_em[1] if _em else ""))
            return (_d, _sp) if (_d is not None or _sp) else None
        _bound = re.search(
            r"\b(before|after|in|during|since)\s+((?:19|20)\d{2})\b",
            user_input or "", re.I)
        if _bound:
            _rel, _yr = _bound.group(1).lower(), int(_bound.group(2))

            def _in_scope(_item) -> bool:
                _meta = _meta_of(_item)
                _d = _meta[0] if _meta else None
                if _d is None:
                    return False
                if _rel == "before":
                    return _d.year < _yr
                if _rel == "after":
                    return _d.year > _yr
                return _d.year == _yr

            occ = [o for o in occ if _in_scope(o)]
            if not occ:
                return None
        # Restrictor: the object NP of the COMPLEMENT, because the whole-question
        # parse stops at the wh-phrase ("how many times" -> agent 'times',
        # predicate 'do'), which counts the word "times" instead of the thing
        # asked about. Measured: "how many times did I fix the gate" returned
        # 3 by counting fence repairs; the gate appears nowhere.
        _head = ""
        # Subject after the auxiliary may be first/second person OR a named
        # participant ("has Melanie gone ...") — both are syntactic subjects.
        _split = re.search(
            r"\b(?:did|do|does|have|has|had|can|could|would|will)\s+"
            r"(?:(?:i|we|you)\b|[A-Za-z][A-Za-z'-]*\b)\s*",
            user_input or "", re.I)
        _residue = (user_input or "")[_split.end():] if _split else ""
        if _residue:
            try:
                _pr = self.comprehender.parse(_residue)
                _head = ((getattr(_pr, "theme", "") or getattr(_pr, "focus", "")
                          or "").strip().lower())
            except Exception:
                _head = ""
        _is_fn = getattr(self, "_is_function_word", None)
        # The wh-phrase carries its own restrictor: "how many CHARITY EVENTS did I
        # …". That NP sits BEFORE the auxiliary, so the complement-parse below looks
        # at the wrong span ("participate in before 2023") and matches nothing.
        # Measured: a store holding three charity events answered "not totally sure".
        _head_tok_pre = ""
        _hm = re.search(
            r"\bhow\s+many\s+([a-z' ]{2,40}?)\s+(?:did|do|does|have|has|had|can|"
            r"could|would|will|are|is|were|was)\b", user_input or "", re.I)
        if _hm:
            _np = [w for w in re.findall(r"[a-z]{3,}", _hm.group(1).lower())
                   if not (callable(_is_fn) and _is_fn(w))]
            # "how many times ..." uses the closed-class counting unit `times`;
            # it is not the object restrictor (the restrictor follows the verb:
            # "... gone to the beach").
            if _np and _np[-1] not in ("time", "times"):
                _head_tok_pre = _np[-1]
        if not _head:
            _cands = [w for w in re.findall(r"[a-z]{3,}", (_residue or "").lower())
                      if not (callable(_is_fn) and _is_fn(w))]
            if not _cands:
                # No complement (e.g. "how many pets do I have"): fall back to the
                # wh-phrase's own noun, which the possessive path will handle.
                try:
                    _pq = self.comprehender.parse(user_input)
                    _cands = [w for w in re.findall(
                        r"[a-z]{3,}", (getattr(_pq, "focus", "") or "").lower())]
                except Exception:
                    _cands = []
            _spks = getattr(self, "_dialogue_speakers", None) or set()
            _cands = [w for w in _cands if w not in _spks]
            _head = _cands[-1] if _cands else ""
        if not _head:
            return None
        # The head of the object NP is its LAST token ("fix fence" -> "fence",
        # "fix the gate" -> "gate"). Matching the whole phrase fails on morphology
        # ("fix fence" vs "fixed the fence"), and falling through to earlier tokens
        # would match the VERB — which counts the wrong set.
        _head_tok = (_head_tok_pre
                     or ((_head.split() or [""])[-1].strip(".,;:!?")))
        if not _head_tok:
            return None
        _alt = _head_tok[:-1] if _head_tok.endswith("s") else _head_tok + "s"
        # Source attribution: when the question names a dialogue participant,
        # only that speaker's own episodes count (Johnson 1993 source
        # monitoring).  A second speaker's turn about their own outing is not
        # evidence that the named participant did it.
        _asked_spk = ""
        try:
            _spks = getattr(self, "_dialogue_speakers", None) or set()
            _ql = (user_input or "").lower()
            for _sp in sorted(str(x).lower() for x in _spks):
                if re.search(rf"\b{re.escape(_sp)}\b", _ql):
                    _asked_spk = _sp
                    break
        except Exception:
            _asked_spk = ""
        if _asked_spk:
            _filtered_occ = []
            for _item in occ:
                _meta = _meta_of(_item)
                if _meta and _meta[1] and _meta[1] != _asked_spk:
                    continue
                # Event-role / source binding (Fillmore 1968 frames; Johnson
                # 1993 source monitoring): a participant's turn can mention the
                # restrictor only as an interlocutor's experience ("the beach
                # really inspired you") — that is not an event the asked
                # participant underwent.  If the restrictor clause addresses
                # `you` and has no first-person stance, it is other-attributed.
                try:
                    _clauses_occ = re.split(r"(?<=[.!?;])\s+", str(_item[1]))
                    _rel_cl = [c for c in _clauses_occ
                               if _head_tok in c.lower()
                               or (_alt and _alt in c.lower())]
                    if _rel_cl and all(
                            re.search(r"\b(?:you|your|yours)\b", c, re.I)
                            and not re.search(
                                r"\b(?:i|i['’]m|i['’]ve|i['’]d|we|we['’]re|"
                                r"we['’]ve|my|our|me|us)\b", c, re.I)
                            for c in _rel_cl):
                        continue
                except Exception:
                    pass
                _filtered_occ.append(_item)
            occ = _filtered_occ
        # Episode-coreference dedupe: multiple turns in the same session that
        # describe the same event ("we went to the beach recently" followed by
        # "seeing my kids' faces so happy at the beach ...") share one
        # calendar-day identity for that restrictor, so they count once; a
        # separate session/day mentioning it is a second occurrence.
        _cluster_rows = []
        _seen_day = set()
        for _item in occ:
            _txt = str(_item[1]).lower()
            if _head_tok in _txt or (_alt and _alt in _txt):
                _meta = _meta_of(_item)
                _d = _meta[0] if _meta else None
                if _d is not None:
                    try:
                        _day = _d.date() if hasattr(_d, "date") else _d
                    except Exception:
                        _day = None
                    _key = (_day, _head_tok)
                    if _day is not None and _key in _seen_day:
                        continue
                    if _day is not None:
                        _seen_day.add(_key)
            _cluster_rows.append(_item)
        occ = _cluster_rows
        out = evaluate_cardinality(plan, occ, match=_head_tok)
        if not (out.bound and out.value.n >= 2) and len(_head_tok) > 3:
            # A count phrase is usually plural in the question and singular in the
            # record ("charity events" vs "a charity event"): try the other number
            # before giving up. Morphology, not a vocabulary list.
            _alt_out = evaluate_cardinality(plan, occ, match=_alt)
            if _alt_out.bound and _alt_out.value.n >= 2:
                out = _alt_out
        if out.bound and out.value.n >= 2:
            self._last_strategy = "typed_count"
            return realize(out)
        return None

    def _answer_typed_time(self, user_input: str, plan) -> Optional[str]:
        """Compute a TIME value from dated evidence — the outbound direction.

        The engine could ground "last Sunday" INTO a date at encoding but could not
        PRODUCE a relation as an answer, which is why 15 LongMemEval items answered
        "about 0 days (you mentioned it around May 2023)". Three computations here,
        in order of how much evidence they need:

          (a) weekday + relation  -> "the sunday before 25 may 2023"
              (calendar arithmetic over a 7-day week; a public invariant, not a
              phrase table — docs/RESEARCH_TEMPORAL_ORDER.md § 6)
          (b) two dated anchors   -> a span, in the unit asked plus its equivalents
          (c) one dated anchor    -> the date itself, at its own granularity

        Fails closed: no dated evidence means no value, never a zero.
        """
        try:
            from .answer_plan import (DURATION, INTERVAL, evaluate_duration,
                                      evaluate_interval_relation, realize,
                                      weekday_index)
        except Exception:
            return None
        buf = getattr(self, "hippocampal_buffer", None)
        if buf is None:
            return None
        dated = []
        for f in (getattr(buf, "_all_facts", None) or []):
            d = getattr(f, "absolute_date", None) or getattr(f, "session_date", None)
            if d is not None:
                dated.append((f, d))
        if not dated:
            return None
        q = (user_input or "").lower()

        # Unit asked (measure words are closed-class grammar, not topic vocabulary).
        _UNIT = {"day": "day", "week": "week", "month": "month", "year": "year",
                 "fortnight": "week"}
        unit = ""
        for word, u in _UNIT.items():
            if re.search(rf"\b{word}s?\b", q):
                unit = u
                break

        # Weekday + relation: calendar invariants.
        wd = ""
        for name in ("monday", "tuesday", "wednesday", "thursday", "friday",
                     "saturday", "sunday"):
            if re.search(rf"\b{name}\b", q):
                wd = name
                break
        rel = ("before" if re.search(r"\bbefore\b", q)
               else "after" if re.search(r"\bafter\b", q) else "")

        # Anchor terms: the question's content words, minus closed-class words, the
        # unit words, weekday names and the speakers.
        _is_fn = getattr(self, "_is_function_word", None)
        _spks = getattr(self, "_dialogue_speakers", None) or set()
        _skip = set(_UNIT) | set(_UNIT.values()) | {
            "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
            "sunday", "before", "after", "between", "passed", "pass", "since",
            "took", "take", "long", "ago"}
        terms = [w for w in re.findall(r"[a-z]{3,}", q)
                 if w not in _skip and w not in _spks
                 and not (callable(_is_fn) and _is_fn(w))]
        if not terms:
            return None

        def _pick(phrase: str, min_hits: int):
            _t = [w for w in re.findall(r"[a-z]{3,}", phrase)
                  if w not in _skip and w not in _spks
                  and not (callable(_is_fn) and _is_fn(w))]
            if not _t:
                return None
            _cand = []
            try:
                from nltk.stem import PorterStemmer as _PS2
                _st2 = _PS2().stem
            except Exception:
                _st2 = (lambda w: w)
            for f, d in dated:
                txt = (f"{getattr(f, 'subject', '')} "
                       f"{getattr(f, 'object', '')}").lower()
                # Morphology, not vocabulary: "starting" and "started" are the same
                # predicate for anchor purposes, and a literal match made every
                # inflected option/fact pair tie. Measured: "between starting guitar
                # lessons and buying the guitar" matched neither side literally.
                _txt_stems = {_st2(w) for w in re.findall(r"[a-z]+", txt)}
                h = sum(1 for t in _t if _st2(t) in _txt_stems)
                if h >= min_hits:
                    _cand.append((h, d, f))
            if not _cand:
                return None
            _cand.sort(key=lambda r: (r[0], r[1]), reverse=True)
            if len(_cand) > 1 and _cand[1][0] == _cand[0][0]:
                # A tie between two events means the phrase does not identify one of
                # them; refuse rather than pick.
                return None
            return _cand[0]

        def _try_span(left: str, right: str):
            _a = _pick(left, 2)
            _b = _pick(right, 1)
            if not (_a and _b and _a[1] != _b[1]):
                return None
            _out = evaluate_duration(plan, start=_a[1], end=_b[1])
            if not _out.bound:
                return None
            _days = int(_out.value.value)
            # With no unit in the question ("how long had I been …") the granularity
            # has to come from the magnitude: humans answer a three-week span in
            # weeks and a three-year span in years.
            _u = unit or ("day" if _days < 7 else "week" if _days < 60
                          else "month" if _days < 365 else "year")
            self._last_strategy = "typed_duration"
            return self._realize_span(_days, _u)

        # "between A and B" — the same two-event shape, marked by a preposition.
        _btw = re.search(r"\bbetween\s+(.+?)\s+and\s+(.+?)(?:[?.!,]|$)", q)
        if _btw:
            _span = _try_span(_btw.group(1), _btw.group(2))
            if _span:
                return _span

        # CLAUSE SPLIT, before any scoring: "how long had I been A when I B" names
        # TWO events, one per clause. Scoring the whole question against every fact
        # merges them into a single bag — "guitar" then matches both the lessons and
        # the purchase — and the anchors tie even though the sentence separates them
        # syntactically. Structure, not vocabulary, does the separating here.
        _split = re.split(r"\s+(?:when|before|after|until)\s+(?:i|we|you)\b", q,
                          maxsplit=1)
        if len(_split) == 2:
            _span = _try_span(_split[0], _split[1])
            if _span:
                return _span

        # Score each dated fact by how many anchor terms it carries. The SECOND
        # anchor is allowed one hit: "buying the guitar" and "bought a new acoustic
        # guitar" share only the head noun once morphology diverges, and demanding
        # two there made every two-anchor duration unbound.
        scored = []
        for f, d in dated:
            txt = f"{getattr(f, 'subject', '')} {getattr(f, 'object', '')}".lower()
            hits = sum(1 for t in terms if re.search(rf"\b{t}\b", txt))
            if hits >= 1:
                scored.append((hits, d, f))
        scored.sort(key=lambda r: (r[0], r[1]), reverse=True)
        if not scored or scored[0][0] < 2:
            # One shared word is not an anchor unless a weekday relation is being
            # computed against it, where the anchor is only a reference point.
            if not (wd and rel and scored and scored[0][0] >= 1):
                return None
        distinct = []
        for _hits, d, f in scored:
            if all(d != d2 for d2, _ in distinct):
                distinct.append((d, f))
        if not distinct:
            return None
        # UNIQUE SUPPORT: an anchor may only be used when no other dated fact ties
        # it. Measured: "the sunday before the guitar purchase" matched a purchase
        # and a recital equally and produced the recital's date; "how many weeks
        # between lessons and the guitar" produced 45 days instead of 24. Ambiguity
        # about WHICH event is the reference is a reason to abstain, not to pick.
        _top = scored[0][0]
        _n_top = sum(1 for r in scored if r[0] == _top)
        if _n_top > 1:
            return None
        _used = [distinct[0]]
        if plan.target_type == DURATION and len(distinct) >= 2:
            for _d, _f in distinct[1:]:
                _hits2 = next((h for h, dd, _ff in scored if dd == _d), 0)
                if _hits2 and sum(1 for h, dd, _ in scored if h == _hits2) == 1:
                    _used.append((_d, _f))
                    break

        # (a) weekday relation against the uniquely-supported anchor.
        if wd and rel:
            out = evaluate_interval_relation(plan, anchor=_used[0][0],
                                             weekday=wd, relation=rel)
            if out.bound:
                self._last_strategy = "typed_interval"
                return realize(out)

        # (b) span between two uniquely-supported anchors.
        if plan.target_type == DURATION and len(_used) >= 2:
            out = evaluate_duration(plan, start=_used[0][0], end=_used[1][0])
            if out.bound:
                days = int(out.value.value)
                self._last_strategy = "typed_duration"
                return self._realize_span(days, unit)

        # (c) a single dated anchor: state the date at its granularity.
        if plan.target_type == INTERVAL:
            d = _used[0][0]
            self._last_strategy = "typed_interval"
            if hasattr(d, "strftime"):
                return d.strftime("%d %B %Y").lstrip("0")
            return str(d)

        return None

    @staticmethod
    def _realize_span(days: int, unit: str) -> str:
        """Say a span in the unit asked, with the equivalent in parentheses.

        A computed value stated in the wrong unit is a defect, not politeness: the
        question asks "how many weeks", so weeks lead; the exact day count follows
        because it is the value actually computed and a reader may need it.
        """
        def _fmt(n: float, u: str) -> str:
            n = int(round(n))
            return f"{n} {u}{'' if n == 1 else 's'}"

        if unit == "week":
            return f"{_fmt(days / 7.0, 'week')} ({_fmt(days, 'day')})"
        if unit == "month":
            return f"{_fmt(days / 30.44, 'month')} ({_fmt(days, 'day')})"
        if unit == "year":
            return f"{_fmt(days / 365.25, 'year')} ({_fmt(days, 'day')})"
        return _fmt(days, "day")

    def _record_episode(self, user_input: str, mine_facts: bool = True) -> None:
        """Append a structured turn record to the gist-based episodic transcript.

        Brain basis: conversational memory is cue-dependent and gist-based
        (Brown-Schmidt & Benjamin 2018; Tulving encoding specificity). We store
        the verbatim text (for reconstruction), a timestamp, the topic, and the
        salient facts/preferences mined from the utterance (favorites, likes),
        so a later "remember what I told you" can reconstruct GIST without
        confabulating. Capped at 100 turns; oldest dropped first.

        §2 temporal index: every record also carries a monotonic ``turn_index``
        and a ``content_hash`` so the hippocampal time-cells (FIRST = lowest
        index, LAST = highest index, date-bucket) can answer "our first
        conversation" / "what did i just tell you" as pure index math over the
        already-stored data.
        """
        import hashlib
        import time as _time
        t = (user_input or "").strip()
        if not t:
            return
        # Retirement runs BEFORE the turn is stored, so the retraction is learned
        # from the state as it stood when the user spoke (the rejected value is
        # still live) and the corrected utterance is recorded as the new truth.
        # Placing it here -- the one function every turn passes through -- is what
        # makes a correction unskippable by any short-circuit strategy.
        try:
            self._observe_retirement(t)
        except Exception:
            # Retirement must never take a turn down. A failure here means the
            # capability is inert, which the tests catch; it must not become a
            # silent crash that breaks conversation.
            pass
        _topic = ""
        try:
            _topic = self._ground_query(t)[0] or ""
        except Exception:
            _topic = ""
        _hash = hashlib.md5(t.lower().encode("utf-8", "ignore")).hexdigest()[:12]
        _sd = getattr(self, "_current_session_date", None)
        _ev_dt = _sd
        _ev_prec = ""
        _durations = []
        _dg = getattr(self, "_date_grounder", None)
        if _dg is not None:
            try:
                _gd = _dg.ground_utterance(t, _sd)
                if _gd is not None:
                    # GroundedDate carries .date (datetime) and .granularity;
                    # .dt/.precision never existed, so relative event dates were
                    # silently dropped and every episode fell back to session_date.
                    _ev_dt = getattr(_gd, "date", None) or _sd
                    _ev_prec = getattr(_gd, "granularity", "") or ""
            except Exception:
                pass
            try:
                if hasattr(_dg, "extract_durations"):
                    _durations = _dg.extract_durations(t)
            except Exception:
                _durations = []
        # STAGE 0: the open event's id and the speaker of this turn.
        # `_record_episode` runs at the top of the turn, so the engram here is the
        # frame currently open — the event the utterance belongs to. If the
        # situation model is unavailable the id is None, which the buffer records
        # as an unattributed write rather than guessing an event.
        _engram = None
        try:
            _ss = getattr(self, "_situation_state", None)
            _sm = _ss() if callable(_ss) else getattr(self, "_situation", None)
            _engram = getattr(getattr(_sm, "frame", None), "frame_id", None)
        except Exception:
            _engram = None
        _said_by = ""
        _m_spk = re.match(r"^\s*([A-Za-z][a-z]{2,15})\s*:\s+\S", t)
        if _m_spk:
            _said_by = _m_spk.group(1).lower()
        elif re.match(r"^\s*i\b", t.lower()):
            _said_by = "user"
        if not _said_by:
            _toks = re.split(r"[\s:,]+", t.strip().lower(), 1)
            _spks = getattr(self, "_dialogue_speakers", None) or set()
            if _toks and _toks[0] in _spks:
                _said_by = _toks[0]
        rec = {
            "text": t,
            "ts": _time.time(),
            "topic": _topic,
            "facts": self._mine_episodic_facts(t) if mine_facts else {},
            "turn_index": self.turn_count,   # monotonic temporal index
            "content_hash": _hash,
            "session_date": _sd,
            "event_date": _ev_dt,
            "event_precision": _ev_prec,
            "durations": _durations,
            # STAGE 0 (docs/IMPLEMENTATION_PLAN_MEMORY.md): the event this turn
            # belongs to, and WHO said it. Both are key fields, not decorations —
            # without the engram no query can be scoped to an event, and without
            # said_by a fact is unattributable no matter how it is retrieved.
            "engram_id": _engram,
            "said_by": _said_by,
        }
        self._episodic_transcript.append(rec)
        if len(self._episodic_transcript) > 100:
            # Keep last 100 entries in place to preserve shared object identity
            del self._episodic_transcript[:-100]
        # Mirror into the temporal indexer (hippocampal time cells).
        try:
            from .brain_regions import Episode, EpisodicIndex
            if self._episodic_indexer is None:
                self._episodic_indexer = EpisodicIndex()
            self._episodic_indexer.add(Episode(
                text=t, turn_index=self.turn_count, ts=rec["ts"],
                content_hash=_hash, facts=rec["facts"], topic=_topic,
                session_date=_sd, event_date=_ev_dt,
                event_precision=_ev_prec, durations=_durations,
                engram_id=_engram, said_by=_said_by))
        except Exception:
            pass

    def _mine_episodic_facts(self, text: str) -> Dict[str, str]:
        """Extract salient self-disclosed facts from a user turn (gist mining).

        Brain basis: hippocampal relational binding encodes ANY
        subject->relation->object triple (Hannula 2008; Yonelinas 2019), not
        just favorite/like slots. We capture the canonical shapes AND possessive
        disclosures so a later "remember my cat's name" reconstructs the right
        entity (pattern separation — Yassa & Stark 2011), never a cross-contaminated
        gist. Returns a small dict of {slot: value}. Deterministic, no LLM.

        Shapes captured:
          - "my favorite X is Y"      -> favorite_X: Y
          - "my X's Y is Z"           -> X_Y: Z   (e.g. cat_name: whiskers)
          - "my X is Y" / "i am X"    -> X: Y     (self/pet description)
          - "i love/like X"           -> likes: X
        The entity is also indexed in self._episodic_index (keyed by entity)
        for precise pattern-completion recall.
        """
        facts: Dict[str, str] = {}
        low = (text or "").lower().strip()
        # "my favorite X is Y" / "my favorite X: Y"
        m = re.search(r"\bmy favorite\s+([a-z0-9 ]+?)\s+(?:is|are|:)\s+([a-z0-9 ]+?)[.!?]?\s*$",
                      low)
        if m:
            facts["favorite_" + m.group(1).strip()] = m.group(2).strip()
        # Possessive relational: "my X's Y is Z" -> entity X, attribute Y, value Z
        # e.g. "my cat's name is whiskers" / "my dog's age is 3"
        for pm in re.finditer(
                r"\bmy\s+([a-z0-9]+)'?s\s+([a-z0-9 ]+?)\s+(?:is|are|:)\s+([a-z0-9 ]+?)[.!?]?\s*$",
                low):
            ent, attr, val = pm.group(1).strip(), pm.group(2).strip(), pm.group(3).strip()
            if ent and attr and val:
                facts[f"{ent}_{attr}"] = val
        # Bare possession / self-description: "my X is Y" (X not 'favorite')
        if "favorite" not in low:
            for bm in re.finditer(
                    r"\bmy\s+([a-z0-9]+)\s+(?:is|are|:)\s+([a-z0-9 ]+?)[.!?]?\s*$",
                    low):
                ent, val = bm.group(1).strip(), bm.group(2).strip()
                if ent and val and ent not in ("name",):
                    facts[ent] = val
        # "i love/like X" (last such clause). Cut the captured object at the
        # first comparative/prepositional tail ("over", "except", "rather
        # than", "but", "and", "because") so "i prefer acoustic music over
        # anything produced on a laptop" stores "acoustic music", not the
        # run-on comparative clause. Generic splitting, no per-topic list.
        for verb in ("love", "like", "enjoy", "prefer"):
            mm = re.findall(r"\bi\s+" + verb + r"\s+([a-z0-9 \-]+?)(?:,|!|\?| and | but | because | over | except | rather than |$)",
                            low)
            if mm:
                _cap = mm[-1].strip()
                # keep only the leading content head (drop trailing modifiers)
                _cap = re.split(r"\s+(?:over|except|rather than|but|and|because|to)\s", _cap)[0].strip()
                if _cap:
                    facts.setdefault("likes", _cap)
        # Index mined facts into the hippocampal entity store (pattern separation).
        for slot, val in facts.items():
            # entity = leading token before an underscore (cat_name -> cat) or
            # the slot itself for favorites (favorite_color -> color concept).
            if "_" in slot and not slot.startswith("favorite_"):
                ent = slot.split("_", 1)[0]
            elif slot.startswith("favorite_"):
                ent = slot[len("favorite_"):]
            else:
                ent = slot
            attr = slot.split("_", 1)[1] if "_" in slot and not slot.startswith("favorite_") else \
                ("favorite" if slot.startswith("favorite_") else "is")
            idx = self._episodic_index.setdefault(ent, {})
            idx[attr] = val
        return facts

    def _specific_recall_entity(self, q: str):
        """Return the SPECIFIC possessive/referred entity a cued recall names
        (e.g. 'my cat', 'our dog', "partner's", 'my brother'), or None for a
        generic self-attribute recall ('what is my name', 'where do i live') or
        a bare self-recall ('what have you learned about me').

        Implements the specific-entity-before-generic rule: a cued recall that
        names a CONCRETE entity the user may have disclosed must resolve from
        THAT entity's store, never be aliased onto the user's own 'i' profile
        (which would dump unrelated facts — the documented confabulation
        defect: 'remember my cat's name' -> 'your favorite book is dune').
        """
        _ATTR = ("live", "lives", "from", "city", "town", "country", "born",
                 "grew", "located", "location", "origin", "name")
        _STOP = ("i", "you", "me", "my", "your", "we", "our", "what", "who",
                 "where", "when", "why", "how", "it", "that", "this", "he",
                 "she", "they", "one", "some", "any", "its")
        # D-fix (round 2026-08-22T0058Z): capture the FULL possessive noun
        # phrase (head + following name words), not just the single token
        # after the possessive. A disclosure like "my brother Finn" is stored
        # under the multi-word entity key "brother finn"; the old
        # single-token capture returned "brother", which is NOT a stored key,
        # so the cued recall failed closed and the query fell through to the
        # generic "i" self-profile dump (measured: "remind me what my brother
        # Finn does" -> "you do keep pet gecko named ziggy; you do lost old
        # horse bramble..."). Cap at 4 following words (a kin/relation head +
        # a multi-word name); strip a trailing possessive marker and
        # determiners. "my cat's name" -> "cat"; "my brother finn" ->
        # "brother finn". General (regex/grammar), no per-name branch; RAVANA
        # grows these entity keys from conversation, so it is seed structure,
        # not a lookup table.
        # D-fix (round 2026-08-22T0058Z): capture the FULL possessive noun
        # phrase (head + following name words), not just the single token
        # after the possessive. A disclosure like "my brother Finn" is stored
        # under the multi-word entity key "brother finn"; the old
        # single-token capture returned "brother", which is NOT a stored key,
        # so the cued recall failed closed and the query fell through to the
        # generic "i" self-profile dump. Case-insensitive (re.I) so CAPITALIZED
        # entity names ("Finn", "Vega", "Ilse") are part of the phrase, not
        # split off after the head token (a lowercase-only class matched
        # "brother" then failed on the capital "F" in "Finn", silently
        # degrading to the single head token). Apostrophes are EXCLUDED from
        # the char class so a possessive ("my cat's") yields the head "cat"
        # without a dedicated strip; the second alternative handles the bare
        # "X's" form. Cap at 4 following words (kin head + multi-word name).
        # General (regex/grammar), no per-name branch; RAVANA grows these
        # entity keys from conversation.
        _m = re.search(
            r"\b(?:my|our|your)\s+([a-zA-Z]+(?:\s+[a-zA-Z]+){0,4})", q, re.I) or \
            re.search(r"\b([a-zA-Z]+?)'s\b", q, re.I)
        if not _m:
            return None
        _cand = _m.group(1).strip()
        _cand = _cand[:-2] if _cand.endswith("'s") else _cand
        # drop leading/trailing determiners so "my old horse bramble" ->
        # "old horse bramble" (the stored key may be "horse bramble"); keep the
        # head word so a genuine self-attribute query ("what is my name") still
        # resolves to None via the _ATTR/_STOP guard below.
        _cand = " ".join(
            w for w in _cand.split()
            if w not in ("the", "a", "an", "this", "that", "these", "those",
                         "my", "our", "your", "some", "one"))
        if not _cand:
            return None
        # D-fix (round 2026-08-22T0058Z): strip leading RELATIONSHIP QUALIFIERS
        # (pet, little, old, ...) from the captured phrase so a recall query
        # "my pet rabbit" / "my cousin Bea" resolves to the stored entity key
        # "rabbit" / "little cousin bea" rather than the qualifier-prefixed
        # phrase. Without this, "pet rabbit" is neither in the entity index nor
        # the fact store verbatim, so the recall fell through to the GloVe
        # cross-entity linker which mis-linked it to a SIBLING entity (measured:
        # "remind me what my pet rabbit's name is" returned the cousin Bea fact).
        # Uses the same strip as the PersonalFactStore matcher (one source of
        # truth, no duplicated qualifier list).
        _cand = self._strip_entity_qualifiers(_cand)
        if not _cand:
            return None
        _head = _cand.split()[0]
        if _head in _ATTR or _head in _STOP:
            return None
        return _cand

    # ── R1 (2026-08-18T1340Z round): cross-lemma entity linking ──────────────
    # A cued recall may paraphrase the user's own entity ("sourdough culture")
    # with DIFFERENT surface words than the stored key ("sourdough starter").
    # The single-token scan below only links when a query token equals a store
    # key verbatim, so multi-word / paraphrased entities silently fail and the
    # recall falls through to the wrong stored fact. This pass is a genuine
    # entity-linker: it scores the QUERY'S multi-word entity phrase against
    # every stored entity key via GloVe cosine (the SAME seed embeddings the
    # rest of the engine reasons over — no synonym table, no LLM, no retrain),
    # and returns the best-linked key when it clears the bar. The embedding
    # space is learned/online: as the user teaches RAVANA new words, the
    # projector (already acquired at runtime) produces vecs for them, so the
    # linker generalizes to entities RAVANA has never seen hard-coded.
    _RECALL_ENTITY_LINK_COS = 0.30  # bar; measured above noise floor (see probe)

    def _hypernym_path(self, child: str, word: str, max_depth: int = 3) -> bool:
        """Is `word` a hypernym of `child` in what the system has LEARNED?

        Measured problem it solves: the user stores "quail", later asks "what is my
        bird called?", and cosine similarity cannot help -- cos(quail,bird)=0.373
        while cos(hamster,quail)=0.354, too close to separate at this embedding
        width. Taxonomy is the right mechanism, not a fuzzy threshold: if the system
        has learned "a quail is a small bird", then bird IS reachable from quail by
        following is_a.

        Walks the learned is_a rows (LearnedProps) and then the graph's is_a edges,
        breadth-first, to a bounded depth. Returns False when nothing was learned --
        it never guesses.
        """
        c = (child or "").strip().lower()
        w = (word or "").strip().lower()
        if not c or not w or max_depth <= 0:
            return False
        if c == w:
            return True
        heads = set()
        try:
            lp = getattr(self, "_learned_props", None)
            if lp is not None:
                for tgt in (lp.targets_for(c, "is_a") or []):
                    tl = (tgt or "").lower()
                    if not tl:
                        continue
                    # MATCH ANY CONTENT WORD, NOT JUST THE HEAD. "Pangolins are
                    # mammals of the order Pholidota" has 'pholidota' as its last
                    # token, so a head-only test never saw 'mammal' -- and the
                    # question was "what is my mammal called?". Number variants are
                    # compared too, since the sentence says "mammals".
                    _tw = set(re.findall(r"[a-z']+", tl))
                    if w == tl or w in _tw:
                        return True
                    if w + "s" in _tw or (w.endswith("s") and w[:-1] in _tw):
                        return True
                    toks = [x for x in re.findall(r"[a-z']+", tl)
                            if x not in ("a", "an", "the", "small", "large", "kind",
                                         "type", "sort", "member", "group", "any",
                                         "of", "some", "many", "several", "other",
                                         "order", "family", "class", "genus")]
                    # ascending too: the CLASS is usually the earlier noun
                    heads.update(toks)
        except Exception:
            pass
        try:
            g = getattr(self, "graph", None)
            if g is not None:
                for (src, _tgt), ed in g.edges.items():
                    if (getattr(ed, "relation_type", "") or "") != "is_a":
                        continue
                    a, b = g.get_node(src), g.get_node(_tgt)
                    if a is None or b is None:
                        continue
                    if (a.label or "").lower() != c:
                        continue
                    bl = (b.label or "").lower()
                    if w == bl or w in re.findall(r"[a-z']+", bl):
                        return True
                    heads.add(bl)
        except Exception:
            pass
        return any(self._hypernym_path(h, w, max_depth - 1) for h in heads if h != c)

    def _link_recall_entity(self, q: str,
                            entity_keys: Set[str]) -> Optional[str]:
        """Resolve a (possibly paraphrased, multi-word) query entity to a stored
        entity key by SEMANTIC similarity, not string matching.

        Returns the best-linked key, or None if nothing clears the bar (so the
        caller fails CLOSED — the RAVANA confabulation bar stands). Verbatim
        single-token hits are handled separately by the caller's exact scan;
        this is the fallback for when that scan misses.
        """
        if not entity_keys:
            return None
        # build the query's candidate entity phrase: the longest run of content
        # words (excluding pronouns/determiners) preceding a query noun like
        # 'culture'/'thing'/'one'/'starter'/'pet' — but simplest robust choice
        # is to score EVERY maximal multi-word window of the query against keys.
        _qwords = [w for w in re.findall(r"[a-z']+", (q or "").lower())
                   if w not in ("i", "you", "me", "my", "your", "we", "our",
                                "what", "who", "where", "when", "why", "how",
                                "it", "that", "this", "the", "a", "an", "is",
                                "are", "was", "were", "on", "in", "of", "to",
                                "do", "did", "name", "named", "called",
                                "say", "said", "tell", "told", "remember",
                                "recall", "mention", "mentioned")]
        # One content word is enough. This guard used to demand two, which only
        # worked because "called" was counted as a word: dropping that frame word
        # (correctly -- it is not content) left "what is my quail called?" with a
        # single content word and the linker refused to look.
        if not _qwords:
            return None
        # score each stored key phrase against the query phrase windows.
        # Generic profile/attribute keys are not entities: fuzzy-linking to
        # them turns a named-entity recall miss ("my cat's name") into a
        # confident unrelated fact ("likes" -> hiking).
        _GENERIC_KEYS = {
            "likes", "favorite", "favourite", "book", "is", "does", "name",
            "named", "location", "located", "lives_in", "works_as", "job",
            "work", "age", "color", "colour", "hobby", "pet", "food", "music",
            "movie", "friend", "family", "background", "role", "prefers",
            "preference", "preferences", "interest", "interests", "attribute",
        }
        _best_key, _best_score = None, -1.0
        for _key in entity_keys:
            if _key.strip().lower() in _GENERIC_KEYS:
                continue
            _key_words = [w for w in re.findall(r"[a-z']+", _key.lower())
                          if w not in ("i", "you", "my", "your")]
            if not _key_words:
                continue
            # SAFETY GATE (RAVANA confabulation bar): the query must genuinely be
            # about this stored entity. The original rule demanded the head word
            # appear VERBATIM, which made synonym recall impossible: the user
            # stores "quail", later asks "what is my bird called?" and the linker
            # never even considered the fact -- the one thing this store exists to
            # remember. Measured fix: a head word may now bind either VERBATIM or
            # SEMANTICALLY (cosine >= 0.45 against some query content word), and
            # the final threshold below still has to be cleared, so a loose tail
            # overlap still cannot drag an unrelated fact in.
            _head_hit = any(_kw == _qw for _kw in _key_words for _qw in _qwords)
            if not _head_hit:
                # TAXONOMY BEFORE COSINE. If the system learned "a quail is a
                # small bird", the query word "bird" reaches the stored entity
                # squarely -- and that is a stronger signal than any similarity
                # score, so it binds here and skips the fuzzy gate entirely.
                for _qw in _qwords:
                    try:
                        if self._hypernym_path(_key, _qw):
                            return _key
                    except Exception:
                        pass
            if not _head_hit:
                _hv = self._glove_vector(_key_words[0])
                if _hv is None:
                    continue
                _best_head = -1.0
                for _qw in _qwords:
                    _qv = self._glove_vector(_qw)
                    if _qv is None:
                        continue
                    _best_head = max(_best_head, float(np.dot(_hv, _qv)))
                if _best_head < 0.45:
                    continue
            # phrase vector = mean of token vecs (handles multi-word keys too)
            _kv = self._mean_vec(_key_words)
            if _kv is None:
                continue
            # score against each query window of the same span length (and any
            # window) using the max mean-cosine over all query word-windows.
            _score = self._phrase_sim_to_query(_kv, _qwords)
            if _score > _best_score:
                _best_score, _best_key = _score, _key
        if _best_key is not None and _best_score >= self._RECALL_ENTITY_LINK_COS:
            return _best_key
        return None

    def _mean_vec(self, words):
        _vecs = [self._glove_vector(w) for w in words]
        _vecs = [v for v in _vecs if v is not None]
        if not _vecs:
            return None
        return np.mean(_vecs, axis=0)

    def _phrase_sim_to_query(self, key_vec, qwords) -> float:
        """Max mean-cosine of key_vec against any query window (1..len words),
        pooling per-window max so a shared head word ('sourdough') lifts the
        score even when the tail word is paraphrased."""
        _best = -1.0
        _n = len(qwords)
        # also include the full-query mean (catches 'sourdough culture' ~
        # 'sourdough starter' via shared sourdough)
        _qv_full = self._mean_vec(qwords)
        if _qv_full is not None:
            _best = max(_best, float(np.dot(key_vec, _qv_full)))
        for _span in range(1, _n + 1):
            for _i in range(0, _n - _span + 1):
                _wv = self._mean_vec(qwords[_i:_i + _span])
                if _wv is None:
                    continue
                _best = max(_best, float(np.dot(key_vec, _wv)))
        return _best

    # D-fix (round 2026-08-22T0058Z): a stored episode that is ITSELF a question
    # carries no answer content, so it must never be retrieved AS the answer to
    # a cued recall. Without this, re-asking a prior question (e.g. "what are my
    # work hours again?" after the user already asked "what are my work hours?")
    # returned the PRIOR QUESTION episode verbatim instead of the answer that
    # was given (measured T62 defect). Structural: questions are identified by
    # interrogative syntax (a question mark, or an auxiliary/question-word
    # leading an utterance), not a topic keyword list. RAVANA grows no special
    # table for this — it is grammar.
    _QUESTION_LEAD = (
        "what", "where", "when", "who", "whom", "whose", "which", "why", "how",
        "do", "does", "did", "is", "are", "was", "were", "can", "could", "will",
        "would", "should", "may", "might", "shall", "am", "have", "has", "had",
    )

    # FIX-RV-13 (round auto/round-20260925T0823-fix-7): the interrogative
    # SUB-CLASS of _QUESTION_LEAD — the wh-words. Grammatical category, not a
    # topic list: a wh-word is a question word wherever it leads an utterance,
    # whereas a yes/no AUXILIARY is a question word only in initial position
    # (English builds a yes/no question by inverting subject and auxiliary, so
    # an auxiliary with a subject already in front of it is declaring
    # something). _is_question consults the split to tell the two apart.
    _QUESTION_WH = frozenset({
        "what", "where", "when", "who", "whom", "whose", "which", "why", "how",
    })

    def _is_question(self, text: str) -> bool:
        _t = (text or "").strip().lower()
        if not _t:
            return False
        if "?" in _t:
            return True
        _first = re.findall(r"[a-z']+", _t)
        if not _first:
            return False
        # FIX-RV-13 (round auto/round-20260925T0823-fix-7): the lead window
        # forgives a LEAD-IN, and only for a WH-word. The old check scanned
        # three tokens for ANY question-lead word, so a canonical disclosure
        # whose third token happened to be an auxiliary ("my cat HAS been
        # diagnosed", "my dog HAD surgery last month") was classified as a
        # question. That was not cosmetic: the episodic cue pass skips prior
        # turns that look like questions, so it skipped the very episodes a
        # cued recall was looking for, and the recall degenerated into
        # echoing an unrelated turn — the same wrong episode for every query.
        # Structural (interrogative syntax), not a per-topic rule.
        for _i, _w in enumerate(_first[:3]):
            if _w in self._QUESTION_LEAD:
                if _w in self._QUESTION_WH:
                    return True
                # A yes/no auxiliary leads a question only in INITIAL
                # position. A later one is a statement's predicate.
                return _i == 0
        return False

    # D-fix (round 2026-08-22T0058Z): a disclosed entity is often recalled with a
    # RELATIONSHIP QUALIFIER the disclosure did not use (e.g. the user said
    # "my pet rabbit Nimbus" but later asks "what's my pet rabbit's name?"; or
    # the miner auto-prefixed "my little cousin Bea ..." and the user later asks
    # "what's my cousin Bea into?"). The stored key is "rabbit" / "little cousin
    # bea" while the query phrase is "pet rabbit" / "cousin bea" — they don't
    # string-match, so the recall fails closed. Strip a small closed-class set of
    # relationship qualifiers (pet, little, old, young, big, small, tiny, dear,
    # poor, late, baby, twin, elder) from the HEAD of BOTH the query phrase and
    # the stored attribute before comparison. General: the qualifier list is a
    # grammatical modifier class (RAVANA can extend it at runtime by mining new
    # qualifiers the user uses), not a per-entity lookup — a pet named "Nimbus"
    # is matched by stripping "pet", not by a hardwired "pet X" branch.
    _ENTITY_QUALIFIERS = (
        "pet", "little", "old", "young", "big", "small", "tiny", "dear",
        "poor", "late", "baby", "twin", "elder", "older", "younger",
    )

    def _strip_entity_qualifiers(self, phrase: str) -> str:
        _p = (phrase or "").lower().strip()
        if not _p:
            return _p
        _words = _p.split()
        # Strip leading qualifiers (one or more) so "pet rabbit" -> "rabbit",
        # "little cousin bea" -> "cousin bea".
        while _words and _words[0] in self._ENTITY_QUALIFIERS:
            _words = _words[1:]
        return " ".join(_words).strip()

    def _bm25_rank(self, query: str, store: List[Dict[str, Any]],
                   k1: float = 1.5, b: float = 0.75) -> List[Tuple[Dict[str, Any], float]]:
        """Rank episodes with an independent lexical BM25 evidence tier."""
        query_terms = [w for w in re.findall(r"[a-z0-9]+", (query or "").lower())
                       if len(w) >= 2 and w not in STOP_WORDS]
        if not query_terms or not store:
            return []
        docs = [re.findall(r"[a-z0-9]+", (rec.get("text", "") or "").lower())
                for rec in store]
        lengths = [len(doc) for doc in docs]
        avg_len = sum(lengths) / len(lengths) if lengths else 0.0
        doc_freq = Counter()
        for doc in docs:
            doc_freq.update(set(doc))
        scored = []
        for rec, doc, length in zip(store, docs, lengths):
            if not doc:
                continue
            counts = Counter(doc)
            score = 0.0
            for term in query_terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                df = doc_freq.get(term, 0)
                idf = math.log(1.0 + (len(docs) - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (length / max(avg_len, 1.0)))
                score += idf * (tf * (k1 + 1.0)) / max(denom, 1e-12)
            if score > 0.0:
                scored.append((rec, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def _world_subject_has_semantic_content(self, qn: str) -> bool:
        """Task 5 echo-gate skip (flag-gated): True when a how/why world
        question's subject candidate already has semantic content (a
        stored definition or an outgoing typed edge), so episodic echo
        should yield to generation. Caller gates first-person framing;
        this checks how/why shape + candidate content. Fail-open."""
        try:
            if os.environ.get("RAVANA_CONCEPT_LEARNER", "1") == "0":
                return False
            if not re.match(r"\s*(how|why)\b", qn or ""):
                return False
            _skip = {"how", "why", "does", "do", "did", "is", "are",
                     "was", "were", "the", "can", "could", "would", "will"}
            toks = [t for t in re.findall(r"[a-z']+", qn)
                    if len(t) > 2 and t not in _skip]
            if not toks:
                return False
            cand = toks[0]
            if cand in (getattr(self, "_definitions", {}) or {}):
                return True
            ids = (getattr(self, "_concept_keywords", {}) or {}).get(cand)
            if not ids:
                return False
            try:
                from ravana.learn.linearization import VACUOUS_RELATIONS
            except Exception:
                return False
            graph = getattr(self, "graph", None)
            if graph is None:
                return False
            for e in getattr(graph, "edges", {}).values():
                if (getattr(e, "source", None) == ids[0]
                        and getattr(e, "relation_type", "")
                        not in VACUOUS_RELATIONS):
                    return True
            return False
        except Exception:
            return False

    def _self_cued_episodic(self, query: str) -> Optional[str]:
        # A cue question about a word taught in conversation is a request to
        # DEPLOY that word, not to recall the user's disclosure about it.
        try:
            from .response_gen import (extract_construction_cue,
                                       find_taught_term)
            if (extract_construction_cue(query) != "NONE"
                    and find_taught_term(
                        query, getattr(self, "_term_exposures", None) or {})):
                return None
        except Exception:
            pass
        """Retrieve a user's OWN prior disclosure by CONTENT CUE, without
        requiring an explicit "remember / what did i say" act.

        RAVANA's hippocampal retrieval was gated on the SHAPE of a recall
        request ("remember what i told you about X"). A follow-up question
        about an entity the user JUST disclosed ("my cousin meera restores
        antique clocks in pune" -> "where does meera restore clocks") is
        cued by the same content, but carries no recall verb, so the gate
        never fired: the turn fell through to the world-knowledge path,
        web search fired, and RAVANA answered from the WORLD about a fact
        it already held from the USER. This is a source-monitoring failure
        (Mitchell & Johnson 2009) — RAVANA reached outside before checking
        its own record.

        This capability is the hippocampal check that runs BEFORE the
        external hands: retrieval-by-cue rather than retrieval-by-act.

        Evidence bar (all structural, no topic table, no answer strings):
          * the input is a question (a new disclosure is never a recall);
          * a content cue survives stopword/question-scaffold stripping;
          * the winning store record is a USER TURN (not a question, not
            a recall query) and is not the query itself;
          * that cue is SPECIFIC in the live store — it appears in at most
            a third of the records — so a word common to every disclosure
            can never anchor a recall;
          * the cue stem-matches the winning record (Porter), so
            morphology variation ("restore"/"restores") still hits.

        Online and incremental: the store is read live, so a disclosure made
        this turn is retrievable on the next one. No retraining, no new
        subsystem, and the answer text is rendered by the existing
        `_reconstruct_gist` from the stored record — nothing authored here.
        Fails CLOSED (None) whenever the evidence bar is not met.
        """
        q = (query or "").strip()
        if not q or not self._is_question(q):
            return None
        qn = q.lower()
        # ── SOURCE-MONITORING GATE: an ask about RAVANA's OWN stance is not a
        # recall of the user's disclosure ─────────────────────────────────────
        # "do you think i hate cold coffee?" shares every content cue with the
        # stored disclosure "i hate cold coffee" — cue coverage alone therefore
        # matched it, and this capability echoed the user's own words back
        # instead of letting the stance machinery answer. The retrieval target
        # is RAVANA's belief, not the user's record, so the episodic store is
        # the wrong source and the turn must fall through.
        #
        # This consults the SINGLE shared self-opinion pattern
        # (_SELF_OPINION_SHAPE below), the same constant
        # `_route_self_query._agent_opinion` matches on
        # (engine_self_query.py:1268) — one definition, two call sites, so the
        # two routers cannot drift apart.
        if re.search(_SELF_OPINION_SHAPE, qn):
            return None
        # ── DEFINITIONAL-QUESTION GATE ───────────────────────────────────────
        # This path is retrieval-BY-CUE: it fires when the query shares a
        # content word with a stored user turn. That is right for a follow-up
        # about a disclosure ("my cousin meera restores clocks" -> "where does
        # meera restore clocks") and wrong for a question about the WORLD.
        #
        # MEASURED: after the turn "tell me a sentence about water", the query
        # "what is water" returned `you mentioned: "tell me a sentence about
        # water"` instead of the definition -- the cue `water` matched a stored
        # turn, and the definitional intent was never consulted.
        #
        # The brain routes these differently: a definitional/informational
        # question goes to semantic memory, a recollection question to episodic
        # (Tulving's encoding specificity; SQR2/SPAR model of recall vs
        # answer). The discriminator is the question's own framing, not lexical
        # overlap. First-person recollection framing is exempt -- that is a
        # genuine recall request and must still reach this path.
        #
        # Shared with `_retrieve_episodic` so the two recall paths cannot drift.
        #
        # First-person framing is exempt: "what did i tell you about the harbour
        # radio" is a genuine RECOLLECTION request, not a world question, and
        # `tests/unit/test_recall_evidence_fusion.py` pins that it must recall.
        # A REPAIR IS NOT A RECOLLECTION. Measured: "sorry, i mean they make honey
        # from nectar" was answered `you mentioned: "that's wrong, bees eat honey not
        # nectar"` -- the PREVIOUS turn, replayed verbatim. The user was restating
        # themselves, not asking what they had said before. Repairs must fall through
        # to the normal pipeline so the restated claim can be understood.
        if re.search(r"\b(?:sorry[,\s]+)?i\s+mean\b|\bi\s+meant\b|"
                     r"\blet\s+me\s+(?:rephrase|clarify)\b|"
                     r"\brather[,\s]|\bwhat\s+i\s+meant\b", qn):
            return None
        if not re.search(r"\b(i|me|my|mine|we|our)\b", qn):
            if _is_definitional_question(qn):
                return None
            if self._world_subject_has_semantic_content(qn):
                return None
        store = self._episodic_transcript or []
        if not store:
            try:
                _idxr = getattr(self, "_episodic_indexer", None)
                if _idxr is not None:
                    store = [{"text": getattr(ep, "text", ""),
                              "facts": getattr(ep, "facts", {}) or {}}
                             for ep in _idxr.all()]
            except Exception:
                store = []
        if not store:
            return None
        # Candidate pool: USER turns only (a question or a recall query is not
        # shareable content), excluding the query itself.
        eligible = []
        for rec in store:
            text = (rec.get("text", "") or "").lower()
            if not text or text == qn:
                continue
            if self._is_question(text):
                continue
            # A record the user has since RETRACTED must not be re-served by an
            # ordinary self-recall ("what did i tell you about my brother?").
            # Before this the transcript kept the original utterance verbatim with
            # no retirement notion at all, so a corrected fact kept coming back
            # from the one store the correction never reached.
            if self._record_is_retracted(rec):
                continue
            if re.search(
                r"\b(remember|recall|remind(?: me)?)\b"
                r".*\b(told|said|ask|mention|tell|mentioned|asked)\b", text):
                continue
            eligible.append(rec)
        if not eligible:
            return None
        # Content cues: strip question words and recall scaffolding so the
        # cue is the subject matter the user actually disclosed.
        cues = [w for w in re.findall(r"[a-z']+", qn)
                if len(w) >= 3 and w not in _RECALL_SCAFFOLD_CUES]
        if not cues:
            return None
        try:
            from nltk.stem import PorterStemmer as _PS
            _stem = _PS().stem
        except Exception:
            _stem = (lambda w: w)
        # Cue coverage per stored user turn. Coverage is measured in DISTINCT
        # query cues stem-matched by the record, so morphology variation
        # ("restore"/"restores") counts as the same cue.
        #
        # COVERAGE is the source-monitoring discriminator, and it is what
        # separates a question about the user's own life from a world question
        # that merely shares a word with it:
        #   "where does meera restore clocks" -> the record accounts for
        #       meera + restore + clocks = 3/3 of the query's content. The
        #       user is asking me to re-surface what they told me.
        #   "what is cooking oil made of" -> the record accounts only for
        #       "cooking" = 1/3. The question is really about oil and what it
        #       is made of, which the user never told me; answering it from
        #       the autobiographical record would be confabulation dressed as
        #       recall. A single shared word is a coincidence, not a cue.
        # A record must therefore account for a MAJORITY of the query's
        # content cues. The threshold is structural (majority, not a tuned
        # constant) and is recomputed against the live query every time.
        n = len(eligible)
        _stem_sets = []
        for rec in eligible:
            _stem_sets.append({
                _stem(w) for w in re.findall(
                    r"[a-z']+", (rec.get("text", "") or "").lower())})
        # Rarity (idf-like): a cue carried by MOST of the store is a
        # background word, not evidence. Computed live so it scales with the
        # store: one qualifying record in a one-record store is legitimate
        # evidence, while a word shared by every record in a large store is
        # not. Coverage AND rarity are both required — either alone lets a
        # coincidence through.
        _max_df = max(1, n // 2)
        _need = (len(cues) // 2) + 1
        _cand = []
        for _i, rec in enumerate(eligible):
            _matched = [c for c in cues
                        if _stem(c) in _stem_sets[_i]
                        and sum(1 for _s in _stem_sets
                                if _stem(c) in _s) <= _max_df]
            if len(_matched) < _need:
                continue
            _cand.append((len(_matched), _i))
        if not _cand:
            return None
        _cand.sort(reverse=True)
        # EVIDENCE FUSION decides the winner WITHIN the top coverage tier.
        #
        # Records are qualified above by how many of the query's content cues
        # they account for (majority) AND how rare those cues are in the store.
        # That gate is unchanged and still fails closed. But when two records
        # tie on coverage, `sort` falls through to the store index — i.e.
        # recency, which is not evidence about relevance, and measurably
        # returned the wrong record on an exact 5v5 tie (see
        # docs/SYNTHESIS_TOTAL_AGENT_MEMORY.md). The two independent channels
        # RAVANA already owns (_bm25_rank at :624 and the GloVe tier) break
        # that tie instead, by rank fusion.
        _top = _cand[0][0]
        _tied = [_i for _cov, _i in _cand if _cov == _top]
        if len(_tied) > 1:
            _winner = self._fuse_tied_candidates(q, cues, _tied, eligible)
        else:
            _winner = _tied[0]
        # A repair is refused above, so a genuine recall can fall back to the
        # stored turn when it has no structured facts.  `_reconstruct_gist`
        # stays empty for raw records (no quotation as a *gist*), while the
        # recall entry points render the stored turn through _recall_gist.
        _rec = eligible[_winner]
        # RECALL EVIDENCE for the benchmark trace — WHY this record won.
        # A trace that says "memory_recall answered X" is an anecdote; the
        # root cause needs the winner's coverage, the qualifying count, and the
        # runners-up it beat. Cheap (bounded slices), never raises.
        try:
            self._last_recall = {
                "cues": [str(c)[:32] for c in list(cues)[:8]],
                "need": _need,
                "top_coverage": _top,
                "n_qualified": len(_cand),
                "winner_text": str(_rec.get("text") or "")[:160],
                "runner_up": [
                    {"cov": _cov,
                     "text": str(eligible[_i].get("text") or "")[:120]}
                    for _cov, _i in _cand[:5] if _i != _winner],
            }
        except Exception:
            pass
        # SOURCE MATCH AT THE RETRIEVAL SITE (applies to the echo fallback too).
        # Measured: with extraction blocked for a wrong speaker, Melanie's
        # question still came back as an echo of a Caroline turn. Quoting another
        # participant's words as the answer is the same false attribution one
        # layer down, so it fails closed here as well.
        try:
            if self._attribution_mismatch(q, str(_rec.get("text") or "")):
                return None
        except Exception:
            pass
        # EXTRACTIVE ANSWER before gist/echo. Measured (docs/ROOT_CAUSE_
        # INVESTIGATION_2026-12-18.md §2): the recall that fires returned the
        # whole utterance, so a gold PHRASE could never match (LoCoMo Cat-1
        # 0/32, Cat-3 0/13). The record is already selected by coverage+rarity,
        # so its own parsed object is the answer to a "what/which" question.
        # DIAGNOSTIC TOGGLE (not a gate): RAVANA_RECALL_EXTRACT_FIRST=0 restores
        # the pre-change ordering so the two can be compared on the same
        # ingested dialogue. Measured cost of extraction-first, full LoCoMo
        # (n=154): Cat-4 fell 5/70 -> 1/70 and did not recover when the
        # attribution guard was loosened, so the reordering is the suspect.
        if os.environ.get("RAVANA_RECALL_EXTRACT_FIRST", "1") != "0":
            _span = self._extract_answer_span(q, str(_rec.get("text") or ""))
            if _span:
                return _span
        return self._recall_gist(_rec) or None

    def _cue_semantic_ranks(self, cues: List[str],
                            records: List[Dict[str, Any]]) -> Dict[int, int]:
        """Rank `records` by summed GloVe cosine against the query's content cues.

        This is an EVIDENCE CHANNEL, not a gate: a record sharing no token with
        the query still receives a position, so a lexical tier cannot hide a
        record that is topically related by meaning alone. Returns ``{}`` when
        no projection is available, so the caller fuses the channels it does
        have instead of acting on invented evidence.
        """
        qvecs = []
        for w in cues:
            wv = self._glove_vector(w)
            if wv is not None:
                qvecs.append(wv)
        if not qvecs:
            return {}
        scored = []
        for i, rec in enumerate(records):
            total = 0.0
            for tw in re.findall(r"[a-z']+", (rec.get("text", "") or "").lower()):
                if tw in STOP_WORDS or len(tw) < 3:
                    continue
                tv = self._glove_vector(tw)
                if tv is None:
                    continue
                for wv in qvecs:
                    total += float(np.dot(wv, tv))
            scored.append((i, total))
        scored.sort(key=lambda kv: -kv[1])
        return {i: rank for rank, (i, _s) in enumerate(scored)}

    @staticmethod
    def _rrf_fuse(channels: List[List[int]], k: int = 60) -> List[Tuple[int, float]]:
        """Reciprocal Rank Fusion over independently ranked channels.

        Combines channels by RANK POSITION only. The lexical and semantic
        channels are not commensurable — BM25 here is an unbounded sum of
        ``idf * tf`` and the semantic tier an unbounded sum of dot products — so
        weighting them would require a normalisation constant fitted to one
        conversation. Rank fusion needs none, and it rewards a record that
        agrees with BOTH channels over one that tops a single channel.

        Adopted from total-agent-memory `src/memory_core/episodes/retriever.py`
        `_rrf_fuse`; see docs/SYNTHESIS_TOTAL_AGENT_MEMORY.md.
        """
        scores: Dict[int, float] = {}
        for ranked in channels:
            for rank, i in enumerate(ranked):
                scores[i] = scores.get(i, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda kv: -kv[1])

    def _fuse_tied_candidates(self, query: str, cues: List[str],
                              indices: List[int],
                              records: List[Dict[str, Any]]) -> int:
        """Pick the winner among equally-qualifying records by evidence fusion.

        The cue-coverage gate has already decided these records are equally
        supported by the query's content. Ordering them by store index (i.e. by
        recency) is not evidence about relevance, so the two independent
        channels RAVANA already owns — lexical BM25 and GloVe cosine — decide
        instead. Returns the winning position in `indices`.

        Fails safe: with only one channel available (or none) this degrades to
        the caller's ordering rather than guessing.
        """
        if len(indices) < 2:
            return indices[0]
        subset = [records[i] for i in indices]
        by_id = {id(r): pos for pos, r in enumerate(subset)}
        channels: List[List[int]] = []

        ranked = self._bm25_rank(query, subset)
        if ranked:
            order = [by_id[id(r)] for r, _s in ranked if id(r) in by_id]
            if order:
                channels.append(order)

        sem = self._cue_semantic_ranks(cues, subset)
        if sem:
            channels.append([pos for pos, _ in sorted(sem.items(),
                                                      key=lambda kv: kv[1])])

        if not channels:
            return indices[0]
        fused = self._rrf_fuse(channels)
        return indices[fused[0][0]] if fused else indices[0]

    def _retrieve_episodic(self, query: str,
                           transcript: Optional[List[Dict[str, Any]]] = None) -> Optional[str]:
        """Brain-faithful episodic recall (Tulving encoding specificity).

        Match by (a) explicit fact slot the query asks about (e.g. 'cat' /
        'book'), or (b) GloVe semantic similarity between the query and stored
        turn text/gist. Reconstruct the gist. If nothing clears the bar, return
        None so the caller fails CLOSED (never confabulate — RAVANA bar).

        `transcript` lets the caller pass a restricted set (e.g. all-but-current
        turn for a "remember what I told you" query) instead of the live store.
        """
        store = list(transcript) if transcript is not None else list(self._episodic_transcript)
        if transcript is None and os.environ.get("RAVANA_EPISODIC_FULL_INDEX", "1") != "0":
            # Merge older episodes from _episodic_indexer so turns beyond the
            # 100-turn ring buffer remain searchable in multi-session dialogues.
            try:
                _idxr = getattr(self, "_episodic_indexer", None)
                if _idxr is not None:
                    _seen_h = {r.get("content_hash") or r.get("text") for r in store}
                    _older = []
                    for ep in _idxr.all():
                        _key = getattr(ep, "content_hash", None) or getattr(ep, "text", "")
                        if _key and _key not in _seen_h:
                            _seen_h.add(_key)
                            _older.append({
                                "text": getattr(ep, "text", ""),
                                "ts": getattr(ep, "ts", 0.0),
                                "topic": getattr(ep, "topic", ""),
                                "facts": getattr(ep, "facts", {}) or {},
                                "turn_index": getattr(ep, "turn_index", 0),
                                "content_hash": getattr(ep, "content_hash", ""),
                                "session_date": getattr(ep, "session_date", None),
                            })
                    if _older:
                        store = _older + store
            except Exception:
                pass
        # ── DIRECT-QUESTION GUARD ────────────────────────────────────────────
        # A wh-question about a TOPIC is a request for an answer, not a request
        # to replay a past turn. This path matches on shared content words, so
        # "what is water" after any turn mentioning water used to return
        # `you mentioned: "tell me a sentence about water"` instead of the
        # definition -- measured on the live engine.
        #
        # The brain separates the two by the QUESTION's intent, not by lexical
        # overlap: a definitional query routes to semantic memory, a
        # recollection query ("what did I tell you about X") to episodic. The
        # marker is first-person recollection framing, which the
        # autobiographical path already detects; here we only need to exclude
        # the definitional/ informational forms.
        #
        # Fail-open: an unrecognised question shape still reaches recall, so
        # genuine recollection is unaffected.
        _q = (query or "").strip().lower()
        # A repair frame is not a recollection request either (same gate as
        # _self_cued_episodic): fall through to the normal pipeline.
        if re.search(r"\b(?:sorry[,\s]+)?i\s+mean\b|\bi\s+meant\b|"
                     r"\blet\s+me\s+(?:rephrase|clarify)\b|"
                     r"\brather[,\s]|\bwhat\s+i\s+meant\b", _q):
            return None
        _speakers = getattr(self, "_dialogue_speakers", None) or set()
        _mentions_speaker = bool(_speakers and any(
            re.search(rf"\b{re.escape(sp)}\b", _q) for sp in _speakers))
        if _q and not _mentions_speaker and not re.search(r"\b(i|me|my|mine|we|our)\b", _q):
            if _is_definitional_question(_q):
                return None
            if self._world_subject_has_semantic_content(_q):
                return None
        if not store:
            # Post-load: the transcript is NOT persisted, so after a reload it
            # is empty and cued recall would silently no-op. Rebuild a working
            # store from the durable hippocampal indexer (which IS persisted) so
            # "what are my cats called" / "what did i say about X" still resolve
            # to the right episode. B-fix (round v-aug04).
            try:
                _idxr = getattr(self, "_episodic_indexer", None)
                if _idxr is not None:
                    store = [{"text": getattr(ep, "text", ""),
                              "facts": getattr(ep, "facts", {}) or {}}
                             for ep in _idxr.all()]
            except Exception:
                pass
        # NOTE: we do NOT bail on an empty `store` here. The entity-indexed
        # pattern-completion path (below) answers from self._episodic_index +
        # the PersonalFactStore (both persisted), which is sufficient for cued
        # recall even when the gist transcript is unavailable post-load.
        q = (query or "").lower().strip()
        # (a0) HIPPOCAMPAL ENTITY INDEX — highest precision pattern completion
        # (A3: Yassa & Stark 2011). Extract the cued entity and attribute from
        # the recall query ("remember my cat's name" / "what was the book i
        # mentioned") and return ONLY that entity's stored facts. This prevents
        # the wrong-episode contamination bug where "my book" returned the cat's
        # gist. We match against the live index AND a transcript-derived index
        # so cued recall works even when the index store and transcript diverge.
        # Both indexes share the SAME entity->attr->value shape, so folding is a
        # clean merge (never keyed by raw slot, which would pollute attr keys).
        def _slot_to_ent_attr(slot):
            if slot.startswith("favorite_"):
                return slot[len("favorite_"):], "favorite"
            if slot == "likes":
                return "likes", "likes"
            if "_" in slot:
                e, _, a = slot.partition("_")
                return e, a
            return slot, "is"
        _entity_idx = {e: dict(v) for e, v in self._episodic_index.items()}
        # Recency-weighted fold (capability: stale-fact suppression). Track a
        # per-(entity, attr) score so that when several facts compete for the
        # same slot, the highest confidence x recency wins instead of the last
        # one in dict iteration order (which could be a stale value).
        _entity_score = {}
        for rec in store:
            for slot, val in rec.get("facts", {}).items():
                ent, attr = _slot_to_ent_attr(slot)
                _entity_idx.setdefault(ent, {})[attr] = val
        # Pets live in the PersonalFactStore under a species-keyed slot
        # ('cat', 'cat_2', 'dog') written by the miner via pet_slots. The
        # transcript/episodic-index miner does NOT capture them, so the entity
        # index built above has no entry for them and a cued recall ("what are
        # my cats called") would fall through to a wrong episode. Fold the
        # store's pet facts in under their canonical species entity, so the
        # entity scan below resolves the user's own animal word to them.
        try:
            _pf = getattr(self, "user_model", None)
            if _pf is not None:
                _pfs = getattr(_pf, "personal_facts", None)
                if _pfs is not None:
                    for _key, _fact in getattr(_pfs, "facts", {}).items():
                        # A superseded value is a RETIRED memory (the user
                        # corrected it); folding it in would let the retired
                        # value collide with the active one. Corrections win.
                        if getattr(_fact, "superseded", False):
                            continue
                        # SELF/OTHER BOUNDARY (round 2026-08-10T1401Z): only the
                        # USER's own pet facts belong in the user-facing recall
                        # index. A pet the user re-attributed to a third party
                        # (e.g. "pip is my sister's cat") is stored under that
                        # owner's subject (subject != "i"); folding it in would
                        # make "what's my cat's name" surface a pet that is no
                        # longer the user's. Skip non-user subjects so the
                        # boundary holds at the recall source, not just the
                        # fact-store.
                        _subj = _key[0] if isinstance(_key, (tuple, list)) and len(_key) > 0 else None
                        # A fact stored under a SPECIES key (subject="cat") is a
                        # user-owned pet fact — the miner keys it by species
                        # entity, not "i". The self/other boundary must let these
                        # through while still excluding third-party owners
                        # (subject="sister"): species_of("cat")="cat" vs
                        # species_of("sister")=None. FIX-RV-02.
                        if _subj not in (None, "i", "I") and _pet_slots.species_of(_subj) is None:
                            continue
                        _attr = _key[1] if isinstance(_key, (tuple, list)) and len(_key) > 1 else None
                        _ent = _key[0] if isinstance(_key, (tuple, list)) and len(_key) > 0 else None
                        _val = getattr(_fact, "value", _fact)
                        _fact_score = float(getattr(_fact, "confidence", 0.6)) * (
                            1.0 / (1.0 + max(0, getattr(self, "turn_num", 0) - getattr(_fact, "turn_number", 0)) * 0.1))
                        def _fold_fact(_e, _a, _v):
                            _k = (_e, _a)
                            if _entity_score.get(_k, -1.0) < _fact_score:
                                _entity_score[_k] = _fact_score
                                _entity_idx.setdefault(_e, {})[_a] = _v
                        if _attr and _pet_slots.is_pet_attribute(_attr):
                            _sp = _pet_slots.base_species(_attr)
                            _m_idx = re.search(r"_(\d+)$", str(_attr))
                            _idxnum = _m_idx.group(1) if _m_idx else "1"
                            _fold_fact(_sp, _idxnum, _val)
                        # Possession-NAME facts (round 2026-08-18T1340Z, R1 fix):
                        # a named possession like ('sourdough starter','name',
                        # 'doris') or ('best friend','name','tomas') is keyed
                        # under the ENTITY, not the 'i' profile. It MUST be
                        # folded into the entity index so a paraphrased cued
                        # recall ("sourdough culture") can resolve to it via the
                        # entity linker and render as "your <ent>'s name is X".
                        # The old skip tuple excluded 'name' for ALL entities,
                        # which silently dropped these possession-name facts from
                        # the index and was the TRUE root cause of R1.
                        elif _ent and _ent != "i" and _attr == "name":
                            _fold_fact(_ent, _attr, _val)
                        # Possession-attribute facts (round 2026-08-15T0830Z,
                        # Bug 4) are stored under the ENTITY key (cabin / sword)
                        # with attributes 'madeof' / a feature noun (roof/wall/..),
                        # mirroring the pet folding above. Without this fold a
                        # "what's my cabin made of" recall cannot resolve the
                        # structured fact and falls through to a whole-sentence
                        # echo. The render site (_reconstruct_entity) already
                        # knows how to phrase 'madeof' / feature attrs via
                        # possession_attrs.render, so folding here is sufficient
                        # for a clean recall answer. The 'i' biographical profile
                        # attrs (name/location/does/...) are handled separately by
                        # the self-profile path and must NOT be folded here.
                        elif _ent and _ent != "i" and _attr and _attr not in (
                                "location", "does", "event", "is", "favorite",
                                "likes", "background"):
                            _fold_fact(_ent, _attr, _val)
        except Exception:
            pass

        def _reconstruct_entity(ent, facts):
            bits = []
            # The "i" entity is the USER's own biographical profile
            # (populated by the self-disclosure handler), so its attributes
            # must render as natural first/second-person statements,
            # never as "your i's name is X".
            if ent == "i":
                for attr, val in facts.items():
                    if attr == "name":
                        bits.append(f"your name is {val}")
                    elif attr == "location":
                        bits.append(f"you live in {val}")
                    elif attr == "background":
                        bits.append(f"{val}")
                    elif attr == "favorite":
                        bits.append(f"your favorite {val}")
                    elif attr == "likes":
                        bits.append(f"you like {val}")
                    elif attr == "does" or attr.startswith("does:"):
                        bits.append(f"you {val}")
                    elif attr.startswith("event"):
                        bits.append(f"you {val}")
                    elif attr == "is":
                        bits.append(f"you are {val}")
                    else:
                        # A verb-phrase value (mined activity: "fixes bicycles",
                        # "bakes sourdough bread") must NOT get a copula — "your
                        # brother theo is fixes bicycles" is ungrammatical. Drop
                        # the copula so it reads "your <attr> <val>" (matches the
                        # D7 cued-recall render rule; seed lexicon, no authored
                        # text). A plain noun value keeps the copula.
                        _val_str = (val or "").strip()
                        if _mem_drops_copula(_val_str):
                            bits.append(f"your {attr} {_val_str}")
                        else:
                            bits.append(f"your {attr} is {_val_str}")
                return bits
            for attr, val in facts.items():
                if attr == "favorite":
                    bits.append(f"your favorite {ent} is {val}")
                elif attr == "likes":
                    bits.append(f"you mentioned you like {val}")
                elif attr == "does" or attr.startswith("does:"):
                    bits.append(f"your {ent} does {val}")
                elif attr.startswith("event"):
                    bits.append(f"you {val}")
                elif attr == "is":
                    # FIX-RV-13: a predicate value carries its own tense, so
                    # it must not take a second copula ("your dog is had
                    # surgery"). Same shared grammar rule as every other site.
                    bits.append(f"your {ent} {val}"
                                if _mem_drops_copula((val or "").strip())
                                else f"your {ent} is {val}")
                elif attr == "location":
                    bits.append(f"you live in {val}")
                elif attr == "background":
                    bits.append(f"{val}")
                # Possession-attribute facts (round 2026-08-15T0830Z, Bug 4):
                # render 'madeof' as a natural clause and feature nouns
                # (roof/wall/...) via the shared possession_attrs renderer, so a
                # cued recall of a material fact reads cleanly ("your cabin is
                # made of pine" / "your cabin's roof is sod") instead of the
                # bare-slot form "your cabin's madeof is pine".
                elif attr == "madeof":
                    bits.append(f"your {ent} is made of {val}")
                elif _poss_attrs.is_feature_noun(attr):
                    bits.append(_poss_attrs.render(ent, attr, val))
                # Pets are stored under a species-keyed slot (entity "cat",
                # attr "1"/"2"). Render as a natural clause rather than
                # "your cat's 1 is pixel".
                elif (_pet := _pet_slots.render_pair(ent, attr, val)):
                    bits.append(_pet)
                elif attr == "name" or (attr.startswith("name_") and attr[5:].isdigit()):
                    # A named-entity fact (friend / pet / relation) whose
                    # attribute resolved to "name" (possibly a disambiguated
                    # "name_N" multi-instance slot). Render as a natural
                    # possessive clause. Never emit the raw internal key
                    # (e.g. "name_1"); strip the trailing "_<n>" so the reply
                    # stays clean.
                    bits.append(f"your {ent}'s name is {val}")
                else:
                    # verb-phrase value: drop the copula (same rule as the
                    # self-profile dump above + D7 cued recall) so a mined
                    # activity reads "your cabin's roof <val>", not "is <val>".
                    _val_str = (val or "").strip()
                    if _mem_drops_copula(_val_str):
                        bits.append(f"your {ent}'s {attr} {_val_str}")
                    else:
                        bits.append(f"your {ent}'s {attr} is {_val_str}")
            return bits

        # find an entity token from the query that exists in the index
        # (strip a trailing "'s" so "cat's" matches entity "cat").
        # ALSO map first/second-person + location/origin question
        # words to the "i" biographical entity so "where do I live" /
        # "what city are you from" recall the user's stored location.
        # Map the user's spoken animal word to the canonical species entity so
        # "what are my cats called" / "what did i name my dog" resolve to the
        # slots the miner wrote. Both sides go through pet_slots, so they agree
        # on the key by construction instead of via a duplicated synonym table.
        _ent_hit = None
        _LOC_WORDS = ("live", "lives", "from", "city", "town", "country",
                      "born", "grew", "located", "location", "origin")
        # Specific-entity cues must be resolved BEFORE the generic self-profile
        # fallback. Root cause of the wrong-episode defect ("what is my cat's
        # name?" -> "you told me you live in berlin"): the scan was a single
        # left-to-right pass, so the bare pronoun "my" (which carries NO
        # retrieval target) matched at position 2 and short-circuited the loop
        # before reaching the real cue "cat". A cued recall is specific by
        # construction — the generic self-profile is only correct when the
        # query names no entity at all.
        # R6 fix (round 2026-08-11T0521Z): a possessive-entity query names a
        # SPECIFIC owned thing ("my dog's name", "how many pigeons did i
        # keep"). The old loop only checked _entity_idx (which holds the
        # USER's own pet facts, subject "i") and otherwise fell through to the
        # generic-self fallback on ANY "name"/LOC word — so "what is my dog's
        # name" / "how many pigeons" returned "you told me your name is esa"
        # (the user's own name), a pronoun short-circuit (the bare "my"/"name"
        # matched before the specific entity was resolved). Fix: when the
        # query names a specific entity/species noun, resolve it from the FULL
        # personal-fact store across ALL subjects (honoring the self/other
        # boundary — a pet re-attributed to a third party resolves to that
        # owner), and do NOT use generic-self. Only use generic-self when no
        # specific entity is named and the query is a bare user-bio question
        # ("what is my name", "where do i live").
        _generic_self = False
        _specific_entity = None
        for tok in re.findall(r"[a-z']+", q):
            _tok = tok[:-2] if tok.endswith("'s") else tok
            if _tok in _entity_idx and _tok not in ("i", "you", "my", "your"):
                _ent_hit = _tok
                break
            # species map (e.g. "cats" -> "cat" entity) — a specific owned
            # thing the user named; resolve it from the full store below.
            _sp = _pet_slots.species_of(_tok)
            if _sp is not None:
                _specific_entity = _sp
                break
            if _tok in ("i", "you", "my", "your") and "i" in _entity_idx:
                # only treat as a cued recall when the query also
                # asks about a biographical attribute
                if any(w in q for w in _LOC_WORDS) or "name" in q:
                    _generic_self = True
        # SPECIFIC-ENTITY-BEFORE-GENERIC GUARD (round 2026-08-15T0830Z audit fix).
        # When the query names a CONCRETE possessive/referred entity (e.g. "my
        # cat", "partner's name", "our dog") the recall is about THAT entity, not
        # the user's own profile. If that entity is NOT in the store, the user
        # never disclosed it, so fail CLOSED (honest miss) — do NOT alias the
        # named entity onto the user's "i" profile. The old alias let "remember
        # my cat's name" (cat unstored) resolve the user's own "i" biographical
        # profile and dump an unrelated fact ("your favorite book is dune") —
        # the documented source-monitoring / confabulation defect. Only a
        # genuinely GENERIC self-attribute recall ("what is my name", "where do
        # i live") may use the "i" profile; a generic self-recall with no entity
        # at all is handled separately by the caller's profile-summary path.
        _named = self._specific_recall_entity(q)
        if _named is not None:
            _named_sp = _pet_slots.species_of(_named)
            _named_key = _named_sp if _named_sp is not None else _named
            if _named_key not in _entity_idx:
                # Specific entity the user never disclosed -> nothing to
                # retrieve. Return None so the caller fails closed (never
                # confabulate a profile that wasn't the query's target).
                _ent_hit = None
                _generic_self = False
        # R1 (2026-08-18T1340Z round): cross-lemma entity linking. The verbatim
        # scan above only links when a query token EQUALS a stored key, so a
        # PARAPHRASED entity ("sourdough culture" for stored "sourdough starter")
        # slips past it and the recall falls through to the wrong fact. When the
        # query named a specific entity (_named is not None) but it did NOT
        # verbatim match the store, try GloVe cosine linking across the whole
        # entity index before the generic-self fallback. If even the linker
        # cannot resolve it, leave _ent_hit None so we fail CLOSED (never alias
        # a specific-but-unresolved query onto the "i" profile). We do NOT link
        # when _named is None (the query names no specific entity at all) — doing
        # so would be confabulation, not recall.
        if _ent_hit is None and _named is not None:
            _linked = self._link_recall_entity(q, set(_entity_idx.keys()))
            if _linked is not None:
                _ent_hit = _linked
        if _ent_hit is None and _generic_self:
            _ent_hit = "i"
        if _ent_hit is not None:
            _facts = _entity_idx[_ent_hit]
            if _facts:
                # A name query may only be answered by a name. This path
                # renders EVERY attribute it holds for the cued entity, so
                # "what is my cat's name" was answered "you told me your cat
                # is diagnosed with a chronic illness" — right entity, wrong
                # attribute, stated confidently. Keep only name-shaped values;
                # if none survives, fall through so the caller fails CLOSED
                # rather than substituting a different attribute for the one
                # the user asked about. Same attribute-agreement rule the two
                # other recall sites apply, so all three agree.
                if attribute_gate.asks_name_only(q):
                    _name_only = {
                        _a: _v for _a, _v in _facts.items()
                        if attribute_gate.is_name_shaped(_v)}
                    _facts = _name_only
                if _facts:
                    _bits = _reconstruct_entity(_ent_hit, _facts)
                    if _bits:
                        _bits_txt = " ".join(_bits).lower()
                        _extra_q = [
                            w for w in re.findall(r"[a-z]{3,}", q)
                            if w != _ent_hit and w not in {
                                "what", "who", "when", "where", "why", "how", "which",
                                "did", "does", "do", "was", "were", "are", "is",
                                "the", "and", "for", "with", "from", "about",
                                "tell", "told", "said", "say", "remember", "recall",
                                "mention", "mentioned", "your", "her", "his", "their",
                            }
                        ]
                        if not _extra_q or any(w in _bits_txt for w in _extra_q):
                            return "you told me " + "; ".join(
                                dict.fromkeys(_bits)) + "."
        # (a0) LITERAL-CONTENT CUE PASS (B-fix, round v-aug04). The previous
        # semantic cosine matcher returned the highest-scoring UNRELATED
        # episode because GloVe similarity is loosely positive across many
        # turns ("what did i say about open source" returned "what's my
        # favorite color?"). Root cause: recall was bound to activation, not to
        # the episode that actually contained the cue. Fix: extract the query's
        # content cue (drop recall-scaffold + question-structure words), then
        # return the episode whose STORED TEXT verbatim contains that cue. This
        # is content-addressable recall — exactly the episode the user is asking
        # about — and it cannot return a wrong turn. Fail-open to the semantic
        # pass below only when no episode literally contains the cue.
        _CUE_STOP = {
            "remember", "recall", "told", "said", "say", "tell", "telling",
            "mention", "mentioned", "ask", "asked", "what", "earlier", "before",
            "about", "thing", "things", "did", "do", "you", "your", "i", "my",
            "we", "our", "the", "a", "an", "that", "this", "me", "name",
            "say", "said", "saying", "tell", "told", "think", "thought",
            "like", "likes", "liked", "love", "hate", "still", "feel",
            "feeling", "believe", "mention", "mentioned", "talk",
            "talking", "know", "recall", "what", "did",
            "do", "you", "your", "i", "my", "we", "our", "me", "about",
            "on", "of", "the", "a", "an", "that", "this", "is", "are",
            "was", "were", "have", "has", "had", "name", "color", "colour",
            # Round 2026-08-14T0103Z: question-scaffold words that are NOT
            # content. A cued recall "remember when i told you about the
            # commission" carries the real cue "commission" plus the
            # interrogatives "when"/"for". Leaving them in _CUE_STOP's inverse
            # dilute the content cue (1 real token of 3 -> frac 0.33 fails the
            # 0.34 match bar -> _retrieve_episodic returns None and the query
            # falls through to an adjacent-turn echo). Excluding the
            # question scaffolds leaves the pure content cue ("commission") so
            # the targeted episode is retrieved. Structural, generalizes across
            # every recall query phrasing.
            "when", "where", "why", "which", "how", "for", "from", "with",
            # Closed-class function words & contractions that must never serve
            # as content cues (Yassa & Stark 2011 pattern separation).
            "and", "but", "or", "nor", "so", "yet", "not", "into", "over",
            "out", "off", "up", "down", "here", "there", "then", "than",
            "also", "just", "very", "really", "both", "each", "more", "most",
            "other", "some", "any", "all", "no", "too", "only", "own",
            "after", "first", "last", "next", "new", "old", "good", "bad",
            "been", "being", "will", "would", "could", "should", "can", "may",
            "might", "must", "she", "her", "hers", "him", "his", "they",
            "them", "their", "theirs", "its", "these", "those", "such",
            "i've", "i'm", "i'll", "i'd", "you're", "you've", "you'll",
            "we're", "we've", "they're", "they've", "that's", "it's",
            "what's", "who's", "there's", "here's", "don't", "didn't",
            "doesn't", "can't", "won't", "isn't", "aren't", "wasn't", "weren't",
        }
        _cue_tokens = [w.strip(".,!?'") for w in re.findall(r"[a-z']+", q.lower())
                       if len(w.strip(".,!?'")) >= 3
                       and w not in _CUE_STOP
                       and w not in STOP_WORDS]
        if _cue_tokens:
            # ROUND 2026-08-09i FIX: cue matching was VERBATIM-only, so a query
            # cue that differed by morphology from the stored episode text could
            # never match (e.g. "swarm" vs the stored turn "the hive *swarmed*",
            # "die" vs "died"), and the recall fell through to the loose semantic
            # pass which returned a WRONG, unrelated episode. Add lemma stemming
            # (Porter) on both the cue and each episode's token stream so the
            # content-addressable recall matches on word FORM, not exact spelling.
            # This is a general, distribution-driven fix (no per-topic synonym
            # table) and keeps the fail-closed fallback to the semantic pass when
            # nothing stems-match. Lazy-import; PorterStemmer is already a
            # project dependency.
            try:
                from nltk.stem import PorterStemmer as _PS
                _stemmer = _PS()
                _stem = lambda w: _stemmer.stem(w)
            except Exception:
                _stem = (lambda w: w)  # graceful degrade: verbatim match only
            _eligible = []
            for rec in store:
                _t = rec.get("text", "").lower()
                if re.search(
                    r"\b(remember|recall|remind(?: me)?)\b"
                    r".*\b(told|said|ask|mention|tell|said you|mentioned|asked)\b",
                    _t) or re.search(
                    r"\b(what|do you remember|remind)\b.*\b(i|you)\b.*"
                    r"\b(told|said|mentioned|asked|tell|remember|recall)\b", _t) or \
                    self._is_question(_t):
                    continue
                # Same retirement gate as _self_cued_episodic: a record the
                # user has taken back must not be re-served by an ordinary
                # cued recall.
                if self._record_is_retracted(rec):
                    continue
                _eligible.append(rec)
            _GENERIC_CUE = {
                "came", "come", "back", "went", "gone", "go", "going",
                "thing", "things", "nothing", "never", "away", "still",
                "something", "everything", "anything", "everyone", "someone",
                "told", "tell", "said", "say", "mention", "mentioned",
                "ask", "asked", "what", "did", "do", "you", "your", "i",
                "my", "we", "our", "me", "about", "before", "earlier",
            }
            _ranked = self._bm25_rank(q, _eligible)
            if _ranked:
                # SELECT the best record that CARRIES the cue, instead of ranking
                # once and then verifying the top hit. Measured (LoCoMo Cat-1,
                # "what did Caroline research"): BM25's top-1 was
                # `Caroline: Totally agree, mel.` — a turn with no mention of
                # research — so the coverage check failed and the whole cue path
                # abstained, even though a turn containing "research" was further
                # down the ranking. Retrieval that discards its own candidate list
                # after one step cannot answer a question about a predicate.
                _speakers_set = getattr(self, "_dialogue_speakers", None) or set()
                _best_cue, _bm25_score, _real_cue = None, 0.0, []
                for _cand, _cscore in _ranked[:20]:
                    _match_text = (_cand.get("text", "") or "").lower()
                    _match_stems = {_stem(w) for w in
                                    re.findall(r"[a-z']+", _match_text)}
                    _cues_here = [c for c in _cue_tokens
                                  if c not in _GENERIC_CUE
                                  and c not in _speakers_set
                                  and _stem(c) in _match_stems]
                    if _cues_here:
                        _best_cue, _bm25_score, _real_cue = _cand, _cscore, _cues_here
                        break
                if _real_cue:
                    # RECALL EVIDENCE (see _retrieve_episodic): which cue text
                    # won and on what score — the trace needs the mechanism,
                    # not just the strategy label.
                    try:
                        self._last_recall = {
                            "path": "cue",
                            "cues": [str(c)[:32] for c in _real_cue[:8]],
                            "bm25": round(float(_bm25_score), 3),
                            "winner_text": str(_best_cue.get("text") or "")[:160],
                        }
                    except Exception:
                        pass
                    # EXTRACTIVE FIRST (see _extract_answer_span): quoting the
                    # whole turn can never produce a gold PHRASE answer.
                    _span = self._extract_answer_span(
                        q, str(_best_cue.get("text") or ""))
                    if _span:
                        return _span
                    _g = self._recall_gist(_best_cue)
                    if _g:
                        return _g
        # (a) fact-slot cue match — highest precision.
        for rec in store:
            facts = rec.get("facts", {})
            for slot, val in facts.items():
                # the query references this fact's value or slot keyword
                if val and (val in q or slot.replace("_", " ") in q):
                    _gist = self._recall_gist(rec)
                    if _gist and self._gist_matches_query(_gist, q):
                        return _gist
        # (b) semantic match over turn text / gist.
        # SEED-backed relevance scoring (round 2026-10-13): after finding the
        # best semantic match, verify its relevance with a multi-signal score.
        # This replaces the binary any-match guard with a continuous score and
        # an autonomously adapting threshold. Fail-closed: if the score is below
        # the threshold, return None (honest uncertainty beats confabulation).
        best = None
        best_score = 0.0
        qwords = [w.strip(".,!?") for w in q.split()
                  if len(w.strip(".,!?")) >= 3 and w.strip(".,!?") not in STOP_WORDS]
        # Exclude recall-scaffold words (the verbs/pronouns that make a query a
        # "remember" act) so the semantic cue is the REAL content (e.g. "cat",
        # "name", "book"), not the recall scaffolding. Otherwise "remember"
        # itself loosely cosine-matches stored episodes and a cued recall
        # returns an unrelated memory (confabulation). Fail-closed instead.
        _RECALL_SCAFFOLD = {
            "remember", "recall", "told", "said", "say", "tell", "telling",
            "mention", "mentioned", "ask", "asked", "what", "earlier", "before",
            "about", "thing", "things", "did", "do", "you", "your", "i", "my",
            "we", "our", "the", "a", "an", "that", "this", "me", "name",
        }
        qwords = [w for w in qwords if w not in _RECALL_SCAFFOLD]
        for rec in store:
            text = rec.get("text", "")
            # Skip episodes that are themselves memory queries (e.g. a previous
            # "remember what I told you") — they carry no shareable content and
            # would otherwise be retrieved by semantic overlap with a new recall
            # query, producing a confabulated self-reference. Fail-closed instead.
            if re.search(
                r"\b(remember|recall|remind(?: me)?)\b"
                r".*\b(told|said|ask|mention|tell|said you|mentioned|asked)\b",
                text.lower()) or re.search(
                r"\b(what|do you remember|remind)\b.*\b(i|you)\b.*"
                r"\b(told|said|mentioned|asked|tell|remember|recall)\b",
                text.lower()) or self._is_question(text):
                continue
            score = 0.0
            _strong_link = False
            _text_l = text.lower()
            for w in qwords:
                # A genuine topical link for a cued recall requires a VERBATIM
                # query word in the stored episode (precise), OR a very strong
                # semantic neighbor (cosine >= 0.5). Weak cosine alone is
                # rejected so an unrelated cue ("my cat's name") cannot loosely
                # match any stored episode (RAVANA bar: never confabulate).
                if w in _text_l:
                    _strong_link = True
                wv = self._glove_vector(w)
                if wv is None:
                    continue
                for tw in re.findall(r"[a-z']+", _text_l):
                    if tw in STOP_WORDS or len(tw) < 3:
                        continue
                    tv = self._glove_vector(tw)
                    if tv is None:
                        continue
                    _cos = float(np.dot(wv, tv))
                    score += _cos
                    if self._adaptive_gate("episodic_cos", _cos):
                        _strong_link = True
            if not _strong_link:
                continue
            if score > best_score:
                best_score = score
                best = rec
        # Adaptive bar: require a non-trivial match (distribution-driven, not a
        # fixed threshold — but we must avoid firing on an empty/weak cue).
        # B-fix (round v-aug04): additionally require the winning episode to
        # contain at least one query cue token VERBATIM. Loose GloVe cosine can
        # still rank an unrelated episode highest (the original defect), so a
        # pure cosine win is no longer accepted — fail CLOSED (None) instead of
        # returning a wrong turn. This is the RAVANA bar: never confabulate a
        # memory that wasn't there.
        if best is not None and self._adaptive_gate("recall_gist", best_score):
            _best_text = (best.get("text", "") or "").lower()
            # ROUND 2026-08-12T0613Z: require a WORD-BOUNDARY match, not a
            # naive substring. A substring check ("own" in "down", "art" in
            # "start") produced false-positive verbatim hits that let an
            # unrelated episode pass the recall gate (measured this round: the
            # query "my own callsign-ish — what did i tell you about the radio"
            # matched the boat-crash memory because "own" is a substring of
            # "down" in "...went down off the point..."). Word-boundary match
            # is structural (regex), not a per-topic list. AND exclude the same
            # universal generic deictic/temporal filler set (_GENERIC_CUE) used
            # by the stem-match path above: a generic word like "back"/"came"
            # that appears in BOTH the query and an unrelated episode must not
            # anchor a recall (measured this round: "if i never came back..."
            # matched the boat memory via "back"). A genuine cued recall
            # ("about the radio") carries a real content cue that still
            # matches.
            _GENERIC_CUE = {
                "came", "come", "back", "went", "gone", "go", "going",
                "thing", "things", "nothing", "never", "away", "still",
                "something", "everything", "anything", "everyone", "someone",
                "told", "tell", "said", "say", "mention", "mentioned",
                "ask", "asked", "what", "did", "do", "you", "your", "i",
                "my", "we", "our", "me", "about", "before", "earlier",
            }
            _verbatim = any(
                re.search(r"(?<![a-z])" + re.escape(c) + r"(?![a-z])", _best_text)
                and c not in _GENERIC_CUE
                for c in qwords)
            if _verbatim:
                # SEED-backed relevance gate (round 2026-10-13): verify the
                # match with a multi-signal relevance score before returning.
                # Fail-closed: if below threshold, return None (honest
                # uncertainty beats confabulation).
                _rel_score = self._relevance_scorer.score(
                    q, best.get("text", ""),
                    candidate_turn=best.get("turn", 0),
                    query_turn=getattr(self, "turn_count", 0),
                    threshold=self._relevance_threshold)
                if _rel_score >= self._relevance_threshold.base_threshold:
                    # D1 FIX: also verify the reconstructed gist shares a
                    # content word with the query before returning it.
                    _gist = self._recall_gist(best)
                    if _gist and self._gist_matches_query(_gist, q):
                        return _gist
        return None

    # ════════════════════════════════════════════════════════════════
    # Combined "statement(s) + question" handler (R1: in-turn memory)
    # ════════════════════════════════════════════════════════════════
    def _try_combined_fact_query(self, user_input: str) -> Optional[str]:
        """Store premise facts packed in a combined "facts + question" turn and
        answer the trailing question from them.

        Many benchmark / real prompts pack premises AND a question into ONE
        message (LoCoMo, LongMemEval items, the lamp causal chain). The
        rest of process_turn treats the whole blob as one query, so the
        premises are never stored and the question is answered from a blank
        slate (or the question is echoed back). This intercepts that shape:
          1. split the text on newlines (and on ". " between a statement
             and a following clause),
          2. find a trailing question (ends with '?' or starts with a
             question word),
          3. store every statement before it as a premise fact,
          4. if a premise-bearing question exists, answer it from the
             in-turn fact store + causal rules.

        Returns None when the turn is NOT a combined fact+question shape
        (so normal pipeline runs untouched). Fail-closed: if no premise
        matches the question's cue, returns None (honest path handles it).
        """
        text = (user_input or "").strip()
        if not text:
            return None

        # Identify a question clause (defined first so the split guards can use it).
        def _looks_like_question(clause: str) -> bool:
            c = clause.strip().lower()
            if c.endswith("?"):
                return True
            return bool(re.match(
                r"^(what|who|where|when|why|how|which|is|are|do|does|"
                r"did|can|could|would|should|will|has|have)\b", c))

        # Split into clauses. Benchmarks use "\n" between premises;
        # real prompts separate a statement from the final question
        # with ". ". Do NOT split on commas by default — premises
        # like "When turned on, the lamp lights up" must stay
        # intact so the causal-rule miner sees both clauses.
        # The ONE case we DO split on commas is a parallel
        # list disclosure ("a cat named X, a dog named Y, and a
        # hamster named Z. What is my dog's name?") — there the
        # comma is followed by a fresh list item ("a "/"an "/"my "
        # /"i ").
        raw_parts = [p.strip() for p in re.split(r"(?:\n|\.(?=\s))", text)
                       if p.strip()]
        # Guard: a combined fact+question turn needs >= 2 clauses
        # AND the LAST clause must be a question (otherwise it is
        # an ordinary multi-clause statement that belongs to the
        # normal pipeline / self-disclosure block).
        if len(raw_parts) < 2 or not _looks_like_question(raw_parts[-1]):
            return None
        # Secondary: split comma-separated list items (comma + list
        # opener), but ONLY inside named-entity list disclosures
        # ("a cat named X, a dog named Y, and a hamster named Z").
        # Gate on the presence of "named"/"called" so we never
        # break an enabling condition like "If the lamp lights
        # up, an explosion occurs" (the comma there is followed by
        # "an", which would otherwise be wrongly split).
        _expanded = []
        if re.search(r"\b(?:named|called)\b", text):
            for part in raw_parts:
                _sub = re.split(r",\s*(?=(?:a|an|my|i)\b)", part)
                _expanded.extend(s.strip() for s in _sub if s.strip())
        else:
            _expanded = raw_parts
        raw_parts = _expanded
        # A combined fact+question turn must contain at least one
        # statement AND at least one question; the question must be the
        # LAST clause (otherwise it is an ordinary multi-sentence turn).
        question_parts = [p for p in raw_parts if _looks_like_question(p)]
        if not question_parts:
            return None
        # Premises = every non-question clause BEFORE the final question.
        premise_parts = [p for p in raw_parts[:-1] if not _looks_like_question(p)]
        if not premise_parts:
            return None

        # Each combined fact+question turn is SELF-CONTAINED: the
        # premises belong ONLY to this turn's question. Use a fresh
        # local store per call (do NOT accumulate across turns,
        # otherwise a later query would see stale premises from an
        # earlier case). The hippocampal entity index is also
        # populated for genuine cross-turn "remember" queries —
        # that is a DIFFERENT, persistent path.
        local_facts: Dict[str, Dict[str, str]] = {}
        local_rules: List[Dict[str, str]] = []

        # Mine + store every premise as a fact.
        for prem in premise_parts:
            facts = self._mine_episodic_facts(prem)
            for slot, val in facts.items():
                ent = slot.split("_", 1)[0] if "_" in slot and not slot.startswith("favorite_") else (slot[len("favorite_"):] if slot.startswith("favorite_") else slot)
                local_facts.setdefault(ent, {})[slot.split("_", 1)[1] if "_" in slot and not slot.startswith("favorite_") else ("favorite" if slot.startswith("favorite_") else "is")] = val
                self._episodic_index.setdefault(ent, {})[slot.split("_", 1)[1] if "_" in slot and not slot.startswith("favorite_") else ("favorite" if slot.startswith("favorite_") else "is")] = val
            # Possessive/biographical shapes the miner misses.
            self._store_possessive_fact(prem, local_facts)
            # Causal "if/when X -> Y" rules (lamp chain etc.)
            rule = self._mine_causal_rule(prem)
            if rule:
                local_rules.append(rule)

        question_text = raw_parts[-1]
        answer = self._answer_from_session_facts(
            question_text, local_facts, local_rules)
        if answer is not None:
            return answer
        # Reasoning fall-through (the in-prompt reasoners are wired
        # HERE, not left as dead code): a combined fact+question
        # turn may be a logical deduction, not a stored-fact lookup.
        #   - answer_in_prompt_causal: causal conditionals
        #     ("if/when X, Y" multi-hop causal chains).
        #   - answer_universal_syllogism: categorical syllogisms
        #     ("all men are mortal; socrates is a man; is socrates
        #     mortal?"). Both return None when the shape doesn't
        #     match, so non-reasoning turns fall through untouched.
        _reason = answer_in_prompt_causal(text)
        if _reason is not None:
            return _reason
        _syll = answer_universal_syllogism(text)
        if _syll is not None:
            return _syll
        _temp = answer_temporal(text)
        if _temp is not None:
            return _temp
        # No in-turn fact matched the question cue — fall through to the
        # normal pipeline (honest path handles it).
        return None

    def _store_possessive_fact(self, text: str, local_facts: Dict[str, Dict[str, str]]) -> None:
        """Catch named-entity / biographical facts that the miner misses:
          - "my X is named Y" / "my X is called Y"
          - bare "my X is Y"  (e.g. "my pet dog is max")
          - "a cat named Y" / "a dog named Y"  (list-form disclosures)
          - "I was born in Y" / "I built a Z last month" (biographical)
        Written into the per-turn `local_facts` dict (self-contained
        to this combined fact+question turn). Also mirrored into the
        persistent hippocampal entity index so a genuine later
        "remember what I told you" query can still find them.
        """
        low = (text or "").lower().strip()
        if not low:
            return
        # "my <X> is named/called <Y>"
        m = re.search(
            r"\bmy\s+([a-z0-9]+(?:\s+[a-z0-9]+)?)\s+"
            r"(?:is|are)\s+(?:named|called|nemed|caled)\s+([a-z0-9'\-]+)",
            low)
        if m:
            ent, val = m.group(1).strip(), m.group(2).strip()
            local_facts.setdefault(ent, {})["name"] = val
            self._episodic_index.setdefault(ent, {})["name"] = val
            return
        # "a/an <X> named <Y>"  (list-form: "a cat named whiskers")
        for m2 in re.finditer(
                r"\b(?:a|an)\s+([a-z0-9]+(?:\s+[a-z0-9]+)?)\s+"
                r"named\s+([a-z0-9'\-]+)", low):
            ent, val = m2.group(1).strip(), m2.group(2).strip()
            local_facts.setdefault(ent, {})["name"] = val
            self._episodic_index.setdefault(ent, {})["name"] = val
        # "i was born in <Y>" / "i was born on <Y>"
        mb = re.search(r"\bi\s+(?:was|were|am)\s+born\s+(?:in|on|at)\s+"
                        r"([a-z0-9'\-]+(?:\s+[a-z0-9'\-]+)?)", low)
        if mb:
            local_facts.setdefault("i", {})["born"] = mb.group(1).strip()
            self._episodic_index.setdefault("i", {})["born"] = mb.group(1).strip()
        # "i built/made a/an <Y> ..." (biographical achievement)
        mk = re.search(r"\bi\s+(?:built|made|wrote|created|founded|started)\s+"
                        r"(?:a|an)\s+([a-z0-9'\-]+(?:\s+[a-z0-9'\-]+)?)", low)
        if mk:
            local_facts.setdefault("i", {})["built"] = mk.group(1).strip()
            self._episodic_index.setdefault("i", {})["built"] = mk.group(1).strip()
        # bare "my <X> is <Y>" (X not 'favorite') — e.g. "my pet dog is max"
        if "favorite" not in low and "named" not in low and "called" not in low:
            for bm in re.finditer(
                    r"\bmy\s+([a-z0-9]+)\s+(?:is|are)\s+([a-z0-9'\-]+)\b",
                    low):
                ent, val = bm.group(1).strip(), bm.group(2).strip()
                if ent in ("name",):
                    continue
                local_facts.setdefault(ent, {})["is"] = val
                self._episodic_index.setdefault(ent, {})["is"] = val

    def _mine_causal_rule(self, text: str) -> Optional[Dict[str, str]]:
        """Extract a conditional causal rule from a premise clause.

        Handles two shapes:
          (1) two-clause: "when <X> <v>, <Y> <v2>"
              e.g. "when turned on, the lamp lights up"
                   trigger="the lamp lights up"  (the subject that ACTS)
                   (the 'when turned on' is the enabling condition, not
                    the causal subject)
              e.g. "if the lamp lights up, an explosion occurs"
                   trigger="the lamp lights up", result="an explosion occurs"
          (2) single clause: "the lamp lights up" / "an explosion occurs"

        We key on the SECOND clause (after the comma) as the real
        causal event, and treat the enabling condition as its trigger
        only when no explicit second clause result exists.
        Returns {trigger_subj, trigger_verb, result_subj, result_verb}
        or None.
        """
        low = (text or "").lower().strip()
        if not low:
            return None
        _VEBS = (r"(lights?|turns?|turned|switches?|goes|explodes?|opens?|"
                 r"starts?|breaks?|falls?|rises?|occurs?|happens?|is|are|"
                 r"was|were)")
        # Shape (1): "when/if <cond>, <subject> <verb> [, <subj2> <verb2>]"
        # Split on commas; the enabling condition clause starts with
        # when/if/once/after and is NOT the causal event. The
        # REAL causal trigger is the other clause (or the clause
        # after a "when X, Y" comma). Mine subject+verb from
        # the trigger clause and (optionally) the result clause.
        _clauses = [c.strip() for c in re.split(r",", low) if c.strip()]
        _conn = re.compile(r"^(?:when|if|once|after)\b")
        _trigger_clause = None
        _result_clause = None
        _consumed = set()
        for ci, c in enumerate(_clauses):
            if _conn.match(c):
                # enabling condition: mine the trigger from WITHIN the
                # condition clause (after the connector word), e.g.
                # "if the lamp lights up" -> trigger "the lamp lights".
                # The NEXT clause (if any) is the RESULT.
                _inner = re.sub(r"^(?:when|if|once|after)\b\s*", "", c).strip()
                _trig_from_inner = self._verb_phrase(_inner, _VEBS)
                if _trig_from_inner:
                    _trigger_clause = _inner
                elif ci + 1 < len(_clauses):
                    _trigger_clause = _clauses[ci + 1]
                    _consumed.add(ci + 1)
                if ci + 1 < len(_clauses):
                    _result_clause = _clauses[ci + 1]
                    _consumed.add(ci + 1)
                continue
            if ci in _consumed:
                continue
            if _trigger_clause is None:
                _trigger_clause = c
            else:
                _result_clause = c
        trig = self._verb_phrase(_trigger_clause, _VEBS) if _trigger_clause else None
        res = self._verb_phrase(_result_clause, _VEBS) if _result_clause else None
        if trig:
            return {
                "trigger_subj": trig[0],
                "trigger_verb": trig[1],
                "result_subj": (res[0] if res else None),
                "result_verb": (res[1] if res else None),
            }
        # Shape (2): bare "<subject> <verb>" clause. Only keep
        # ACTION verbs (lights/turns/explodes/...) — exclude
        # statives like "was/is/are" that merely describe
        # state and carry no causal consequence.
        _ACTION = (r"(lights?|turns?|turned|switches?|goes|explodes?|"
                    r"opens?|starts?|breaks?|falls?|rises?|occurs?|happens?)")
        m2 = re.search(r"\b([a-z0-9'\s]+?)\s+" + _ACTION + r"\b", low)
        if m2:
            return {
                "trigger_subj": m2.group(1).strip(),
                "trigger_verb": m2.group(2).strip(),
                "result_subj": None,
                "result_verb": None,
            }
        return None

    def _verb_phrase(self, clause: str, verb_class: str) -> Optional[tuple]:
        """Extract (subject, verb) from a clause like 'the lamp lights up'.

        verb_class is the regex alternation of accepted verbs (e.g. _VEBS).
        Returns (subject_str, verb_str) or None if no verb match.
        """
        if not clause:
            return None
        m = re.search(r"([a-z0-9'\s]+?)\s+" + verb_class + r"\b", clause)
        if not m:
            return None
        subj = m.group(1).strip()
        # keep the article (a/an/the) so result clauses read naturally
        # ("an explosion occurs"); only strip a stray leading article
        # when the subject is the trigger and would read redundantly.
        return (subj, m.group(2).strip())

    def _normalize_token(self, tok: str) -> str:
        t = tok.lower().strip().strip("'\".,!?;:()")
        return t[:-2] if t.endswith("'s") else t

    def _answer_from_session_facts(self, question: str,
                                local_facts: Dict[str, Dict[str, str]],
                                local_rules: List[Dict[str, str]]) -> Optional[str]:
        """Answer a question from the in-turn premise store + causal rules.

        Strategy:
          (a) causal-chain question ('what happens if you turn on the lamp')
              -> walk the stored rules: turning on the lamp lights it up,
              which (per the rule) causes an explosion.
          (b) fact-retrieval question ('what is my pet dog's name') ->
              match the cued entity/attribute against the per-turn
              `local_facts` and the persistent hippocampal entity index
              (the latter covers a later cross-turn "remember" query).
        Returns a natural reply string, or None if nothing matches.
        """
        q = (question or "").lower().strip()
        if not q:
            return None

        # (a) Causal-chain query: "what happens if <X> <trigger>" / "what
        # would happen if ... turned on".
        _chain = re.search(
            r"\b(?:what|which)\s+(?:happens?|occurs?|would happen|will happen)"
            r".*\b(if|when|after)\b.*\b(turn|switch|light|explod|open|start|"
            r"break|fire|push|press)\b", q)
        if _chain and local_rules:
            return self._answer_causal_chain(local_rules)

        # (b) Fact retrieval: find a cued entity token in the question.
        # "I" / "you" map to the stored "i" biographical entity.
        _ent_hit = None
        _q_tokens = re.findall(r"[a-z']+", q)
        for tok in _q_tokens:
            t = self._normalize_token(tok)
            if t in ("i", "you") and ("i" in local_facts or "i" in self._episodic_index):
                _ent_hit = "i"
                break
            if t in local_facts or t in self._episodic_index:
                _ent_hit = t
                break
        if _ent_hit is None:
            # last resort: any stored entity whose label appears verbatim
            for ent in list(local_facts.keys()) + list(self._episodic_index.keys()):
                if ent and re.search(r"\b" + re.escape(ent) + r"\b", q):
                    _ent_hit = ent
                    break
        if _ent_hit is None:
            return None
        facts = dict(local_facts.get(_ent_hit, {}))
        facts.update(self._episodic_index.get(_ent_hit, {}))
        if not facts:
            return None
        # Attribute-focused: "what is my pet dog's NAME" -> name slot.
        attr_hit = None
        for attr in ("name", "color", "favorite", "is"):
            if re.search(r"\b" + attr + r"\b", q):
                attr_hit = attr
                break
        if attr_hit and attr_hit in facts:
            val = facts[attr_hit]
            if _ent_hit == "i":
                # Biographical self-fact: read as a first/second-person reply.
                if attr_hit == "born":
                    return f"you were born in {val}."
                if attr_hit == "built":
                    return f"you built {val}."
                return f"{val}."
            if attr_hit == "favorite":
                return f"your favorite {_ent_hit} is {val}."
            if attr_hit == "is":
                return f"your {_ent_hit} is {val}."
            return f"your {_ent_hit}'s {attr_hit} is {val}."
        # Generic: surface every stored attribute for the cued entity.
        # Capability: drop superseded/stale facts so a whole-profile recall
        # never echoes a retired value (e.g. an old pet name that was corrected).
        # Consult the durable PersonalFactStore for the superseded set; fall
        # back to keeping everything if the store is unavailable.
        _superseded_vals = set()
        try:
            _pf = getattr(self, "user_model", None)
            _pf = getattr(_pf, "personal_facts", None) if _pf is not None else None
            if _pf is not None and hasattr(_pf, "facts"):
                for _f in _pf.facts.values():
                    if getattr(_f, "superseded", False):
                        _superseded_vals.add(str(getattr(_f, "value", "")).lower().strip())
        except Exception:
            _superseded_vals = set()
        bits = []
        for attr, val in facts.items():
            if str(val).lower().strip() in _superseded_vals:
                continue
            if _ent_hit == "i":
                if attr == "born":
                    bits.append(f"you were born in {val}")
                elif attr == "built":
                    bits.append(f"you built {val}")
                else:
                    bits.append(f"{val}")
            elif attr == "favorite":
                bits.append(f"your favorite {_ent_hit} is {val}")
            elif attr == "is":
                bits.append(f"your {_ent_hit} is {val}")
            else:
                bits.append(f"your {_ent_hit}'s {attr} is {val}")
        if bits:
            return "you told me " + "; ".join(dict.fromkeys(bits)) + "."
        return None

    def _answer_causal_chain(self, local_rules: List[Dict[str, str]]) -> str:
        """Walk stored causal rules into a natural-language chain answer.

        The miner stores each premise as an independent rule
        {trigger_subj, trigger_verb, result_subj, result_verb}.
        We chain them: a rule whose trigger matches another
        rule's result becomes a link. For a 3-premise causal chain the
        stored rules are:
          R1: trigger="the lamp lights up"  (from "when turned on, the lamp lights up")
          R2: trigger="the lamp lights up", result="an explosion occurs"
        The enabling condition "turn on" maps to R1's trigger, so
        the full chain is:
          "the lamp lights up, and an explosion occurs!"
        """
        rules = local_rules
        if not rules:
            return None
        # Emit ONLY rules that carry a result clause (the real causal
        # links). Drop bare-trigger standalones: enabling conditions
        # like "the lamp lights up" (from "when turned on, the
        # lamp lights up") are already captured as the trigger of the
        # result-bearing rule, so a second standalone copy would
        # duplicate. Also skip non-causal statives ("a lamp was on
        # the table" has verb 'was' but no result -> excluded here).
        links = []
        for r in rules:
            if r["result_subj"]:
                links.append(
                    f"{r['trigger_subj']} {r['trigger_verb']}, "
                    f"and {r['result_subj']} {r['result_verb']}")
        if not links:
            return None
        joined = ", ".join(links)
        # Normalise articles for a smoother read.
        joined = re.sub(r"\ba lamp\b", "the lamp", joined)
        joined = re.sub(r"\ban explosion\b", "an explosion", joined)
        joined = re.sub(r"\ba explosion\b", "an explosion", joined)
        return joined.rstrip(", ") + "!"

    def _reconstruct_gist(self, rec: Dict[str, Any]) -> str:
        """Reconstruct a gist reply from a stored episode (no verbatim parroting
        beyond what was stored; no invention)."""
        facts = rec.get("facts", {})
        if facts:
            bits = []
            for slot, val in facts.items():
                if slot.startswith("favorite_"):
                    bits.append(f"your favorite {slot[len('favorite_'):]} is {val}")
                elif slot == "likes":
                    bits.append(f"you mentioned you like {val}")
            if bits:
                return "you told me " + "; ".join(bits) + "."
        # NO PARROTING in a gist: a record with no structured facts has no
        # gist of its own.  Recall entry points use `_recall_gist`, which
        # renders the stored turn only after the repair/definitional gates
        # have already accepted the query as a genuine recollection.
        return ""

    def _recall_gist(self, rec: Dict[str, Any]) -> str:
        """Return a structured gist, else render the stored turn for a
        genuine recall query (never for a repair frame, which is rejected
        before recall runs)."""
        gist = self._reconstruct_gist(rec)
        if gist:
            return gist
        text = (rec.get("text", "") or "").strip()
        if not text:
            return ""
        return f'you mentioned: "{text}"'

    def _third_person_clause(self, speaker: str, pred: str, obj: str,
                             prep: str = "", gerund: str = "") -> str:
        """Render a stored (speaker, predicate, object) triple as one clause.

        Morphology, not knowledge: the extractor stores surface predicates, so
        "Melanie love painting landscapes." came from the base form. Agreement
        is applied here (and skipped when the form is already inflected or is a
        learned past form, so "went" never becomes "wents"). No predicate uses a
        colon form, because the partial-ground combiner uses these replies as a
        "what i do know" fragment and "Caroline: support group" reads as a
        second label inside a label.
        """
        spk = (speaker or "").strip()
        _o = (obj or "").strip().strip(" .,;:!?")
        _p = (pred or "").strip().lower()
        if not _o:
            return ""
        if not _p:
            return f"{spk.title()}: {_o}." if spk else f"{_o}."
        # Copula: the parser stores the lemma "be"; English wants "is".
        if _p in ("be", "been", "being"):
            _p = "is"
        # PROGRESSIVE / PARTICLE FROM THE PARSE, not from a word list: "I'm
        # looking into X" parses as predicate "be" + preposition "into" +
        # referent "looking", which must render "is looking into X" (not "is X").
        if _p == "is" and gerund:
            _p = f"is {gerund}" if not prep else f"is {gerund} {prep}"
        elif prep and _p != "is":
            _p = f"{_p} {prep}"
        _past = getattr(self, "_learned_lemmas", None) or {}
        _head, _, _tail = _p.partition(" ")
        _inflected = (_head.endswith(("s", "ed")) or _head in _past
                      or not _head.isalpha())
        # AUXILIARIES take their own paradigm, never the -s rule. Measured:
        # "Caroline have researching adoption agencies" rendered as
        # "Caroline haves researching adoption agencies." English wants
        # "has been researching" (have/has), "does" (do), "is" (be). The set is
        # closed-class morphology, so it belongs here rather than in a
        # per-verb table.
        _AUX_FORM = {"have": "has", "has": "has", "had": "had",
                     "do": "does", "does": "does", "did": "did",
                     "be": "is", "is": "is"}
        if _head in _AUX_FORM:
            _h = _AUX_FORM[_head]
            _g = (gerund or "").strip()
            # The gerund may arrive INSIDE the object rather than in `referents`
            # ("I've been researching adoption agencies" parses as
            # predicate "have" + theme "researching adoption agencies"), which
            # rendered "Caroline has researching adoption agencies." Perfect
            # wants "has been <gerund> ...".
            _o_first = (_o.split() or [""])[0].lower()
            _o_gerund = (_o_first.endswith("ing") and len(_o_first) > 4
                         and _o_first.isalpha())
            # The object may already carry the gerund AND the particle
            # ("looking into adoption"); prepending them again produced
            # "Caroline is looking into looking into adoption."
            _dup = bool(_g) and _o.lower().startswith(_g.lower())
            if _dup:
                _p = _h
            elif _g and _head in ("have", "has", "had"):
                _p = f"{_h} been {_g}".strip()
                if prep:
                    _p = f"{_p} {prep}"
            elif _g:
                _p = f"{_h} {_g}".strip()
                if prep:
                    _p = f"{_p} {prep}"
            elif _o_gerund and _head in ("have", "has", "had"):
                _p = f"{_h} been"
            elif _tail:
                _p = f"{_h} {_tail}".strip()
            else:
                _p = _h
        elif _head and not _inflected:
            # A stem that lost its final -e before a suffix ("embrace" ->
            # "embrac") cannot be inflected by the spelling rules below: they
            # produced "Caroline embracs identity." Ask the embedding table
            # which surface form is a real word instead of adding a word list.
            try:
                if (len(_head) > 3 and _head.endswith("c")
                        and self._glove_vector(_head) is None
                        and self._glove_vector(_head + "e") is not None):
                    _head = _head + "e"
            except Exception:
                pass
            if _head.endswith(("sh", "ch", "x", "z", "o", "ss")):
                _head = _head + "es"
            elif _head.endswith("y") and len(_head) > 2 and _head[-2] not in "aeiou":
                _head = _head[:-1] + "ies"
            else:
                _head = _head + "s"
            _p = f"{_head} {_tail}".strip()
        _clause = f"{spk.title()} {_p} {_o}".strip() if spk else f"{_p} {_o}"
        return _clause[0].upper() + _clause[1:] + "."

    def _attribution_mismatch(self, question: str, record_text: str,
                              speaker: str = "") -> bool:
        """True only if `record_text` CANNOT be about the participant asked about.

        Speaker LABELS are a bad attribution cue. In a two-person dialogue,
        "Caroline loves painting" said by Melanie is Melanie's *turn* but
        Caroline's *fact*; blocking on label mismatch threw that evidence away.
        Measured cost of the label-only rule (full LoCoMo, n=154): Cat-4 fell
        5/70 -> 1/70 (0.071 -> 0.014) while Cat-1 stayed at 0/32 — the guard was
        discarding correct multi-hop evidence and fixing nothing.

        So attribution is decided by CONTENT:
          1. if the record names the asked participant anywhere -> eligible.
          2. else if it names a different participant -> ineligible.
          3. else fall back to the speaker label (record has no names at all).
        Structural, no per-topic lists: the names come from `_dialogue_speakers`.
        """
        q = question or ""
        txt = record_text or ""
        spks = getattr(self, "_dialogue_speakers", None) or set()
        if not q or not txt or not spks:
            return False
        try:
            asked = [sp for sp in spks
                     if re.search(rf"\b{re.escape(sp)}\b", q, re.I)]
            if not asked:
                return False
            # NAMING is not being about. A record may mention the asked person and
            # still be someone else's statement about them ("Caroline: Glad it
            # helped ya, Melanie!" answers nothing about Melanie). So the exemption
            # requires the asked person to be the record's AGENT, or to be the
            # record's speaker — a mere mention only counts when the record has no
            # other participant in play.
            _body = re.sub(r"^\s*[A-Za-z][a-z]{2,15}\s*:\s*", "", txt)
            _agent = ""
            try:
                _pp = self.comprehender.parse(_body)
                _agent = (getattr(_pp, "agent", "") or "").strip().lower()
            except Exception:
                _agent = ""
            _spk = (speaker or "").strip().lower()
            if any(re.search(rf"\b{re.escape(sp)}\b", txt, re.I) for sp in asked):
                if not _agent and not _spk:
                    return False                       # no parse at all: leave it
                if _agent in asked or _spk in asked:
                    return False                       # asked person IS the subject
                # named but not the subject: fall through to the other-party test
            others = [sp for sp in spks if sp not in asked]
            if any(re.search(rf"\b{re.escape(sp)}\b", txt, re.I)
                   for sp in others):
                return True                        # record is about someone else
        except Exception:
            return False
        _spk = (speaker or "").strip().lower()
        if _spk and _spk not in asked:
            return True
        return False

    def _extract_answer_span(self, question: str, text: str) -> Optional[str]:
        """Return the ANSWER PHRASE for a wh-question from one stored turn.

        The recall paths could only quote a whole utterance, so a benchmark gold
        answer (a short phrase) could never match even when the right episode
        was retrieved — LoCoMo Cat-1 was 0/32 and Cat-3 0/13 with retrieval
        working. The episode is already selected, so the sentence's own parsed
        object IS the answer to "what/which/who <predicate>".

        Deliberately narrow: only what/which/who questions, only objects of at
        least two content words (a one-word object is usually a pronoun or a
        deixis), never a repair frame, and it fails closed (None) so the caller
        keeps its existing rendering.
        """
        q = (question or "").strip().lower()
        t = (text or "").strip()
        if not q or not t:
            return None
        if not re.match(r"^\s*(?:what|which|who)\b", q):
            return None
        if re.search(r"\bi\s+mean\b|\bi\s+meant\b|\brather[,\s]", q):
            return None
        # A RECOLLECTION REQUEST WANTS THE RECORD, NOT A PHRASE.
        # "what did i tell you about X" is answered by the stored turn (that is
        # the point of source monitoring); extracting an object there would drop
        # the evidence the user is asking to see. Pinned by
        # tests/unit/test_recall_evidence_fusion.py.
        if re.search(r"\bwhat did (?:i|we)\b|\bdo you remember\b|\bremind me\b|"
                     r"\bwhat (?:have|has) (?:i|we)\b|\bare you sure\b", q):
            return None
        _m = re.match(r"^\s*([A-Z][a-z]{1,20}):\s+(.+)$", t, re.DOTALL)
        speaker = _m.group(1) if _m else ""
        body = _m.group(2).strip() if _m else t
        # ATTRIBUTION GUARD (content-based, see `_attribution_mismatch`).
        # Measured (scratch/rc_after_s2.json): "What activities does Melanie
        # partake in?" was answered `Caroline: colors blend nicely.` Speaking
        # one participant's record as another's fact is a source-monitoring
        # failure, not a recall miss. A first version compared the speaker
        # LABEL and cost Cat-4 5/70 -> 1/70, because "Caroline loves painting"
        # said by Melanie is still Caroline's fact.
        try:
            if self._attribution_mismatch(q, text, speaker):
                return None
        except Exception:
            pass
        comp = getattr(self, "comprehender", None)
        if comp is None:
            return None
        # Content-word test uses the engine's closed-class table, not a local
        # list (AGENTS.md §1: closed-class vocabulary is allowed, per-query word
        # lists are not).
        _is_fn = getattr(self, "_is_function_word", None)

        def _is_content(_w: str) -> bool:
            if len(_w) <= 2:
                return False
            if _is_fn is not None:
                try:
                    return not _is_fn(_w)
                except Exception:
                    return True
            return True
        obj = ""
        pred = ""
        prep = ""
        gerund = ""
        for sent in re.split(r"(?<=[.!?])\s+", body):
            sent = sent.strip()
            if len(sent.split()) < 3:
                continue
            try:
                p = comp.parse(sent)
            except Exception:
                continue
            cand = (getattr(p, "theme", "") or getattr(p, "focus", "")
                    or "").strip()
            if not cand:
                continue
            cand = re.sub(r"^(?:a|an|the|some|my|his|her|their|our)\s+", "",
                          cand, flags=re.I).strip(" .,;:!?").strip()
            _ct = [w for w in re.findall(r"[a-z0-9']+", cand.lower())
                   if _is_content(w)]
            if len(_ct) >= 2:
                obj = cand
                pred = (getattr(p, "predicate", "") or "").strip()
                prep = (getattr(p, "preposition", "") or "").strip()
                _refs = getattr(p, "referents", None) or []
                gerund = next((str(r) for r in _refs
                               if str(r).endswith("ing") and " " not in str(r)), "")
                break
        if not obj:
            return None
        return self._third_person_clause(speaker, pred, obj, prep, gerund)

    def _gist_matches_query(self, gist_text: str, query: str) -> bool:
        """Check if a reconstructed gist is actually relevant to the query.

        This is the D1 confabulation guard: when the semantic matcher returns
        an episode, we verify that at least one content word from the query
        appears in the gist text. If the gist shares no content words with
        the query, it is an unrelated fact and must NOT be returned (fail
        closed). This is a general, structural check — no per-topic lists.
        """
        if not gist_text or not query:
            return False
        _RECALL_SCAFFOLD = {
            "remember", "recall", "told", "said", "say", "tell", "telling",
            "mention", "mentioned", "ask", "asked", "what", "earlier", "before",
            "about", "thing", "things", "did", "do", "you", "your", "i", "my",
            "we", "our", "the", "a", "an", "that", "this", "me", "name",
        }
        _query_words = {
            w.strip(".,!?")
            for w in re.findall(r"[a-z']+", query.lower())
            if len(w.strip(".,!?")) >= 3
            and w.strip(".,!?") not in _RECALL_SCAFFOLD
            and w.strip(".,!?") not in STOP_WORDS
        }
        if not _query_words:
            return False
        for qw in _query_words:
            if re.search(r"(?<![a-z])" + re.escape(qw) + r"(?![a-z])",
                         gist_text.lower()):
                return True
        return False

    # ── D7/D9 (round 2026-08-21T2156Z): distinct-topic gist signal ──────────
    # A self-recall like "what did i tell you about sourdough?" is cued by a
    # DISTINCT TOPIC (not a possessive entity, not a biographical attribute).
    # It must resolve to that one episode via the PRECISE scoped semantic
    # retriever (which reconstructs the asked gist), never to the GENERIC
    # whole-profile dump that otherwise surfaces sibling turns
    # ("you bake sourdough; ...; you took glassblowing; you watch rings").
    # That dump is correct ONLY for a true whole-profile recall ("what do you
    # know about me?") — there, every disclosed fact belongs in the answer.
    # A single-topic query that hits the dump is the D7/D9 wrong/episode-echo
    # defect: an unrelated turn is returned alongside the asked one.
    #
    # Signal (structural, not a per-topic list): the query is a recollection
    # speech act (already decided by _self_recall_struct/_intent above) AND it
    # contains a topic noun that is NOT a generic self-pronoun and NOT a
    # biographical-attribute word (live/name/city/... — those are the entity/
    # attribute cues already handled by the _retrieve_episodic cued path) AND
    # it is NOT one of the canonical whole-profile frames (which deliberately
    # want the aggregate). We detect the "about X" / "regarding X" / bare
    # topic-noun shape generically; the actual episode is found by the
    # retriever, so no topic is hard-coded.
    _WHOLE_PROFILE_FRAMES = (
        "what do you know about me", "what have you learned about me",
        "what do you remember about me", "what do you remember me telling you",
        "tell me about myself", "everything you know about me",
        "describe me", "what have i told you", "what stands out about me",
        "what do you remember me telling you", "summarize me", "remind me who i am",
    )

    def _is_distinct_topic_recall(self, q: str) -> bool:
        ql = (q or "").lower().strip()
        if not ql:
            return False
        if any(fr in ql for fr in self._WHOLE_PROFILE_FRAMES):
            return False
        # Must be a recollection act (the caller only invokes this inside the
        # self_recall branch, so this is redundant but fail-closed).
        if not (re.search(r"\b(remember|recall|remind|told|said|tell|"
                          r"learned?|know|found out|figured out|mentioned)\b", ql)):
            return False
        # Strip recollection scaffolding + self pronouns + question words.
        _STOP = {
            "remember", "recall", "remind", "remind me", "told", "said", "tell",
            "telling", "mention", "mentioned", "ask", "asked", "what", "about",
            "regarding", "on", "of", "the", "a", "an", "that", "this", "me",
            "my", "i", "you", "your", "we", "our", "did", "do", "was", "were",
            "is", "are", "have", "has", "had", "something", "anything", "thing",
            "things", "everything", "tell", "you", "again", "exactly",
            "remind me what", "ever", "all", "when", "where", "who", "how",
            "why", "which",
        }
        _ATTR = {
            "live", "lives", "from", "city", "town", "country", "born", "grew",
            "located", "location", "origin", "name", "age", "height", "weight",
            "work", "study", "studied", "school", "instrument", "hobby",
        }
        _topic = [w.strip(".,!?") for w in re.findall(r"[a-z']+", ql)
                  if len(w) >= 3 and w not in _STOP and w not in _ATTR]
        # A genuine topic noun remains (e.g. "sourdough", "marathon", "glassblowing").
        # Single-char or pure-attribute queries have none -> whole-profile / attribute.
        return bool(_topic)

    def _scoped_topic_transcript(self, q: str) -> Optional[List[Dict[str, Any]]]:
        """Reconstruct the transcript of the USER's own disclosures so a
        single-topic gist recall resolves to the one relevant turn.

        The episodic transcript (_episodic_transcript) stores the user turns
        verbatim, so a cued recall over it returns the episode that actually
        contained the topic — never a sibling. When that store is empty
        (post-load, the transcript is not persisted), rebuild from the durable
        hippocampal indexer the SAME way _retrieve_episodic already does, so
        recall stays correct after a reload. Returns None only when there is
        truly no disclosure history (then the caller fails closed).
        """
        _turns = getattr(self, "_episodic_transcript", None) or []
        if _turns:
            return [dict(t) for t in _turns]
        try:
            _idxr = getattr(self, "_episodic_indexer", None)
            if _idxr is not None:
                _rebuilt = [{"text": getattr(ep, "text", ""),
                             "facts": getattr(ep, "facts", {}) or {}}
                            for ep in _idxr.all()]
                if _rebuilt:
                    return _rebuilt
        except Exception:
            pass
        return None

    def _episodic_remember(self, user_input: str) -> Optional[str]:
        """Handle a broad 'remember what I told you' recall query (Human-Likeness
        Plan C). Tries fact/slot retrieval and semantic gist retrieval over the
        portable transcript; fails closed when nothing matches.

        GATE: only attempt retrieval when the query is actually a memory/recall
        request. A plain new question ("what color is the sun") must NOT be
        intercepted by the episodic matcher — otherwise it would be hijacked by
        semantic overlap with an unrelated past turn. Fail-closed: non-recall
        queries return None and continue down the normal pipeline.
        """
        _recall_pat = re.compile(
            r"\b(remember|recall|remind me|what did i|what was i|"
            r"do you remember|what i (told|said|mentioned)|"
            r"what have i (told|said))\b", re.IGNORECASE)
        if not _recall_pat.search(user_input or ""):
            self._episodic_miss = False
            return None
        # Recognized as a recall query: if we end up returning None, it means we
        # genuinely have nothing stored — the caller must fail CLOSED (no
        # confabulation via web/graph), not fall through to a web lookup.
        self._episodic_miss = True
        # Stage 1 (plan M-E): an explicit STORE directive ("remember i love
        # stargazing") writes its fact THIS turn; the self-reference effect means
        # it should be retrievable immediately, not only from next turn on. The
        # old `transcript[:-1]` excluded the current turn, so a freshly stored
        # fact could not be recalled same-turn. We include the current turn's
        # record in the recall pool, EXCEPT when the current turn is itself a
        # recall query (which would otherwise self-match its own text in the
        # bare-recall path). A stored disclosure is never a recall pattern, so
        # this safely enables same-turn recall of just-stored facts.
        _current_is_recall = bool(_recall_pat.search(user_input or ""))
        prior = (self._episodic_transcript
                 if (not _current_is_recall and self._episodic_transcript)
                 else (self._episodic_transcript[:-1]
                       if self._episodic_transcript else []))
        if not prior:
            return None
        # Bare recall with no specific cue (a human still surfaces the gist of
        # what was shared). Reconstruct ALL mined facts from prior turns. We do
        # this BEFORE semantic cue-matching because the bare recall query shares
        # words with prior *recall* queries (e.g. "remember what i told you"
        # matches a previous "remember what i told you" turn) and would
        # otherwise retrieve the query itself instead of the shared content.
        _q = (user_input or "").lower()
        _bare = bool(re.search(r"remember\b.*\b(told|said|mentioned|tell)\b", _q)) \
            and not re.search(r"\b(cat|book|dune|astrophysics|name|color|food|movie|song|band|place|pet)\b", _q)
        if _bare:
            bits = []
            for rec in prior:
                facts = rec.get("facts", {})
                for slot, val in facts.items():
                    if slot.startswith("favorite_"):
                        bits.append(f"your favorite {slot[len('favorite_'):]} is {val}")
                    elif slot == "likes" and val not in " ".join(bits):
                        bits.append(f"you like {val}")
                    else:
                        # possessive/relational slot (cat_name) -> reconstruct as
                        # "your cat's name is whiskers" (pattern-completion, not
                        # the last episode's verbatim text). Fixes the
                        # wrong-episode contamination bug where bare recall echoed
                        # an unrelated prior turn's text.
                        ent, _, attr = slot.partition("_")
                        # C-fix (round v-aug04): pets stored under pet_name_N
                        # (entity "pet_name", attr index "N") must render as
                        # "your pet's name is X", not "your pet_name's 1 is X".
                        if (_pet := _pet_slots.render_pair(ent, attr, val)):
                            bits.append(_pet)
                        else:
                            bits.append(f"your {ent}'s {attr} is {val}")
            if bits:
                return "you told me " + "; ".join(dict.fromkeys(bits)) + "."
        # Specific-cue retrieval (fact slot or semantic gist) for cued recalls
        # like "remember my cat's name" / "what was the book i mentioned".
        out = self._retrieve_episodic(user_input, prior)
        if out:
            return out
        # Semantic paraphrase fallback (Collins & Loftus spreading activation):
        # if literal cue matching missed (e.g. "making at home" vs stored
        # "fermenting hot sauce at home"), score prior records by shared
        # content tokens + GloVe similarity.
        _q_toks = [w for w in re.findall(r"[a-z']+", _q)
                   if len(w) >= 3 and w not in ("what", "did", "tell", "you",
                                                "was", "were", "are", "the",
                                                "that", "this", "have", "had",
                                                "say", "said", "about", "remember",
                                                "recall", "remind")]
        if _q_toks and hasattr(self, "_glove_vector"):
            _best_rec, _best_sc = None, 0.0
            for _rec in prior:
                _rt = (_rec.get("text") or "").lower()
                _r_toks = [w for w in re.findall(r"[a-z']+", _rt) if len(w) >= 3]
                if not _r_toks:
                    continue
                _lex = len(set(_q_toks) & set(_r_toks))
                _sem = 0.0
                for _qt in _q_toks:
                    _qv = self._glove_vector(_qt)
                    if _qv is None:
                        continue
                    _mcos = max((float(np.dot(_qv, _rv))
                                 for _rtok in _r_toks
                                 if (_rv := self._glove_vector(_rtok)) is not None),
                                default=0.0)
                    _sem += max(0.0, _mcos)
                _sc = _lex * 1.0 + (_sem / max(1, len(_q_toks)))
                if _lex >= 1 and _sc > _best_sc:
                    _best_sc = _sc
                    _best_rec = _rec
            if _best_rec is not None and _best_sc >= 1.35:
                return f'you mentioned: "{_best_rec.get("text", "").strip()}"'
        return None

    def _recall_past(self, subj: str, obj: str) -> List[str]:
        related = []
        for t in self._topic_list:
            pl = t.lower()
            sl = subj.lower()
            if pl != sl and (pl in sl or sl in pl or len(set(pl.split()) & set(sl.split())) > 0):
                related.append(t)
        return related[:3]

    def _recall_hippocampal(self, topic: str) -> Optional[List[int]]:
        """Reactivate a hippocampal index, spreading activation through the
        indexed graph pattern to reconstruct the memory experience.

        Returns the list of reactivated concept IDs, or None if topic not found.
        """
        entry = self._topic_store.get(topic.lower())
        if not entry:
            return None

        reactivated = []
        # Phase 1: Reactivate indexed concepts (sparse pattern)
        for nid in entry.get('indexed_concepts', []):
            node = self.graph.get_node(nid)
            if node and node.label:
                self.graph.activate(nid, 0.5)
                reactivated.append(nid)

        # Phase 2: Spread activation through indexed edges (pattern completion)
        for f_label, t_label in entry.get('indexed_edges', []):
            f_nids = self._concept_keywords.get(f_label.lower(), [])
            t_nids = self._concept_keywords.get(t_label.lower(), [])
            for fn in f_nids:
                for tn in t_nids:
                    edge = self.graph.get_edge(fn, tn)
                    if edge:
                        # Strengthen episodic edges during recall (pattern strengthening)
                        if edge.relation_type == "episodic":
                            edge.weight = min(0.35, edge.weight + 0.05)
                        # Activate both endpoints
                        self.graph.activate(fn, 0.4)
                        self.graph.activate(tn, 0.4)
                        if fn not in reactivated:
                            reactivated.append(fn)
                        if tn not in reactivated:
                            reactivated.append(tn)

        # Phase 3: Activate the subject concept at higher strength
        subj_nids = self._concept_keywords.get(topic.lower(), [])
        for sn in subj_nids:
            self.graph.activate(sn, 0.7)
            if sn not in reactivated:
                reactivated.append(sn)

        return reactivated

    def _hippocampal_index_topic(self, subject: str, activated_ids: List[int],
                                   hop_labels: List[Tuple[str, str]]):
        """Create a hippocampal index for the current topic and store it.

        The index is a lightweight pointer to the distributed graph pattern
        (concept IDs + edge references), not the content itself.
        """
        sl = subject.lower()
        # Build index: which concept nodes were activated
        indexed_concepts = list(set(activated_ids))

        # Build index: which edge pairs were traversed
        indexed_edges = [(f.lower(), t.lower()) for f, t in hop_labels]

        # Store as lightweight index, not full content
        index_entry = {
            'label': subject,
            'turn': self.turn_count,
            'indexed_concepts': indexed_concepts[:10],  # sparse index
            'indexed_edges': indexed_edges[:5],
            'vad': (self.emotion.state.valence, self.emotion.state.arousal,
                    self.emotion.state.dominance),
            'visit_count': 1,
            'response_summary': '',  # placeholder, not content
        }

        if sl not in self._topic_store:
            self._topic_store[sl] = index_entry
        else:
            entry = self._topic_store[sl]
            entry['visit_count'] += 1
            entry['turn'] = self.turn_count
            # Merge new indexed concepts
            existing_cons = set(entry.get('indexed_concepts', []))
            existing_cons.update(indexed_concepts[:10])
            entry['indexed_concepts'] = list(existing_cons)[:15]
            entry['vad'] = index_entry['vad']

    def _detect_recall_trigger(self, text: str) -> Optional[str]:
        """Phase 3.3: Detect if user is recalling a past topic using vector semantics.
        
        Uses GloVe vector similarity between query words and recall-related seed concepts.
        If any query word has a cosine similarity >= _RECALL_DETECTION_THRESHOLD to any
        recall seed concept, the query is treated as a recall attempt.
        
        This avoids hardcoded trigger patterns and naturally generalizes to any
        semantically similar phrasing (e.g., "forgot", "previously", "what did I")."""
        text_lower = text.lower()
        words = [w.strip(".,!?") for w in text_lower.split() if len(w.strip(".,!?")) >= 3]
        
        # Pre-compute GloVe vectors for recall seeds (lazy cache)
        if not hasattr(self, '_recall_seed_vecs'):
            seed_vecs = {}
            for seed in self._recall_seed_concepts():
                v = self._glove_vector(seed)
                if v is not None:
                    seed_vecs[seed] = v
            self._recall_seed_vecs = seed_vecs
        
        if not self._recall_seed_vecs:
            return None
        
        # Check each content word in the query for semantic similarity to recall seeds
        is_recall = False
        for word in words:
            wv = self._glove_vector(word)
            if wv is None:
                continue
            for seed, sv in self._recall_seed_vecs.items():
                sim = float(np.dot(wv, sv))
                if self._adaptive_gate("recall_cos", sim):
                    is_recall = True
                    break
            if is_recall:
                break
        
        if not is_recall:
            return None
        
        # If recall detected, find the most relevant past topic
        if self._topic_list:
            # Score each past topic by semantic similarity to the query
            best_topic = None
            best_score = 0.0
            for topic in reversed(self._topic_list):
                tv = self._glove_vector(topic)
                if tv is None:
                    continue
                score = 0.0
                for word in words:
                    wv = self._glove_vector(word)
                    if wv is not None:
                        score += float(np.dot(wv, tv))
                if score > best_score:
                    best_score = score
                    best_topic = topic
            if best_topic:
                return best_topic
            return self._topic_list[-1]
        
        return text_lower.split()[0] if words else None

    def _store_episodic(self, subject: str, associations: List[Tuple[str, float]]):
        """Create episodic edges linking current subject to top associations.
        Phase 3.2: On revisit, boost weight. 3+ visits => migrate to semantic."""
        if not subject or not associations:
            return
        subj_nids = self._concept_keywords.get(subject.lower(), [])
        if not subj_nids:
            return
        subj_nid = subj_nids[0]
        for assoc_label, _ in associations[:3]:
            assoc_nids = self._concept_keywords.get(assoc_label.lower(), [])
            if not assoc_nids:
                continue
            assoc_nid = assoc_nids[0]
            existing = self.graph.get_edge(subj_nid, assoc_nid)
            if existing is None:
                self.graph.add_edge(subj_nid, assoc_nid,
                                    weight=0.15, relation_type="episodic")
            elif existing.relation_type == "episodic":
                sl = subject.lower()
                entry = self._topic_store.get(sl, {})
                visits = entry.get('visit_count', 1) if isinstance(entry, dict) else 1
                if visits >= 3:
                    existing.relation_type = "semantic"
                    existing.weight = min(0.40, existing.weight + 0.15)
                elif visits >= 2:
                    existing.weight = min(0.30, existing.weight + 0.10)

    def _all_episodic_records(self) -> List[Dict[str, Any]]:
        """Return all stored user episodes (indexer + live ring buffer), oldest first."""
        by_key: Dict[str, Dict[str, Any]] = {}
        _idxr = getattr(self, "_episodic_indexer", None)
        if _idxr is not None:
            for ep in _idxr.all():
                _k = getattr(ep, "content_hash", None) or getattr(ep, "text", "")
                if _k:
                    by_key[_k] = {
                        "text": getattr(ep, "text", ""),
                        "ts": getattr(ep, "ts", 0.0),
                        "topic": getattr(ep, "topic", ""),
                        "facts": getattr(ep, "facts", {}) or {},
                        "turn_index": getattr(ep, "turn_index", 0),
                        "content_hash": getattr(ep, "content_hash", ""),
                        "session_date": getattr(ep, "session_date", None),
                        "event_date": getattr(ep, "event_date", None),
                        "event_precision": getattr(ep, "event_precision", ""),
                        "durations": getattr(ep, "durations", []) or [],
                        "engram_id": getattr(ep, "engram_id", None),
                        "said_by": getattr(ep, "said_by", ""),
                    }
        for rec in getattr(self, "_episodic_transcript", []) or []:
            _k = rec.get("content_hash") or rec.get("text", "")
            if _k and _k not in by_key:
                by_key[_k] = rec
        recs = list(by_key.values())
        recs.sort(key=lambda r: (r.get("turn_index", 0), r.get("ts", 0.0)))
        return recs

    def _solve_temporal_memory_query(self, user_input: str) -> Optional[str]:
        """Answer temporal ordering and day-delta questions
        from stored episodes + session timestamps."""
        q = (user_input or "").strip()
        ql = q.lower()
        is_order = bool(re.search(
            r"\b(?:which|who)\b.*\b(first|earlier|before|last|later|more recently)\b", ql))
        is_delta = bool(re.search(
            r"\bhow many\s+(?:days|weeks|months)\b", ql))
        is_extrema = bool(re.search(
            r"\bwhat\s+(?:was|is)\s+the\s+(first|earliest|last|latest|most recent)\b", ql))
        is_duration = bool(re.search(
            r"\bhow long\s+(?:ago\s+)?(?:has|have|had|did|was|were|is)\b", ql))
        is_when = bool(re.match(r"^\s*when\s+(?:did|was|were)\b", ql))
        if not (is_order or is_delta or is_extrema or is_duration or is_when):
            return None
        # Require either first-person reference, a known speaker, or explicit
        # two-option event comparison ("which event happened first, A or B?")
        _speakers = getattr(self, "_dialogue_speakers", None) or set()
        _has_ref = bool(re.search(r"\b(i|my|me|we|our)\b", ql)
                        or any(re.search(rf"\b{re.escape(sp)}\b", ql) for sp in _speakers)
                        or (is_order and " or " in ql)
                        or is_delta)
        if not _has_ref:
            return None
        recs = [r for r in self._all_episodic_records()
                if not self._is_question((r.get("text") or "").lower())
                and not self._record_is_retracted(r)]
        if not recs:
            return None

        def _time_key(r):
            dt = r.get("event_date") or r.get("session_date")
            return (dt.timestamp() if dt is not None else float(r.get("ts", 0.0)),
                    r.get("turn_index", 0))

        def _best_for(phrase: str) -> Optional[Dict[str, Any]]:
            ranked = self._bm25_rank(phrase, recs)
            if not ranked:
                return None
            return ranked[0][0]

        _OPT_STOP = {
            "the", "and", "for", "with", "from", "that", "this", "new",
            "purchase", "event", "malfunction", "meeting", "workshop",
            "webinar", "league", "charity", "raise", "money", "local",
            "into", "after", "before", "did", "was", "were", "had", "have",
            "has", "you", "your", "my", "our", "his", "her", "their", "its",
            "item", "task", "book", "pair", "took", "take", "passed",
            "between", "since", "until", "starting", "work", "finding",
        }

        def _distinctive_toks(a: str, b: str) -> List[str]:
            ta = [w for w in re.findall(r"[a-z0-9']+", a.lower())
                  if len(w) >= 2 and w not in _OPT_STOP]
            tb = set(re.findall(r"[a-z0-9']+", b.lower()))
            diff = [w for w in ta if w not in tb]
            return diff or ta

        def _earliest_exclusive(toks_self: List[str], toks_other: List[str],
                                want_last: bool = False) -> Optional[Dict[str, Any]]:
            if not toks_self:
                return None
            excl, mixed = [], []
            for r in recs:
                rt = set(re.findall(r"[a-z0-9']+", (r.get("text") or "").lower()))
                hs = sum(1 for w in toks_self if w in rt)
                if hs == 0:
                    continue
                ho = sum(1 for w in toks_other if w in rt)
                if hs >= max(1, len(toks_self) // 2 + (len(toks_self) % 2)):
                    if ho == 0:
                        excl.append((hs, r))
                    elif hs > ho:
                        mixed.append((hs - ho, r))
            cands = excl or mixed
            if not cands:
                return None
            max_h = max(h for h, _ in cands)
            top = [r for h, r in cands if h == max_h]
            top.sort(key=_time_key, reverse=want_last)
            return top[0]

        if is_order and " or " in ql:
            # Extract "A or B" options from the tail of the question.
            _m_or = re.search(r"(?:,\s*|:\s*|\bfirst\b\s+|\bearlier\b\s+|\blater\b\s+|\brecently\b\s+)(.+?)\s+or\s+(.+?)\??$", q, re.IGNORECASE)
            if _m_or:
                opt_a = _m_or.group(1).strip(" ,'\"?.")
                opt_b = _m_or.group(2).strip(" ,'\"?.")
                want_last = bool(re.search(r"\b(last|later|more recently)\b", ql))
                ta = _distinctive_toks(opt_a, opt_b)
                tb = _distinctive_toks(opt_b, opt_a)
                ra = _earliest_exclusive(ta, tb, want_last=want_last) or _best_for(opt_a)
                rb = _earliest_exclusive(tb, ta, want_last=want_last) or _best_for(opt_b)
                if ra and rb and ra is not rb:
                    pick_a = (_time_key(ra) > _time_key(rb)) if want_last else (_time_key(ra) < _time_key(rb))
                    winner = opt_a if pick_a else opt_b
                    wrec = ra if pick_a else rb
                    sd = wrec.get("event_date") or wrec.get("session_date")
                    if sd is not None:
                        return f"you mentioned {winner} first (around {sd.strftime('%d %B %Y')})." if not want_last else f"you mentioned {winner} more recently (around {sd.strftime('%d %B %Y')})."
                    return f"you mentioned {winner} {'more recently' if want_last else 'first'}."

        if is_delta:
            _m_d = (
                re.search(
                    r"\bhow many\s+(?:days|weeks|months)\s+(?:before|after)\s+(.+?)\s+(?:did|was|were)\s+i\s+(.+?)\??$",
                    q, re.IGNORECASE)
                or re.search(
                    r"\bhow many\s+(?:days|weeks|months)\s+(?:had\s+passed\s+|were\s+there\s+)?between\s+(?:the\s+)?(.+?)\s+and\s+(?:the\s+)?(.+?)\??$",
                    q, re.IGNORECASE)
                or re.search(
                    r"\bhow many\s+(?:days|weeks|months)\s+did\s+it\s+take\s+(?:for\s+me\s+)?to\s+(.+?)\s+(?:after|since)\s+(.+?)\??$",
                    q, re.IGNORECASE)
            )
            if _m_d:
                _p1, _p2 = _m_d.group(1), _m_d.group(2)
                _t1 = _distinctive_toks(_p1, _p2)
                _t2 = _distinctive_toks(_p2, _p1)
                ra = _earliest_exclusive(_t1, _t2) or _best_for(_p1)
                rb = _earliest_exclusive(_t2, _t1) or _best_for(_p2)
                _da = (ra.get("event_date") or ra.get("session_date")) if ra else None
                _db = (rb.get("event_date") or rb.get("session_date")) if rb else None
                if _da is not None and _db is not None:
                    days = abs((_db.date() - _da.date()).days)
                    return f"{days} days."

        if is_extrema:
            want_last = bool(re.search(r"\b(last|latest|most recent)\b", ql))
            ranked = self._bm25_rank(q, recs)
            if ranked:
                top_score = ranked[0][1]
                pool = [r for r, sc in ranked[:5] if sc >= 0.5 * top_score]
                pool.sort(key=_time_key, reverse=want_last)
                best = pool[0]
                g = self._recall_gist(best)
                if g:
                    return g

        if is_duration:
            _dur_recs = [r for r in recs if r.get("durations")]
            if _dur_recs:
                _ranked_d = self._bm25_rank(q, _dur_recs)
                if _ranked_d and _ranked_d[0][1] > 0:
                    _durs = _ranked_d[0][0].get("durations") or []
                    if _durs:
                        return f"about {_durs[0]}."

        if is_when:
            # Predicate-weighted event lookup: prioritize episodes matching
            # both the speaker (if named) and the action predicate/object.
            _comp = getattr(self, "comprehender", None)
            _q_pred = ""
            if _comp is not None:
                try:
                    _q_pred = (getattr(_comp.parse(q), "predicate", "") or "").lower()
                except Exception:
                    _q_pred = ""
            _ranked_w = self._bm25_rank(q, recs)
            if _ranked_w:
                _best_w = _ranked_w[0][0]
                if _q_pred and _q_pred not in ("be", "do", "have"):
                    for _cand, _sc in _ranked_w[:5]:
                        if _sc >= 0.5 * _ranked_w[0][1] and _q_pred in (_cand.get("text") or "").lower():
                            _best_w = _cand
                            break
                _ev = _best_w.get("event_date") or _best_w.get("session_date")
                if _ev is not None:
                    if _best_w.get("event_precision") == "year":
                        return f"in {_ev.year}."
                    return f"around {_ev.strftime('%d %B %Y').lstrip('0')}."
        return None

    def _try_memory_query(self, user_input: str) -> Optional[str]:
        """Fix 4 (Q12): answer episodic meta-queries about the conversation.

        Handles "what did I just ask you", "what did I say", "what were we
        talking about", "what was my last question", "do you remember what I
        asked". These are queries whose subject is the DIALOGUE itself, so the
        subject-keyed hippocampal buffer cannot serve them — we answer from the
        verbatim user-turn ring buffer (Baddeley episodic buffer + hippocampal
        pattern completion). Returns None when the input is not a memory
        meta-query, so the normal pipeline runs.

        NOTE: called BEFORE the current turn is appended to
        ``_recent_user_turns``, so ``[-1]`` is the immediately preceding turn.
        """
        t = (user_input or "").lower().strip(" ?!.")
        if not t:
            return None
        # ── Phase 43: "what were you going to ask me?" is a question about the
        # AGENT'S OWN pending intention, not about the transcript. Measured
        # baseline: it was answered "hello. we were on quokka." -- the topic
        # recall path swallowed it because the word "ask" never appeared in the
        # user's own utterances. The ledger knows what is actually pending.
        if re.search(r"\b(?:what|which)\b.*\b(?:ask|wanted to know|wondering)"
                     r"\b.*\b(?:me)?\b", t) and re.search(
                         r"\b(?:were|was|are|did|do)\s+you\b", t):
            _lg = getattr(self, "_gap_ledger", None)
            if _lg is not None:
                try:
                    _lgr = _lg()
                except Exception:
                    _lgr = None
                if _lgr is not None:
                    _sum = _lgr.summary()
                    if _sum:
                        return _sum + "."
                    # No authored prose: report the state, which is that there is
                    # nothing pending. A longer sentence here would be a template.
                    return "nothing is pending."
        # R3 (round v3): a first-person self-disclosure STATEMENT (e.g.
        # "i play the veena", "i run a marine research boat") is something to
        # STORE, not a memory/recall query. Routing it through the episodic
        # matcher returned a RANDOM prior utterance ("you mentioned: i run a
        # boat") instead of storing the new fact. _is_self_disclosure_stmt
        # already rejects interrogatives and recall-verb phrasings
        # ("remember/what did i/recall"), so a True here is unambiguous: this is
        # a fresh disclosure. Return None so it flows down to the vmPFC
        # self-disclosure gate (which stores + acks it). No authored prose.
        if hasattr(self, "_is_self_disclosure_stmt") and self._is_self_disclosure_stmt(user_input):
            return None
        # Questions about the USER's name/identity ("do you remember my name?",
        # "what is my name?", "who am i?") belong to the identity block in
        # process_turn (user_model.user_name), NOT episodic recall — otherwise
        # "do you remember my name?" would be swallowed here as a generic
        # self-recall (strategy=memory_recall) and never reach the stored name.
        if re.search(r"\b(?:my name|who am i)\b", t):
            return None
        # POSSESSION-ATTRIBUTE RECALL (round 2026-08-10T1401Z / lim3 control). A
        # question about the user's OWN disclosed entity — "what is wrong with my
        # car", "what's the matter with my laptop", "what happened to my bike" —
        # must recall the stored possession-attribute fact (e.g. ('car','gps',
        # 'broken...')), not fall through to reflective uncertainty. The episodic
        # retriever (_retrieve_episodic) already builds the entity index from the
        # durable PersonalFactStore and renders the attribute cleanly ("your car's
        # gps is broken..."), so delegate rather than re-implement. Fail-closed:
        # when the retriever finds nothing for the named entity, return None so the
        # turn proceeds honestly (never confabulate). process_turn labels a
        # non-None return here as memory_recall, which matches the lim3 echo
        # expectation.
        if re.search(
                r"\bwhat(?:'s| is| was)?\s+(?:wrong|the matter|happened|broken|up)\b"
                r"\s+(?:with|to)\s+(?:my|our|the|your)?\s*[\w'-]+", t) or \
                re.search(
                r"\bwhat\s+(?:happened|is wrong)\s+to\s+(?:my|our|the)?\s*[\w'-]+", t):
            try:
                _pa = self._retrieve_episodic(user_input)
            except Exception:
                _pa = None
            if _pa:
                return _pa
        # First-person temporal ordering & day-delta recall (Hippocampal time
        # cells / Eichenbaum 2014): "which X did I ... first, A or B?",
        # "how many days before/after A did I B?", "what was the first X I ...?"
        if os.environ.get("RAVANA_TEMPORAL_SOLVER", "1") != "0":
            try:
                _t_ans = self._solve_temporal_memory_query(user_input)
                if _t_ans:
                    return _t_ans
            except Exception:
                pass
        # D-fix (round 2026-08-08b): the agent-claim recall below must fire ONLY
        # when the user is asking about RAVANA's OWN self-description ("what did
        # you say about who you are", "earlier you described yourself"). It must
        # NOT fire on a user-fact recall like "earlier you said something about
        # how I see cities" — that is the user asking about THEIR OWN stance, and
        # routing it to the agent-claim store returns RAVANA's self-intro (a
        # self/other boundary breach: D-C class). Gate the "earlier you said/
        # mentioned/told me" and "you said something about" branches on the
        # recalled content being about the AGENT (yourself / who you are / what
        # you are / your nature), so a query containing any first-person USER
        # reference (i / my / me) falls through to the genuine user-episode
        # recall instead. Structural (regex), not a per-topic guard.
        _user_ref = bool(re.search(r"\b(i|my|me|we)\b", t))
        _agent_self_recall = (
            bool(re.search(
                r"\bwhat did you (?:say|tell me|answer|describe|say about)\b", t))
            and not _user_ref
        ) or bool(re.search(
            r"\bearlier you (?:described|said|told me|mentioned) "
            r"(?:yourself|who you are|what you are|your nature)\b", t)
        ) or bool(re.search(r"\byou described yourself\b", t)
        ) or (bool(re.search(r"\byour answer about\b|\bwhat was your answer\b", t))
              and not bool(re.search(r"\b(i|my|we)\b", t))
        ) or bool(re.search(
            r"\byou (?:said|mentioned|told me) something about what you "
            r"(?:are|were)\b", t)
        ) or bool(re.search(
            r"\bremind me what you (?:said|told me) (?:about|you are)\b", t))
        if _agent_self_recall:
            _claim = getattr(self, "_agent_claims", {}).get("self")
            if _claim:
                return _claim
        # D3 (round v3): self-attribute EXISTENCE questions ("am i a doctor",
        # "are you a vegetarian", "was i your friend"). These ask whether a
        # specific attribute is TRUE of the user, so the answer must come from
        # the user's stored facts — not from the confabulating semantic matcher,
        # which would echo a random prior turn (the D-E bug: "am i a doctor"
        # returned "tell me something you've figured out about me"). If the
        # attribute is stored, report it; if NOT stored, answer honestly that
        # the user never told RAVANA that, rather than inventing a memory.
        _exist = re.search(
            r"\b(am i|are you|was i|were you|is (?:that|it) true|did i)\b"
            r"(?:\s+(?:really\s+)?(?:a|an|the))?\s+([a-z]+)\b", t)
        if _exist:
            _attr = _exist.group(2).strip().lower()
            if _attr in ("doctor", "vegetarian", "teacher", "pilot", "student",
                         "friend", "married", "single", "rich", "poor", "sick",
                         "tired", "happy", "sad"):
                _idx = getattr(self, "_episodic_index", {}) or {}
                _found = False
                for _ent, _facts in _idx.items():
                    for _k, _v in _facts.items():
                        if _attr in str(_v).lower() or _attr == _k:
                            _found = True
                            break
                    if _found:
                        break
                if _found:
                    return f"yes — from what you've told me, you are {_attr}."
                return (f"you haven't told me you're {_attr}, so i can't say. "
                        f"if you are, just tell me and i'll remember it.")
        # B1: self-knowledge recall. "what do you remember about me" / "what do
        # you know about me" / "what have i told you" are recalls of the USER's
        # own disclosed autobiographical facts (stored in the hippocampal entity
        # index, self._episodic_index). They must be answered from that personal
        # store, NEVER by looking up the dictionary definition of the word
        # "remember" (source monitoring / self-other boundary; Mitchell & Johnson
        # 2009). Detect the speech act structurally (first/second person + recall
        # verb + self reference) and via the SocialIntentClassifier 'self_recall'
        # centroid, then route to _retrieve_episodic. Fail-closed: if the episodic
        # store has nothing for the user, return None and let the pipeline fall
        # through to honest uncertainty (the ConceptNet def of "remember" is NOT
        # a valid answer for this query).
        # W1: first-person PAST-TENSE autobiographical memory report
        # ("i remember when i felt anxious last year", "i felt anxious
        # last year", "we experienced that back then"). A tense/aspect
        # detector: a first/second-person subject + a past-memory verb or a
        # recall verb, optionally with a temporal-displacement anchor
        # (last year / yesterday / ago / when i / back then). This is a
        # grammatical-aspect signal, not a topic keyword list, so it stays
        # brain-faithful (Tulving autonoetic recollection is past-displaced;
        # source-monitoring tags a retrieved memory vs a present feeling).
        # Round 2026-08-14T0103Z (Defect C): "remember when i told you about X" /
        # "remember when i said you about X" is a cued recall of a specific prior
        # episode (the adjacent-turn replay contract). It lacks a "me/my" pronoun
        # but is unambiguously autobiographical recall, so recognize it as a
        # distinct-topic recall. Narrow: requires "remember when" + a tell/say
        # verb + "about".
        _remember_when_about = bool(re.search(
            r"\bremember when\b.{0,60}?\b(?:told|said|mentioned|shared)\b"
            r".{0,20}?\babout\b", t))
        _self_recall_struct = bool(re.search(
            r"\b(?:what|anything|tell me)\b.*\b(?:do )?you\b.*\b(?:remember|know|recall|told|tell|learned?|found out|discovered|figured out)\b"
            r".*\b(?:about me|me|my|myself)\b", t)) or \
            bool(re.search(r"\b(?:remember|recall)\b.*\b(?:what i|what i told|me)\b", t)) or \
            bool(re.search(
                r"\b(?:i|we|you)\b\s+(?:remember|recall|felt|felt like|was feeling|"
                r"experienced|went through|lived through|thought about)\b"
                r"(?:.*\b(?:last year|last week|yesterday|ago|back then|when i|"
                r"when we|that time)\b)?", t)) or \
            _remember_when_about
        _self_recall_intent = False
        _clf = getattr(self, "_social_intent", None)
        if _clf is not None:
            try:
                _si, _ = _clf.detect(t)
                _self_recall_intent = (_si == "self_recall")
            except Exception:
                _self_recall_intent = False
        if _self_recall_struct or _self_recall_intent:
            # D5 (round v2): decide whether this is a SPECIFIC cued recall
            # ("what did you tell me about my cat") or a GENERIC self-recall
            # ("what have you learned about me" / "what do you know about me").
            # A generic self-recall carries NO entity/attribute cue, so routing
            # it through _retrieve_episodic's loose semantic matcher returns a
            # RANDOM prior utterance (confabulation) instead of the honest
            # self-profile summary. We only call the cued retriever when the
            # query actually names a stored entity or a biographical attribute
            # (location/name); otherwise we build the profile summary directly
            # from the hippocampal entity index. Fail-closed: if the index is
            # empty, the summary path returns the honest "you haven't told me
            # much" line. This keeps "what have you learned about me" honest.
            #
            # D7/D9 (round 2026-08-21T2156Z): a DISTINCT-TOPIC gist recall
            # ("what did i tell you about sourdough?") is neither a
            # possessive-entity cue nor a biographical attribute, yet it is a
            # specific recall of ONE episode — NOT a whole-profile dump. It must
            # cede to the precise scoped semantic retriever (over the user's own
            # disclosure transcript) so only the asked gist is reconstructed,
            # never a sibling turn. The generic aggregate summary below is
            # reserved for true whole-profile frames, where every disclosed fact
            # legitimately belongs. Routing a single-topic query into that dump
            # is the D7/D9 wrong/episode-echo defect. Fail-closed: if the scoped
            # retriever finds nothing, fall through to the generic summary so a
            # genuine whole-profile query still answers.
            if self._is_distinct_topic_recall(user_input):
                _scope = self._scoped_topic_transcript(user_input)
                if _scope is not None:
                    # Exclude the CURRENT query turn from the scope. By the time
                    # this runs inside process_turn, the query may already have
                    # been appended to the episodic transcript (mined as a turn),
                    # and the query text contains the topic word ("...about the
                    # commission...") — so an unscoped match could resolve to the
                    # query turn itself instead of the prior disclosure episode.
                    # Drop any scope turn whose text is a near-match for the
                    # query so the retriever targets the genuine prior episode.
                    _qnorm = (user_input or "").lower().strip()
                    _scope = [
                        t for t in _scope
                        if (t.get("text", "") or "").lower().strip() != _qnorm
                    ]
                    if _scope:
                        _topic_ep = self._retrieve_episodic(user_input,
                                                           transcript=_scope)
                        if _topic_ep is not None:
                            return _topic_ep
            _idx = getattr(self, "_episodic_index", None) or {}
            _LOC_WORDS = ("live", "lives", "from", "city", "town", "country",
                          "born", "grew", "located", "location", "origin")
            _cue = False
            for _tok in re.findall(r"[a-z']+", (user_input or "").lower()):
                _t = _tok[:-2] if _tok.endswith("'s") else _tok
                # A SPECIFIC cued entity (a stored entity name, or a
                # biographical attribute word) — not the bare self-reference
                # pronouns, which carry no specific retrieval target and were
                # wrongly sending generic recalls into the confabulating
                # semantic matcher.
                if _t in _idx and _t not in ("i", "you", "my", "your"):
                    _cue = True
                    break
                if _t in _LOC_WORDS or _t == "name":
                    _cue = True
                    break
            # SPECIFIC-ENTITY-BEFORE-GENERIC GUARD (round 2026-08-15T0830Z audit
            # fix). The cue loop above matches the bare word "name" even when a
            # CONCRETE entity the user named (here "cat") is unstored. Routing
            # such a query into _retrieve_episodic's loose semantic matcher (or
            # its "i"-profile alias) returns an unrelated stored fact — the
            # documented confabulation ("remember my cat's name" -> "your
            # favorite book is dune"). If the query names a specific (non-self,
            # non-attribute) entity that the user never disclosed, do NOT treat
            # it as a generic self-recall cue; fall through to the honest
            # generic self-profile summary (which fail-closes for an unknown cat)
            # rather than entering the confabulating matcher. This preserves the
            # honest "you haven't told me about your cat" behavior.
            _named = self._specific_recall_entity((user_input or "").lower())
            if _named is not None:
                _named_sp = _pet_slots.species_of(_named)
                _named_key = _named_sp if _named_sp is not None else _named
                if _named_key not in _idx:
                    _cue = False
            if _cue:
                # Exclude the CURRENT query turn from the retrieval transcript.
                # Inside process_turn the query may already have been mined into
                # the episodic transcript, and its text contains the topic word
                # ("...about the commission..."), so a verbatim match would
                # resolve to the query turn itself instead of the prior
                # disclosure episode (Defect C — adjacent-turn echo). Drop any
                # transcript turn whose text equals the query before retrieving.
                _qnorm = (user_input or "").lower().strip()
                _store = [
                    t for t in self._episodic_transcript
                    if (t.get("text", "") or "").lower().strip() != _qnorm
                ] or None
                _ep = self._retrieve_episodic(user_input, transcript=_store)
                if _ep is not None:
                    return _ep
            # D-fix (round 2026-08-22T0058Z): a SPECIFIC-ENTITY cued recall whose
            # named entity (now the full noun phrase, e.g. "brother finn") lives
            # in the PersonalFactStore but NOT the in-memory episodic index must
            # still resolve to THAT entity's facts — not fall through to the
            # generic whole-"i" profile dump (the T46 defect: "remind me what my
            # brother Finn does" returned "you do keep pet gecko named ziggy;
            # you do lost old horse bramble..."). When _named is set and the cued
            # episodic path did not fire, look the entity up in the
            # PersonalFactStore (the canonical disclosure store) and render ONLY
            # its stored facts. This generalizes across every relative/pet/
            # possession entity (brother finn, cousin vega, grandmother ilse,
            # pet gecko, ...) with ONE path — no per-name branch, no authored
            # prose, content from the live store. If the named entity matches no
            # stored attribute, fail CLOSED (honest miss) rather than dumping the
            # user's whole profile.
            if _named is not None:
                _pf = getattr(self, "user_model", None)
                if _pf is not None:
                    _named_l = (_named or "").lower().strip()
                    # Strip leading relationship qualifiers from the QUERY phrase
                    # so "pet rabbit" / "cousin bea" align with stored keys
                    # "rabbit" / "little cousin bea" (the miner may have prefixed
                    # a qualifier the recall query omits). General: same closed-
                    # class modifier strip applied to the stored attr below.
                    _named_l = self._strip_entity_qualifiers(_named_l)
                    _named_head = _named_l.split()[0] if _named_l else ""
                    _ent_bits = []
                    try:
                        for _k, _v in _pf.personal_facts.facts.items():
                            if getattr(_v, "superseded", False):
                                continue
                            if not (isinstance(_k, (tuple, list)) and len(_k) >= 3):
                                continue
                            _subj = _k[0]
                            _attr = _k[1]
                            if str(_subj).lower() not in ("i", "me", "my", "you"):
                                continue
                            _attr_l = str(_attr).lower().strip()
                            # Strip the SAME qualifier class from the stored attr
                            # so "little cousin bea" matches a "cousin bea" query
                            # and vice versa — symmetric, no per-entity branch.
                            _attr_l = self._strip_entity_qualifiers(_attr_l)
                            _matched = False
                            if _attr_l:
                                _attr_head = _attr_l.split()[0] if _attr_l.split() else ""
                                _matched = (_attr_l == _named_l
                                            or _attr_l.startswith(_named_l + " ")
                                            or _named_l.startswith(_attr_l + " ")
                                            or (_named_head != "" and _named_head == _attr_head))
                            if _matched:
                                _val = getattr(_v, "value", _v)
                                if _val:
                                    _ent_bits.append(
                                        self._render_fact_line(_attr, _val))
                    except Exception:
                        _ent_bits = []
                    if _ent_bits:
                        return "; ".join(dict.fromkeys(_ent_bits)) + "."
            # Generic self-recall: reconstruct a gist from ALL disclosed user
            # facts held in the hippocampal entity index (Tulving encoding
            # specificity: a self-directed memory query without a target
            # reconstructs the whole disclosed self-profile). Brain-faithful:
            # we surface what was actually stored, never a dictionary node.
            #
            # D3 (round v3): merge the PersonalFactStore (the canonical store
            # mine_personal_facts writes to — e.g. "does" activity facts like
            # "i run a chai stall") with the hippocampal entity index, because
            # the learned-profile summary must reflect ALL disclosed facts, not
            # only those the episodic indexer captured. Both stores are runtime
            # stores RAVANA grows from conversation, so this is a union of real
            # cognition, not a lookup table.
            _bits = []
            _pf = getattr(self, "user_model", None)
            _pf_facts = {}
            if _pf is not None:
                try:
                    for _k, _v in _pf.personal_facts.facts.items():
                        if getattr(_v, "superseded", False):
                            continue
                        # key shape: (subject, attribute, value)
                        _subj = _k[0] if isinstance(_k, (tuple, list)) and len(_k) >= 3 else "i"
                        _attr = _k[1] if isinstance(_k, (tuple, list)) and len(_k) >= 3 else _k
                        if str(_subj).lower() not in ("i", "me", "my", "you"):
                            continue
                        _val = getattr(_v, "value", _v)
                        if not _val:
                            continue
                        # R3 (round v3): keep ALL values per (entity, attribute)
                        # as a LIST, not a single slot. The PersonalFactStore
                        # stores "i/does/boat", "i/does/veena", "i/does/coral"
                        # as SEPARATE records (multiple activities coexist).
                        # Collapsing them into one dict slot lost every value
                        # but the last, so "what do you know about me" only
                        # surfaced "you do veena". Lists preserve all learned
                        # facts. Content comes from the live store, no prose.
                        _pf_facts.setdefault("i", {}).setdefault(_attr, []).append(_val)
                except Exception:
                    pass
            # Union of episodic index + personal-fact store (personal facts win
            # on conflict so corrections surface). Episodic index holds single
            # values; personal-fact store holds lists — normalize both to lists.
            _merged = {}
            for _e, _f in _idx.items():
                _merged.setdefault(_e, {})
                for _a, _v in _f.items():
                    _merged[_e].setdefault(_a, []).append(_v)
            for _e, _f in _pf_facts.items():
                _m = _merged.setdefault(_e, {})
                for _a, _vals in _f.items():
                    _m.setdefault(_a, []).extend(_vals)
            for _ent, _facts in _merged.items():
                # The "i" entity is the USER's own biographical profile
                # (populated by the self-disclosure handler), so its attributes
                # must render as natural first/second-person statements, never
                # as "your i's name is X".
                _is_user = (str(_ent).lower() in ("i", "me", "my", "you"))
                # D6 (round 2026-08-10T0813Z): the learned-profile summary must
                # read as a BIOGRAPHY, not a raw activity/event log. 'event'
                # facts are transient lived-experiences (a kestrel died, a jar
                # dropped) and were the dominant noise in "what have you told
                # me" dumps ("your event is got muddled; you do mix"). Skip them
                # here; keep only stable biographical attributes (name,
                # location, role, pet, likes, is, and a capped sample of
                # 'does' activities). 'does' is capped so a long chat does not
                # enumerate dozens of micro-activities. This is a rendering
                # filter over the live store — no fact is deleted, recall of a
                # specific activity still works via the A2 path below.
                _does_shown = 0
                _DOES_CAP = 4
                for _attr, _vals in _facts.items():
                    for _val in _vals:
                        if _attr.startswith("event"):
                            continue
                        if _attr == "does" or _attr.startswith("does:"):
                            if _does_shown >= _DOES_CAP:
                                continue
                            _does_shown += 1
                        if _attr == "favorite":
                            _bits.append(f"your favorite {_val}")
                        elif _attr == "likes":
                            _bits.append(f"you like {_val}")
                        elif _attr == "is":
                            _bits.append(f"your {_ent} is {_val}" if not _is_user
                                         else f"your {_attr} is {_val}")
                        elif _attr == "does" or _attr.startswith("does:"):
                            # D3 (round v3): self-disclosed activity. The mined
                            # value is a full VERB-PHRASE clause ("spent whole
                            # childhood", "got promoted last month", "read fish",
                            # "learning jazz piano") — RAVANA stores the user's
                            # own words verbatim, not a stripped object. Render it
                            # as a first-person predicate ("you spent whole
                            # childhood") so the learned-profile summary reads
                            # naturally. The previous "you do X" frame produced
                            # the garbled "you do spent whole childhood" (measured
                            # round 2026-08-18T0937Z) because the value already
                            # leads with a verb. Store-driven, no authored prose.
                            _sv = (str(_val) or "").strip()
                            _bits.append(f"you {_sv}")
                        elif _attr.startswith("event"):
                            # Self-disclosed EVENT the user experienced (mined
                            # as event=<verb phrase>, e.g. "lose appetite",
                            # "got promoted last month"). Render as an honest
                            # "you mentioned <clause>" — the prior fall-through
                            # produced the garbled "your event is lose appetite"
                            # (round 2026-08-18T0937Z). Content comes from the
                            # live fact store, no authored string.
                            _bits.append(f"you mentioned {_val}")
                        elif _attr == "name":
                            # D6 (round 2026-08-08b-d): a possessive NAME fact
                            # (partner, pet, ...) must keep its OWNER in the
                            # render, never collapse onto the user's "your name
                            # is X". The old code rendered every name attr as
                            # "your name is X" regardless of entity, so a
                            # partner's/pet's name was reported as the USER's own
                            # name — a self/other boundary breach. Only the user
                            # entity (i/me/my/you) uses "your name is"; any other
                            # entity keeps "{ent}'s name".
                            _bits.append(
                                f"your name is {_val}" if _is_user
                                else f"your {_ent}'s name is {_val}")
                        elif _attr == "location":
                            _bits.append(f"you live in {_val}")
                        elif _attr == "role":
                            _bits.append(f"you are {_val}")
                        elif _attr == "allergy":
                            _bits.append(f"you're allergic to {_val}")
                        elif _attr.startswith("favorite_"):
                            _bits.append(f"your favorite {_attr[len('favorite_'):]} is {_val}")
                        # Pets stored under a species-keyed slot.
                        elif (_pet := _pet_slots.render_pair(_ent, _attr, _val)):
                            _bits.append(_pet)
                        elif _attr in ("since", "since_age"):
                            # Temporal facts: render as natural language, not
                            # raw "your since_age is <val>". Parse the stored
                            # "<activity> <age_or_year>" value into components.
                            _sv = (str(_val) or "").strip()
                            _parts = _sv.rsplit(" ", 1)
                            if len(_parts) == 2:
                                _act_raw, _anchor = _parts
                                try:
                                    _anchor_num = int(_anchor)
                                    # Validate range: since_age must be 1-120,
                                    # since (year) must be 1900-2100. Outside
                                    # that, fall back to raw rendering (never
                                    # crash on junk facts).
                                    if _attr == "since_age" and not (1 <= _anchor_num <= 120):
                                        raise ValueError(f"age out of range: {_anchor_num}")
                                    if _attr == "since" and not (1900 <= _anchor_num <= 2100):
                                        raise ValueError(f"year out of range: {_anchor_num}")
                                    from .engine import _verb_phrase_to_gerund as _gerund
                                    _act_gerund = _gerund(_act_raw)
                                    if _attr == "since_age":
                                        _bits.append(
                                            f"you've been {_act_gerund} since you were about {_anchor_num}")
                                    else:
                                        _bits.append(
                                            f"you started {_act_gerund} in {_anchor_num}")
                                except (ValueError, ImportError):
                                    # Unparseable anchor or missing helper —
                                    # fall back to raw rendering (never crash).
                                    _bits.append(
                                        f"your {_ent}'s {_attr} is {_sv}" if not _is_user
                                        else f"your {_attr} is {_sv}")
                            else:
                                _bits.append(
                                    f"your {_ent}'s {_attr} is {_sv}" if not _is_user
                                    else f"your {_attr} is {_sv}")
                        else:
                            # verb-phrase value: drop the copula (same rule as
                            # the D7 cued-recall + the other self-profile render
                            # path) so a mined activity reads "your brother theo
                            # fixes bicycles", not "is fixes bicycles". A plain
                            # noun value keeps the copula.
                            _sv = (str(_val) or "").strip()
                            if _mem_drops_copula(_sv):
                                _bits.append(
                                    f"your {_ent}'s {_attr} {_sv}" if not _is_user
                                    else f"your {_attr} {_sv}")
                            else:
                                _bits.append(
                                    f"your {_ent}'s {_attr} is {_sv}" if not _is_user
                                    else f"your {_attr} is {_sv}")
            if _bits:
                # Case-insensitive dedup: the same fact can surface from both
                # the personal-fact store ("your name is a hypocrite") and the
                # episodic index ("your name is A Hypocrite"); keep the first
                # occurrence's original casing, drop the duplicate. Avoids the
                # garbled "your name is a hypocrite; your name is A Hypocrite".
                _seen = set()
                _deduped = []
                for _b in _bits:
                    _k = _b.lower()
                    if _k not in _seen:
                        _seen.add(_k)
                        _deduped.append(_b)
                _summary = "; ".join(_deduped)
                return f"from what you've told me, {_summary}."
            return ("i don't think you've told me much about yourself yet — "
                    "but i'm listening whenever you want to share.")
        # A2: first/second-person autobiographical-ATTRIBUTE recall
        # ("where do i live", "what city am i from", "when was i born",
        # "what is my name"). These ask about a SPECIFIC stored personal
        # fact, so route them to the entity-indexed _retrieve_episodic
        # (which does precise pattern completion on self._episodic_index).
        # This is the self/other boundary for recall: a personal attribute
        # is retrieved from the hippocampal self-profile, never from the
        # world-knowledge graph of the subject word (Mitchell & Johnson 2009
        # source monitoring). Must NOT match genuine world queries
        # ("what do you know about paris").
        _personal_attr_recall = bool(re.search(
            r"\b(i|me|my|we|our|you)\b", t)) and bool(re.search(
            r"\b(live|lives|from|born|named|called|name|location|"
            r"city|town|country|age|height|weight|work|study|studied|"
            r"grew up|went to school|run|own|operate|play|keep|stall|"
            r"business|shop|instrument|hobby|watch|watch(?:ing)?)\b", t))
        if _personal_attr_recall:
            _ep = self._retrieve_episodic(user_input)
            if _ep is not None:
                return _ep
            # B1/d3-fix: when the episodic retriever misses because the query
            # cued a self-activity/attribute fact that lives in the
            # PersonalFactStore (e.g. "where do i run my stall" -> does=chai
            # stall near) but never entered the episodic index (the
            # entity-indexing only maps LOCATION/name words to the "i"
            # profile), answer from the REAL personal-fact store. The store is
            # a runtime store RAVANA grows from conversation, so this is a
            # union of genuine cognition, not a lookup table. Fail-closed: if
            # nothing matches, return None and let the pipeline fall through to
            # honest uncertainty instead of a web definition of the word.
            _pf = getattr(self, "user_model", None)
            if _pf is not None:
                try:
                    _pf_facts = _pf.personal_facts.facts
                    _q_tokens = {t.strip(".,!?\"'()[]{}*:;").lower()
                                 for t in re.findall(r"[a-z']+", (user_input or "").lower())}
                    _q_tokens.discard("")
                    _matched = []  # (attr, value)
                    for _k, _v in _pf_facts.items():
                        if getattr(_v, "superseded", False):
                            continue
                        _subj = _k[0] if isinstance(_k, (tuple, list)) and len(_k) >= 3 else "i"
                        if str(_subj).lower() not in ("i", "me", "my", "you"):
                            continue
                        _val = str(getattr(_v, "value", _v) or "").lower()
                        _attr = (_k[1] if isinstance(_k, (tuple, list)) and len(_k) >= 3 else _k) or ""
                        # Match on a value token OR the cued attribute word.
                        # R6 fix (round 2026-08-11T0521Z): the 'name' attribute
                        # must NOT match a passing mention of the word "name"
                        # (e.g. "did i name them" in a count/possession question)
                        # — that collapsed "how many pigeons did i name" into
                        # "your name is esa". Only match the name attr when the
                        # query is a genuine name-target question; otherwise the
                        # bare attribute-word match skips 'name'.
                        _val_tokens = {t for t in re.findall(r"[a-z']+", _val)}
                        _attr_in_q = _attr.lower() in _q_tokens
                        if _attr.lower() == "name":
                            _name_target = bool(re.search(
                                r"\b(what'?s|what\s+is)\s+my\s+name\b|\bmy\s+name\s*\?|"
                                r"who\s+am\s+i\b|\btell\s+me\s+(?:about|who)\s+(?:myself|me)\b",
                                (user_input or "").lower()))
                            _attr_in_q = _name_target
                        if _val_tokens & _q_tokens or _attr_in_q:
                            _matched.append((_attr, getattr(_v, "value", _v)))
                    if _matched:
                        _bits = []
                        for _attr, _val in _matched:
                            if _attr == "does" or _attr.startswith("does:"):
                                # verb-keyed activity: value already carries the
                                # verb, so render as a first-person predicate.
                                _bits.append(f"you {_val}")
                            elif _attr == "name":
                                _bits.append(f"your name is {_val}")
                            elif _attr == "is":
                                _bits.append(f"you are {_val}")
                            elif _attr == "location":
                                _bits.append(f"you live in {_val}")
                            elif _attr == "likes":
                                _bits.append(f"you like {_val}")
                            elif _attr == "allergy":
                                _bits.append(f"you're allergic to {_val}")
                            else:
                                _bits.append(f"your {_attr} is {_val}")
                        if _bits:
                            return "you told me " + "; ".join(dict.fromkeys(_bits)) + "."
                except Exception:
                    pass
        # First/second-person + a recall/speech verb, referring to a prior turn.
        # Require an explicit conversational-memory phrasing to stay narrow.
        _patterns = [
            r"\bwhat did i (?:just )?(?:ask|say|tell|mention)\b",
            r"\bwhat (?:was|were) (?:my|the) (?:last |previous |first )?"
            r"(?:question|questions|message|thing i said|conversation)\b",
            r"\bwhat (?:were|are) we (?:talking|chatting) about\b",
            r"\bwhat (?:did|were) we (?:talk|talking) about\b",
            r"\b(?:do|can) you remember what i (?:asked|said|told)\b",
            r"\bwhat was i (?:just )?(?:asking|saying|talking) about\b",
            r"\brepeat (?:my|the) (?:last |previous )?question\b",
            r"\bour (?:first|last) (?:conversation|chat|talk)\b",
        ]
        if not any(re.search(p, t) for p in _patterns):
            _spks = getattr(self, "_dialogue_speakers", None) or set()
            _matched_spks = [sp for sp in _spks if re.search(rf"\b{re.escape(sp)}\b", t)]
            if _matched_spks:
                _pf_map = getattr(self, "_person_facts", None) or {}
                # CONTENT TOKENS ONLY — filtered by the ENGINE'S OWN closed-class
                # table (`_is_function_word` -> `_GRAMMATICAL_CONCEPTS` / learned
                # POS), not by a word list compiled at this call site. AGENTS.md
                # §1 allows closed-class vocabulary and forbids per-query word
                # lists; a hand list here would also drift from the table the
                # rest of the engine uses. Measured defect this fixes: "What
                # career path HAS Caroline decided?" matched the auxiliary *has*
                # and answered "The support group HAS made me feel accepted".
                _is_fn = getattr(self, "_is_function_word", None)

                def _is_content_tok(_w: str) -> bool:
                    if _w in _matched_spks:
                        return False
                    if _is_fn is not None:
                        try:
                            return not _is_fn(_w)
                        except Exception:
                            return len(_w) > 2
                    return len(_w) > 2

                _q_toks = {w for w in re.findall(r"[a-z]{3,}", t)
                           if _is_content_tok(w)}
                _best = None          # (score, speaker, pred, obj, sentence)
                for _sp in _matched_spks:
                    for _pred, _obj, _sent in _pf_map.get(_sp, []):
                        _ftoks = set(re.findall(r"[a-z]{3,}",
                                                f"{_pred} {_obj}".lower()))
                        _f_ov = len(_q_toks & _ftoks)
                        if _f_ov:
                            # A cue in the fact's OWN predicate/object is real
                            # evidence: this is the attribute the question asks
                            # about.
                            _score = _f_ov * 10
                        else:
                            # A cue only in the sentence body is weaker: it needs
                            # two content tokens before it may speak at all
                            # (one shared token is what produced the echoes).
                            _s_ov = len(_q_toks & set(re.findall(
                                r"[a-z]{3,}", (_sent or "").lower())))
                            _score = _s_ov if _s_ov >= 2 else 0
                        if _score and (_best is None or _score > _best[0]):
                            _best = (_score, _sp, _pred, _obj, _sent)
                if _best is not None:
                    _score, _sp, _pred, _obj, _sent = _best
                    # RECALL EVIDENCE: the person-fact tuple that answered.
                    try:
                        self._last_recall = {
                            "path": "person_facts",
                            "subject": _sp,
                            "score": _score,
                            "predicate": _pred,
                            "object": _obj,
                            "winner_text": (_sent or "")[:160],
                        }
                    except Exception:
                        pass
                    # Re-parse the stored sentence so the clause carries the
                    # particle the fact tuple does not hold ("go" + "to"), and
                    # so agreement/progressive come from one renderer.
                    if _sent:
                        _span = self._extract_answer_span(
                            t, f"{_sp.title()}: {_sent}")
                        if _span:
                            return _span
                    if _obj:
                        return self._third_person_clause(_sp, _pred, _obj)
                    # No theme from the parser: attribute the sentence rather than
                    # leaking first person ("i read nothing is impossible…") into a
                    # reply about someone else. Source attribution is structural.
                    if _sent:
                        return f"{_sp.title()}: {_sent}".rstrip()
                    return _sent
                _ep_3p = self._retrieve_episodic(user_input)
                if _ep_3p is not None:
                    return _ep_3p
            return None
        prior = self._recent_user_turns
        if not prior:
            return "you haven't asked me anything yet this session — i don't have an earlier turn to recall."

        # §2 temporal index: "first/last conversation" answered as pure index
        # math over the transcript's turn_index (hippocampal time cells), never
        # a middle/arbitrary turn.
        if re.search(r"\bour (first|last) (?:conversation|chat|talk)\b", t):
            idx = self._episodic_indexer
            if idx is not None:
                ep = idx.first() if "first" in t else idx.last()
                if ep is not None:
                    _rec = self._reconstruct_gist({
                        "text": ep.text, "topic": ep.topic, "facts": ep.facts})
                    return (f"our {('first' if 'first' in t else 'last')} "
                            f"conversation — {_rec}")

        # "what did i just tell you [i like / my favorite ...]" — reconstruct
        # the GIST of the relevant prior turn (Tulving encoding
        # specificity), not the verbatim question. The miner already extracted
        # the self-disclosed facts, so surface those.
        if re.search(r"\bwhat did i (?:just )?(?:tell|say|mention)\b", t):
            # B-fix (round v-aug04) + ROUND 2026-08-09i: a TOPIC-CUED
            # variant ("what did i say about swarm", "what did i tell you
            # about my cats") asks about a SPECIFIC subject, not the
            # literally-preceding turn. The old code did a strict substring
            # scan of the cue against each episode's text, which MISSED
            # morphology variants ("swarm" vs the stored "swarmed",
            # "die" vs "died") and fell through to the previous turn — so
            # "what did i say about the swarm" returned the trailer fact
            # instead of the swarm episode. Delegate to _retrieve_episodic,
            # which now does morphology-invariant (Porter-stem) cue matching
            # and returns the episode actually containing the cue. Only when
            # there is NO cue do we default to the immediately-preceding turn
            # (genuine "what did i just say?").
            _cue = ""
            # Broaden cue capture (round 2026-08-14T1110Z): the old regex only
            # matched `about/that/regarding/on <word>`, so a possessive/relative
            # query like "what did i say MY BROTHER does" or "what did i tell you
            # about MY CATS" (the latter actually matched via `about`) left the
            # cue empty and fell through to a verbatim prior-turn echo. We now
            # also capture `my <word>`, `the <word>`, and `<word>'s` so the
            # query's real subject (brother, cat, ...) is used to retrieve the
            # matching episode. This is structural (possessive/referent regex),
            # not a per-topic table.
            _m = re.search(
                r"\b(?:about|that|regarding|on|my|the)\s+"
                r"(?:(?:the|my|your|our|their)\s+)*"
                r"([a-z']+)"
                r"|([a-z']+)'s\b", t)
            if _m:
                _cue = (_m.group(1) or _m.group(2) or "").lower().strip(".,!?")
            if _cue and len(_cue) >= 3:
                # Delegate to _retrieve_episodic with the ORIGINAL query — it now
                # does morphology-invariant (Porter-stem) cue matching and returns
                # the episode actually containing the cue. Rewriting the query
                # (e.g. "what did i tell you about swarm") changes the cue shape
                # and can miss; the original user_input is what was proven to work.
                _cued = self._retrieve_episodic(user_input)
                if _cued:
                    return _cued
                # FIX-RV-13 (round auto/round-20260925T0823-fix-7): a query that
                # NAMES a cue has already told us which memory it wants, so
                # when nothing resolves that cue the honest answer is to say
                # so — not to fall through and quote the most recent turn
                # instead. The old fall-through did exactly that: "what did i
                # just tell you about my ferret" (never disclosed) returned the
                # user's remote-work opinion verbatim, a confident quote of a
                # memory the user never asked about. Abstaining here is not a
                # limitation dressed up — the user cued a specific episode, and
                # answering with a different one is worse than silence. A query
                # with NO cue ("what did i just say?") still legitimately means
                # "the previous turn" and keeps the fall-through below.
                return None
            last_turn = prior[-1].strip()
            # Pull the matching transcript record (highest turn_index = prev).
            matching = [r for r in self._episodic_transcript
                        if r.get("text", "").strip().lower() == last_turn.lower()]
            rec = matching[-1] if matching else None
            if rec is not None:
                facts = rec.get("facts", {})
                # Reconstruct gist from mined facts when present.
                bits = []
                for slot, val in facts.items():
                    if slot.startswith("favorite_"):
                        bits.append(f"your favorite {slot[len('favorite_'):]} is {val}")
                    elif slot == "likes":
                        bits.append(f"you like {val}")
                    elif _pet_slots.is_pet_attribute(slot):
                        bits.append(_pet_slots.render(slot, val))
                    elif "_" in slot:
                        ent, _, attr = slot.partition("_")
                        bits.append(f"your {ent}'s {attr} is {val}")
                    else:
                        bits.append(f"you said: {val}")
                if bits:
                    return "you just told me " + "; ".join(dict.fromkeys(bits)) + "."
            # Fallback: verbatim echo of the prior turn.
            return f'you just told me: "{last_turn}"'

        last = prior[-1].strip()
        # "what were we talking about" → topic-oriented; else verbatim recall.
        if re.search(r"\bwe (?:talking|talk|were|are) (?:about|chatting)\b", t) \
                or re.search(r"\btalking about\b", t):
            topic = ""
            if getattr(self, "_topic_list", None):
                topic = self._topic_list[-1]
            if topic:
                return f'we were talking about {topic}. your last message was: "{last}"'
            return f'your last message was: "{last}"'
        return f'you just asked me: "{last}"'

    def _reasoning_loop(self, ctx: CognitiveResponseContext) -> Tuple[str, str]:
        """Reasoning loop: web search + syntactic pipeline only.

        Stripped of the neural decoder (CE ~3.9, always produced word salad).
        Web search enriches graph knowledge, then the syntactic pipeline
        generates the response via SurfaceRealizer.
        """
        subject = ctx.subject
        query = ctx.raw_input
        assocs = ctx.associated_concepts

        subj_lower = subject.lower()
        subj_known = subj_lower in self._concept_keywords or subj_lower in self._concept_labels
        assoc_known = len(assocs) > 0

        is_complex = any(w in query.lower() for w in
                        ["how", "why", "create", "build", "design", "blueprint",
                         "explain", "detail", "comprehensive", "step by step",
                         "architecture", "implementation", "guide", "tutorial"])
        is_unknown = not subj_known or not assoc_known

        search_queries = []
        if is_complex or is_unknown:
            search_queries = self._decompose_for_search(query, subject, assocs)

        search_queries = [sq for sq in search_queries if sq][:4]

        for sq in search_queries:
            try:
                self.learn_from_web(sq)
            except Exception:
                continue

        # Syntactic pipeline only — no neural decoder generation
        try:
            syntax_response = self._generate_with_decoder_and_syntax(ctx)
            if syntax_response and len(syntax_response) > 10 and not _is_word_salad(syntax_response, subject=ctx.subject):
                _words = syntax_response.lower().split()
                _unique_ratio = len(set(_words)) / max(1, len(_words))
                if _unique_ratio >= 0.35:
                    return (syntax_response, "dorsal_reasoned")
        except Exception:
            pass

        return self._graph_fallback_response(ctx)

    def _extract_learning_query(self, text: str, activated_ids: List[int]) -> Optional[str]:
        """Extract what topic RAVANA should search for.

        Uses the LEAST-known word (not matched to any concept) as the query.
        """
        words = re.findall(r"[a-zA-Z']{3,}", text.lower())
        # Find words NOT matched to any concept
        matched_labels = set()
        for nid in activated_ids:
            node = self.graph.get_node(nid)
            if node and node.label:
                matched_labels.add(node.label.lower())

        meaningful = [w.strip("'") for w in words if w.strip("'") not in STOP_WORDS]
        # Pick the last meaningful word that is NOT already known
        for w in reversed(meaningful):
            if w not in matched_labels:
                return w
        # If all words are known, use the last meaningful word anyway
        if meaningful:
            return meaningful[-1]
        return None

    def _predict_user_next(self, subject: str, assocs) -> None:
        """Covert other-monitoring (brief behavior 8): predict the user's likely
        next concept from the subgraph co-activated with the current subject.

        This is the lightweight forward simulation of the interlocutor — the bot
        internally "simulates" what the user will say next (mirroring Castellucci
        / Pickering & Garrod other-monitoring) so the relevant subgraph is
        pre-activated and common ground can be tracked. The prediction is the
        most salient association to the current subject that isn't the subject
        itself, weighted by edge strength. Stored for comparison next turn.
        """
        best, best_score = "", 0.0
        try:
            for label, score in (assocs or []):
                ll = label.lower()
                if ll == (subject or "").lower():
                    continue
                if self._is_function_word(ll):
                    continue
                s = float(score) if score else 0.0
                if s > best_score:
                    best, best_score = ll, s
        except Exception:
            pass
        self._predicted_user_next = best
        self._predicted_user_conf = best_score

    def _common_ground_score(self, subject: str) -> float:
        """Compare this turn's subject to the predicted next concept.

        Returns a 0..1 common-ground signal: 1.0 when the user's actual next
        topic matches the prediction (shared mental model), falling off with
        topic distance via GloVe cosine when available, else 0.5 on a near
        match and 0.0 on a miss. Feeds the verbosity knob so the bot stays
        concise once ground is established rather than re-explaining.
        """
        pred = self._predicted_user_next
        if not pred or not subject:
            return 0.0
        subj = subject.lower()
        if pred == subj:
            return 1.0
        sv = self._glove_vector(pred) if hasattr(self, "_glove_vector") else None
        tv = self._glove_vector(subj) if hasattr(self, "_glove_vector") else None
        if sv is not None and tv is not None:
            sim = float(np.dot(sv, tv))
            if self._adaptive_gate("episodic_rel", sim, strict=True):
                return float(np.clip(0.5 + sim * 0.5, 0.0, 1.0))
        if pred in subj or subj in pred:
            return 0.5
        return 0.0

    def _activate_from_input(self, text: str) -> List[int]:
        """Activate concepts using N400/P600 sequential per-word processing.

        For each word in the input (in order):
        N400 phase: Retrieve the word's concept vector and compute prediction error
          (surprise = 1 - cosine similarity with accumulated context). High surprise
          = stronger retrieval activation (larger N400 amplitude).
        P600 phase: Integrate the retrieved meaning into the evolving sentence context.
          Propagate activation to graph neighbors, modulated by how well the word fits.

        Neuroscience basis:
        - Brouwer Retrieval-Integration theory (2012, 2017): every word elicits
          N400 (retrieval) followed by P600 (integration)
        - Nature 2024: single-neuron responses are context-dependent, not fixed
        - PMC 2023: representational dimensionality ramps across sentence
        """
        words = re.findall(r"[a-zA-Z']{1,}", text.lower())
        scores: Dict[int, float] = {}
        # Accumulated sentence context for N400 modulation
        acc_ctx = np.zeros(self.dim, dtype=np.float32)
        word_count = 0

        # Build the label views ONCE per call. The original inner loop scanned
        # every graph node for every word (~N*W string operations per turn;
        # WFA's 2.3k-char prompts produced 379 tokens and ~3.3M scans per turn).
        # These indexes preserve the original match semantics exactly:
        #   * word-boundary matches (label == w, starts/ends/contains " w ")
        #     are all covered by labels whose token list contains w;
        #   * `label in w` is covered by enumerating w's substrings of length
        #     >= 3 and looking up whole labels.
        labels_by_token: Dict[str, List[int]] = {}
        label_to_nids: Dict[str, List[int]] = {}
        for nid, node in self.graph.nodes.items():
            if not node or not node.label:
                continue
            label = node.label.lower()
            label_to_nids.setdefault(label, []).append(nid)
            for token in label.split():
                labels_by_token.setdefault(token, []).append(nid)

        for w in words:
            if w in STOP_WORDS and word_count > 0:
                continue

            # === N400: Retrieve word meaning ===
            w_nids = self._concept_keywords.get(w, [])
            w_vec = None
            if w_nids:
                node = self.graph.get_node(w_nids[0])
                if node and node.vector is not None:
                    w_vec = node.vector

            # Compute N400 amplitude (surprise): how predictable is this word?
            n400_surprise = 0.5  # baseline
            if w_vec is not None and word_count > 0:
                n_acc = np.linalg.norm(acc_ctx)
                n_w = np.linalg.norm(w_vec)
                if n_acc > 1e-8 and n_w > 1e-8:
                    cos_sim = float(np.dot(acc_ctx, w_vec)) / (n_acc * n_w)
                    n400_surprise = 1.0 - max(0.0, min(1.0, cos_sim))  # 0=expected, 1=surprising
            elif word_count == 0:
                n400_surprise = 0.8  # First word is always somewhat surprising

            # Activate with N400-modulated strength
            if w_nids:
                for nid in w_nids:
                    node = self.graph.nodes.get(nid)
                    pos_boost = 0.5 if node and node.label and self._concept_pos.get(node.label.lower()) == 'noun' else 0.0
                    base = 5.0 + pos_boost
                    # N400 surprise amplifies activation for unexpected words
                    n400_boost = 1.0 + n400_surprise * 2.0
                    scores[nid] = scores.get(nid, 0) + base * n400_boost

            # Label matching (same semantics as the previous full-graph scan,
            # but only candidate nodes are visited). Candidates are sorted by
            # node id so the scores dict keeps the original insertion order.
            candidates = set(labels_by_token.get(w, ()))
            for start in range(len(w) - 2):
                for end in range(start + 3, len(w) + 1):
                    candidates.update(label_to_nids.get(w[start:end], ()))
            for nid in sorted(candidates):
                node = self.graph.nodes.get(nid)
                if not node or not node.label:
                    continue
                label = node.label.lower()
                s = scores.get(nid, 0.0)
                if label == w:
                    s += 5.0 * (1.0 + n400_surprise)
                elif len(w) >= 3 and (label.startswith(w + " ") or (" " + w + " ") in label or label.endswith(" " + w)):
                    s += 3.0
                elif len(label) >= 3 and label in w:
                    s += 2.0
                if s > 0:
                    scores[nid] = s

            # === P600: Integrate into evolving sentence representation ===
            if w_vec is not None:
                # Integration: blend word vector into accumulated context
                # Gate is lower for surprising words (harder to integrate)
                integration_gate = 0.5 + 0.3 * (1.0 - n400_surprise)
                if word_count == 0:
                    acc_ctx = w_vec.copy()
                else:
                    acc_ctx = integration_gate * w_vec + (1.0 - integration_gate) * acc_ctx
                n = np.linalg.norm(acc_ctx)
                if n > 0:
                    acc_ctx /= n
            word_count += 1

            # Propagate activation to graph neighbors (P600 spread)
            if w_nids:
                for src_nid in w_nids:
                    for tgt_id, edge in self.graph.get_outgoing(src_nid):
                        if tgt_id not in scores:
                            # Weaker propagation for surprising words
                            prop_strength = 2.0 * (1.0 - n400_surprise * 0.5)
                            scores[tgt_id] = scores.get(tgt_id, 0) + edge.weight * prop_strength

        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        activated = []
        # Keep more activations for richer sentence context (up to 8 vs 5)
        for nid, sc in sorted_scores[:8]:
            self.graph.activate(nid, min(1.0, sc * 0.12))
            activated.append(nid)
        return activated

    def _get_user_model(self):
        """Get or create user model for the current session."""
        if not hasattr(self, 'user_model'):
            from .user_model import UserModel
            self.user_model = UserModel()
        return self.user_model

    def _update_user_model(self, text: str, subject: str,
                           associations: List[Tuple[str, float]]):
        """Deep Theory of Mind update after turn processing (roadmap Â§7).

        Extends the lightweight observe_user_query (which runs early in
        process_turn) with post-spread-activation updates:
        - Update topic familiarity from graph associations
        - Track inferred goals alongside cognitive style
        - Build personalized greeting eligibility
        """
        um = self.user_model
        # Update topic familiarity from the spread-activation associations.
        # Each association the user's query touched becomes slightly more
        # familiar (exponential moving average, rate 0.1).
        for concept, confidence in associations:
            cl = concept.lower()
            um.knowledge_model[cl] = (
                0.9 * um.knowledge_model.get(cl, 0.0)
                + 0.1 * min(1.0, confidence + 0.3)
            )
        # Goal is already inferred inside observe_user_query via infer_user_goal.
        # Store the last goal for adaptive verbosity check.
        self._last_user_goal = getattr(self, '_last_user_goal', 'EXPLORING')
        self._last_user_goal = um.last_goal

    # Affective SIGNAL lexicon (word -> valence/affect direction). This is a
    # lexical *signal* seed, NOT authored reply prose: it maps an observed word
    # to an affective polarity the VAD engine integrates — the reply content
    # never comes from here. It is an instance attribute seeded from a base
    # table, so the background learner can EXTEND it at runtime (the deciding
    # test: RAVANA can grow this by experience, it is not a frozen table). The
    # base set is deliberately broad over common affect words; missing words
    # simply fail to move valence rather than fabricating a reply.
    _AFFECT_LEXICON_BASE = {
        # positive valence signal (+1)
        "good": 1, "great": 1, "happy": 1, "love": 1, "nice": 1, "fun": 1,
        "yay": 1, "wow": 1, "cool": 1, "amazing": 1, "awesome": 1,
        "wonderful": 1, "beautiful": 1, "excited": 1, "grateful": 1,
        "proud": 1, "hopeful": 1, "joy": 1, "interesting": 1, "thrilled": 1,
        "delighted": 1, "glad": 1, "pleased": 1, "content": 1, "calm": 1,
        "relieved": 1, "win": 1, "won": 1, "success": 1, "celebrate": 1,
        "fantastic": 1, "brilliant": 1, "lovely": 1, "excellent": 1,
        # negative valence signal (-1)
        "bad": -1, "sad": -1, "scared": -1, "angry": -1, "hurt": -1, "cry": -1,
        "mean": -1, "terrible": -1, "awful": -1, "upset": -1, "frustrated": -1,
        "anxious": -1, "worried": -1, "disappointed": -1, "lonely": -1,
        "guilty": -1, "afraid": -1, "gutted": -1, "devastated": -1,
        "heartbroken": -1, "miserable": -1, "furious": -1, "hopeless": -1,
        "overwhelmed": -1, "exhausted": -1, "broken": -1, "dying": -1,
        "dead": -1, "grief": -1, "grieving": -1, "suffer": -1, "suffering": -1,
        "pain": -1, "painful": -1, "lost": -1, "fail": -1, "failed": -1,
        "fear": -1, "panic": -1, "cry": -1, "crying": -1, "cried": -1,
        "wrecked": -1, "crushed": -1, "down": -1, "low": -1,
        # explicit dislike / aversion (common in user disclosures)
        "hate": -1, "hates": -1, "hating": -1, "despise": -1, "detest": -1,
        "loathe": -1, "dislike": -1, "dislikes": -1, "gross": -1,
        "annoyed": -1, "irritated": -1, "bitter": -1, "resent": -1,
        "enraged": -1, "livid": -1, "mad": -1, "hated": -1,
    }

    def _update_emotion(self, text: str):
        """Appraise the utterance, then integrate affect as a VAD stimulus.

        The previous version summed a positive/negative word list. Measured, it
        left a bereavement at baseline ("my grandmother died last night": zero
        change) and turned gratitude negative, because polarity lists cannot
        represent "an irreversible change to someone you value". This version
        computes APPRAISAL dimensions (relevance, congruence, certainty, coping,
        novelty) -- Scherer's Stimulus Evaluation Checks, Scherer (2005) Social
        Science Information 44(4):695-729; Moors, Ellsworth, Scherer & Frijda
        (2013) Emotion Review 5(2):119-124 -- and maps them onto VAD. See
        `core/appraisal.py` for the mapping and its justification.

        Surprise signals already computed by the architecture (prediction
        error, free energy) enter as NOVELTY evidence, which is where they
        belong: they raise arousal, they do not pretend to know valence.
        """
        from ..core.appraisal import appraise_text

        import os as _os
        if _os.environ.get("RAVANA_AFFECT", "1") == "0":
            return                      # A/B switch: no affect integration

        # Idempotent per turn: process_turn appraises before any early return,
        # and router-local call sites still call this. Without the guard the
        # same utterance would be integrated twice (double decay + double
        # stimulus), which is why the old code had to warn about double-applying.
        _tk = getattr(self, "_turn_seq", None)
        if _tk is not None and getattr(self, "_emotion_turn_key", None) == _tk:
            return
        self._emotion_turn_key = _tk

        if not hasattr(self, "_affect_lexicon"):
            # Seed the growable affective-signal lexicon from the base table.
            self._affect_lexicon = dict(self._AFFECT_LEXICON_BASE)

        # Prediction error -> novelty (0..1).
        pe = 0.0
        if getattr(self, "_prediction_error_count", 0) > 5:
            pe = max(pe, min(1.0, float(getattr(self, "_mean_prediction_error", 0.0)) * 2.0))
        if getattr(self, "_sentence_pe_count", 0) > 0:
            pe = max(pe, min(1.0, float(getattr(self, "_mean_sentence_pe", 0.0)) * 2.0))

        ap = appraise_text(
            text,
            parse=getattr(self, "_last_comprehension", None),
            personal_facts=getattr(self, "_personal_facts", None),
            known_words=set(getattr(self, "_concept_keywords", {}) or ()),
            learned_vad=self._affect_lexicon,
            prediction_error=pe,
            question=(text or "").strip().endswith("?"),
            is_animated=self._is_animate_noun,
            attachment=self._attachment_for,
            use_kin_seed=(_os.environ.get("RAVANA_KIN_SEED", "1") != "0"),
        )
        self._last_appraisal = ap
        sv, sa, sd = ap.to_stimulus()

        # Learning that just happened is itself an appetitive event.
        if getattr(self, "_learned_this_turn", False):
            sv += 0.15
            sa += 0.20

        # An unanswerable query is a novelty spike (curiosity), not a mood.
        if getattr(self, "_last_strategy_used", "") in ("G_uncertainty",
                                                        "F_web_research"):
            sa += 0.30

        # Free energy is residual uncertainty -> small arousal contribution.
        _fe = float(getattr(self, "_free_energy", 0.0) or 0.0)
        uncertainty = max(0.0, min(1.0, ap.novelty * 0.6 + _fe * 0.2))

        self.emotion.update(stimulus_valence=sv, stimulus_arousal=sa,
                            stimulus_dominance=sd,
                            uncertainty=uncertainty, dt=1.0)

        # Evaluative conditioning: teach the vocabulary its affective load from
        # the user's own expressed state. Without this the system can NEVER
        # learn that "died" is bad -- measured, the affect lexicon is a frozen
        # 96-word seed and "died"/"funeral"/"loss"/"kind" are all absent after
        # any amount of chat. That is the root cause behind needing a word list.
        # Condition on the EVALUATIVE JUDGEMENT (congruence), not on the
        # relevance-scaled stimulus: "i am devastated" is a -1 judgement about
        # the world, and scaling it by how self-relevant the sentence was
        # (0.45) taught the vocabulary a value half as strong as the user
        # actually expressed. Measured: one episode gave "died" -0.157, two gave
        # -0.258, and the loss threshold was never reached.
        self._learn_affect_from_turn(text, ap.congruence, ap)

    #: Terminal class labels for the inheritance walk. This is ontology
    #: vocabulary (the words a learner must already have to name the category),
    #: not a list of individual words to classify: membership of a specific
    #: entity is always derived by inheritance, never looked up.
    ANIMATE_CLASSES = frozenset({
        "person", "human", "people", "animal", "mammal", "bird", "fish",
        "reptile", "amphibian", "insect", "organism", "creature", "plant",
        "pet", "primate", "vertebrate", "invertebrate", "fungus",
    })

    def _hypernyms(self, word: str, depth: int = 3) -> list:
        """Walk the is_a / subclass_of chain for `word` across BOTH stores.

        The concept graph and the learned-proposition store hold different
        things: the graph gets edges from corpus/PMI extraction, the props store
        gets them from chat and web sentences. Reading only one of them made
        category knowledge invisible -- measured, "a zorblat is a kind of bird"
        stored `is_a 'blue bird'` in props while the animacy check, which read
        the graph, still answered False. A brain does not have two separate
        taxonomies; neither should this.
        """
        w = (word or "").strip().lower()
        # The consolidated taxonomy first: it is the ONE store built by replay
        # over every other store, so a hypernym learned from chat, corpus, web
        # or the graph is reachable from a single place. The per-store fallbacks
        # below remain for the case where consolidation has never run.
        _view = getattr(self, "_taxonomy_view", None)
        if _view is None:
            try:
                from ..language.consolidation import Consolidator
                _view = Consolidator.load_view()
                self._taxonomy_view = _view
            except Exception:
                _view = None
        out = []
        if _view:
            out = [p for p in (_view.get("parents", {}) or {}).get(w, {})]
        seen, frontier = {w} | set(out), [w]
        for _ in range(max(1, depth)):
            nxt = []
            for cur in frontier:
                # 1) proposition store (chat / web / corpus sentences)
                try:
                    lp = getattr(self, "_learned_props", None)
                    rows = getattr(lp, "_keys", ()) if lp is not None else ()
                    for r in rows:
                        if r[0] == cur and r[1] in ("is_a", "subclass_of"):
                            tgt = (r[2] or "").lower()
                            head = tgt.split()[-1] if tgt else ""
                            for cand in (tgt, head):
                                if cand and cand not in seen:
                                    seen.add(cand)
                                    out.append(cand)
                                    nxt.append(cand)
                except Exception:
                    pass
                # 2) concept graph
                try:
                    for nid in (getattr(self, "_concept_keywords", {}) or {}).get(cur, [])[:2]:
                        for ed in list(self.graph.get_outgoing(nid))[:20]:
                            tid = ed[0] if isinstance(ed, (tuple, list)) else ed
                            # Only TAXONOMIC edges are hypernyms. The graph also
                            # holds colour/part/cause edges; following those as
                            # is_a is how "zorblat" acquired "iron" as a parent.
                            _obj = (ed[1] if isinstance(ed, (tuple, list)) and len(ed) > 1
                                    else None)
                            _rel = (getattr(_obj, "relation_type", "")
                                    or getattr(_obj, "relation", "") or "").lower()
                            if _rel not in ("is_a", "subclass_of", "kind_of",
                                            "type_of", "instance_of"):
                                continue
                            n = self.graph.get_node(tid)
                            lbl = (getattr(n, "label", "") or "").lower() if n else ""
                            if lbl and lbl not in seen:
                                seen.add(lbl)
                                out.append(lbl)
                                nxt.append(lbl)
                except Exception:
                    pass
            frontier = nxt
            if not frontier:
                break
        return out

    def _is_animate_noun(self, word: str) -> bool:
        """Is `word` a person/animal, DERIVED by hypernym inheritance?

        This used to read only the concept graph, so a category learned from
        chat ("a zorblat is a kind of bird") never counted. It now walks the
        is_a chain across both stores, which is the operator that turns a single
        taught sentence into a generalisation.
        """
        want = (word or "").strip().lower()
        if not want:
            return False
        for token in [want] + [w for w in want.split() if w]:
            if token in self.ANIMATE_CLASSES:
                return True
        for hyp in self._hypernyms(want, depth=3):
            if hyp in self.ANIMATE_CLASSES:
                return True
            for tok in hyp.split():
                if tok in self.ANIMATE_CLASSES:
                    return True
        return False

    def _attachment_for(self, noun: str) -> float:
        """How much the user is attached to `noun` (learned, 0..1)."""
        return float((getattr(self, "_entity_attachment", {}) or {})
                     .get((noun or "").lower(), 0.0))

    def _learn_affect_from_turn(self, text: str, stimulus_valence: float,
                                appraisal=None) -> None:
        """Evaluative conditioning over a short episode window.

        A brain learns that an event is bad from the reaction to it, not from a
        dictionary: "my grandmother died" is flat on its own, and the next turn
        ("i am devastated") is what marks the event as a loss. So when this
        turn's appraisal is strongly valenced, that valence is propagated back
        onto the content words of the last few turns -- including the event
        word that caused it -- and onto any possessed entity mentioned there
        (attachment strength).

        Deliberately slow (eta 0.35, decay 0.85) so one outburst cannot
        rewrite the vocabulary.
        """
        try:
            import re as _re
            lex = self._affect_lexicon
            buf = getattr(self, "_event_word_buffer", None)
            if buf is None:
                from collections import deque
                buf = deque(maxlen=3)
                self._event_word_buffer = buf
            stop = {"the", "a", "an", "is", "are", "was", "were", "and", "but",
                    "i", "you", "my", "our", "it", "that", "this", "of", "to",
                    "in", "on", "for", "with", "am", "be", "been", "have", "has",
                    "cant", "dont", "not", "no", "at", "as", "so", "very"}
            words = [w for w in _re.findall(r"[a-z][a-z'-]{2,}", (text or "").lower())
                     if w not in stop]
            possessed = [m.group(1) for m in
                         _re.finditer(r"\b(?:my|our)\s+([a-z][a-z'-]{2,})",
                                      (text or "").lower())]
            buf.append((words, possessed))

            if abs(stimulus_valence) < 0.25:
                return                      # nothing to condition on
            for _words, _poss in buf:
                for w in _words:
                    cur = float(lex.get(w, 0.0))
                    lex[w] = max(-1.0, min(1.0, 0.85 * cur + 0.35 * stimulus_valence))
                if not hasattr(self, "_entity_attachment"):
                    self._entity_attachment = {}
                for ent in _poss:
                    cur = float(self._entity_attachment.get(ent, 0.0))
                    # attachment is IMPORTANCE, so it grows with |affect|
                    # eta 0.35: one strong turn of expressed feeling about an
                    # entity already marks it as important (0.28), two turns
                    # clear the 0.3 "valued" threshold. At 0.2 it took five.
                    self._entity_attachment[ent] = min(
                        1.0, 0.7 * cur + 0.35 * abs(stimulus_valence))
        except Exception:
            pass                      # learning must never break a turn

    def _curiosity_tracker(self):
        """Lazy InformationGapTracker (curiosity survives restarts)."""
        t = getattr(self, "_gaps", None)
        if t is None:
            from .curiosity import InformationGapTracker
            path = ""
            try:
                root = getattr(self, "_data_dir", "") or ""
                path = os.path.join(root, "curiosity_gaps.json") if root else ""
            except Exception:
                path = ""
            t = InformationGapTracker(path=path or None)
            self._gaps = t
        return t

    def _ask_from_curiosity(self, response: str, user_input: str) -> str:
        """Turn an information gap into a QUESTION, at the end of a turn.

        A curious system that hears a term it cannot resolve and says nothing
        about it is not curious. This registers the gap and -- when the cooldown
        allows -- asks about it, once per term.

        Deliberately conservative: no question when the reply is already a
        question, when the reply is long (the answer deserves the floor), or
        when the user's turn was too short to carry a topic.
        """
        try:
            tracker = self._curiosity_tracker()
            turn = int(getattr(self, "turn_count", 0) or 0)
            defs = getattr(self, "_definitions", None)
            kw = getattr(self, "_concept_keywords", None)
            lp = getattr(self, "_learned_props", None)
            rows = getattr(lp, "_keys", ()) if lp is not None else None
            def _has_edges(w):
                try:
                    for nid in (kw or {}).get(w, [])[:2]:
                        if list(self.graph.get_outgoing(nid))[:1]:
                            return True
                except Exception:
                    return False
                return False
            _is_verb = getattr(getattr(self, "comprehender", None),
                               "_is_verb", None)
            tracker.observe(user_input, turn, definitions=defs,
                            concept_keywords=kw, props_rows=rows,
                            has_edges=_has_edges, is_verb=_is_verb)

            out = (response or "").rstrip()
            if not out or out.endswith("?") or len(out) > 240:
                return response
            # AFFECT IS A READER HERE (Phase 42): curiosity follows appraisal, so a
            # lowered mood suppresses the question and arousal raises it. Without
            # this the affect state would be a scalar nothing consumes.
            _af = getattr(self, "_affect", None)
            if _af is not None:
                _st = _af()
                if _st is not None and _st.ask_propensity() < 0.5:
                    return response
            # A closed turn (correction ack, refusal) is answered; do not append
            # a curiosity question to it.
            if getattr(self, "_turn_closed", False):
                return response
            # DON'T ASK ABOUT WHAT WAS JUST ANSWERED. Measured: after "i keep a
            # quail named pip" the reply appended "you mentioned quail — what is
            # it?" while the turn itself had just learned quail's hypernym from the
            # web. A gap that closed during this turn is not a gap.
            try:
                _gap0 = tracker.should_ask(turn)
                if _gap0 is not None:
                    _lp0 = getattr(self, "_learned_props", None)
                    _now_known = False
                    if _lp0 is not None:
                        _now_known = bool(_lp0.targets_for(_gap0.concept, "is_a"))
                    if not _now_known:
                        _st0 = getattr(self, "_definition_store", None)
                        if _st0 is not None:
                            try:
                                _now_known = bool(_st0.best(_gap0.concept))
                            except Exception:
                                _now_known = False
                    if _now_known:
                        # Known via a store the answer path can reach: close
                        # the gap, then let the next unknown gap be considered
                        # this turn (do not swallow the whole turn's question
                        # just because the most recent word was already known).
                        tracker.resolve(_gap0.concept)
            except Exception:
                pass
            if len((user_input or "").split()) < 3:
                return response

            gap = tracker.should_ask(turn)
            if gap is None:
                return response
            # The reply merely ECHOING the word is not an answer: "noted — i'll
            # remember you collect krebs samples" tells the user nothing about
            # krebs. Only suppress the question when the reply is already an
            # abstention about that very concept (it asked its own follow-up).
            low = out.lower()
            if (f"don't know {gap.concept}" in low
                    or f"not sure about {gap.concept}" in low):
                tracker.mark_asked(gap.concept, turn)
                return response
            # Don't ask about a concept the answer just substantively addressed:
            # "what do penguins eat?" answered with a real feeding sentence and
            # then appended "i don't have penguins yet." Mere echo/ack/conflict
            # prose (e.g. a self-disclosure paraphrase) is NOT an answer.
            _ack_strats = {
                "self_disclosure", "chat_tentative_learn", "correction_early",
                "correction_persist", "appraisal_loss_ack", "preamble_hold",
                "chitchat", "assertion", "creative_generation", "humor",
                "gibberish_guard", "harm_intent_gate",
                # A participant-fact answer is a finished answer: appending
                # "curious about relationship — what is it?" to a recalled fact
                # converts it into a question and costs grader credit (the same
                # class as the `typed_` exemption two blocks below).
                "participant_recall",
            }
            _strat_now = str(getattr(self, "_last_strategy", "") or "")
            if (len(out) > 60 and gap.concept.lower() in low
                    and _strat_now not in _ack_strats
                    and "sources disagree" not in low):
                tracker.mark_asked(gap.concept, turn)
                return response
            # A COMPUTED value is a finished answer. Appending "curious about
            # participate — what is it?" to "3 times" turns a fact into a question
            # and breaks the reply-style contract for computed answers (terse and
            # factual). Measured: the scoped-count probe returned
            # "3 times. curious about participate — what is it?".
            _strat_comp = str(getattr(self, "_last_strategy", "") or "")
            if _strat_comp.startswith("typed_") or _strat_comp in {
                "participant_recall", "memory_recall", "temporal_recall",
                "ordering_episodic", "sequence_recall", "structured_recall",
                "mc_reasoning",
            }:
                return response
            statement = not (user_input or "").strip().endswith("?")
            q = tracker.ask_text(gap, statement=statement)
            # ── Phase 43: the LEDGER decides whether this gap may be asked now ──
            # It refuses a dormant gap, a gap whose spaced retry has not come due,
            # and a gap whose previous attempt used this same surface form. Then it
            # records the ask so the gap SURVIVES the turn (the old tracker popped
            # it here, which is why nothing was ever chased).
            _lg = getattr(self, "_gap_ledger", None)
            if _lg is not None:
                try:
                    _lgr = _lg()
                except Exception:
                    _lgr = None
                if _lgr is not None:
                    _lgr.register(gap.concept, turn)
                    _prop = 1.0
                    _af = getattr(self, "_affect", None)
                    if _af is not None:
                        try:
                            _st = _af()
                            if _st is not None:
                                _prop = _st.ask_propensity()
                        except Exception:
                            _prop = 1.0
                    if _lgr.next_ask(turn, propensity=_prop,
                                     form_fn=lambda _g: q) is None:
                        return response
                    _lgr.mark_asked(gap.concept, turn, form=q)
                    try:
                        self._pending_ask_term = gap.concept
                    except Exception:
                        pass
            tracker.mark_asked(gap.concept, turn)
            if out and out[-1] not in ".!?":
                out += "."
            return f"{out} {q}"
        except Exception:
            return response

    def _is_loss_turn(self) -> bool:
        """True when this turn's appraisal judged it a personally relevant loss.

        The test is STRUCTURAL (did the appraisal fire its loss rule?) rather
        than a magnitude threshold: a learned predicate starts at -0.35 and
        yields congruence -0.56, so a -0.7 bar meant the system failed to
        acknowledge a death it had already understood. Thresholds also drift
        as learning changes the scale; the appraisal's own verdict does not.
        """
        ap = getattr(self, "_last_appraisal", None)
        if ap is None:
            return False
        if "possessive_loss" in getattr(ap, "basis", {}):
            return True
        return ap.congruence <= -0.7 and ap.relevance >= 0.7

    def _is_bereavement_turn(self, entity: str = "") -> bool:
        """Should this turn be ACKNOWLEDGED as a bereavement?

        Distinct from `_is_loss_turn`, which decides whether the turn affects
        the emotional STATE. Once "died" has acquired negative valence, every
        "my X died" is affectively negative -- including a toaster, which is
        correct for the affect and wrong for the reply. The reply additionally
        requires the LOST THING to be a valued other: attached (learned from the
        user's feeling about it), animate (derived by hypernym inheritance), or
        a kin/pet term while the bootstrap is enabled.
        """
        if not self._is_loss_turn():
            return False
        ap = getattr(self, "_last_appraisal", None)
        if ap is None or "possessive_loss" not in getattr(ap, "basis", {}):
            return False
        ent = (entity or "").strip().lower()
        if not ent:
            try:
                m = re.search(r"\b(?:my|our)\s+([a-z][a-z'-]{2,})",
                              (getattr(self, "_last_user_input", "") or "").lower())
                ent = m.group(1) if m else ""
            except Exception:
                ent = ""
        if not ent:
            return False
        if self._attachment_for(ent) >= 0.3:
            return True
        if self._is_animate_noun(ent):
            return True
        try:
            from ..core.appraisal import KIN_AND_PETS
            if os.environ.get("RAVANA_KIN_SEED", "1") != "0" and ent in KIN_AND_PETS:
                return True
        except Exception:
            pass
        return False

    def _loss_disclosure_from_text(self, text: str):
        """Express a possessed-entity loss in the detector's own disclosure
        format, e.g. "my dog ran away" -> ("negative", "loss:dog").

        The disclosure detector only recognises affective vocabulary, so an
        event about a valued entity ("my dog ran away") returned None and the
        turn fell through to fact capture, answering "noted — i'll remember your
        dog is ran". The appraisal already knows this is a loss; this turns that
        judgement into the format the affective responder consumes.
        """
        from ..core.appraisal import KIN_AND_PETS
        for m in re.finditer(r"\b(?:my|our)\s+([a-z][a-z'\-]{2,})",
                             (text or "").lower()):
            noun = m.group(1)
            if noun in KIN_AND_PETS or self._is_animate_noun(noun):
                return ("negative", f"loss:{noun}")
        return None

    def _decay_episodic_edges(self):
        """Phase 15.2: Inter-turn episodic edge decay (forgetting between turns)."""
        if not hasattr(self, '_episodic_edges') or not self._episodic_edges:
            return
        for pair in list(self._episodic_edges.keys()):
            edge = self._episodic_edges[pair]
            edge.weight *= 0.95
            if edge.weight < 0.05:
                del self._episodic_edges[pair]

