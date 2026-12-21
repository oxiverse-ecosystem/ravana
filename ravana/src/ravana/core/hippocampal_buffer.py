"""
Hippocampal Buffer — Episodic Fact Memory with Pattern Completion
=================================================================
Implements a fast-learning, high-capacity, temporary buffer for episodic
factual assertions, inspired by hippocampal pattern completion.

Neuroscience grounding:
- Hippocampus performs pattern completion: from partial cue → full memory trace
- Fast learning, temporary storage, turn-gated decay
- Sleep consolidation transfers high-confidence facts to neocortical graph

Design:
- Stores (subject, predicate, object, turn_number, confidence) triples
- Pattern completion retrieval: query by subject cue
- Turn-gated decay: facts older than N turns naturally fade
- Reinforcement: facts referenced in user queries get strengthened
- Recall triggers route to this buffer instead of the graph
"""
from typing import Any, Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import defaultdict
from datetime import datetime
import time


@dataclass
class FactTriple:
    """A single episodic fact with metadata."""
    subject: str
    predicate: str
    object: str
    turn_number: int
    confidence: float = 0.8
    rehearsal_count: int = 1
    timestamp: float = field(default_factory=time.time)
    consolidated: bool = False  # True after sleep consolidation → graph edges
    # Temporal grounding (Phase 1): the real-world date of the session in which
    # the fact was stated, and the absolute date the fact REFERS to (resolved
    # from relative phrases like "yesterday"/"3 years ago" against session_date).
    session_date: Optional[datetime] = None
    absolute_date: Optional[datetime] = None
    # Knowledge-update bookkeeping (Phase 4): superseded facts are kept for
    # "you said X before but now Y" queries; the active one is returned first.
    superseded: bool = False
    # Source monitoring: True when the fact is a USER self-disclosure ("my cat
    # is pixel"). User facts stay in the buffer for episodic recall but are
    # NEVER drained into the neocortical world graph — the entity-keyed edge
    # would conflate "this user's cat" with "cats in general". They graduate
    # through UserModel.personal_facts instead.
    user_fact: bool = False
    # Temporal context (TCM; docs/RESEARCH_TEMPORAL_ORDER.md § 2): the drifting
    # context vector that was active when this fact was encoded. Order/recency
    # are read out as cos(c_now, encoding_context), so they survive missing or
    # coarse timestamps — exactly where a date read-off fails.
    encoding_context: Optional[Any] = None
    # Engram identity and source (docs/IMPLEMENTATION_PLAN_MEMORY.md stage 0).
    # engram_id: the event this record belongs to, minted at the last boundary by
    # SituationModel. said_by: WHO uttered it — a key component, distinct from
    # `subject` (the fact's referent). "Caroline loves painting" said by Melanie is
    # Melanie's turn carrying Caroline's fact; collapsing the two cost LoCoMo
    # Cat-4 5/70 -> 1/70. Source monitoring then REJECTS on fields already here
    # (Johnson, Hashtroudi & Lindsay 1993) instead of scanning content.
    engram_id: Optional[int] = None
    said_by: str = ""
    # Discourse anaphora binding (docs/RESEARCH_EVENT_TIME_BINDING.md § 2.2):
    # the salient noun phrase of the preceding sentence in the same turn, so a
    # pronoun-only sentence ("I bought it about three weeks ago") stays reachable
    # from the entity it refers to ("coffee maker"). Binding edge, not a rewrite.
    context_entity: str = ""
    # Encoding-time clause-local event frames (docs/RESEARCH_EVENT_TIME_BINDING.md
    # § 2.1): each time expression bound to the predicate it scopes over, with
    # source granularity. Serialized as plain dicts for storage compatibility.
    event_frames: List[Dict] = field(default_factory=list)


@dataclass
class HippocampalConfig:
    """Configuration for hippocampal buffer."""
    max_facts: int = 50  # Maximum episodes before oldest decay
    decay_turns: int = 50  # Turns before unrehearsed facts decay
    confidence_threshold: float = 0.6  # Min confidence for direct retrieval
    replay_batch_size: int = 10  # How many facts to replay during sleep


class HippocampalBuffer:
    """Fast-learning episodic fact buffer with pattern completion.

    Stores recent factual assertions and supports pattern-completion retrieval.
    """

    def __init__(self, config: Optional[HippocampalConfig] = None):
        self.config = config or HippocampalConfig()
        self.facts: Dict[str, List[FactTriple]] = defaultdict(list)  # subject → [facts]
        self._all_facts: List[FactTriple] = []  # Flat list for decay/consolidation
        self._turn_counter: int = 0
        self._recent_retrievals: Set[str] = set()
        # Occurrence registry (plan stage 0): engram_id -> {normalised utterance}.
        # A SET, not a counter, so identical content inside one episode counts once
        # and a count is |set| at read time rather than an increment kept in step
        # by hand.
        self.occurrences: Dict[int, Set[str]] = {}
        # Records written without an engram id. The engine stamps one on every
        # path it owns; this counter exists so a test can assert it stays 0 instead
        # of the absence being silent (plan stage 0: an unattributed record must
        # not silently exist).
        self.unattributed_writes: int = 0

    # ── occurrence API (counting reads the SET; it never increments) ────────
    def occurrence_set(self, engram_id: Optional[int] = None
                       ) -> Set[Tuple[int, str]]:
        """Distinct occurrences as (engram_id, normalised utterance) pairs.

        The pair IS the event identity: the same words in a different episode are
        a different occurrence, and the same words twice in one episode are one
        (Kahneman, Treisman & Gibbs 1992 — re-viewing a file is not a new file).
        Returning texts alone would collapse those two cases into one, which is
        exactly the double-count / under-count confusion the registry exists to
        prevent.
        """
        if engram_id is None:
            return {(e, t) for e, s in self.occurrences.items() for t in s}
        _e = int(engram_id)
        return {(_e, t) for t in self.occurrences.get(_e, set())}

    def occurrence_count(self, engram_id: Optional[int] = None) -> int:
        return len(self.occurrence_set(engram_id))

    def advance_turn(self):
        """Advance turn counter and apply decay to unrehearsed facts."""
        self._turn_counter += 1
        self._apply_decay()

    def store(self, subject: str, predicate: str, object: str,
              confidence: float = 0.8, aliases: Optional[List[str]] = None,
              session_date: Optional["datetime"] = None,
              absolute_date: Optional["datetime"] = None,
              user_fact: bool = False,
              encoding_context: Optional[Any] = None,
              engram_id: Optional[int] = None,
              said_by: str = "",
              context_entity: str = "",
              event_frames: Optional[List[Dict]] = None):
        """Store a factual assertion in the hippocampal buffer.

        If the same (subject, predicate, object) triple already exists,
        strengthen its confidence and rehearsal count.

        Args:
            subject: Primary subject key
            predicate: Relation predicate
            object: Object value
            confidence: Confidence score (0-1)
            aliases: Additional subject aliases to index this fact under
                     (e.g., content words from the user's statement)
            session_date: Real-world date of the session (Phase 1 temporal)
            absolute_date: Resolved absolute date the fact refers to
        """
        subj_lower = subject.lower().strip()
        obj_lower = object.lower().strip()
        pred_lower = predicate.lower().strip()

        # Build all keys: primary subject + any aliases
        all_keys = [subj_lower]
        if aliases:
            for alias in aliases:
                a = alias.lower().strip()
                if a and a != subj_lower and len(a) >= 2:
                    all_keys.append(a)

        # Check if this exact triple already exists under any key
        existing = None
        for key in all_keys:
            for fact in self.facts.get(key, []):
                if fact.predicate == pred_lower and fact.object == obj_lower:
                    existing = fact
                    break
            if existing:
                break

        if existing:
            # Strengthen existing memory
            existing.confidence = min(1.0, existing.confidence + 0.1)
            existing.rehearsal_count += 1
            existing.turn_number = self._turn_counter
            existing.timestamp = time.time()
            existing.user_fact = existing.user_fact or user_fact
            # A rehearsal strengthens the trace but must not overwrite the
            # context it was ENCODED in (encoding specificity).
            if encoding_context is not None and existing.encoding_context is None:
                existing.encoding_context = encoding_context
            # Encoding specificity (Tulving): the episodic trace keeps the
            # date of FIRST encoding. A later-session rehearsal must never
            # retroactively shift the event onto the rehearsal's session
            # date — that was the LoCoMo 'when did X' leak. Later info only
            # FILLS a gap (fact stored before its date was known).
            if session_date is not None and existing.session_date is None:
                existing.session_date = session_date
            if absolute_date is not None and existing.absolute_date is None:
                existing.absolute_date = absolute_date
            if context_entity and not getattr(existing, "context_entity", ""):
                existing.context_entity = context_entity
            if event_frames and not getattr(existing, "event_frames", None):
                existing.event_frames = list(event_frames)
            # A rehearsal inside a DIFFERENT event is still a second occurrence,
            # so the occurrence registry is updated on this branch too — putting it
            # only on the "new record" branch meant a repeat in a new engram
            # silently vanished from the count.
            if engram_id is not None:
                self.occurrences.setdefault(int(engram_id), set()).add(obj_lower)
            else:
                self.unattributed_writes += 1
            # Ensure it's indexed under all keys
            for key in all_keys:
                if existing not in self.facts.get(key, []):
                    self.facts[key].append(existing)
        else:
            # New episodic memory
            fact = FactTriple(
                subject=subj_lower,
                predicate=pred_lower,
                object=obj_lower,
                turn_number=self._turn_counter,
                confidence=confidence,
                session_date=session_date,
                absolute_date=absolute_date,
                user_fact=user_fact,
                encoding_context=encoding_context,
                engram_id=engram_id,
                said_by=(said_by or "").strip().lower(),
                context_entity=(context_entity or "").strip().lower(),
                event_frames=list(event_frames or []),
            )
            # OCCURRENCE REGISTRY (plan stage 0): the same function that mints a
            # record is the only increment site, so a count can never diverge from
            # identity (Gallistel & Gelman 1992 - counting is a process, not a
            # lookup). Identity is (engram, normalised content): repeating one
            # event inside an unbroken episode does not open a new file
            # (Kahneman, Treisman & Gibbs 1992), while the same wording in a
            # different engram does.
            if engram_id is not None:
                self.occurrences.setdefault(int(engram_id), set()).add(obj_lower)
            else:
                self.unattributed_writes += 1
            # Index under all keys for multi-alias lookup
            for key in all_keys:
                self.facts[key].append(fact)
            self._all_facts.append(fact)

        # Enforce the capacity policy. Previously this ran only at 2x cap, so the
        # buffer silently overshot its own limit and trimmed in bursts — which made
        # the eviction key apply to a different set depending on arrival order.
        if len(self._all_facts) > self.config.max_facts:
            self._trim_oldest()

    def retrieve(self, subject: str) -> Optional[List[FactTriple]]:
        """Pattern completion: retrieve facts by subject cue.

        Returns all facts matching the subject with confidence > threshold.
        Strengthens retrieved facts (retrieval practice effect).
        """
        subj_lower = subject.lower().strip()
        subj_facts = self.facts.get(subj_lower, [])

        if not subj_facts:
            # Fuzzy match: try to find partial or substring matches
            for s, facts in self.facts.items():
                if subj_lower in s or s in subj_lower:
                    subj_facts = facts
                    break

        if not subj_facts:
            return None

        # Filter by confidence threshold and reinforce
        valid = []
        for fact in subj_facts:
            if fact.confidence >= self.config.confidence_threshold:
                # Deduplicate by checking if already in valid list
                if not any(v.subject == fact.subject and v.predicate == fact.predicate and v.object == fact.object for v in valid):
                    valid.append(fact)
                # Retrieval practice: strengthen
                fact.confidence = min(1.0, fact.confidence + 0.05)
                fact.rehearsal_count += 1
                self._recent_retrievals.add(subj_lower)

        return valid if valid else None

    def retrieve_any(self, cues: List[str]) -> Optional[List[FactTriple]]:
        """Cross-subject retrieval: search across ALL stored facts using
        multiple cue words. Returns facts where ANY cue word matches ANY
        part of the fact (subject, predicate, or object).

        This enables recall like "remember when you said my name is Pixel"
        where the cues are ["remember", "name", "pixel", "said"].
        """
        if not cues:
            return None

        matched_facts = []
        seen = set()  # Track (subject, predicate, object) to deduplicate
        reinforced = set()  # Track facts already strengthened this call

        for cue in cues:
            c = cue.lower().strip()
            if len(c) < 2:
                continue

            # Check direct key match
            if c in self.facts:
                for fact in self.facts[c]:
                    key = (fact.subject, fact.predicate, fact.object)
                    if key not in seen and fact.confidence >= self.config.confidence_threshold:
                        seen.add(key)
                        matched_facts.append(fact)

            # Check partial key match
            for stored_key, facts in self.facts.items():
                if c in stored_key or stored_key in c:
                    for fact in facts:
                        key = (fact.subject, fact.predicate, fact.object)
                        if key not in seen and fact.confidence >= self.config.confidence_threshold:
                            seen.add(key)
                            matched_facts.append(fact)

            # Check content match in stored facts' object field
            for fact in self._all_facts:
                if fact.confidence < self.config.confidence_threshold:
                    continue
                key = (fact.subject, fact.predicate, fact.object)
                if key in seen:
                    continue
                # Check if cue matches fact's object content
                if c in fact.object or fact.object in c:
                    seen.add(key)
                    matched_facts.append(fact)

        # Apply retrieval practice ONCE per matched fact (after dedup)
        for fact in matched_facts:
            if id(fact) not in reinforced:
                reinforced.add(id(fact))
                fact.confidence = min(1.0, fact.confidence + 0.05)
                fact.rehearsal_count += 1

        # Sort by confidence (highest first), then by recency
        matched_facts.sort(key=lambda f: (f.confidence, f.turn_number), reverse=True)
        return matched_facts[:5] if matched_facts else None

    # ── Phase 1: temporal / recency-aware retrieval ─────────────────────────
    def retrieve_dated(self, subject: str) -> Optional[List[FactTriple]]:
        """Retrieve facts for a subject that carry an absolute_date, sorted
        chronologically (oldest first). Used by temporal 'when did X' queries."""
        facts = self.retrieve(subject) or []
        dated = [f for f in facts if f.absolute_date is not None]
        dated.sort(key=lambda f: f.absolute_date)
        return dated or None

    def retrieve_between(self, subject: str, start, end) -> List[FactTriple]:
        """Facts about subject whose absolute_date falls in [start, end]."""
        out = []
        for f in (self.retrieve(subject) or []):
            if f.absolute_date is not None and start <= f.absolute_date <= end:
                out.append(f)
        out.sort(key=lambda f: f.absolute_date)
        return out

    def retrieve_latest(self, subject: str,
                        predicate: Optional[str] = None) -> Optional[FactTriple]:
        """Return the most recent (by absolute_date, then turn_number) ACTIVE
        fact for a subject — Phase 4 recency-wins for knowledge updates."""
        cands = [f for f in (self.retrieve(subject) or []) if not f.superseded]
        if predicate:
            cands = [f for f in cands if f.predicate == predicate.lower().strip()]
        if not cands:
            return None
        return max(cands, key=lambda f: (
            f.absolute_date or datetime.min, f.turn_number))

    def query(self, subject: str, predicate: str) -> Optional[str]:
        """Direct query: get the object for a (subject, predicate) pair."""
        subj_lower = subject.lower().strip()
        pred_lower = predicate.lower().strip()
        subj_facts = self.facts.get(subj_lower, [])

        for fact in subj_facts:
            if fact.predicate == pred_lower:
                # Retrieval practice
                fact.confidence = min(1.0, fact.confidence + 0.05)
                fact.rehearsal_count += 1
                return fact.object

        return None

    def get_facts_for_subject(self, subject: str) -> List[FactTriple]:
        """Get all facts about a subject without reinforcement."""
        subj_lower = subject.lower().strip()
        return self.facts.get(subj_lower, [])

    def get_consolidation_candidates(self) -> List[FactTriple]:
        """Get high-confidence facts ready for sleep consolidation."""
        candidates = []
        for fact in self._all_facts:
            if (fact.confidence >= 0.7 and fact.rehearsal_count >= 2
                    and not fact.consolidated):
                candidates.append(fact)
        # Sort by confidence * rehearsal, take top N
        candidates.sort(key=lambda f: f.confidence * f.rehearsal_count, reverse=True)
        return candidates[:self.config.replay_batch_size]

    def mark_consolidated(self, fact: FactTriple):
        """Mark a fact as consolidated (transferred to long-term memory)."""
        fact.consolidated = True

    def _apply_decay(self):
        """Decay unrehearsed facts that haven't been retrieved recently."""
        to_remove = []
        for i, fact in enumerate(self._all_facts):
            turns_ago = self._turn_counter - fact.turn_number
            if turns_ago > self.config.decay_turns and fact.rehearsal_count <= 2:
                fact.confidence *= 0.9  # Gradual decay
                if fact.confidence < 0.2:
                    to_remove.append(i)

        # Remove decayed facts (reverse order to maintain indices)
        for idx in sorted(to_remove, reverse=True):
            fact = self._all_facts[idx]
            subj_facts = self.facts.get(fact.subject, [])
            if fact in subj_facts:
                subj_facts.remove(fact)
            self._all_facts.pop(idx)

    def _trim_oldest(self):
        """Evict by INFORMATION, not by age.

        The old rule sorted by (turn_number, confidence) and deleted the oldest —
        recency-as-deletion, which no cited theory supports (CLS: recency effects
        are a retrieval phenomenon, McClelland et al. 1995; survival is driven by
        tagging and replay, Frey & Morris 1997; Rasch & Born 2013). Measured cost:
        LoCoMo conversation 0 is 419 turns, so with `max_facts=50` session 1 was
        gone before the questions arrived.

        Lexicographic policy (the literature gives an ORDER, not weights, so no
        invented coefficients):
          1. a fact redundant with another (>=2 shared informative words) goes first
          2. then a low-salience fact (not a user self-disclosure)
          3. then the least distinctive (highest overlap with its nearest neighbour)
          4. then the oldest — recency is the LAST resort, as the plan requires
        """
        cap = self.config.max_facts
        if len(self._all_facts) <= cap:
            return
        facts = list(self._all_facts)
        words = [self._info_words(getattr(f, "object", "")) for f in facts]

        def _overlap(i: int) -> int:
            best = 0
            wi = words[i]
            if not wi:
                return 0
            for j in range(len(facts)):
                if i == j:
                    continue
                shared = len(wi & words[j])
                if shared > best:
                    best = shared
            return best

        overlaps = [_overlap(i) for i in range(len(facts))]

        def _key(i: int):
            f = facts[i]
            redundant = 0 if overlaps[i] >= 2 else 1      # redundant dropped first
            salience = 1 if getattr(f, "user_fact", False) else 0
            distinct = overlaps[i]                        # less distinct dropped first
            return (redundant, salience, distinct, f.turn_number)

        order = sorted(range(len(facts)), key=_key)
        drop = set(order[:len(facts) - cap])
        if not drop:
            return
        for idx in sorted(drop, reverse=True):
            fact = facts[idx]
            subj_facts = self.facts.get(fact.subject, [])
            if fact in subj_facts:
                subj_facts.remove(fact)
            self._all_facts.remove(fact)

    @staticmethod
    def _info_words(text: str) -> Set[str]:
        """Informative words of a fact: length >= 4, no closed-class baggage.

        A crude but sufficient distinctiveness estimate — it never decides what is
        TRUE, only what is redundant with what.
        """
        import re as _re
        return {w for w in _re.findall(r"[a-z]{4,}", (text or "").lower())}

    def get_state(self) -> Dict:
        """Serialize state for saving/loading."""
        return {
            'facts': [
                {
                    'subject': f.subject,
                    'predicate': f.predicate,
                    'object': f.object,
                    'turn_number': f.turn_number,
                    'confidence': f.confidence,
                    'rehearsal_count': f.rehearsal_count,
                    'consolidated': f.consolidated,
                    'session_date': (f.session_date.isoformat()
                                     if f.session_date else None),
                    'absolute_date': (f.absolute_date.isoformat()
                                      if f.absolute_date else None),
                    'superseded': f.superseded,
                    'user_fact': f.user_fact,
                    # Stage 0 addressing must survive a reload, or every engram
                    # id and speaker is lost on the next session.
                    'engram_id': getattr(f, 'engram_id', None),
                    'said_by': getattr(f, 'said_by', ''),
                    'context_entity': getattr(f, 'context_entity', ''),
                    'event_frames': getattr(f, 'event_frames', []),
                }
                for f in self._all_facts
            ],
            'turn_counter': self._turn_counter,
        }

    def set_state(self, state: Dict):
        """Restore state from serialized data."""
        self._all_facts = []
        self.facts.clear()
        for fd in state.get('facts', []):
            fact = FactTriple(
                subject=fd['subject'],
                predicate=fd['predicate'],
                object=fd['object'],
                turn_number=fd['turn_number'],
                confidence=fd.get('confidence', 0.8),
                rehearsal_count=fd.get('rehearsal_count', 1),
                timestamp=time.time(),
                consolidated=fd.get('consolidated', False),
                session_date=self._parse_iso(fd.get('session_date')),
                absolute_date=self._parse_iso(fd.get('absolute_date')),
                superseded=fd.get('superseded', False),
                user_fact=fd.get('user_fact', False),
                engram_id=fd.get('engram_id'),
                said_by=fd.get('said_by', ''),
                context_entity=fd.get('context_entity', ''),
                event_frames=list(fd.get('event_frames', []) or []),
            )
            if fact.engram_id is not None:
                self.occurrences.setdefault(int(fact.engram_id), set()).add(
                    fact.object.lower().strip())
            self._all_facts.append(fact)
            self.facts[fact.subject].append(fact)
        self._turn_counter = state.get('turn_counter', 0)

    @staticmethod
    def _parse_iso(val) -> Optional["datetime"]:
        if not val:
            return None
        try:
            return datetime.fromisoformat(val)
        except Exception:
            return None
