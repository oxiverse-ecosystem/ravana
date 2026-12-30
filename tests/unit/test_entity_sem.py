"""Unit tests for Entity-Centric SEM & TEM Relational Consolidation."""
import pickle
import numpy as np

from ravana.chat.entity_sem import EntitySEM
from ravana.chat.participant_recall import ParticipantRecall


def _toy_vec_fn(word: str):
    """Deterministic orthogonal-ish 32-d word vector for offline unit tests."""
    w = (word or "").lower().strip()
    if not w:
        return None
    rng = np.random.default_rng(abs(hash(w)) % (2**31))
    v = rng.normal(size=32).astype(np.float32)
    # Tie semantically related test words together
    clusters = {
        "like": np.array([1.0, 0.0, 0.0, 0.0]),
        "love": np.array([0.98, 0.1, 0.0, 0.0]),
        "enjoy": np.array([0.95, 0.15, 0.0, 0.0]),
        "read": np.array([0.0, 1.0, 0.0, 0.0]),
        "book": np.array([0.0, 0.95, 0.1, 0.0]),
        "paint": np.array([0.0, 0.0, 1.0, 0.0]),
        "pottery": np.array([0.0, 0.0, 0.92, 0.1]),
        "camp": np.array([0.0, 0.0, 0.88, 0.2]),
    }
    for k, prefix in clusters.items():
        if w.startswith(k):
            v[:4] = prefix * 4.0
            break
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else None


def test_nested_entity_separation():
    sem = EntitySEM()
    sem.ingest_turn(
        "melanie",
        "I loved reading Charlotte's Web as a kid.",
        session=1,
        vector_fn=_toy_vec_fn,
    )
    sem.ingest_turn(
        "melanie",
        "My kids love dinosaurs and nature!",
        session=2,
        vector_fn=_toy_vec_fn,
    )
    sem.consolidate()

    assert "melanie" in sem.by_entity
    assert "melanie::kid" in sem.by_entity
    assert sem.resolve_query_entity("What do Melanie's kids like?", "melanie") == "melanie::kid"

    res = sem.query("What do Melanie's kids like?", "melanie", vector_fn=_toy_vec_fn, min_confidence=0.35)
    assert res is not None
    ans, _, _ = res
    assert "dinosaurs" in ans.lower() or "nature" in ans.lower()
    assert "charlotte" not in ans.lower()


def test_cross_session_consolidation_multi_target():
    sem = EntitySEM()
    sem.ingest_turn("melanie", "I enjoy pottery.", session=1, vector_fn=_toy_vec_fn)
    sem.ingest_turn("melanie", "I enjoy camping.", session=2, vector_fn=_toy_vec_fn)
    sem.ingest_turn("melanie", "I enjoy painting.", session=3, vector_fn=_toy_vec_fn)
    n_slots = sem.consolidate()
    assert n_slots >= 1

    res = sem.query("What activities does Melanie enjoy?", "melanie", vector_fn=_toy_vec_fn, min_confidence=0.40)
    assert res is not None
    ans, _, tag = res
    assert "pottery" in ans.lower()
    assert "camping" in ans.lower()
    assert "painting" in ans.lower()
    assert tag == "entity_sem_multi"


def test_fail_closed_when_ungrounded():
    sem = EntitySEM()
    sem.ingest_turn("caroline", "I went to the store.", session=1, vector_fn=_toy_vec_fn)
    res = sem.query("What quantum equations did Bob invent?", "bob", vector_fn=_toy_vec_fn)
    assert res is None


def test_participant_recall_pickle_roundtrip():
    pr = ParticipantRecall()
    pr.add_turn("melanie", "My kids love dinosaurs and nature!", session=1)
    blob = pickle.dumps(pr)
    pr2 = pickle.loads(blob)
    assert hasattr(pr2, "entity_sem")
    assert "melanie::kid" in pr2.entity_sem.by_entity


def test_simulate_options_and_falsifier():
    sem = EntitySEM()
    sem.ingest_turn("melanie", "I enjoy camping and painting.", session=1, vector_fn=_toy_vec_fn)
    sem.consolidate()

    res = sem.simulate_options(
        "Would Melanie prefer camping or reading?",
        ["camping", "reading"],
        "melanie",
        vector_fn=_toy_vec_fn,
        min_sim=0.25,
        min_margin=0.04,
    )
    assert res is not None
    win_opt, _, _ = res
    assert win_opt == "camping"

    # Falsifier: entity without supporting trait slots must abstain (return None)
    assert sem.simulate_options(
        "Would Bob prefer camping or reading?",
        ["camping", "reading"],
        "bob",
        vector_fn=_toy_vec_fn,
    ) is None


def test_caption_binding_and_cross_sentence_anaphora():
    sem = EntitySEM()
    # 1. Cross-sentence anaphora: "It" in sentence 2 should carry "stained glass window"
    sem.ingest_turn(
        "melanie",
        "I made a stained glass window. It was made for a local church.",
        session=1,
        vector_fn=_toy_vec_fn,
    )
    # 2. Image caption binding
    sem.ingest_turn(
        "melanie",
        "Look at what I finished today!",
        session=2,
        caption="a photo of a sunset painting",
        vector_fn=_toy_vec_fn,
    )
    sem.consolidate()

    anaph_bindings = [
        b for b in sem.by_entity.get("melanie", [])
        if "local church" in b.clause.lower()
    ]
    assert anaph_bindings, "Expected binding for second sentence"
    assert "stained glass window" in anaph_bindings[0].target.lower()
    assert "stained glass window" in anaph_bindings[0].clause.lower()

    cap_bindings = [
        b for b in sem.by_entity.get("melanie", [])
        if b.relation == "share_image" and "sunset painting" in b.target.lower()
    ]
    assert cap_bindings, "Expected share_image binding for turn caption"


def test_consolidate_to_graph_and_focused_macroplanning():
    sem = EntitySEM()
    sem.ingest_turn(
        "melanie",
        "Pottery causes deep relaxation.",
        session=1,
        vector_fn=_toy_vec_fn,
    )
    sem.consolidate()

    class _StubGraph:
        def __init__(self):
            self.nodes = {}
            self.edges = []
        def add_concept(self, label):
            if label not in self.nodes:
                self.nodes[label] = len(self.nodes) + 1
            return self.nodes[label]
        def connect(self, src, tgt, relation_type="related_to", weight=0.5, confidence=0.5, provenance=""):
            self.edges.append((src, tgt, relation_type, weight, confidence, provenance))

    g = _StubGraph()
    added = sem.consolidate_to_graph(g)
    assert added >= 1
    assert any(e[2] in ("causes", "related_to") for e in g.edges)


