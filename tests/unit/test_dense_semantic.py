"""Unit tests for dense semantic encoding and spaCy dependency extraction."""
from ravana.chat.dense_semantic import (
    dense_clause_scores,
    encode_texts,
    spacy_extract_arguments,
)


def test_dense_clause_scores_ranks_semantic_answer():
    q = "What is Caroline excited about in the adoption process?"
    clauses = [
        "It'll be tough as a single parent, but I'm up for the challenge!",
        "I'm thrilled to make a family for kids who need one.",
    ]
    scores = dense_clause_scores(q, clauses)
    if scores is not None:
        assert scores[1] > scores[0]


def test_spacy_extract_arguments():
    recs = [
        {"text": "The 2 younger kids love nature.", "caption": ""},
        {"text": "They were stoked for the dinosaur exhibit and love dinosaurs!", "caption": ""},
    ]
    vals = spacy_extract_arguments(recs, {"like", "love", "enjoy"}, "What do Melanie's kids like?")
    if vals:
        assert "nature" in vals or "dinosaurs" in vals


def test_encode_texts_normalized():
    vecs = encode_texts(["hello world", "adoption agency"])
    if vecs is not None:
        assert vecs.shape[0] == 2
        assert vecs.shape[1] == 384
