"""Minimal NP projection for Cat-4 what-object answers."""
from ravana.chat.dense_semantic import spacy_wh_project


def test_what_find_projects_compound_object_to_indefinite_np():
    q = "What did Caroline find in her neighborhood during her walk?"
    a = ("Caroline was out walking in Caroline's neighborhood when "
         "Caroline came across this cool rainbow sidewalk for Pride Month.")
    assert spacy_wh_project(q, a) == "a rainbow sidewalk"


def test_projection_preserves_short_or_non_compound_answers():
    q = "What painting did Melanie show to Caroline on October 13, 2023?"
    a = "a painting inspired by sunsets with a pink sky"
    assert spacy_wh_project(q, a) == a
