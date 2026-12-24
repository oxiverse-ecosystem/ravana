# Research Gate: Argument-Structure Completeness and Discourse-Connective Filtering in Gist Gates

## 1. Problem Statement
In `scripts/probe_gates_paired.py` (`n=408`), `apply_gates` achieves `G1_precision_kept = 0.715` (below the `0.80` bar) because two systematic structural failure classes pass `gist_gate`:
1. **Discourse-connective / meta-quantifier prepositional objects** on `use_in` / `have` (e.g. `('species', 'use_in', 'addition')`, `('skills', 'use_in', 'contrast')`, `('career', 'use_in', 'variety of ways')`, `('health', 'have', 'variety of definitions')`).
2. **Complement-requiring bare predicative adjectives** on `has_property` (e.g. `('carbon', 'has_property', 'able')`, `('wealth', 'has_property', 'dependent')`).

## 2. Cognitive Mechanism & Citations
- **Fuzzy-Trace Theory (Brainerd & Reyna 1990, *Developmental Review*, 10(1), 3–47):** Semantic memory stores coherent, self-contained *gists* rather than verbatim syntactic fragments.
- **Construction Grammar & Obligatory Complements (Goldberg 1995, *Constructions: A Construction Grammar Approach to Argument Structure*, University of Chicago Press; Jespersen 1965, *A Modern English Grammar*):**
  - Prepositional discourse markers (*in addition to*, *in contrast to*, *in a variety of ways*) are procedural connective constructions, not substantive domain concepts.
  - Relational/control adjectives (*able*, *dependent*, *similar*, *characteristic*) subcategorize for an obligatory infinitival/prepositional complement (*able to X*, *dependent on X*); extracting the bare adjective as a standalone `has_property` attribute yields an incoherent gist.
  - Delexical / light-verb idioms (*take place*, *make sense*, *give rise*, *use word*) carry meaning in the idiom rather than a compositional predicate-argument relation, and directional/locative copulas (*south west of London*) are spatial relations rather than taxonomic `is_a` edges.

## 3. Computation & Falsifier
- **Computation:** In `candidate_gates.py`:
  1. Reject `use_in` / `have` candidates whose head or first content noun is a procedural discourse-connective/quantifier shell (`addition`, `contrast`, `variety`, `ways`, `usage`).
  2. Reject `has_property` candidates whose target is a bare complement-requiring predicate (`able`, `dependent`, `similar`).
- **Falsifier:** On `scripts/probe_gates_paired.py`, `G1_precision_kept` must increase toward `>= 0.80` while keeping `G2_recall >= 0.30` and `G3_mcnemar_p < 0.05`.
