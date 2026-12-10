# How people structure a spoken explanation (research note)

Condensed from a cited literature pass; full citations in the commit body.

## What is established
- **Linearization is its own stage.** Selection, ordering, then wording are
  separable (Levelt 1981/1989 macroplanning 1 and 2; Kintsch & van Dijk 1978).
- **Unmarked order**: causes before effects, means before ends, given before new.
  Departures cost the listener an extra bridging inference.
- **One new idea per sentence** (Chafe 1994; Du Bois 1987 One New Argument
  Constraint). Next sentence's subject should be the previous sentence's NEW
  element — that is given-new chaining, operationally.
- **Connectives pay only where inference is costly** (Sanders, Spooren &
  Noordman 1992): "because" helps on inverted order, does nothing on iconic
  cause→effect.
- **Selection is satisficing, not exhaustive** (Grice 1975 quantity; Keil 2003;
  Lombrozo & Liquin 2023): one substantive proposition beyond the identity is the
  modal unit; ~3 is the unpressured ceiling.
- **Address vs emission** (Clark & Carlson 1982; Clark & Brennan 1991): built
  against a specific addressee's common ground, presented for acceptance, and
  terminated when both parties believe it was understood well enough.

## What is NOT established (flagged in the source research)
- No head-to-head experiment tests category-first vs function-first ordering for
  multi-sentence "what is X" answers. The rule is **synthesized** from natural
  order + macrostructure + chaining — motivated, not proven.
- Audience design is real but **shallow** (Brown & Dell 1987; Dell & Brown 1991):
  a 1-bit "does the listener already know the hypernym" plus content-conditioned
  termination captures most of it.

## Implemented in scripts/compose_answer.py
Slot 0 identity (hypernym from the graph, never the stored sentence) → slot 1 the
relation the question asked → remaining types in a fixed hierarchy (made_of →
used_for → causes → located_in → has_part), one proposition per type, satisficing
stop, pronoun subject for continuation sentences, no connective on iconic
cause-first order.
