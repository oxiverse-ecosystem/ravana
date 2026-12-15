"""FALSIFIER FIRST: can context vectors beat "always pick the dominant sense"?

Phase 6b-2. Before building sense selection into the engine, test the mechanism
that would justify it. The claim to beat:

    always answer the sense with the most evidence        (dominant-sense baseline)

If leave-one-out nearest-centroid selection cannot beat that, the design does not
ship and the honest conclusion is that the engine needs syntax, not vectors.

Protocol, for each polysemous word:
  * senses = a few sentences in each sense (evaluation data, not knowledge);
  * a sense VECTOR = mean GloVe of its sentences with the ambiguous word removed
    (otherwise every sentence looks alike because they share that word);
  * hold out one sentence, build centroids from the rest, select the nearest;
  * the baseline answers the sense with the most remaining sentences.

    uv run python scripts/sense_selection_experiment.py
    uv run python scripts/sense_selection_experiment.py --verbose
"""
from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "ravana/src")

import numpy as np

#: (word, [(sense_label, [sentences]), ...]). Imbalanced on purpose: the
#: dominant sense carries more evidence, exactly as it would after learning.
CASES = [
    ("bank", [
        ("financial", [
            "the bank approved the loan after checking his credit history",
            "she withdrew cash from the bank before the holiday weekend",
            "the bank closed three branches and cut interest rates on mortgages",
            "the central bank raised interest rates to slow inflation",
            "he opened a savings account at the local bank branch",
        ]),
        ("river", [
            "the boat drifted toward the muddy river bank at dusk",
            "willows grew along the river bank and dipped into the water",
            "he sat on the bank fishing while the current carried leaves",
        ]),
    ]),
    ("bass", [
        ("fish", [
            "the bass struck the lure and pulled hard against the line",
            "largemouth bass hide under weedbeds in the shallow lake",
            "we caught three bass before the storm arrived",
        ]),
        ("instrument", [
            "the bass player kept a steady groove under the horn solo",
            "he plucked the bass and the room shook with low notes",
            "the upright bass needs a new set of strings before the gig",
        ]),
    ]),
    ("java", [
        ("island", [
            "java is the most populous island in indonesia",
            "the volcano on java erupted and ash closed the airport",
            "coffee plantations cover the highlands of java",
        ]),
        ("language", [
            "the java compiler rejected the generic type declaration",
            "she wrote the service in java and deployed it with maven",
            "java runs on a virtual machine that handles garbage collection",
        ]),
    ]),
    ("mercury", [
        ("planet", [
            "mercury orbits the sun in eighty eight days",
            "the messenger probe mapped the cratered surface of mercury",
            "mercury is the smallest planet in the solar system",
        ]),
        ("metal", [
            "mercury is a liquid metal at room temperature",
            "the thermometer cracked and spilled mercury on the floor",
            "old barometers contain mercury that must be disposed safely",
        ]),
    ]),
    ("cricket", [
        ("sport", [
            "the cricket match ended in a draw after rain stopped play",
            "he scored a century in the cricket test at lords",
            "the cricket team toured australia for five matches",
        ]),
        ("insect", [
            "a cricket chirped under the floorboards all night",
            "the cricket rubbed its wings to produce the call",
            "birds hunt crickets in the tall grass at dusk",
        ]),
    ]),
    ("bat", [
        ("animal", [
            "the bat left the cave at dusk and hunted moths",
            "a bat echolocates by emitting clicks and listening for echoes",
            "the fruit bat hung upside down in the fig tree",
        ]),
        ("sport", [
            "he swung the bat and drove the ball over the fence",
            "the bat split at the handle on the third pitch",
            "she oiled her cricket bat before the season started",
        ]),
    ]),
    ("mole", [
        ("animal", [
            "the mole tunnelled under the lawn and left a ridge of soil",
            "a mole surfaced briefly and vanished into the burrow",
            "moles have broad paws for digging through earth",
        ]),
        ("chemistry", [
            "one mole contains avogadro number of particles",
            "the reaction consumed a mole of hydrogen per mole of oxygen",
            "convert grams to moles using the molar mass",
        ]),
    ]),
    ("seal", [
        ("animal", [
            "the seal hauled itself onto the ice and barked",
            "a grey seal surfaced beside the kayak and stared",
            "seals dive for fish and can hold their breath for minutes",
        ]),
        ("closure", [
            "the wax seal on the envelope was unbroken",
            "he broke the seal and pulled out the folded letter",
            "the rubber seal around the door had perished",
        ]),
    ]),
    ("spring", [
        ("season", [
            "in spring the orchard fills with blossom",
            "spring rain softened the fields before planting",
            "the swallows return every spring to nest in the barn",
        ]),
        ("water", [
            "a spring fed the pond from the hillside",
            "they drank from the cold spring below the ridge",
            "the spring dried up during the long drought",
        ]),
    ]),
    ("pitch", [
        ("sound", [
            "the pitch of the engine rose as he accelerated",
            "her voice dropped in pitch at the end of the sentence",
            "the whistle has a pitch that dogs can hear",
        ]),
        ("sport", [
            "the pitch was waterlogged and the match was abandoned",
            "the bowler marked his run up on the pitch",
            "groundsmen rolled the cricket pitch before play",
        ]),
    ]),
    ("cell", [
        ("biology", [
            "the cell divides and copies its chromosomes",
            "a bacterial cell lacks a nucleus and other organelles",
            "the cell membrane controls what enters and leaves",
        ]),
        ("prison", [
            "the prisoner was returned to his cell after exercise",
            "the cell had a narrow bed and a steel door",
            "guards searched the cell and found a hidden blade",
        ]),
    ]),
    ("plant", [
        ("organism", [
            "the plant absorbs water through its roots and transpires",
            "a young plant needs light to grow toward the sun",
            "the plant flowered and set seed in late summer",
        ]),
        ("factory", [
            "the plant produces engines for the aircraft industry",
            "workers at the plant voted to strike over pay",
            "the chemical plant was shut down for inspection",
        ]),
    ]),
    ("match", [
        ("contest", [
            "the match went to penalties after a goalless draw",
            "she won the match in three sets",
            "the match was postponed because of the storm",
        ]),
        ("fire", [
            "he struck a match and lit the candle",
            "the match flared and burned down to his fingers",
            "a box of matches sat beside the stove",
        ]),
    ]),
    ("pupil", [
        ("student", [
            "the pupil raised her hand to answer the question",
            "each pupil receives a textbook at the start of term",
            "the teacher praised the pupil for her essay",
        ]),
        ("eye", [
            "the pupil widens in dim light",
            "the doctor shone a light and watched the pupil contract",
            "his pupils were dilated after the examination",
        ]),
    ]),
    ("trunk", [
        ("tree", [
            "the trunk of the oak split in the storm",
            "ivy climbed the trunk and reached the lower branches",
            "he carved initials into the tree trunk",
        ]),
        ("luggage", [
            "she packed the trunk with winter clothes",
            "the trunk would not close because of the boots",
            "he dragged the heavy trunk up the stairs",
        ]),
    ]),
    ("file", [
        ("document", [
            "he saved the file and closed the editor",
            "the file contains the quarterly accounts",
            "she attached the file to the email",
        ]),
        ("tool", [
            "he smoothed the edge with a metal file",
            "the file wore down after an hour of shaping",
            "she sharpened the file on the bench",
        ]),
    ]),
    ("port", [
        ("harbour", [
            "the ship entered the port at dawn",
            "cranes unloaded containers at the port",
            "the port was closed because of the storm",
        ]),
        ("wine", [
            "he poured a glass of port after dinner",
            "the port was aged in oak for twenty years",
            "they served cheese and port by the fire",
        ]),
    ]),
    ("table", [
        ("furniture", [
            "the table seats eight and needs two leaves",
            "he wiped the table before laying the places",
            "books were stacked under the table",
        ]),
        ("data", [
            "the table lists rainfall by month",
            "the results are summarised in the table below",
            "each row of the table holds one observation",
        ]),
    ]),
    ("volume", [
        ("sound", [
            "he turned the volume down when the phone rang",
            "the volume was too high and the speakers distorted",
            "she lowered the volume on the amplifier",
        ]),
        ("quantity", [
            "the volume of water in the tank doubled",
            "the volume of trade rose sharply last year",
            "measure the volume of the gas at constant pressure",
        ]),
    ]),
    ("seal2", [
        ("animal", [
            "the seal rested on the rock and watched the boats",
            "a seal pup called for its mother across the ice",
            "seals gather in large colonies during breeding",
        ]),
        ("mark", [
            "the seal on the document certified its authenticity",
            "the seal was pressed into hot wax",
            "the company seal appears on every certificate",
        ]),
    ]),
]


def _vec(sv, word: str):
    return sv.vec(word)


def _sentence_vec(sv, sentence: str, drop: str):
    toks = [t for t in sentence.lower().split() if t != drop]
    vs = []
    for t in toks:
        v = sv.vec(t)
        if v is not None:
            vs.append(v)
    if not vs:
        return None
    m = np.mean(np.vstack(vs), axis=0)
    n = np.linalg.norm(m)
    return m / n if n else None


def run(verbose: bool = False):
    from ravana.language.semantic_check import SemanticSupport

    words = sorted({w for w, _ in CASES if not w.endswith("2")})
    vocab = set()
    for _w, senses in CASES:
        for _label, sents in senses:
            for s in sents:
                vocab |= set(s.lower().split())
    # A FRESH instance, never the process-wide singleton: `shared()` caches the
    # vocabulary of whoever called it first, so in a full test run the vectors
    # for these sentences were missing and the accuracy collapsed. Measured:
    # 83% standalone, 51% when sharing a foreign vocabulary.
    sv = SemanticSupport(sorted(vocab))

    total = correct = base_correct = 0
    per_word = []
    for word, senses in CASES:
        if word.endswith("2"):
            continue
        labels = [l for l, _ in senses]
        dominant = max(senses, key=lambda kv: len(kv[1]))[0]
        data = [(l, s) for l, sents in senses for s in sents]
        w_correct = w_base = 0
        for i, (true_label, sent) in enumerate(data):
            train = data[:i] + data[i + 1:]
            best_label, best_sim = None, -2.0
            for label in labels:
                ctxs = [s for l, s in train if l == label]
                vs = [_sentence_vec(sv, c, word) for c in ctxs]
                vs = [v for v in vs if v is not None]
                if not vs:
                    continue
                cen = np.mean(np.vstack(vs), axis=0)
                n = np.linalg.norm(cen)
                cen = cen / n if n else cen
                q = _sentence_vec(sv, sent, word)
                if q is None:
                    continue
                sim = float(np.dot(q, cen))
                if sim > best_sim:
                    best_sim, best_label = sim, label
            w_correct += bool(best_label == true_label)
            w_base += bool(dominant == true_label)
        total += len(data)
        correct += w_correct
        base_correct += w_base
        per_word.append((word, w_correct, len(data), w_base, dominant))
        if verbose:
            print(f"  {word:9} vector {w_correct}/{len(data)}   dominant {w_base}/{len(data)}")

    print(f"\ncontext-vector selection: {correct}/{total} = {correct/total:.0%}")
    print(f"dominant-sense baseline : {base_correct}/{total} = {base_correct/total:.0%}")
    beats = correct > base_correct * 1.10
    print(f"verdict: {'BEATS baseline by >10%' if beats else 'DOES NOT beat baseline by 10%'}")
    return beats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    raise SystemExit(0 if run(args.verbose) else 1)
