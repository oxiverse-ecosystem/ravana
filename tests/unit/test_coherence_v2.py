import pytest
import numpy as np
from ravana.core.coherence import CoherenceNetwork


def _numpy_reference_settle(net, max_iter, tolerance, learning_rate):
    pids = list(net.propositions)
    activations = net.propositions.copy()
    adjacency = {pid: [] for pid in pids}
    for (p1, p2), weight in net.constraints.items():
        adjacency[p1].append((p2, weight))
        adjacency[p2].append((p1, weight))

    for _ in range(max_iter):
        prev_activations = activations.copy()
        max_change = 0.0
        for pid in pids:
            if pid in net.evidence:
                activations[pid] = 1.0
                continue

            net_input = sum(weight * prev_activations[neighbor]
                            for neighbor, weight in adjacency[pid])
            current = prev_activations[pid]
            if net_input > 0:
                delta = net_input * (net.upper_bound - current) - net.decay * current
            else:
                delta = net_input * (current - net.lower_bound) - net.decay * current
            new_val = np.clip(current + learning_rate * delta,
                              net.lower_bound, net.upper_bound)
            activations[pid] = float(new_val)
            max_change = max(max_change, abs(new_val - current))

        if max_change < tolerance:
            break

    return activations


def test_coherence_init():
    net = CoherenceNetwork(decay=0.05)
    assert net.decay == 0.05
    assert len(net.propositions) == 0

def test_coherence_settling():
    net = CoherenceNetwork(decay=0.05, upper_bound=1.0, lower_bound=-1.0)
    
    # 2 competing hypotheses explaining a fact (evidence)
    # Evidence: Fact A
    # Hypothesis 1: H1 (coheres with A)
    # Hypothesis 2: H2 (coheres with A, contradicts H1)
    net.add_proposition("FactA", is_evidence=True)
    net.add_proposition("H1", initial_activation=0.1)
    net.add_proposition("H2", initial_activation=0.1)
    
    net.add_coherence("FactA", "H1", weight=0.4)
    net.add_coherence("FactA", "H2", weight=0.2) # H1 has stronger evidence coherence
    net.add_contradiction("H1", "H2", weight=-0.5) # Direct contradiction
    
    activations = net.settle(max_iter=100)
    
    # FactA should be clamped at 1.0
    assert activations["FactA"] == 1.0
    
    # H1 should win and be accepted, H2 should be rejected/suppressed due to contradiction and weaker coherence
    assert activations["H1"] > 0.4
    assert activations["H2"] < 0.0
    
    accepted = net.get_accepted(threshold=0.3)
    assert "H1" in accepted
    assert "H2" not in accepted
    
    rejected = net.get_rejected(threshold=0.0)
    assert "H2" in rejected


@pytest.mark.parametrize(
    ("lower_bound", "upper_bound"),
    [(-0.65, 0.75), (1.0, -1.0), (float("nan"), 1.0)],
)
def test_settle_matches_numpy_clipping(lower_bound, upper_bound):
    net = CoherenceNetwork(decay=0.17, upper_bound=upper_bound, lower_bound=lower_bound)
    net.add_proposition("evidence", is_evidence=True)
    net.add_proposition("positive", initial_activation=1.4)
    net.add_proposition("negative", initial_activation=-1.3)
    net.add_proposition("neutral", initial_activation=0.2)
    net.add_coherence("evidence", "positive", weight=12.0)
    net.add_contradiction("evidence", "negative", weight=-9.0)
    net.add_contradiction("positive", "negative", weight=-3.0)

    expected = _numpy_reference_settle(net, max_iter=12, tolerance=1e-8, learning_rate=0.4)
    actual = net.settle(max_iter=12, tolerance=1e-8, learning_rate=0.4)

    for pid in net.propositions:
        assert actual[pid] == pytest.approx(expected[pid], nan_ok=True)
    assert actual["evidence"] == 1.0
