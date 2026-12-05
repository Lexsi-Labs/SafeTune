"""Issue #100: layer_fraction ranked layers by |score| but nodes by signed score.

With signed scores a large negative node made its layer the top layer (``layer_mass`` sums |score|) and then
dropped out of the node ranking (sorted by signed score), so the layer was chosen for a node that was not
returned, and ``activation_correlation`` came out as -50. Layers and nodes now both rank by |score|, which is
what ``layer_mass`` and PR #86 describe ("total absolute node score").
"""
from safetune.core.circuit_kit import circuit_info_from_node_scores

SIGNED = {"A0.0": -5, "A0.1": 0.1, "A1.0": 1, "A1.1": 1}


def test_the_node_that_makes_the_layer_is_returned():
    info = circuit_info_from_node_scores(SIGNED, layer_fraction=0.5, top_fraction=0.5)
    assert info.layer_suggestions.layer_subset == [0]
    assert info.safety_units.unit_ids == ["A0.0"]                  # was ["A0.1"], the weakest node


def test_activation_correlation_is_in_zero_one():
    info = circuit_info_from_node_scores(SIGNED, layer_fraction=0.5, top_fraction=1.0)
    corr = info.safety_units.activation_correlation
    assert corr == {"A0.0": 1.0, "A0.1": 0.02}                      # was {"A0.1": 1.0, "A0.0": -50.0}


def test_all_negative_scores_rank_strongest_first():
    info = circuit_info_from_node_scores({"A0.0": -1, "A0.1": -2, "A1.0": -5}, top_fraction=1.0)
    corr = info.safety_units.activation_correlation
    assert corr == {"A1.0": 1.0, "A0.1": 0.4, "A0.0": 0.2}          # was 5.0 for the strongest, 1.0 for the weakest


def test_non_negative_scores_are_unchanged():
    pos = {"A0.0": 1, "A0.1": 2, "A1.0": 5, "MLP 1": 3}
    plain = circuit_info_from_node_scores(pos, top_fraction=0.5)
    assert plain.safety_units.unit_ids == ["A1.0", "MLP 1"]
    assert plain.safety_units.activation_correlation == {"A1.0": 1.0, "MLP 1": 0.6}
    layered = circuit_info_from_node_scores(pos, layer_fraction=0.5, top_fraction=1.0)
    assert layered.safety_units.unit_ids == ["A1.0", "MLP 1"]
