import numpy as np

from lossy_universe.detection import rank
from scripts.replay_queue import recall_effects, score_assignments


def test_score_substitutions_isolate_each_group_at_the_cutoff():
    # Both groups' movement matters, and moving them together restores the original hit count.
    ids = ["a", "b", "c", "d"]
    hidden = np.array([False, True, True, False])
    original = np.array([0.81, 0.80, 0.72, 0.70])
    compressed = np.array([0.68, 0.71, 0.65, 0.69])
    assignments = score_assignments(original, compressed, hidden)
    assert assignments["R10"].tolist() == [0.68, 0.80, 0.72, 0.69]
    assert assignments["R01"].tolist() == [0.81, 0.71, 0.65, 0.70]
    recall = {name: hidden[rank(values, ids)[:2]].sum() / 2 for name, values in assignments.items()}
    assert recall == {"R00": 0.5, "R10": 1, "R01": 0.5, "R11": 0.5}
    assert recall_effects(recall) == {"familiar": 0.5, "withheld": 0, "interaction": -0.5, "total": 0}
