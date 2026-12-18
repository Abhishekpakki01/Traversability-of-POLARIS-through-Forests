"""Pieces of the live camera-cone node that do not need ROS messages."""
from pathlib import Path

import numpy as np
import pytest

from semantic_mapping.cone_semantic_node import evidence_arrays
from semantic_mapping.semantic_fusion import SemanticEvidence

WEIGHTS = Path.home()/'semantic_map_ws/models/goose/ppliteseg_class_512.pth'


def test_evidence_arrays_match_semantic_evidence_query():
    rng = np.random.default_rng(1)
    evidence = SemanticEvidence(min_observations=2, min_confidence=.6)
    keys = [tuple(k) for k in rng.integers(-50, 50, (300, 3))]
    occupied = frozenset(keys)
    for stamp in range(1, 5):        # 4 images, each sees a random half of the voxels
        seen = rng.random(len(keys)) < .5
        probabilities = rng.dirichlet(np.full(6, .3), len(keys))
        evidence.update({k: p for k, p, s in zip(keys, probabilities, seen) if s}, stamp, occupied)
    got_keys, labels, confidence, observations, posterior = evidence_arrays(evidence)
    want_labels, want_confidence, want_observations = evidence.query(got_keys)
    assert len(got_keys) == len(evidence.voxels)
    assert np.array_equal(labels, want_labels)
    assert np.allclose(confidence, want_confidence)
    assert np.array_equal(observations, want_observations)
    assert np.allclose(posterior.sum(axis=1), 1, atol=1e-5)
    assert (labels > 0).any() and (labels == 0).any()


def test_evidence_arrays_empty():
    keys, labels, confidence, observations, posterior = evidence_arrays(SemanticEvidence())
    assert keys.shape == (0, 3) and posterior.shape == (0, 6) and len(labels) == 0


@pytest.mark.skipif(not WEIGHTS.exists(), reason='GOOSE weights not on this computer')
def test_device_predictor_on_cpu_matches_aspect_predictor():
    from semantic_mapping.cone_semantic_node import DevicePredictor
    from semantic_mapping.goose_inference import AspectPredictor
    import torch
    groups = [i % 6 for i in range(64)]
    image = np.random.default_rng(0).integers(0, 255, (128, 256, 3), dtype=np.uint8)
    reference = AspectPredictor(WEIGHTS, groups, 2, (128, 256)).predict(image)
    on_device = DevicePredictor(WEIGHTS, groups, 2, (128, 256), False, None, torch.device('cpu')).predict(image)
    assert on_device.shape == reference.shape == (128, 256, 6)
    assert np.allclose(on_device, reference, atol=1e-5)
