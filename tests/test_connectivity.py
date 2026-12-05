import cv2
import numpy as np

from src.connectivity import (
    connected_components,
    component_stats,
    filter_components,
)


def test_four_connected_components_match_opencv():
    mask = np.array([
        [1, 1, 0, 0],
        [0, 1, 0, 1],
        [0, 0, 0, 1],
        [1, 0, 1, 1],
    ], dtype=np.uint8)
    labels, count = connected_components(mask, connectivity=4)
    _, reference = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    assert count == int(reference.max())
    assert set(np.unique(labels)) == set(np.unique(reference))


def test_eight_connected_components_match_opencv():
    mask = np.array([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ], dtype=np.uint8)
    labels, count = connected_components(mask, connectivity=8)
    _, reference = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    assert count == int(reference.max())
    assert labels.sum() > 0


def test_component_stats_area_and_centroid():
    labels = np.zeros((5, 5), dtype=np.int32)
    labels[1:4, 2] = 1
    stats = component_stats(labels, 1)
    assert stats[0]["area"] == 3
    assert np.allclose(stats[0]["centroid"], (2.0, 2.0))
    assert stats[0]["elongation"] >= 1.0


def test_filter_components_removes_small_round_blob():
    mask = np.array([
        [1, 1, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.bool_)
    filtered = filter_components(
        mask,
        connectivity=8,
        min_area=4,
        min_elongation=2.0,
        big_area=100,
    )
    assert filtered.sum() == 0
