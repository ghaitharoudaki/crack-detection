"""Connected-component labeling and crack-oriented component filtering."""

import numpy as np


def connected_components(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, int]:
    """Label a 2-D Boolean mask using 4- or 8-neighbor union-find."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    binary = np.asarray(mask, dtype=np.bool_)
    height, width = binary.shape
    labels = np.zeros((height, width), dtype=np.int32)
    parent = [0]

    def find(label: int) -> int:
        while parent[label] != label:
            parent[label] = parent[parent[label]]
            label = parent[label]
        return label

    def union(first: int, second: int) -> None:
        root_first = find(first)
        root_second = find(second)
        if root_first != root_second:
            parent[max(root_first, root_second)] = min(root_first, root_second)

    next_label = 1
    for row in range(height):
        for col in range(width):
            if not binary[row, col]:
                continue
            neighbors = []
            if row > 0:
                neighbors.append(labels[row - 1, col])
                if connectivity == 8 and col > 0:
                    neighbors.append(labels[row - 1, col - 1])
                if connectivity == 8 and col + 1 < width:
                    neighbors.append(labels[row - 1, col + 1])
            if col > 0:
                neighbors.append(labels[row, col - 1])

            neighbors = [label for label in neighbors if label > 0]
            if not neighbors:
                labels[row, col] = next_label
                parent.append(next_label)
                next_label += 1
            else:
                minimum = min(neighbors)
                labels[row, col] = minimum
                for neighbor in neighbors:
                    union(minimum, neighbor)

    count = 0
    remap = {}
    for row in range(height):
        for col in range(width):
            if labels[row, col] == 0:
                continue
            root = find(int(labels[row, col]))
            if root not in remap:
                remap[root] = count + 1
                count += 1
            labels[row, col] = remap[root]
    return labels, count


def component_stats(label_image: np.ndarray, count: int) -> list[dict]:
    """Return area, bounding box, centroid, and elongation per component."""
    stats = []
    yy, xx = np.indices(label_image.shape)
    for label in range(1, count + 1):
        ys = yy[label_image == label]
        xs = xx[label_image == label]
        if ys.size == 0:
            continue
        coordinates = np.column_stack((xs, ys))
        centroid = coordinates.mean(axis=0)
        covariance = np.cov(coordinates, rowvar=False, bias=True)
        covariance = np.asarray(covariance)
        if covariance.shape != (2, 2):
            covariance = np.zeros((2, 2), dtype=np.float64)
        eigenvalues = np.linalg.eigvalsh(covariance)
        lambda_min = max(float(eigenvalues[0]), 1e-12)
        elongation = float(np.sqrt(max(float(eigenvalues[1]) / lambda_min, 1.0)))
        stats.append({
            "label": label,
            "area": int(ys.size),
            "bbox": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
            "centroid": (float(centroid[0]), float(centroid[1])),
            "elongation": elongation,
        })
    return stats


def filter_components(
    mask: np.ndarray,
    connectivity: int = 8,
    min_area: int = 20,
    min_elongation: float = 2.0,
    big_area: int = 100,
) -> np.ndarray:
    """Keep components with sufficient area and crack-like elongation."""
    binary = np.asarray(mask, dtype=np.bool_)
    labels, count = connected_components(binary, connectivity)
    if count == 0:
        return binary.astype(np.uint8)
    kept = np.zeros(binary.shape, dtype=np.bool_)
    for stats in component_stats(labels, count):
        if stats["area"] >= min_area and (
            stats["elongation"] >= min_elongation or stats["area"] >= big_area
        ):
            kept |= labels == stats["label"]
    return kept.astype(np.uint8)
