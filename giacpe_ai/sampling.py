"""Selección acotada de fotogramas generales y momentos propuestos."""

from __future__ import annotations

import math
from collections.abc import Iterable


def sample_frame_indices(total: int, fps: float, candidates: Iterable[float] = (), limit: int = 8) -> list[int]:
    if total <= 0 or not math.isfinite(fps) or fps <= 0 or limit <= 0:
        raise ValueError("Invalid video sampling parameters")
    target = min(total, limit)

    def evenly(values: list[int], count: int) -> list[int]:
        if not values or count <= 0:
            return []
        if count == 1:
            return [values[len(values) // 2]]
        return [values[round(i * (len(values) - 1) / (count - 1))] for i in range(count)]

    candidates = sorted({min(total - 1, round(second * fps)) for second in candidates
                         if math.isfinite(second) and 0 <= second < total / fps})
    all_uniform = [round(i * (total - 1) / max(target - 1, 1)) for i in range(target)]
    if not candidates:
        return sorted(set(all_uniform))
    general_count = (target + 1) // 2
    general = [round(i * (total - 1) / max(general_count - 1, 1)) for i in range(general_count)]
    chosen = set(general + evenly(candidates, target - general_count))
    for frame in all_uniform:
        if len(chosen) == target:
            break
        chosen.add(frame)
    return sorted(chosen)
