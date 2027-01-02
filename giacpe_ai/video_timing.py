"""Tiempos de presentación de fotogramas, relativos al primer fotograma del MP4."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator


def frame_seconds(video_path: Path, fps: float) -> Iterator[float]:
    try:
        import av
    except ImportError:
        av = None
    if av is not None:
        with av.open(str(video_path)) as container:
            origin = None
            for index, frame in enumerate(container.decode(video=0)):
                timestamp = frame.time
                if timestamp is not None:
                    if origin is None:
                        origin = float(timestamp)
                    yield max(0.0, float(timestamp) - origin)
                else:
                    yield index / fps
        return
    index = 0
    while True:
        yield index / fps
        index += 1
