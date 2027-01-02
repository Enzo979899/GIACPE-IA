"""Asociación espacial de observaciones para un único detector de vídeo."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from uuid import UUID, uuid4


@dataclass(frozen=True)
class Observation:
    detection_type: str
    second: float
    box: tuple[float, float, float, float]
    confidence: float | None = None
    frame: int | None = None


@dataclass(frozen=True)
class TrackingEvent:
    situation_id: UUID
    kind: str
    sequence: int
    detection_type: str
    second: float
    end_reason: str | None = None
    observation: Observation | None = None


@dataclass
class _Track:
    situation_id: UUID
    detection_type: str
    last_seen: float
    box: tuple[float, float, float, float]
    sequence: int = 1
    velocity_x: float = 0.0
    velocity_y: float = 0.0
    last_update: float = 0.0


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def _match_score(track: _Track, observation: Observation, second: float) -> float:
    elapsed = second - track.last_seen
    # La extrapolación se limita para evitar predicciones ilimitadas durante una oclusión.
    predicted_time = min(elapsed, 2.0)
    dx, dy = track.velocity_x * predicted_time, track.velocity_y * predicted_time
    predicted = (track.box[0] + dx, track.box[1] + dy, track.box[2] + dx, track.box[3] + dy)
    overlap = _iou(predicted, observation.box)
    ax, ay = (predicted[0] + predicted[2]) / 2, (predicted[1] + predicted[3]) / 2
    bx, by = (observation.box[0] + observation.box[2]) / 2, (observation.box[1] + observation.box[3]) / 2
    aw, ah = track.box[2] - track.box[0], track.box[3] - track.box[1]
    bw, bh = observation.box[2] - observation.box[0], observation.box[3] - observation.box[1]
    if min(aw, ah, bw, bh) <= 0 or max(aw / bw, bw / aw, ah / bh, bh / ah) > 2.0:
        return 0.0
    distance = hypot(ax - bx, ay - by) / max(hypot(aw, ah), hypot(bw, bh))
    if distance > 1.5:
        return 0.0
    return max(overlap, 0.3 * (1.0 - distance / 1.5))


class ObjectTracker:
    """Asocia por tipo, posición y movimiento en tiempo de vídeo."""

    def __init__(self, absence_seconds: float = 15.0, min_iou: float = 0.05,
                 update_interval: float = 5.0):
        self.absence_seconds = absence_seconds
        self.min_iou = min_iou
        self.update_interval = update_interval
        self.tracks: dict[UUID, _Track] = {}
        self.last_second = -1.0

    def advance(self, second: float, observations: list[Observation],
                force_updates: frozenset[int] = frozenset()) -> list[TrackingEvent]:
        if second < self.last_second or any(o.second != second for o in observations):
            raise ValueError("Observaciones fuera de orden")
        self.last_second = second
        events = []
        for key, track in list(self.tracks.items()):
            if second - track.last_seen > self.absence_seconds:
                events.append(TrackingEvent(key, "FIN_SEGUIMIENTO", track.sequence + 1,
                                            track.detection_type, track.last_seen + self.absence_seconds,
                                            "ABSENCE"))
                del self.tracks[key]

        candidates = sorted(
            ((_match_score(t, o, second), key, index) for key, t in self.tracks.items()
             for index, o in enumerate(observations) if t.detection_type == o.detection_type),
            key=lambda item: item[0], reverse=True,
        )
        assigned_tracks, assigned_observations = set(), set()
        for score, key, index in candidates:
            if score < self.min_iou:
                break
            if key in assigned_tracks or index in assigned_observations:
                continue
            track = self.tracks[key]
            elapsed = second - track.last_seen
            old_x, old_y = (track.box[0] + track.box[2]) / 2, (track.box[1] + track.box[3]) / 2
            new_box = observations[index].box
            new_x, new_y = (new_box[0] + new_box[2]) / 2, (new_box[1] + new_box[3]) / 2
            if 0 < elapsed <= 2.0:
                track.velocity_x = (new_x - old_x) / elapsed
                track.velocity_y = (new_y - old_y) / elapsed
            elif elapsed > 2.0:
                track.velocity_x = track.velocity_y = 0.0
            if second - track.last_update >= self.update_interval or index in force_updates:
                track.sequence += 1
                track.last_update = second
                events.append(TrackingEvent(key, "ACTUALIZACION", track.sequence, track.detection_type, second,
                                            observation=observations[index]))
            track.box = observations[index].box
            track.last_seen = second
            assigned_tracks.add(key)
            assigned_observations.add(index)
        # Si queda una sola pista y una sola observación del mismo tipo, la
        # continuidad temporal es una señal más fiable que una caja inestable.
        # Esto evita crear varias situaciones para un único objeto cuando el
        # detector cambia de escala o pierde la caja durante algunos frames.
        for detection_type in {item.detection_type for item in observations}:
            pending_tracks = [key for key, track in self.tracks.items()
                              if key not in assigned_tracks and track.detection_type == detection_type
                              and second - track.last_seen <= self.absence_seconds]
            pending_observations = [index for index, item in enumerate(observations)
                                    if index not in assigned_observations and item.detection_type == detection_type]
            if len(pending_tracks) != 1 or len(pending_observations) != 1:
                continue
            key, index = pending_tracks[0], pending_observations[0]
            track = self.tracks[key]
            old_x, old_y = (track.box[0] + track.box[2]) / 2, (track.box[1] + track.box[3]) / 2
            new_box = observations[index].box
            new_x, new_y = (new_box[0] + new_box[2]) / 2, (new_box[1] + new_box[3]) / 2
            old_diagonal = hypot(track.box[2] - track.box[0], track.box[3] - track.box[1])
            new_diagonal = hypot(new_box[2] - new_box[0], new_box[3] - new_box[1])
            if min(old_diagonal, new_diagonal) <= 0 or hypot(old_x - new_x, old_y - new_y) \
                    > 3.0 * max(old_diagonal, new_diagonal):
                continue
            if second - track.last_update >= self.update_interval or index in force_updates:
                track.sequence += 1
                track.last_update = second
                events.append(TrackingEvent(key, "ACTUALIZACION", track.sequence, track.detection_type,
                                            second, observation=observations[index]))
            track.box = observations[index].box
            track.last_seen = second
            assigned_tracks.add(key)
            assigned_observations.add(index)
        for index, obs in enumerate(observations):
            if index not in assigned_observations:
                key = uuid4()
                self.tracks[key] = _Track(key, obs.detection_type, second, obs.box, last_update=second)
                events.append(TrackingEvent(key, "INICIO", 1, obs.detection_type, second, observation=obs))
        return events

    def finish(self, second: float) -> list[TrackingEvent]:
        events = self.advance(second, [])
        for key, track in list(self.tracks.items()):
            events.append(TrackingEvent(key, "FIN_SEGUIMIENTO", track.sequence + 1,
                                        track.detection_type, second, "END_OF_VIDEO"))
            del self.tracks[key]
        return events
