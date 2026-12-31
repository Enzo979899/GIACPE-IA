"""Cola durable de eventos pendientes; se vacía al confirmar la entrega."""

from __future__ import annotations

import json
import base64
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable
from uuid import UUID
from .domain import Evidence


class PendingEventStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(descriptor)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS batches (
                    job_id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, result TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    job_id TEXT NOT NULL REFERENCES batches(job_id),
                    ordinal INTEGER NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY (job_id, ordinal)
                );
                CREATE TABLE IF NOT EXISTS accepted_jobs (
                    job_id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, payload TEXT NOT NULL
                );
            """)
            # Versiones anteriores guardaban la credencial junto al sobre.
            # Actualizar solo los metadatos: los lotes y sus IDs siguen intactos.
            for job_id, raw in db.execute("SELECT job_id,payload FROM accepted_jobs").fetchall():
                payload = json.loads(raw)
                if "videoToken" in payload:
                    db.execute("UPDATE accepted_jobs SET payload=? WHERE job_id=?",
                               (self._persistent_payload(payload), job_id))
        if os.name != "nt":
            os.chmod(path, 0o600)

    @classmethod
    def from_env(cls):
        return cls(Path(os.environ.get("GIACPE_PENDING_DB", ".giacpe-state/pending.sqlite3")))

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA secure_delete = ON")
            with db:
                yield db
        finally:
            db.close()

    @contextmanager
    def worker_lock(self):
        """Evita que dos procesos recuperen el mismo volumen simultáneamente."""
        path = self.path.with_name(self.path.name + ".worker.lock")
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        acquired = False
        try:
            if os.name == "nt":
                import msvcrt
                if os.fstat(descriptor).st_size == 0:
                    os.write(descriptor, b"\0")
                os.lseek(descriptor, 0, os.SEEK_SET)
                msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
            yield
        finally:
            if acquired:
                if os.name == "nt":
                    os.lseek(descriptor, 0, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def enqueue(self, job_id: UUID, camera_id: UUID, events: Iterable[dict], result: dict):
        """Registra todos los eventos atómicamente antes de entregar el primero."""
        with self._connect() as db:
            db.execute("INSERT INTO batches(job_id,camera_id,result) VALUES(?,?,?)",
                       (str(job_id), str(camera_id), json.dumps(result, ensure_ascii=False)))
            db.executemany("INSERT INTO events(job_id,ordinal,payload) VALUES(?,?,?)",
                           ((str(job_id), n, json.dumps(event, ensure_ascii=False))
                            for n, event in enumerate(events)))

    def pending(self) -> list[tuple[UUID, UUID]]:
        with self._connect() as db:
            rows = db.execute("SELECT job_id,camera_id FROM batches ORDER BY rowid").fetchall()
        return [(UUID(job), UUID(camera)) for job, camera in rows]

    def pending_jobs(self) -> list[dict]:
        """Returns accepted job envelopes that still have delivery batches."""
        with self._connect() as db:
            rows = db.execute("""
                SELECT a.payload
                FROM accepted_jobs a JOIN batches b ON b.job_id = a.job_id
                ORDER BY a.rowid
            """).fetchall()
        return [json.loads(row[0]) for row in rows]

    def has_job(self, job_id: UUID) -> bool:
        with self._connect() as db:
            return db.execute("SELECT 1 FROM batches WHERE job_id=?", (str(job_id),)).fetchone() is not None

    def remember_job(self, payload: dict) -> None:
        """Registra el trabajo antes del 202 para poder recuperar sus entregas."""
        job_id, camera_id = str(UUID(str(payload["jobId"]))), str(UUID(str(payload["cameraId"])))
        encoded = self._persistent_payload(payload)
        with self._connect() as db:
            previous = db.execute("SELECT camera_id,payload FROM accepted_jobs WHERE job_id=?", (job_id,)).fetchone()
            if previous is not None and (previous[0], self._persistent_payload(json.loads(previous[1]))) != (camera_id, encoded):
                raise ValueError("El identificador del trabajo ya tiene otros datos")
            db.execute("INSERT OR IGNORE INTO accepted_jobs(job_id,camera_id,payload) VALUES(?,?,?)",
                       (job_id, camera_id, encoded))

    @staticmethod
    def _persistent_payload(payload: dict) -> str:
        # La copia en memoria del llamante conserva el token para la ejecución inicial.
        return json.dumps({key: value for key, value in payload.items() if key != "videoToken"},
                          ensure_ascii=False, sort_keys=True)

    def accepted_jobs(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT payload FROM accepted_jobs ORDER BY rowid").fetchall()
        return [json.loads(row[0]) for row in rows]

    def forget_job(self, job_id: UUID) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM accepted_jobs WHERE job_id=?", (str(job_id),))

    def deliver(self, job_id: UUID, gateway) -> bool:
        """Reintenta con el payload original y solo borra tras confirmación."""
        key = str(job_id)
        while True:
            with self._connect() as db:
                batch = db.execute("SELECT result FROM batches WHERE job_id=?", (key,)).fetchone()
                if batch is None:
                    return True
                row = db.execute("SELECT ordinal,payload FROM events WHERE job_id=? ORDER BY ordinal LIMIT 1",
                                 (key,)).fetchone()
            if row is None:
                gateway.complete_delivery(job_id, json.loads(batch[0]))
                with self._connect() as db:
                    removed = db.execute("DELETE FROM batches WHERE job_id=? AND NOT EXISTS "
                                         "(SELECT 1 FROM events WHERE job_id=?)", (key, key)).rowcount
                    if removed:
                        db.execute("DELETE FROM accepted_jobs WHERE job_id=?", (key,))
                return True
            ordinal, raw = row
            payload = json.loads(raw)
            if "_unassociated" in payload:
                gateway.upload_unassociated_evidence(payload["_unassociated"])
            elif "_evidence" in payload:
                item = payload["_evidence"]
                gateway.upload_evidence(UUID(item["eventId"]), Evidence(
                    item["mediaType"], base64.b64decode(item["contentBase64"], validate=True), item["kind"]))
            else:
                gateway.send_detection_event(payload)
            with self._connect() as db:
                db.execute("DELETE FROM events WHERE job_id=? AND ordinal=?", (key, ordinal))
