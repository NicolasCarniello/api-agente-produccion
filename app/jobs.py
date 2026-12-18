"""Estado de los jobs y cola de trabajo en Redis (cliente async: no bloquea el event loop).

Claves:
- job:{id}        -> hash con status, timestamps, resultado, error, payload de aprobación
- queue:jobs      -> lista FIFO de mensajes {"job_id", "action": "start" | "resume", ...}

Ciclo de vida:
PENDING -> RUNNING -> DONE
                   -> WAITING_APPROVAL -> (approve) PENDING -> RUNNING -> DONE
                                       -> (reject)  PENDING -> RUNNING -> REJECTED
                   -> FAILED  (cualquier excepción del worker)
"""

from __future__ import annotations

import json
import time
import uuid
from enum import Enum
from typing import Any

import redis.asyncio as aioredis

from app import settings


class JobStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    DONE = "DONE"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


TERMINAL = {JobStatus.DONE, JobStatus.REJECTED, JobStatus.FAILED}
_JSON_FIELDS = {"request", "result", "approval_request", "approval", "history"}


class JobStore:
    def __init__(self, redis_url: str = settings.REDIS_URL):
        self.redis = aioredis.from_url(redis_url, decode_responses=True)

    @staticmethod
    def key(job_id: str) -> str:
        return f"job:{job_id}"

    async def ping(self) -> bool:
        return await self.redis.ping()

    async def create(self, request: dict[str, Any]) -> str:
        job_id = uuid.uuid4().hex
        now = time.time()
        record = {
            "job_id": job_id,
            "status": JobStatus.PENDING.value,
            "request": request,
            "created_at": now,
            "updated_at": now,
            "history": [{"status": JobStatus.PENDING.value, "at": now}],
        }
        await self._write(job_id, record)
        return job_id

    async def get(self, job_id: str) -> dict[str, Any] | None:
        raw = await self.redis.hgetall(self.key(job_id))
        if not raw:
            return None
        out: dict[str, Any] = {}
        for k, v in raw.items():
            if k in _JSON_FIELDS:
                out[k] = json.loads(v)
            elif k in {"created_at", "updated_at", "started_at", "finished_at", "duration_s"}:
                out[k] = float(v)
            else:
                out[k] = v
        return out

    async def update(self, job_id: str, status: JobStatus | None = None, **fields: Any) -> None:
        now = time.time()
        if status is not None:
            fields["status"] = status.value
            current = await self.get(job_id) or {}
            history = current.get("history", [])
            history.append({"status": status.value, "at": now})
            fields["history"] = history
            if status == JobStatus.RUNNING and "started_at" not in current:
                fields["started_at"] = now
            if status in TERMINAL:
                fields["finished_at"] = now
                fields["duration_s"] = round(now - float(current.get("created_at", now)), 3)
        fields["updated_at"] = now
        await self._write(job_id, fields)

    async def _write(self, job_id: str, fields: dict[str, Any]) -> None:
        mapping = {k: json.dumps(v, ensure_ascii=False, default=str) if k in _JSON_FIELDS else str(v)
                   for k, v in fields.items() if v is not None}
        key = self.key(job_id)
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.hset(key, mapping=mapping)
            pipe.expire(key, settings.JOB_TTL_SECONDS)
            await pipe.execute()

    # ----------------- cola -----------------
    async def enqueue(self, message: dict[str, Any]) -> None:
        await self.redis.rpush(settings.QUEUE_KEY, json.dumps(message, ensure_ascii=False))

    async def dequeue(self, timeout: int = 2) -> dict[str, Any] | None:
        item = await self.redis.blpop([settings.QUEUE_KEY], timeout=timeout)
        return json.loads(item[1]) if item else None

    async def close(self) -> None:
        await self.redis.aclose()
