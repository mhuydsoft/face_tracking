from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.config import Settings
from app.utils.alignment import l2_normalize

LOGGER = logging.getLogger(__name__)


@dataclass
class VectorSearchResult:
    embedding_id: str
    person_id: str | None
    person_code: str | None
    person_name: str | None
    person_type: str | None
    capture_id: str | None
    track_id: str | None
    camera_id: str | None
    quality_score: float | None
    source: str | None
    similarity: float
    payload: dict[str, Any]


class QdrantStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = None
        self.available = False
        self.vector_size: int | None = None
        self.memory: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
        self._connect()

    def _connect(self) -> None:
        try:
            from qdrant_client import QdrantClient

            self.client = QdrantClient(url=self.settings.qdrant_url, timeout=3.0)
            self.client.get_collections()
            self.available = True
            LOGGER.info("Qdrant connected at %s", self.settings.qdrant_url)
        except Exception as exc:
            self.available = False
            LOGGER.warning("Qdrant unavailable; using in-memory vector fallback: %s", exc)

    def health(self) -> str:
        return "ok" if self.available else "memory-fallback"

    def ensure_collection(self, vector_size: int) -> None:
        self.vector_size = vector_size
        if not self.available or self.client is None:
            return
        try:
            from qdrant_client.models import Distance, VectorParams

            collections = self.client.get_collections().collections
            names = {c.name for c in collections}
            if self.settings.qdrant_collection not in names:
                self.client.create_collection(
                    collection_name=self.settings.qdrant_collection,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
                )
                LOGGER.info("Created Qdrant collection %s size=%d", self.settings.qdrant_collection, vector_size)
        except Exception as exc:
            self.available = False
            LOGGER.warning("Could not ensure Qdrant collection; using memory fallback: %s", exc)

    def upsert_embedding(self, embedding: np.ndarray, payload: dict[str, Any], embedding_id: str | None = None) -> str:
        vector = l2_normalize(embedding)
        embedding_id = embedding_id or str(uuid.uuid4())
        payload = dict(payload)
        payload.setdefault("embedding_id", embedding_id)
        self.ensure_collection(len(vector))
        self.memory[embedding_id] = (vector, payload)
        if self.available and self.client is not None:
            try:
                from qdrant_client.models import PointStruct

                self.client.upsert(
                    collection_name=self.settings.qdrant_collection,
                    points=[PointStruct(id=embedding_id, vector=vector.tolist(), payload=payload)],
                )
            except Exception as exc:
                self.available = False
                LOGGER.warning("Qdrant upsert failed; kept vector in memory: %s", exc)
        return embedding_id

    def search(self, embedding: np.ndarray, top_k: int = 5) -> list[VectorSearchResult]:
        vector = l2_normalize(embedding)
        self.ensure_collection(len(vector))
        if self.available and self.client is not None:
            try:
                raw = self._qdrant_search(vector, top_k)
                return [self._from_qdrant(point) for point in raw]
            except Exception as exc:
                self.available = False
                LOGGER.warning("Qdrant search failed; using memory fallback: %s", exc)
        return self._memory_search(vector, top_k)

    def update_person_payload(self, person_id: str, fields: dict[str, Any]) -> None:
        for embedding_id, (vector, payload) in list(self.memory.items()):
            if payload.get("person_id") == person_id:
                updated = dict(payload)
                updated.update(fields)
                self.memory[embedding_id] = (vector, updated)
        if self.available and self.client is not None:
            try:
                from qdrant_client.models import FieldCondition, Filter, MatchValue

                self.client.set_payload(
                    collection_name=self.settings.qdrant_collection,
                    payload=fields,
                    points=Filter(
                        must=[
                            FieldCondition(
                                key="person_id",
                                match=MatchValue(value=person_id),
                            )
                        ]
                    ),
                )
            except Exception as exc:
                self.available = False
                LOGGER.warning("Qdrant payload update failed; updated memory only: %s", exc)

    def update_embedding_payload(self, embedding_id: str, fields: dict[str, Any]) -> None:
        if embedding_id in self.memory:
            vector, payload = self.memory[embedding_id]
            updated = dict(payload)
            updated.update(fields)
            self.memory[embedding_id] = (vector, updated)
        if self.available and self.client is not None:
            try:
                self.client.set_payload(
                    collection_name=self.settings.qdrant_collection,
                    payload=fields,
                    points=[embedding_id],
                )
            except Exception as exc:
                self.available = False
                LOGGER.warning("Qdrant embedding payload update failed; updated memory only: %s", exc)

    def list_person_vectors(self, person_id: str, limit: int = 200) -> list[dict[str, Any]]:
        vectors = [
            {"embedding_id": embedding_id, **payload}
            for embedding_id, (_, payload) in self.memory.items()
            if payload.get("person_id") == person_id
        ]
        if self.available and self.client is not None:
            try:
                from qdrant_client.models import FieldCondition, Filter, MatchValue

                points, _ = self.client.scroll(
                    collection_name=self.settings.qdrant_collection,
                    scroll_filter=Filter(
                        must=[
                            FieldCondition(
                                key="person_id",
                                match=MatchValue(value=person_id),
                            )
                        ]
                    ),
                    limit=limit,
                    with_payload=True,
                    with_vectors=False,
                )
                vectors = [
                    {"embedding_id": str(point.payload.get("embedding_id") or point.id), **(point.payload or {})}
                    for point in points
                ]
            except Exception as exc:
                self.available = False
                LOGGER.warning("Qdrant vector listing failed; using memory fallback: %s", exc)
        return vectors[:limit]

    def _qdrant_search(self, vector: np.ndarray, top_k: int) -> list[Any]:
        assert self.client is not None
        try:
            response = self.client.search(
                collection_name=self.settings.qdrant_collection,
                query_vector=vector.tolist(),
                limit=top_k,
                with_payload=True,
            )
            return list(response)
        except AttributeError:
            response = self.client.query_points(
                collection_name=self.settings.qdrant_collection,
                query=vector.tolist(),
                limit=top_k,
                with_payload=True,
            )
            return list(getattr(response, "points", response))

    def _memory_search(self, vector: np.ndarray, top_k: int) -> list[VectorSearchResult]:
        scored: list[VectorSearchResult] = []
        for embedding_id, (stored, payload) in self.memory.items():
            similarity = float(np.dot(vector, stored))
            scored.append(self._result_from_payload(embedding_id, payload, similarity))
        scored.sort(key=lambda item: item.similarity, reverse=True)
        return scored[:top_k]

    def _from_qdrant(self, point: Any) -> VectorSearchResult:
        payload = dict(getattr(point, "payload", None) or {})
        embedding_id = str(payload.get("embedding_id") or getattr(point, "id", ""))
        similarity = float(getattr(point, "score", 0.0))
        return self._result_from_payload(embedding_id, payload, similarity)

    def _result_from_payload(self, embedding_id: str, payload: dict[str, Any], similarity: float) -> VectorSearchResult:
        return VectorSearchResult(
            embedding_id=embedding_id,
            person_id=payload.get("person_id"),
            person_code=payload.get("person_code"),
            person_name=payload.get("person_name"),
            person_type=payload.get("person_type"),
            capture_id=payload.get("capture_id"),
            track_id=payload.get("track_id"),
            camera_id=payload.get("camera_id"),
            quality_score=payload.get("quality_score"),
            source=payload.get("source"),
            similarity=similarity,
            payload=payload,
        )
