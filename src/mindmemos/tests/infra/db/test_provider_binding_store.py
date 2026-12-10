from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
from mindmemos.config import QdrantConfig
from mindmemos.infra.db import EntityPoint, MemoryPoint, QdrantStore, SparseVectorData
from mindmemos.provider_bindings import (
    ProviderBindingRecord,
    ProviderBindingScope,
    QdrantProviderBindingStore,
    _config_hash,
)
from qdrant_client import AsyncQdrantClient


class FakeQdrant:
    def __init__(self) -> None:
        self.existing = None
        self.upserts = []

    async def get_provider_binding(self, project_id: str, binding_id: str):
        # Match the provider binding repository interface.
        return self.existing

    async def upsert_provider_binding(self, point) -> None:
        self.upserts.append(point)
        self.existing = SimpleNamespace(payload=deepcopy(point.payload))


def _record(*, model: str = "openai/gpt-a") -> ProviderBindingRecord:
    return ProviderBindingRecord(
        binding_id="binding-1",
        project_id="project-1",
        scope=ProviderBindingScope(user_id="user-1"),
        routers={
            "chat_model_router": {
                "endpoints": [
                    {
                        "model": model,
                        "api_key": "EMPTY",
                        "api_base": "http://backend:8010/litellm_memory_proxy/{userId}/v1",
                        "transport": "platform_gateway",
                    }
                ]
            }
        },
    )


@pytest.mark.asyncio
async def test_store_skips_upsert_when_full_binding_content_is_unchanged() -> None:
    qdrant = FakeQdrant()
    store = QdrantProviderBindingStore(clients=SimpleNamespace(qdrant=qdrant))

    await store.upsert(_record())
    original_payload = deepcopy(qdrant.existing.payload)
    await store.upsert(_record())

    assert len(qdrant.upserts) == 1
    assert qdrant.existing.payload == original_payload


@pytest.mark.asyncio
async def test_store_upserts_when_binding_content_changes() -> None:
    qdrant = FakeQdrant()
    store = QdrantProviderBindingStore(clients=SimpleNamespace(qdrant=qdrant))

    await store.upsert(_record(model="openai/gpt-a"))
    await store.upsert(_record(model="openai/gpt-b"))

    assert len(qdrant.upserts) == 2
    assert qdrant.existing.payload["routers"]["chat_model_router"]["endpoints"][0]["model"] == "openai/gpt-b"


@pytest.mark.asyncio
async def test_store_rewrites_legacy_router_only_hash_once() -> None:
    qdrant = FakeQdrant()
    store = QdrantProviderBindingStore(clients=SimpleNamespace(qdrant=qdrant))
    record = _record()

    await store.upsert(record)
    qdrant.existing.payload["config_hash"] = _config_hash(record.routers)
    await store.upsert(record)

    assert len(qdrant.upserts) == 2
    assert qdrant.existing.payload["config_hash"] != _config_hash(record.routers)


@pytest.mark.asyncio
@pytest.mark.parametrize("namespace_enabled", [False, True])
async def test_qdrant_has_project_vectors_distinguishes_empty_pending_memory_and_entity(
    namespace_enabled: bool,
) -> None:
    client = AsyncQdrantClient(":memory:")
    cfg = QdrantConfig(
        url="http://unused",
        memory_collection="default_memos",
        entity_collection="default_entities",
        source_collection="default_sources",
        vector_size=2,
        project_collection_namespace_enabled=namespace_enabled,
    )
    qdrant = QdrantStore(cfg, client=client)
    store = QdrantProviderBindingStore(clients=SimpleNamespace(qdrant=qdrant))
    try:
        await qdrant.ensure_schema()

        assert await store.has_project_vectors("proj-empty") is False

        pending_id = "00000000-0000-0000-0000-000000000101"
        await qdrant.upsert_memory(
            MemoryPoint(
                memory_id=pending_id,
                semantic_vector=[0.0, 0.0],
                bm25_vector=SparseVectorData(indices=[1], values=[1.0]),
                payload={
                    "memory_id": pending_id,
                    "project_id": "proj-pending",
                    "content": "pending",
                    "status": "active",
                    "mem_type": "fact",
                    "metadata": {"vector_pending": True},
                },
            )
        )
        assert await store.has_project_vectors("proj-pending") is False

        mem_id = "00000000-0000-0000-0000-000000000102"
        await qdrant.upsert_memory(
            MemoryPoint(
                memory_id=mem_id,
                semantic_vector=[1.0, 0.0],
                bm25_vector=SparseVectorData(indices=[1], values=[1.0]),
                payload={
                    "memory_id": mem_id,
                    "project_id": "proj-memory",
                    "content": "materialized",
                    "status": "active",
                    "mem_type": "fact",
                },
            )
        )
        assert await store.has_project_vectors("proj-memory") is True

        ent_id = "00000000-0000-0000-0000-000000000103"
        await qdrant.upsert_entity(
            EntityPoint(
                entity_id=ent_id,
                vector=[0.0, 1.0],
                bm25_vector=SparseVectorData(indices=[1], values=[1.0]),
                payload={
                    "entity_id": ent_id,
                    "project_id": "proj-entity",
                    "name": "Alice",
                },
            )
        )
        assert await store.has_project_vectors("proj-entity") is True
    finally:
        await client.close()
