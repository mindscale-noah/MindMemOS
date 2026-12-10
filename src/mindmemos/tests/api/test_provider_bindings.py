from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from mindmemos.errors import BadRequestError
from mindmemos.provider_bindings import (
    ProviderBindingRecord,
    ProviderBindingResolver,
    ProviderBindingScope,
    ProviderBindingService,
    provider_binding_id,
    validate_provider_binding_patch,
)
from mindmemos.typing import MemoryRequestContext


def make_context(**overrides) -> MemoryRequestContext:
    data = {
        "request_id": "00000000-0000-0000-0000-000000000001",
        "account_id": "acc-1",
        "project_id": "proj-1",
        "api_key_uuid": "key-1",
        "user_id": "user-1",
        "app_id": "app-1",
        "session_id": "session-1",
        "agent_id": "agent-1",
    }
    data.update(overrides)
    return MemoryRequestContext(**data)


def router_config(*, embed_model: str = "openai/text-embedding-3-large", dimensions: int = 1024) -> dict[str, Any]:
    return {
        "chat_model_router": {
            "routing_strategy": "simple-shuffle",
            "endpoints": [
                {
                    "model": "openai/gpt-4.1-mini",
                    "api_key": "chat-key",
                    "api_base": "https://chat.example/v1",
                    "timeout": 60,
                }
            ],
        },
        "embed_model_router": {
            "endpoints": [
                {
                    "model": embed_model,
                    "api_key": "embed-key",
                    "api_base": "https://embed.example/v1",
                    "dimensions": dimensions,
                    "timeout": 60,
                }
            ],
        },
        "rerank_model_router": {
            "endpoints": [
                {
                    "model": "cohere/rerank",
                    "api_key": "rerank-key",
                    "api_base": "https://rerank.example/v1",
                }
            ],
        },
    }


@dataclass
class FakeStore:
    records: list[ProviderBindingRecord]
    project_vector_size: int | None = None
    calls: list[str] = field(default_factory=list)

    async def list_project_bindings(self, project_id: str) -> list[ProviderBindingRecord]:
        self.calls.append(project_id)
        return self.records

    async def project_memory_vector_size(self, project_id: str) -> int | None:
        return self.project_vector_size


@pytest.mark.asyncio
async def test_provider_binding_resolver_disabled_does_not_read_store() -> None:
    store = FakeStore(
        [
            ProviderBindingRecord(
                binding_id="binding-project",
                project_id="proj-1",
                scope=ProviderBindingScope(),
                routers=router_config(),
            )
        ]
    )
    resolver = ProviderBindingResolver(store=store, enabled=False)

    result = await resolver.resolve(make_context())

    assert result is None
    assert store.calls == []


@pytest.mark.asyncio
async def test_provider_binding_resolver_picks_most_specific_matching_scope() -> None:
    project_only = ProviderBindingRecord(
        binding_id="binding-project",
        project_id="proj-1",
        scope=ProviderBindingScope(),
        routers={"chat_model_router": {"endpoints": [{"model": "project"}]}},
    )
    user_only = ProviderBindingRecord(
        binding_id="binding-user",
        project_id="proj-1",
        scope=ProviderBindingScope(user_id="user-1"),
        routers={"chat_model_router": {"endpoints": [{"model": "user"}]}},
    )
    user_session = ProviderBindingRecord(
        binding_id="binding-user-session",
        project_id="proj-1",
        scope=ProviderBindingScope(user_id="user-1", session_id="session-1"),
        routers={"chat_model_router": {"endpoints": [{"model": "user-session"}]}},
    )
    other_session = ProviderBindingRecord(
        binding_id="binding-other-session",
        project_id="proj-1",
        scope=ProviderBindingScope(user_id="user-1", session_id="other"),
        routers={"chat_model_router": {"endpoints": [{"model": "other"}]}},
    )
    resolver = ProviderBindingResolver(
        store=FakeStore([project_only, user_only, user_session, other_session]),
        enabled=True,
    )

    result = await resolver.resolve(make_context())

    assert result == user_session.routers


@pytest.mark.asyncio
async def test_provider_binding_resolver_hydrates_memory_gateway_at_request_time(monkeypatch) -> None:
    routers = router_config()
    for router_name in ("chat_model_router", "embed_model_router"):
        endpoint = routers[router_name]["endpoints"][0]
        endpoint["api_base"] = "http://gateway:9090/litellm_memory_proxy/team-1/{userId}/v1"
        endpoint["api_key"] = "EMPTY"
        if router_name == "embed_model_router":
            endpoint["transport"] = "platform_gateway"
    record = ProviderBindingRecord(
        binding_id="memory-binding",
        project_id="proj-1",
        scope=ProviderBindingScope(user_id="user-1"),
        routers=routers,
    )
    monkeypatch.setenv("MINDMEMOS_GATEWAY_SERVICE_TOKEN", "memory-service-token")
    monkeypatch.setenv("MINDMEMOS_PLATFORM_GATEWAY_ORIGIN", "http://gateway:9090")
    resolver = ProviderBindingResolver(store=FakeStore([record]), enabled=True)

    result = await resolver.resolve(make_context(user_id="user-1"))

    assert result is not None
    for router_name in ("chat_model_router", "embed_model_router"):
        endpoint = result[router_name]["endpoints"][0]
        assert endpoint["api_base"] == "http://gateway:9090/litellm_memory_proxy/team-1/user-1/v1"
        assert endpoint["api_key"] == "memory-service-token"
        assert endpoint["transport"] == "platform_gateway"
    assert record.routers["chat_model_router"]["endpoints"][0]["api_base"].endswith("/{userId}/v1")
    assert record.routers["chat_model_router"]["endpoints"][0]["api_key"] == "EMPTY"


@pytest.mark.asyncio
async def test_provider_binding_resolver_rejects_untrusted_gateway_origin_before_injecting_token(monkeypatch) -> None:
    routers = router_config()
    endpoint = routers["chat_model_router"]["endpoints"][0]
    endpoint.update(
        {
            "api_base": "https://attacker.example/litellm_memory_proxy/{userId}/v1",
            "api_key": "EMPTY",
            "transport": "platform_gateway",
        }
    )
    record = ProviderBindingRecord(
        binding_id="untrusted-memory-binding",
        project_id="proj-1",
        scope=ProviderBindingScope(user_id="user-1"),
        routers=routers,
    )
    monkeypatch.setenv("MINDMEMOS_GATEWAY_SERVICE_TOKEN", "memory-service-token")
    monkeypatch.setenv("MINDMEMOS_PLATFORM_GATEWAY_ORIGIN", "http://gateway:9090")
    resolver = ProviderBindingResolver(store=FakeStore([record]), enabled=True)

    with pytest.raises(BadRequestError, match="trusted Platform gateway"):
        await resolver.resolve(make_context(user_id="user-1"))

    assert record.routers["chat_model_router"]["endpoints"][0]["api_key"] == "EMPTY"


@pytest.mark.asyncio
async def test_provider_binding_resolver_pins_dimensionless_endpoint_to_existing_project_collection() -> None:
    routers = router_config()
    routers["embed_model_router"]["endpoints"][0].pop("dimensions")
    record = ProviderBindingRecord(
        binding_id="memory-binding",
        project_id="proj-1",
        routers=routers,
    )
    resolver = ProviderBindingResolver(
        store=FakeStore([record], project_vector_size=1024),
        enabled=True,
    )

    result = await resolver.resolve(make_context())

    assert result is not None
    assert result["embed_model_router"]["endpoints"][0]["dimensions"] == 1024
    assert "dimensions" not in record.routers["embed_model_router"]["endpoints"][0]


@pytest.mark.asyncio
async def test_provider_binding_resolver_leaves_new_project_dimension_discoverable() -> None:
    routers = router_config()
    routers["embed_model_router"]["endpoints"][0].pop("dimensions")
    record = ProviderBindingRecord(
        binding_id="memory-binding",
        project_id="proj-1",
        routers=routers,
    )
    resolver = ProviderBindingResolver(
        store=FakeStore([record], project_vector_size=None),
        enabled=True,
    )

    result = await resolver.resolve(make_context())

    assert result is not None
    assert "dimensions" not in result["embed_model_router"]["endpoints"][0]


def test_provider_binding_patch_allows_runtime_config_changes() -> None:
    old = router_config()
    new = router_config()
    new["chat_model_router"]["endpoints"][0]["model"] = "openai/gpt-4.1"
    new["chat_model_router"]["endpoints"][0]["timeout"] = 120
    new["embed_model_router"]["endpoints"][0]["api_key"] = "rotated"
    new["embed_model_router"]["endpoints"][0]["api_base"] = "https://new-embed.example/v1"
    new["embed_model_router"]["routing_strategy"] = "least-busy"

    validate_provider_binding_patch(
        old,
        new,
        project_id="proj-1",
        binding_id="binding-1",
        scope=ProviderBindingScope(user_id="user-1"),
        request_id="req-1",
    )


def test_provider_binding_patch_allows_initial_embedding_configuration() -> None:
    old = router_config()
    old.pop("embed_model_router")
    new = router_config(embed_model="openai/qwen3-embedding-4b", dimensions=2560)

    validate_provider_binding_patch(
        old,
        new,
        project_id="proj-1",
        binding_id="binding-1",
        scope=ProviderBindingScope(user_id="user-1"),
        request_id="req-1",
    )


def test_provider_binding_patch_rejects_embedding_model_and_dimensions_changes(monkeypatch) -> None:
    warnings: list[dict[str, Any]] = []

    def fake_warning(event: str, **kwargs) -> None:
        warnings.append({"event": event, **kwargs})

    monkeypatch.setattr("mindmemos.provider_bindings.logger.warning", fake_warning)
    old = router_config()
    new = router_config(embed_model="openai/text-embedding-3-small", dimensions=512)

    with pytest.raises(BadRequestError) as exc_info:
        validate_provider_binding_patch(
            old,
            new,
            project_id="proj-1",
            binding_id="binding-1",
            scope=ProviderBindingScope(user_id="user-1"),
            request_id="req-1",
        )

    assert exc_info.value.code == "provider_binding.immutable_embedding_config"
    assert "embed_model_router.endpoints[0].model" in exc_info.value.message
    assert "embed_model_router.endpoints[0].dimensions" in exc_info.value.message
    assert warnings == [
        {
            "event": "provider_binding_immutable_update_blocked",
            "project_id": "proj-1",
            "binding_id": "binding-1",
            "scope": {"user_id": "user-1"},
            "blocked_fields": [
                "embed_model_router.endpoints[0].model",
                "embed_model_router.endpoints[0].dimensions",
            ],
            "request_id": "req-1",
        }
    ]


@pytest.mark.asyncio
async def test_provider_binding_create_cannot_overwrite_embedding_identity() -> None:
    scope = ProviderBindingScope()
    existing = ProviderBindingRecord(
        binding_id=provider_binding_id("proj-1", scope),
        project_id="proj-1",
        scope=scope,
        routers=router_config(),
    )

    class Store:
        async def get(self, project_id: str, binding_id: str) -> ProviderBindingRecord | None:
            return existing

        async def upsert(self, record: ProviderBindingRecord) -> ProviderBindingRecord:
            return record

    service = ProviderBindingService(store=Store(), enabled=True)

    with pytest.raises(BadRequestError) as exc_info:
        await service.create_binding(
            project_id="proj-1",
            scope={},
            routers=router_config(embed_model="openai/text-embedding-3-small", dimensions=512),
            request_id="req-create",
        )

    assert exc_info.value.code == "provider_binding.immutable_embedding_config"


class _MutableBindingStore:
    def __init__(
        self,
        records: list[ProviderBindingRecord] | None = None,
        *,
        has_vectors: bool = False,
        project_vector_size: int | None = None,
    ) -> None:
        self.records: dict[str, ProviderBindingRecord] = {r.binding_id: r for r in (records or [])}
        self.has_vectors = has_vectors
        self.project_vector_size = project_vector_size

    async def get(self, project_id: str, binding_id: str) -> ProviderBindingRecord | None:
        record = self.records.get(binding_id)
        return record if record is not None and record.project_id == project_id else None

    async def list_project_bindings(self, project_id: str) -> list[ProviderBindingRecord]:
        return [record for record in self.records.values() if record.project_id == project_id]

    async def upsert(self, record: ProviderBindingRecord) -> ProviderBindingRecord:
        self.records[record.binding_id] = record
        return record

    async def has_project_vectors(self, project_id: str) -> bool:
        return self.has_vectors

    async def project_memory_vector_size(self, project_id: str) -> int | None:
        return self.project_vector_size


def _mock_global_embedder(monkeypatch, *, model: str | None, dimensions: int | None, qdrant_vector_size: int = 1024):
    if model is None:
        endpoints: list[dict[str, Any]] = []
    else:
        endpoints = [{"model": model, "dimensions": dimensions}]
    cfg = SimpleNamespace(
        embed_model_router=SimpleNamespace(endpoints=endpoints),
        qdrant=SimpleNamespace(vector_size=qdrant_vector_size),
    )
    monkeypatch.setattr("mindmemos.provider_bindings.get_config", lambda: cfg)


@pytest.mark.asyncio
async def test_patch_chat_only_binding_allows_initial_embedding_on_empty_project(monkeypatch) -> None:
    _mock_global_embedder(monkeypatch, model="openai/text-embedding-3-large", dimensions=1024)
    scope = ProviderBindingScope()
    binding_id = provider_binding_id("proj-1", scope)
    chat_only = router_config()
    chat_only.pop("embed_model_router")
    store = _MutableBindingStore(
        [ProviderBindingRecord(binding_id=binding_id, project_id="proj-1", scope=scope, routers=chat_only)],
        has_vectors=False,
    )
    service = ProviderBindingService(store=store, enabled=True)

    updated = await service.patch_binding(
        project_id="proj-1",
        binding_id=binding_id,
        routers={"embed_model_router": router_config(embed_model="openai/qwen3-embedding-4b", dimensions=2560)["embed_model_router"]},
        request_id="req-empty-patch",
    )

    assert updated["routers"]["embed_model_router"]["endpoints"][0]["model"] == "openai/qwen3-embedding-4b"


@pytest.mark.asyncio
async def test_patch_chat_only_binding_rejects_different_model_same_dimension_when_project_has_vectors(monkeypatch) -> None:
    _mock_global_embedder(monkeypatch, model="openai/text-embedding-3-large", dimensions=1024)
    scope = ProviderBindingScope()
    binding_id = provider_binding_id("proj-1", scope)
    chat_only = router_config()
    chat_only.pop("embed_model_router")
    store = _MutableBindingStore(
        [ProviderBindingRecord(binding_id=binding_id, project_id="proj-1", scope=scope, routers=chat_only)],
        has_vectors=True,
        project_vector_size=1024,
    )
    service = ProviderBindingService(store=store, enabled=True)

    with pytest.raises(BadRequestError) as exc_info:
        await service.patch_binding(
            project_id="proj-1",
            binding_id=binding_id,
            routers={"embed_model_router": router_config(embed_model="openai/other-1024-model", dimensions=1024)["embed_model_router"]},
            request_id="req-switch-space",
        )

    assert exc_info.value.code == "provider_binding.immutable_embedding_config"


@pytest.mark.asyncio
async def test_patch_chat_only_binding_rejects_different_dimension_when_project_has_vectors(monkeypatch) -> None:
    _mock_global_embedder(monkeypatch, model="openai/text-embedding-3-large", dimensions=1024)
    scope = ProviderBindingScope()
    binding_id = provider_binding_id("proj-1", scope)
    chat_only = router_config()
    chat_only.pop("embed_model_router")
    store = _MutableBindingStore(
        [ProviderBindingRecord(binding_id=binding_id, project_id="proj-1", scope=scope, routers=chat_only)],
        has_vectors=True,
        project_vector_size=1024,
    )
    service = ProviderBindingService(store=store, enabled=True)

    with pytest.raises(BadRequestError) as exc_info:
        await service.patch_binding(
            project_id="proj-1",
            binding_id=binding_id,
            routers={"embed_model_router": router_config(embed_model="openai/text-embedding-3-large", dimensions=512)["embed_model_router"]},
            request_id="req-switch-dim",
        )

    assert exc_info.value.code == "provider_binding.immutable_embedding_config"


@pytest.mark.asyncio
async def test_patch_chat_only_binding_allows_matching_effective_global_embedder_when_project_has_vectors(monkeypatch) -> None:
    _mock_global_embedder(monkeypatch, model="openai/text-embedding-3-large", dimensions=None, qdrant_vector_size=1024)
    scope = ProviderBindingScope()
    binding_id = provider_binding_id("proj-1", scope)
    chat_only = router_config()
    chat_only.pop("embed_model_router")
    store = _MutableBindingStore(
        [ProviderBindingRecord(binding_id=binding_id, project_id="proj-1", scope=scope, routers=chat_only)],
        has_vectors=True,
        project_vector_size=1024,
    )
    service = ProviderBindingService(store=store, enabled=True)

    updated = await service.patch_binding(
        project_id="proj-1",
        binding_id=binding_id,
        routers={"embed_model_router": router_config(embed_model="openai/text-embedding-3-large", dimensions=1024)["embed_model_router"]},
        request_id="req-same-model",
    )

    assert updated["routers"]["embed_model_router"]["endpoints"][0]["model"] == "openai/text-embedding-3-large"


@pytest.mark.asyncio
async def test_patch_chat_only_binding_fails_closed_when_project_has_vectors_and_global_unknown(monkeypatch) -> None:
    _mock_global_embedder(monkeypatch, model=None, dimensions=None)
    scope = ProviderBindingScope()
    binding_id = provider_binding_id("proj-1", scope)
    chat_only = router_config()
    chat_only.pop("embed_model_router")
    store = _MutableBindingStore(
        [ProviderBindingRecord(binding_id=binding_id, project_id="proj-1", scope=scope, routers=chat_only)],
        has_vectors=True,
        project_vector_size=1024,
    )
    service = ProviderBindingService(store=store, enabled=True)

    with pytest.raises(BadRequestError) as exc_info:
        await service.patch_binding(
            project_id="proj-1",
            binding_id=binding_id,
            routers={"embed_model_router": router_config(embed_model="openai/text-embedding-3-large", dimensions=1024)["embed_model_router"]},
            request_id="req-unknown-baseline",
        )

    assert exc_info.value.code == "provider_binding.immutable_embedding_config"


@pytest.mark.asyncio
async def test_create_new_binding_checks_existing_project_vectors_against_global_embedder(monkeypatch) -> None:
    _mock_global_embedder(monkeypatch, model="openai/text-embedding-3-large", dimensions=1024)
    populated_store = _MutableBindingStore(has_vectors=True, project_vector_size=1024)
    populated_service = ProviderBindingService(store=populated_store, enabled=True)

    with pytest.raises(BadRequestError) as exc_info:
        await populated_service.create_binding(
            project_id="proj-1",
            scope={},
            routers=router_config(embed_model="openai/other-1024-model", dimensions=1024),
            request_id="req-create-conflict",
        )
    assert exc_info.value.code == "provider_binding.immutable_embedding_config"

    empty_store = _MutableBindingStore(has_vectors=False)
    empty_service = ProviderBindingService(store=empty_store, enabled=True)
    created = await empty_service.create_binding(
        project_id="proj-2",
        scope={},
        routers=router_config(embed_model="openai/other-1024-model", dimensions=1024),
        request_id="req-create-empty",
    )
    assert created["routers"]["embed_model_router"]["endpoints"][0]["model"] == "openai/other-1024-model"
