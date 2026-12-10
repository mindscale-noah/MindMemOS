"""Dynamic provider binding rules and resolution."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import nullcontext
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from .config import bind_config_overrides, get_config, get_config_overrides
from .errors import BadRequestError, ConfigNotInitializedError
from .infra.db import ProviderBindingPoint, QdrantRecord, resolve_database_clients
from .logging import get_logger
from .typing import MemoryRequestContext

logger = get_logger(__name__)

SCOPE_FIELDS = ("user_id", "app_id", "session_id", "agent_id")
IMMUTABLE_EMBEDDING_ENDPOINT_FIELDS = ("model", "dimensions")
MEMORY_GATEWAY_ROUTE_MARKER = "/litellm_memory_proxy/"


class ProviderBindingScope(BaseModel):
    """Optional actor scope fields attached to one provider binding."""

    model_config = ConfigDict(extra="forbid")

    user_id: str | None = None
    app_id: str | None = None
    session_id: str | None = None
    agent_id: str | None = None

    def specificity(self) -> int:
        """Return how many scope fields are constrained by this binding."""

        return sum(1 for field in SCOPE_FIELDS if getattr(self, field))

    def matches(self, ctx: MemoryRequestContext) -> bool:
        """Whether all non-empty binding scope fields match the request context."""

        for field in SCOPE_FIELDS:
            expected = getattr(self, field)
            if expected and getattr(ctx, field) != expected:
                return False
        return True

    def compact_dict(self) -> dict[str, str]:
        """Return only non-empty scope fields for logs and payloads."""

        return {field: value for field in SCOPE_FIELDS if (value := getattr(self, field))}


class ProviderBindingRecord(BaseModel):
    """Stored provider binding payload after hydration from storage."""

    model_config = ConfigDict(extra="forbid")

    binding_id: str
    project_id: str
    scope: ProviderBindingScope = Field(default_factory=ProviderBindingScope)
    routers: dict[str, Any]
    enabled: bool = True


class ProviderBindingStore(Protocol):
    """Storage contract used by the runtime resolver."""

    async def list_project_bindings(self, project_id: str) -> list[ProviderBindingRecord]: ...

    async def project_memory_vector_size(self, project_id: str) -> int | None: ...


class QdrantProviderBindingStore:
    """Qdrant-backed dynamic provider binding store."""

    def __init__(self, clients: Any | None = None) -> None:
        self._clients = resolve_database_clients(clients)

    async def upsert(self, record: ProviderBindingRecord) -> ProviderBindingRecord:
        config_hash = _binding_content_hash(record)
        existing = await self._clients.qdrant.get_provider_binding(record.project_id, record.binding_id)
        if existing is not None and existing.payload.get("config_hash") == config_hash:
            return record

        now = datetime.now(UTC)
        payload = {
            "binding_id": record.binding_id,
            "project_id": record.project_id,
            **record.scope.compact_dict(),
            "scope": record.scope.compact_dict(),
            "routers": record.routers,
            "enabled": record.enabled,
            "config_hash": config_hash,
            "updated_at": now,
        }
        payload["created_at"] = existing.payload.get("created_at") if existing is not None else now
        await self._clients.qdrant.upsert_provider_binding(
            ProviderBindingPoint(binding_id=record.binding_id, payload=payload)
        )
        return record

    async def get(self, project_id: str, binding_id: str) -> ProviderBindingRecord | None:
        record = await self._clients.qdrant.get_provider_binding(project_id, binding_id)
        return _record_from_qdrant(record) if record is not None else None

    async def list_project_bindings(self, project_id: str) -> list[ProviderBindingRecord]:
        records: list[ProviderBindingRecord] = []
        cursor = None
        while True:
            page, cursor = await self._clients.qdrant.scroll_provider_bindings(
                project_id,
                limit=100,
                cursor=cursor,
            )
            records.extend(_record_from_qdrant(record) for record in page)
            if cursor is None:
                return records

    async def project_memory_vector_size(self, project_id: str) -> int | None:
        """Return the project's existing memory-vector dimension, if it has one."""

        return await self._clients.qdrant.project_memory_vector_size(project_id)

    async def has_project_vectors(self, project_id: str) -> bool:
        """Return whether the project already has materialized dense vectors."""

        return await self._clients.qdrant.has_project_vectors(project_id)


class ProviderBindingService:
    """Management facade for dynamic provider bindings."""

    def __init__(self, *, store: QdrantProviderBindingStore | None = None, enabled: bool | None = None) -> None:
        self._store = store or QdrantProviderBindingStore()
        self._enabled = get_config().provider_binding.enabled if enabled is None else enabled

    async def create_binding(
        self,
        *,
        project_id: str,
        scope: dict[str, Any],
        routers: dict[str, Any],
        request_id: str | None,
    ) -> dict[str, Any]:
        self._ensure_enabled()
        binding_scope = ProviderBindingScope.model_validate(scope or {})
        binding_id = provider_binding_id(project_id, binding_scope)
        record = ProviderBindingRecord(
            binding_id=binding_id,
            project_id=project_id,
            scope=binding_scope,
            routers=deepcopy(routers),
        )
        existing = await self._store.get(project_id, binding_id)
        await self._validate_embedding_transition(
            old_routers=existing.routers if existing is not None else {},
            new_routers=record.routers,
            project_id=project_id,
            binding_id=binding_id,
            scope=binding_scope,
            request_id=request_id,
        )
        stored = await self._store.upsert(record)
        return stored.model_dump(mode="json")

    async def patch_binding(
        self,
        *,
        project_id: str,
        binding_id: str,
        routers: dict[str, Any],
        request_id: str | None,
    ) -> dict[str, Any]:
        self._ensure_enabled()
        existing = await self._store.get(project_id, binding_id)
        if existing is None:
            raise BadRequestError("provider binding not found", code="provider_binding.not_found", status_code=404)
        merged = _deep_merge(existing.routers, routers)
        await self._validate_embedding_transition(
            old_routers=existing.routers,
            new_routers=merged,
            project_id=project_id,
            binding_id=binding_id,
            scope=existing.scope,
            request_id=request_id,
        )
        stored = await self._store.upsert(existing.model_copy(update={"routers": merged}))
        return stored.model_dump(mode="json")

    async def _validate_embedding_transition(
        self,
        *,
        old_routers: dict[str, Any],
        new_routers: dict[str, Any],
        project_id: str,
        binding_id: str,
        scope: ProviderBindingScope,
        request_id: str | None,
    ) -> None:
        old_endpoints = _router_endpoints(old_routers, "embed_model_router")
        new_endpoints = _router_endpoints(new_routers, "embed_model_router")
        has_existing_vectors = False
        baseline_endpoints: list[dict[str, Any]] | None = None
        fallback_dimension: int | None = None

        if not old_endpoints and new_endpoints:
            has_vectors_fn = getattr(self._store, "has_project_vectors", None)
            has_existing_vectors = bool(await has_vectors_fn(project_id)) if callable(has_vectors_fn) else True
            if has_existing_vectors:
                list_fn = getattr(self._store, "list_project_bindings", None)
                if callable(list_fn):
                    records = await list_fn(project_id)
                    broader = [
                        record
                        for record in records
                        if record.enabled
                        and record.binding_id != binding_id
                        and _scope_covers(record.scope, scope)
                        and _router_endpoints(record.routers, "embed_model_router")
                    ]
                    if broader:
                        selected = max(broader, key=lambda record: (record.scope.specificity(), record.binding_id))
                        baseline_endpoints = _router_endpoints(selected.routers, "embed_model_router")
                global_endpoints, global_default_dim = _global_embed_baseline()
                if baseline_endpoints is None:
                    baseline_endpoints = global_endpoints
                dim_fn = getattr(self._store, "project_memory_vector_size", None)
                existing_dim = await dim_fn(project_id) if callable(dim_fn) else None
                fallback_dimension = existing_dim or global_default_dim

        validate_provider_binding_patch(
            old_routers,
            new_routers,
            project_id=project_id,
            binding_id=binding_id,
            scope=scope,
            request_id=request_id,
            has_existing_vectors=has_existing_vectors,
            effective_old_embed_endpoints=baseline_endpoints,
            fallback_dimension=fallback_dimension,
        )

    async def list_bindings(self, *, project_id: str) -> list[dict[str, Any]]:
        self._ensure_enabled()
        records = await self._store.list_project_bindings(project_id)
        return [record.model_dump(mode="json") for record in records]

    def _ensure_enabled(self) -> None:
        if not self._enabled:
            raise BadRequestError("provider binding is disabled", code="provider_binding.disabled")


class ProviderBindingResolver:
    """Resolve the best dynamic provider config override for one request."""

    def __init__(self, *, store: ProviderBindingStore, enabled: bool) -> None:
        self._store = store
        self._enabled = enabled

    async def resolve(self, ctx: MemoryRequestContext) -> dict[str, Any] | None:
        """Return the most specific matching router config, or None."""

        if not self._enabled:
            return None
        records = await self._store.list_project_bindings(ctx.project_id)
        candidates = [
            record
            for record in records
            if record.enabled and record.project_id == ctx.project_id and record.scope.matches(ctx)
        ]
        if not candidates:
            return None
        selected = max(candidates, key=lambda record: (record.scope.specificity(), record.binding_id))
        resolved = _hydrate_memory_gateway_routers(selected.routers, ctx)
        dimension_resolver = getattr(self._store, "project_memory_vector_size", None)
        if callable(dimension_resolver):
            existing_dimension = await dimension_resolver(ctx.project_id)
            if existing_dimension is not None:
                for endpoint in _router_endpoints(resolved, "embed_model_router"):
                    dimensions = endpoint.get("dimensions")
                    if not isinstance(dimensions, int) or dimensions <= 0:
                        endpoint["dimensions"] = existing_dimension
        return resolved


async def provider_config_context(
    ctx: MemoryRequestContext,
    *,
    resolver: ProviderBindingResolver | None = None,
):
    """Return a temporary config context for the binding selected for ``ctx``.

    The helper deliberately returns a no-op context when provider binding is
    disabled or no actor/project binding matches. This preserves standalone
    upstream deployments and permits explicitly configured static model
    routers to remain the fallback.
    """

    try:
        if resolver is None and not get_config().provider_binding.enabled:
            return nullcontext()
        active_resolver = resolver or get_provider_binding_resolver()
        dynamic_project_config = await active_resolver.resolve(ctx)
    except ConfigNotInitializedError:
        return nullcontext()
    if not dynamic_project_config:
        return nullcontext()

    overrides = get_config_overrides()
    tenant_config = overrides.tenant_config if overrides is not None else None
    project_config = _deep_merge(
        overrides.project_config if overrides is not None else {},
        dynamic_project_config,
    )
    return bind_config_overrides(
        tenant_config=tenant_config,
        project_config=project_config,
        allow_project_embedding_dimensions=True,
    )


def validate_provider_binding_patch(
    old_routers: dict[str, Any],
    new_routers: dict[str, Any],
    *,
    project_id: str,
    binding_id: str,
    scope: ProviderBindingScope,
    request_id: str | None,
    has_existing_vectors: bool = False,
    effective_old_embed_endpoints: list[dict[str, Any]] | None = None,
    fallback_dimension: int | None = None,
) -> None:
    """Reject provider updates that would invalidate stored embedding vectors."""

    blocked_fields = _changed_embedding_identity_fields(
        old_routers,
        new_routers,
        has_existing_vectors=has_existing_vectors,
        effective_old_embed_endpoints=effective_old_embed_endpoints,
        fallback_dimension=fallback_dimension,
    )
    if not blocked_fields:
        return
    logger.warning(
        "provider_binding_immutable_update_blocked",
        project_id=project_id,
        binding_id=binding_id,
        scope=scope.compact_dict(),
        blocked_fields=blocked_fields,
        request_id=request_id,
    )
    fields = ", ".join(blocked_fields)
    raise BadRequestError(
        f"cannot update embedding model identity fields for an existing provider binding: {fields}",
        code="provider_binding.immutable_embedding_config",
    )


def _changed_embedding_identity_fields(
    old_routers: dict[str, Any],
    new_routers: dict[str, Any],
    *,
    has_existing_vectors: bool = False,
    effective_old_embed_endpoints: list[dict[str, Any]] | None = None,
    fallback_dimension: int | None = None,
) -> list[str]:
    old_endpoints = _router_endpoints(old_routers, "embed_model_router")
    new_endpoints = _router_endpoints(new_routers, "embed_model_router")
    if not old_endpoints:
        if not new_endpoints or not has_existing_vectors:
            return []
        baseline_endpoints = list(effective_old_embed_endpoints or [])
        blocked: list[str] = []
        max_len = max(len(baseline_endpoints), len(new_endpoints))
        for index in range(max_len):
            old_endpoint = baseline_endpoints[index] if index < len(baseline_endpoints) else {}
            new_endpoint = new_endpoints[index] if index < len(new_endpoints) else {}
            if old_endpoint.get("model") != new_endpoint.get("model"):
                blocked.append(f"embed_model_router.endpoints[{index}].model")
            if index < len(baseline_endpoints):
                old_dim = _effective_dimension(old_endpoint, fallback_dimension)
                new_dim = _effective_dimension(new_endpoint, fallback_dimension)
            else:
                old_dim = old_endpoint.get("dimensions")
                new_dim = new_endpoint.get("dimensions")
            if old_dim != new_dim:
                blocked.append(f"embed_model_router.endpoints[{index}].dimensions")
        return blocked
    blocked: list[str] = []
    max_len = max(len(old_endpoints), len(new_endpoints))
    for index in range(max_len):
        old_endpoint = old_endpoints[index] if index < len(old_endpoints) else {}
        new_endpoint = new_endpoints[index] if index < len(new_endpoints) else {}
        for field in IMMUTABLE_EMBEDDING_ENDPOINT_FIELDS:
            if old_endpoint.get(field) != new_endpoint.get(field):
                blocked.append(f"embed_model_router.endpoints[{index}].{field}")
    return blocked


def _effective_dimension(endpoint: dict[str, Any], fallback_dimension: int | None) -> int | None:
    dimensions = endpoint.get("dimensions")
    return dimensions if isinstance(dimensions, int) and dimensions > 0 else fallback_dimension


def _scope_covers(broader: ProviderBindingScope, target: ProviderBindingScope) -> bool:
    return all(getattr(broader, field) in (None, getattr(target, field)) for field in SCOPE_FIELDS)


def _global_embed_baseline() -> tuple[list[dict[str, Any]], int | None]:
    try:
        cfg = get_config()
    except ConfigNotInitializedError:
        return [], None
    embed_router = getattr(cfg, "embed_model_router", None)
    raw_endpoints = getattr(embed_router, "endpoints", None) or []
    endpoints: list[dict[str, Any]] = []
    for endpoint in raw_endpoints:
        if isinstance(endpoint, dict):
            endpoints.append({"model": endpoint.get("model"), "dimensions": endpoint.get("dimensions")})
        else:
            endpoints.append(
                {
                    "model": getattr(endpoint, "model", None),
                    "dimensions": getattr(endpoint, "dimensions", None),
                }
            )
    vector_size = getattr(getattr(cfg, "qdrant", None), "vector_size", None)
    default_dim = vector_size if isinstance(vector_size, int) and vector_size > 0 else None
    return endpoints, default_dim


def _router_endpoints(routers: dict[str, Any], router_name: str) -> list[dict[str, Any]]:
    router = routers.get(router_name) or {}
    endpoints = router.get("endpoints") or []
    return [endpoint for endpoint in endpoints if isinstance(endpoint, dict)]


def _hydrate_memory_gateway_routers(routers: dict[str, Any], ctx: MemoryRequestContext) -> dict[str, Any]:
    """Inject request-only identity and credentials for LLM4AD's memory gateway."""

    hydrated = deepcopy(routers)
    memory_endpoints = [
        endpoint
        for router_name in ("chat_model_router", "embed_model_router", "rerank_model_router")
        for endpoint in _router_endpoints(hydrated, router_name)
        if endpoint.get("transport") == "platform_gateway"
        or (endpoint.get("transport") is None and MEMORY_GATEWAY_ROUTE_MARKER in str(endpoint.get("api_base") or ""))
    ]
    if not memory_endpoints:
        return hydrated

    if not ctx.user_id:
        raise BadRequestError(
            "memory gateway route requires a user_id",
            code="provider_binding.memory_gateway_user_required",
        )
    service_token = os.getenv("MINDMEMOS_GATEWAY_SERVICE_TOKEN", "").strip()
    if not service_token:
        raise BadRequestError(
            "MINDMEMOS_GATEWAY_SERVICE_TOKEN is not configured",
            code="provider_binding.memory_gateway_token_missing",
        )

    from .llm.gateway import is_trusted_platform_gateway_url

    for endpoint in memory_endpoints:
        api_base = str(endpoint.get("api_base") or "")
        hydrated_base = api_base.replace("{userId}", ctx.user_id)
        if "{userId}" not in api_base or not is_trusted_platform_gateway_url(hydrated_base):
            raise BadRequestError(
                "memory gateway route must use the configured trusted Platform gateway origin",
                code="provider_binding.memory_gateway_route_untrusted",
            )
        endpoint["api_base"] = hydrated_base
        endpoint["api_key"] = service_token
        # In-memory migration for bindings written before explicit transports
        # were introduced. The stored binding remains unchanged.
        endpoint["transport"] = "platform_gateway"
    return hydrated


def provider_binding_id(project_id: str, scope: ProviderBindingScope) -> str:
    """Return a deterministic binding id for a project/scope pair."""

    payload = {"project_id": project_id, "scope": scope.compact_dict()}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:32]
    return f"pb_{digest}"


def get_provider_binding_service() -> ProviderBindingService:
    """Return the default provider binding management service."""

    return ProviderBindingService()


def get_provider_binding_resolver() -> ProviderBindingResolver:
    """Return the default runtime provider binding resolver."""

    return ProviderBindingResolver(
        store=QdrantProviderBindingStore(),
        enabled=get_config().provider_binding.enabled,
    )


def _record_from_qdrant(record: QdrantRecord) -> ProviderBindingRecord:
    payload = record.payload
    return ProviderBindingRecord(
        binding_id=str(payload.get("binding_id") or record.point_id),
        project_id=str(payload.get("project_id") or ""),
        scope=ProviderBindingScope.model_validate(payload.get("scope") or {}),
        routers=dict(payload.get("routers") or {}),
        enabled=bool(payload.get("enabled", True)),
    )


def _config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _binding_content_hash(record: ProviderBindingRecord) -> str:
    """Fingerprint all mutable persisted binding content, excluding timestamps."""

    return _config_hash(
        {
            "scope": record.scope.compact_dict(),
            "routers": record.routers,
            "enabled": record.enabled,
        }
    )


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in patch.items():
        current = result.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            result[key] = _deep_merge(current, value)
        elif isinstance(current, list) and isinstance(value, list):
            merged_list = list(current)
            for index, item in enumerate(value):
                if index < len(merged_list) and isinstance(merged_list[index], dict) and isinstance(item, dict):
                    merged_list[index] = _deep_merge(merged_list[index], item)
                elif index < len(merged_list):
                    merged_list[index] = deepcopy(item)
                else:
                    merged_list.append(deepcopy(item))
            result[key] = merged_list
        else:
            result[key] = deepcopy(value)
    return result
