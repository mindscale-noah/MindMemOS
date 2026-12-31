"""Task discovery: isolation, input filtering, cursor ordering and HTTP validation."""

import asyncio
from datetime import UTC, datetime

import httpx
import pytest
from mindmemos_skill.api.auth import SkillHttpIdentity
from mindmemos_skill.api.entries.fastapi import create_app
from mindmemos_skill.api.factory import create_service
from mindmemos_skill.api.typing import RegisterRequest, StructuredSkillInfo
from mindmemos_skill.infra.database import Scope
from mindmemos_skill.infra.database.builtin_backends.sqlite import SQLiteDatabase
from mindmemos_skill.infra.database.config import SQLiteConfig
from mindmemos_skill.infra.database.typing import Filter
from mindmemos_skill.infra.database.validation import filter_clause
from mindmemos_skill.infra.task_manager import LocalTaskManager, TaskSpec
from mindmemos_skill.infra.task_manager.kafka import KafkaTaskManager
from mindmemos_skill.infra.task_manager.typing import TaskListQuery, TaskStatus
from mindmemos_skill.persistence.config import SkillPersistenceConfig
from mindmemos_skill.persistence.constants import LEGACY_SKILL_ID_MAP, SKILL_TASKS_TABLE
from mindmemos_skill.persistence.db_services.skills import SkillVersionRecord
from mindmemos_skill.persistence.db_services.tasks import TaskWorkerService
from mindmemos_skill.persistence.store import SkillPersistence
from mindmemos_skill.persistence.typing import LegacySkillIdMapping
from mindmemos_skill.skill import SkillContent, SkillSnapshot
from sqlalchemy.dialects import postgresql

from .service_config import deployment_config


@pytest.mark.parametrize("durable", [False, True])
async def test_task_list_scope_filters_and_stable_cursor(tmp_path, durable):
    gate = asyncio.Event()

    async def handler(spec):
        await gate.wait()
        return {}

    database = None
    if durable:
        database = SQLiteDatabase(SQLiteConfig(url=f"sqlite:///{tmp_path / 'tasks.db'}"))
        await SkillPersistence(SkillPersistenceConfig(), database=database).initialize_storage()
        store = TaskWorkerService(database)
        manager = KafkaTaskManager(
            store=store, bootstrap_servers="unused", topic="test", group_id="test", handler=handler
        )
    else:
        manager = LocalTaskManager(handler)
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    try:
        for task_id, project, versions, kind in [
            ("a", "p1", ["v1"], "skill.evolve"),
            ("b", "p1", ["v2", "v1"], "skill.evolve"),
            ("c", "p1", ["v3"], "skill.evolve"),
            ("d", "p1", [], "skill.judge"),
            ("z", "p2", ["v1"], "skill.evolve"),
        ]:
            spec = TaskSpec(
                task_id=task_id,
                project_id=project,
                kind=kind,
                payload={"request": {"skill_version_ids": versions}, "secret": "never-return"},
            )
            if durable:
                await store.scoped(Scope(fields={"project_id": project})).create(spec)
                await database.update(SKILL_TASKS_TABLE, {"created_at": stamp}, filters={"task_id": task_id})
            else:
                await manager.submit(spec)
                manager._snapshots[task_id].accepted_at = stamp
        # Controlled terminal states exercise nonempty filters before pagination.
        for task_id, status in [("a", "succeeded"), ("b", "failed"), ("c", "cancelled"), ("z", "succeeded")]:
            if durable:
                await database.update(SKILL_TASKS_TABLE, {"status": TaskStatus(status)}, filters={"task_id": task_id})
            else:
                manager._snapshots[task_id].status = TaskStatus(status)
        single = await manager.list("p1", TaskListQuery(status=["succeeded"]))
        assert [item.task_id for item in single.items] == ["a"]
        combined = TaskListQuery(kind="skill.evolve", status=["failed", "cancelled"], limit=1)
        first_status = await manager.list("p1", combined, version_ids=["v1", "v2", "v3"])
        assert [item.task_id for item in first_status.items] == ["c"]
        next_status = await manager.list(
            "p1", combined.model_copy(update={"cursor": first_status.next_cursor}), version_ids=["v1", "v2", "v3"]
        )
        assert [item.task_id for item in next_status.items] == ["b"]
        assert next_status.next_cursor is None
        matched = await manager.list("p1", combined, version_ids=["v1"])
        assert [item.task_id for item in matched.items] == ["b"]
        query = TaskListQuery(kind="skill.evolve", limit=1)
        first = await manager.list("p1", query)
        assert [item.task_id for item in first.items] == ["c"]
        second = await manager.list("p1", query.model_copy(update={"cursor": first.next_cursor}))
        assert [item.task_id for item in second.items] == ["b"]
        third = await manager.list("p1", query.model_copy(update={"cursor": second.next_cursor}))
        assert [item.task_id for item in third.items] == ["a"]
        assert third.next_cursor is None
        filtered = await manager.list("p1", query, version_ids=["v1"])
        assert [item.task_id for item in filtered.items] == ["b"]
        assert "secret" not in filtered.model_dump_json()
        assert "payload" not in filtered.items[0].model_dump()
        assert (await manager.list("p1", query, version_ids=[])).items == []
        assert (await manager.list("p1", TaskListQuery(status=[]))).items == []
        assert (await manager.list("unknown", TaskListQuery())).items == []
        with pytest.raises(ValueError, match="cursor"):
            await manager.list("p2", query.model_copy(update={"cursor": first.next_cursor}))
        with pytest.raises(ValueError, match="cursor"):
            await manager.list("p1", TaskListQuery(cursor="not-a-cursor"))
        if durable:
            spec = database.tables.get(SKILL_TASKS_TABLE)
            clause = filter_clause(
                spec,
                [
                    Filter(field="project_id", value="p1"),
                    Filter(field="kind", value="skill.evolve"),
                    Filter(field="status", op="in", value=["queued"]),
                    Filter(
                        field="payload",
                        op="json_array_any",
                        json_path=("request", "skill_version_ids"),
                        value=["v1", "v2"],
                    ),
                ],
            )
            compiled = clause.compile(dialect=postgresql.dialect())
            sql = str(compiled)
            assert "status IN" in sql
            assert " AND (" in sql
            assert " OR " in sql
            assert ["v1"] in compiled.params.values()  # bound values, not SQL interpolation
            assert ["v2"] in compiled.params.values()
    finally:
        gate.set()
        await manager.close()
        if database is not None:
            await database.close()


async def test_http_task_list_family_and_validation(tmp_path):
    config = deployment_config(
        {
            "home": tmp_path / "home",
            "persistence": {
                "database": {"class_name": "sqlite", "config": {"url": f"sqlite:///{tmp_path / 'service.db'}"}}
            },
            "repository_pipeline": {"class_name": "repository"},
            "task_manager": {"mode": "local"},
        },
        "p1",
    )
    service = await create_service(config)

    async def offline_handler(spec):
        return {}

    await service.task_manager.close()
    service._task_manager = LocalTaskManager(offline_handler)
    try:
        registered = await service.register_skill(
            RegisterRequest(
                project_id="p1",
                skill=StructuredSkillInfo(
                    content="---\nname: task-list\ndescription: Test discovery\n---\nDo nothing."
                ),
            )
        )
        version = registered.skill_version_id
        family = registered.skill_id
        legacy_version = "11111111-2222-3333-4444-555555555555"
        with service._persistence.session(Scope(fields={"project_id": "p1"})) as session:
            await session.database.insert(
                LEGACY_SKILL_ID_MAP,
                [
                    LegacySkillIdMapping(
                        project_id="p1", kind="version", legacy_id=legacy_version, target_id=version
                    ).model_dump()
                ],
            )
        await service.task_manager.submit(
            TaskSpec(
                task_id="history",
                project_id="p1",
                kind="skill.evolve",
                payload={"request": {"skill_version_ids": [version]}},
            )
        )
        await service.task_manager.submit(
            TaskSpec(
                task_id="legacy-history",
                project_id="p1",
                kind="skill.evolve",
                payload={"request": {"skill_version_ids": [legacy_version]}},
            )
        )
        app = create_app(service)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            response = await client.post("/v1/skills/tasks/list", json={"skill_id": family})
            assert response.status_code == 200, response.text
            assert {item["task_id"] for item in response.json()["data"]["items"]} == {
                "history",
                "legacy-history",
            }
            response = await client.post("/v1/skills/tasks/list", json={"skill_version_id": version})
            assert response.status_code == 200
            assert {item["task_id"] for item in response.json()["data"]["items"]} == {
                "history",
                "legacy-history",
            }
            other = await service.register_skill(
                RegisterRequest(
                    project_id="p1",
                    skill=StructuredSkillInfo(
                        content="---\nname: other-task-list\ndescription: Other family\n---\nDo nothing."
                    ),
                )
            )
            mismatch = await client.post(
                "/v1/skills/tasks/list", json={"skill_id": other.skill_id, "skill_version_id": version}
            )
            assert mismatch.status_code == 404
            for body in [{"project_id": "p2"}, {"limit": 0}, {"limit": 101}, {"status": ["bad"]}, {"cursor": "bad"}]:
                response = await client.post("/v1/skills/tasks/list", json=body)
                assert response.status_code in {400, 422}, response.text
            response = await client.post("/v1/skills/tasks/list", json={"skill_id": "missing"})
            assert response.status_code == 404

        async def read_only_identity(token):
            return SkillHttpIdentity(project_id="p1", scopes=frozenset())

        denied_app = create_app(service, identity_from_bearer=read_only_identity)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=denied_app), base_url="http://localhost"
        ) as client:
            response = await client.post("/v1/skills/tasks/list", json={}, headers={"Authorization": "Bearer test"})
            assert response.status_code == 403
    finally:
        await service.close()


async def test_version_ids_enforces_project_scope(tmp_path):
    database = SQLiteDatabase(SQLiteConfig(url=f"sqlite:///{tmp_path / 'skills.db'}"))
    persistence = SkillPersistence(SkillPersistenceConfig(), database=database)
    await persistence.initialize_storage()
    try:
        snapshot = SkillSnapshot.from_content(
            SkillContent(content="Body.", name="shared-family", description="Project isolation", standard_format=False)
        ).model_dump()
        for project_id, version_id in [("p1", "skv-p1"), ("p2", "skv-p2")]:
            with persistence.session(Scope(fields={"project_id": project_id})) as session:
                await session.skills.add(
                    SkillVersionRecord(
                        project_id=project_id,
                        skill_id="sk-shared",
                        version_id=version_id,
                        **snapshot,
                    )
                )

        with persistence.maintenance() as session:
            with pytest.raises(RuntimeError, match="project scope"):
                await session.skills.version_ids("sk-shared")

        with persistence.session(Scope(fields={"project_id": "p1"})) as session:
            assert await session.skills.version_ids("sk-shared") == ["skv-p1"]
        with persistence.session(Scope(fields={"project_id": "p2"})) as session:
            assert await session.skills.version_ids("sk-shared") == ["skv-p2"]
    finally:
        await database.close()
