"""Run-scoped, version-pinned collaboration artifacts backed by execution events."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from crewforge.schemas import ExecutionEvent, TaskSpec
from crewforge.storage.database import Database

ArtifactStatus = Literal["valid", "partial", "invalid", "unproven", "verified"]


@dataclass(frozen=True)
class Artifact:
    artifact_id: str
    version: int
    author: str
    task_id: str
    sources: tuple[str, ...]
    dependencies: tuple[tuple[str, int], ...]
    status: ArtifactStatus
    defects: tuple[str, ...]
    requirements: tuple[str, ...]
    value: dict
    bindings: tuple[dict, ...] = ()
    run_id: str = ""
    kind: str = ""

    def reference(self) -> tuple[str, int]:
        return self.artifact_id, self.version


class ArtifactWorkspace:
    def __init__(self, run_id: str, database: Database):
        self.run_id = run_id
        self.db = database
        self._current: dict[str, Artifact] = {}

    def get(self, key: str) -> Artifact | None:
        artifact = self._current.get(key)
        if artifact and all(
            (dep := self._current.get(name)) and dep.version == version and self.get(name)
            for name, version in artifact.dependencies
        ):
            return artifact
        return None

    async def initialize(self, author: str, value: BaseModel,
                         sources: list[str], defects: list[str]) -> Artifact:
        from crewforge.schemas import TaskStatus

        # Recruitment already completed before the scheduler starts.
        task = TaskSpec(
            task_id=f"{self.run_id}:recruitment", run_id=self.run_id, title="Lead recruitment",
            description="Extracted source bounds and assigned typed model work.",
            assigned_agent_id=author, status=TaskStatus.COMPLETED,
        )
        return await self.publish(
            "foundation", task, value, status="partial" if defects else "valid",
            sources=sources, dependencies=[], requirements=[], defects=defects,
        )

    async def publish(
        self, key: str, task: TaskSpec, value: BaseModel,
        *, status: ArtifactStatus, sources: list[str], dependencies: list[Artifact],
        requirements: list[str], defects: list[str], bindings: list[dict] | None = None,
    ) -> Artifact:
        artifact_id = f"{self.run_id}:{key}"
        if task.run_id != self.run_id or any(
            d.artifact_id == artifact_id or self.get(d.artifact_id) != d for d in dependencies
        ):
            raise ValueError("Artifact owner or dependency is outside the current workspace.")
        current = self._current.get(key)
        if current and current.task_id != task.task_id:
            raise ValueError("Only the owning task may revise an artifact.")
        version = current.version + 1 if current else 1
        artifact = Artifact(
            artifact_id, version, task.assigned_agent_id, task.task_id, tuple(sources),
            tuple(d.reference() for d in dependencies), status, tuple(defects),
            tuple(requirements), value.model_dump(mode="json"), tuple(bindings or ()),
            self.run_id, key,
        )
        await self.db.append_artifact(ExecutionEvent(
            run_id=self.run_id, event_type="artifact_revised" if current else "artifact_published",
            actor=task.assigned_agent_id, message=f"{key} v{version} recorded ({status}).",
            payload={
                "run_id": self.run_id, "kind": key,
                "task_id": task.task_id, "artifact_id": artifact_id, "version": version,
                "author": artifact.author, "sources": artifact.sources,
                "dependencies": artifact.dependencies, "status": status, "defects": defects,
                "requirement_refs": requirements, "value": artifact.value,
                "parameter_bindings": artifact.bindings,
            },
        ))
        self._current[key] = self._current[artifact_id] = artifact
        return artifact
