"""Persistent work queue backed by SQLAlchemy.

Defaults to SQLite but any SQLAlchemy-supported backend (PostgreSQL, …)
works by changing the connection URL.

Tasks have priority and optional dependencies.  A task is eligible for
popping only when all its dependencies are in *completed* status.

The queue is the cross-process coordination mechanism — agents pop tasks,
do work, then push results.  Each row links to text files on disk (spec,
context, result) so everything stays git-trackable.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    case,
    create_engine,
    desc,
    JSON,
    or_,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Session,
    sessionmaker,
)


class TaskStatus:
    PENDING = "pending"
    CURATING = "curating"
    READY = "ready"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    REVIEW = "review"


def _now():
    return datetime.now(timezone.utc)


def _task_id():
    return uuid.uuid4().hex[:12]


# ---------------------------------------------------------------------------
# ORM model
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


class Task(Base):
    __tablename__ = "tasks"

    id          = Column(String, primary_key=True, default=_task_id)
    kind        = Column(String, default="llm_complete", index=True)
    gpu         = Column(Integer, default=0)
    title       = Column(String, nullable=False)
    description = Column(Text, default="")
    status      = Column(String, default=TaskStatus.PENDING, index=True)
    priority    = Column(Integer, default=0)
    spec        = Column(Text, default="")
    spec_path   = Column(String, default="")    #
    context_path = Column(String, default="")   #
    result_path = Column(String, default="")
    worktree    = Column(String, default="")
    retries     = Column(Integer, default=0)
    max_retries = Column(Integer, default=3)
    created_at  = Column(DateTime(timezone=True), default=_now)
    updated_at  = Column(DateTime(timezone=True), default=_now, onupdate=_now)
    started_at  = Column(DateTime(timezone=True), nullable=True, default=None)
    assigned_to = Column(String, default="")
    depends_on  = Column(String, default="")
    error_log   = Column(Text, default="")
    project     = Column(String, default="", index=True)
    agent       = Column(String, default="")
    parent_task = Column(String, ForeignKey("tasks.id"), nullable=True, default=None)
    root_task   = Column(String, ForeignKey("tasks.id"), nullable=True, default=None, index=True)
    enable_thinking = Column(Boolean, nullable=True, default=None)
    conversation = Column(String, default="", index=True) # FIXME I don't like this
    ext = Column(JSON)


class TaskNote(Base):
    """One entry of a task's history: a comment, a transition, a run result,
    a review.  Written by people and agents alike (``author``)."""
    __tablename__ = "task_notes"

    id         = Column(Integer, primary_key=True, autoincrement=True)
    task_id    = Column(String, ForeignKey("tasks.id"), index=True, nullable=False)
    author     = Column(String, default="")
    role       = Column(String, default="")
    kind       = Column(String, default="comment")   # comment | transition | run | review | plan
    body       = Column(Text, default="")
    data       = Column(JSON, nullable=True, default=None)
    created_at = Column(DateTime(timezone=True), default=_now)

# ---------------------------------------------------------------------------
# Queue
# ---------------------------------------------------------------------------

class WorkQueue:
    """Work queue with priority and dependency support.

    Parameters
    ----------
    url : str
        SQLAlchemy connection URL.  Defaults to a local SQLite file.
    """

    def __init__(self, url: str = "sqlite:///work.db"):
        self.engine = create_engine(url)
        Base.metadata.create_all(self.engine)
        self._migrate(self.engine)
        self._Session = sessionmaker(bind=self.engine)

    @staticmethod
    def _migrate(engine):
        """Add columns that may be missing in older databases."""
        from sqlalchemy import inspect as sa_inspect, text
        inspector = sa_inspect(engine)
        cols = {c["name"] for c in inspector.get_columns("tasks")}
        with engine.begin() as conn:
            if "agent" not in cols:
                conn.execute(text(
                    "ALTER TABLE tasks ADD COLUMN agent VARCHAR DEFAULT ''"
                ))
            if "started_at" not in cols:
                conn.execute(text(
                    "ALTER TABLE tasks ADD COLUMN started_at DATETIME DEFAULT NULL"
                ))
            if "enable_thinking" not in cols:
                conn.execute(text(
                    "ALTER TABLE tasks ADD COLUMN enable_thinking BOOLEAN DEFAULT NULL"
                ))
            if "conversation" not in cols:
                conn.execute(text(
                    "ALTER TABLE tasks ADD COLUMN conversation VARCHAR DEFAULT ''"
                ))
            if "ext" not in cols:
                conn.execute(text(
                    "ALTER TABLE tasks ADD COLUMN ext JSON DEFAULT NULL"
                ))
            if "worktree" not in cols:
                conn.execute(text(
                    "ALTER TABLE tasks ADD COLUMN worktree VARCHAR DEFAULT ''"
                ))

    def session(self) -> Session:
        return self._Session()

    # ------------------------------------------------------------------
    # Push / pop
    # ------------------------------------------------------------------

    def push(self, title: str, description: str = "",
             priority: int = 0, depends_on: list[str] | None = None,
             max_retries: int = 3, spec: str = "", spec_path: str = "",
             kind: str = "llm_complete", gpu: int = 0,
             project: str = "", agent: str = "",
             parent_task: str = "",
             root_task: str = "",
             enable_thinking: bool | None = None,
             conversation: str = "") -> Task:
        """Insert a new task and return it."""
        deps = ",".join(depends_on) if depends_on else ""
        task = Task(
            kind=kind,
            gpu=gpu,
            title=title,
            description=description,
            priority=priority,
            depends_on=deps,
            max_retries=max_retries,
            spec=spec,
            spec_path=spec_path,
            project=project,
            agent=agent,
            parent_task=parent_task or None,
            root_task=root_task or None,
            enable_thinking=enable_thinking,
            conversation=conversation,
        )
        with self.session() as s:
            s.add(task)
            s.commit()
            s.refresh(task)
        return task

    def pop(self, status: str = TaskStatus.PENDING) -> Task | None:
        """Atomically grab the next eligible task and mark it IN_PROGRESS.

        Ordering: sub-tasks (``root_task IS NOT NULL``) come first, then
        root tasks, each group sorted by priority descending then
        ``created_at`` ascending.  The status update happens in the same
        transaction to avoid race conditions with concurrent pollers.
        """
        is_sub = case(
            (Task.root_task.isnot(None), 0),
            else_=1,
        )
        with self.session() as s:
            candidates = (
                s.query(Task)
                .filter(Task.status == status)
                .order_by(is_sub, desc(Task.priority), Task.created_at)
                .all()
            )
            for task in candidates:
                if self._deps_resolved(s, task):
                    task.status = TaskStatus.IN_PROGRESS
                    if task.started_at is None:
                        task.started_at = _now()
                    s.commit()
                    s.expunge(task)
                    return task
        return None

    # ------------------------------------------------------------------
    # Update / query
    # ------------------------------------------------------------------

    def update(self, task_id: str, **fields):
        """Update arbitrary fields on a task."""
        with self.session() as s:
            task = s.get(Task, task_id)
            if task is None:
                return
            if fields.get("status") == TaskStatus.IN_PROGRESS and task.started_at is None:
                task.started_at = _now()
            for key, value in fields.items():
                setattr(task, key, value)
            s.commit()

    def get(self, task_id: str) -> Task | None:
        with self.session() as s:
            task = s.get(Task, task_id)
            if task:
                s.expunge(task)
            return task

    def list(self, status: str | None = None,
             project: str | None = None,
             root_only: bool = False) -> list[Task]:
        with self.session() as s:
            q = s.query(Task).order_by(desc(Task.priority), Task.created_at)
            if status is not None:
                q = q.filter(Task.status == status)
            if project is not None:
                q = q.filter(Task.project == project)
            if root_only:
                q = q.filter(Task.parent_task.is_(None))
            tasks = q.all()
            for t in tasks:
                s.expunge(t)
            return tasks

    def list_tree(self, root_id: str) -> list[Task]:
        """Return the root task and all its descendants in one query."""
        with self.session() as s:
            tasks = (
                s.query(Task)
                .filter(or_(Task.id == root_id, Task.root_task == root_id))
                .order_by(Task.created_at)
                .all()
            )
            for t in tasks:
                s.expunge(t)
            return tasks

    def resolve_root(self, parent_id: str) -> str:
        """Given a parent task id, return the root_task id for a new child."""
        parent = self.get(parent_id)
        if parent is None:
            return ""
        return parent.root_task or parent.id

    def merge_ext(self, task_id: str, **values) -> dict | None:
        """Merge *values* into the task's ``ext`` JSON (``None`` deletes a key).
        Returns the new ``ext``."""
        with self.session() as s:
            task = s.get(Task, task_id)
            if task is None:
                return None
            ext = dict(task.ext or {})
            for k, v in values.items():
                if v is None:
                    ext.pop(k, None)
                else:
                    ext[k] = v
            task.ext = ext
            s.commit()
            return ext

    def claim(self, project: str, states: list[str], *, assignee: str,
              working_state: str, ext: dict | None = None,
              task_id: str = "") -> Task | None:
        """Atomically take the next task of *project* in one of *states*
        (dependencies resolved, highest priority, oldest first), set it to
        *working_state*, assign it and merge *ext* (plus ``claimed_from``,
        the state it was taken from).  *task_id* restricts the claim to that
        task.  ``None`` when nothing is eligible."""
        if not states:
            return None
        with self.session() as s:
            q = s.query(Task).filter(Task.project == project, Task.status.in_(states))
            if task_id:
                q = q.filter(Task.id == task_id)
            candidates = q.order_by(desc(Task.priority), Task.created_at).all()
            # states listed first win (e.g. reworks before new work); stable
            # sort: priority then age inside a state
            candidates.sort(key=lambda t: states.index(t.status))
            for task in candidates:
                if not self._deps_resolved(s, task):
                    continue
                # conditional update: another claimer may have won the row
                values = {"status": working_state, "assigned_to": assignee,
                          "updated_at": _now()}
                if task.started_at is None:
                    values["started_at"] = _now()
                n = (s.query(Task)
                     .filter(Task.id == task.id, Task.status == task.status)
                     .update(values, synchronize_session=False))
                if n != 1:
                    s.rollback()
                    continue
                task.ext = {**(task.ext or {}), **(ext or {}),
                            "claimed_from": task.status}
                s.commit()
                s.refresh(task)
                s.expunge(task)
                return task
        return None

    # ------------------------------------------------------------------
    # Notes (task history)
    # ------------------------------------------------------------------

    def add_note(self, task_id: str, body: str, *, author: str = "",
                 role: str = "", kind: str = "comment",
                 data: dict | None = None) -> TaskNote:
        note = TaskNote(task_id=task_id, body=body, author=author, role=role,
                        kind=kind, data=data)
        with self.session() as s:
            s.add(note)
            s.commit()
            s.refresh(note)
            s.expunge(note)
        return note

    def count(self, project: str, states: list[str]) -> int:
        """Tasks of *project* in one of *states*."""
        if not states:
            return 0
        with self.session() as s:
            return (s.query(Task)
                    .filter(Task.project == project, Task.status.in_(states)).count())

    def notes(self, task_id: str, kind: str | None = None) -> list[TaskNote]:
        with self.session() as s:
            q = s.query(TaskNote).filter(TaskNote.task_id == task_id)
            if kind:
                q = q.filter(TaskNote.kind == kind)
            rows = q.order_by(TaskNote.id).all()
            for r in rows:
                s.expunge(r)
            return rows

    # ------------------------------------------------------------------
    # Dependency resolution
    # ------------------------------------------------------------------

    def _deps_resolved(self, session: Session, task: Task) -> bool:
        if not task.depends_on:
            return True

        dep_ids = [d.strip() for d in task.depends_on.split(",") if d.strip()]
        for dep_id in dep_ids:
            dep = session.get(Task, dep_id)
            if dep is None:
                return False
            ext = dep.ext or {}
            # a ticket: merged, or finished with nothing to merge (tracker sets ``resolved``)
            if dep.status != TaskStatus.COMPLETED and not (
                    ext.get("pr_state") == "MERGED" or ext.get("resolved")):
                return False
        return True
