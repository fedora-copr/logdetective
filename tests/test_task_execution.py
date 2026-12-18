"""Tests for direct task execution and cooperative cancellation."""

import asyncio
import threading
import time
from contextlib import AsyncExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from beeai_framework.context import RunContext
from beeai_framework.emitter import Emitter

from logdetective import task_execution
from logdetective.agents.common import analysis_attempt, run_agent
from logdetective.database.models import Forge
from logdetective.database.models.tasks import TaskAnalysis, TaskType
from logdetective.models import APIResponse, GitLabInstanceConfig, JobHook, KojiTaskMetadata
from logdetective.task_execution import TaskOutcome, run_task
from logdetective.utils import SSRFProtectedConnector, run_blocking


@pytest.mark.asyncio
async def test_execute_generic_uses_configured_log_source_timeout(monkeypatch):
    """Remote log downloads use the configured request timeout."""
    captured_timeout = None
    response = APIResponse(explanation="done")

    class ClientSession:
        """Capture aiohttp configuration without opening a network session."""

        def __init__(self, *, connector, timeout):
            del connector
            nonlocal captured_timeout
            captured_timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    monkeypatch.setattr(task_execution.aiohttp, "ClientSession", ClientSession)
    monkeypatch.setattr(
        task_execution, "get_artifacts_from_payload", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        task_execution, "analyze_artifacts", AsyncMock(return_value=response)
    )
    monkeypatch.setattr(task_execution, "get_chat_model", lambda _config: object())
    monkeypatch.setattr(
        task_execution.SERVER_CONFIG.general, "log_source_request_timeout", 12.5
    )

    async with AsyncExitStack() as stack:
        outcome = await task_execution._execute_generic(
            {"files": [{"name": "build.log", "content": "failed"}]},
            request_size=128, deadline=asyncio.get_running_loop().time() + 1200, stack=stack,
        )

    assert captured_timeout is not None
    assert captured_timeout.total == 12.5
    assert captured_timeout.connect == 3.07
    assert outcome.response == response


@pytest.mark.asyncio
@pytest.mark.parametrize("protection_enabled", [True, False])
async def test_execute_generic_ssrf_connector_configuration(monkeypatch, protection_enabled):
    """Generic downloads use the configured resolver, unless opted out."""
    captured_connector = None

    class ClientSession:
        """Capture the worker's connector without making a request."""

        def __init__(self, *, connector, timeout):
            del timeout
            nonlocal captured_connector
            captured_connector = connector

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    monkeypatch.setattr(task_execution.aiohttp, "ClientSession", ClientSession)
    monkeypatch.setattr(
        task_execution, "get_artifacts_from_payload", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        task_execution, "analyze_artifacts", AsyncMock(return_value=APIResponse(explanation="done"))
    )
    monkeypatch.setattr(task_execution, "get_chat_model", lambda _config: object())
    monkeypatch.setattr(
        task_execution.SERVER_CONFIG.general,
        "block_localhost_urls",
        protection_enabled,
    )
    monkeypatch.setattr(
        task_execution.SERVER_CONFIG.general.ssrf_protection,
        "allowed_hostnames",
        ["trusted.example"],
    )
    monkeypatch.setattr(
        task_execution.SERVER_CONFIG.general.ssrf_protection,
        "blocked_cluster_cidrs",
        [],
    )

    async with AsyncExitStack() as stack:
        await task_execution._execute_generic(
            {"files": [{"name": "build.log", "content": "failed"}]},
            request_size=128, deadline=asyncio.get_running_loop().time() + 1200, stack=stack,
        )

    if protection_enabled:
        assert isinstance(captured_connector, SSRFProtectedConnector)
        assert captured_connector._ssrf_resolver._blocked_cluster_cidrs == ()  # pylint: disable=protected-access
        assert captured_connector._ssrf_resolver._allowed_hostnames == {"trusted.example"}  # pylint: disable=protected-access
    else:
        assert isinstance(captured_connector, task_execution.aiohttp.TCPConnector)
        assert not isinstance(captured_connector, SSRFProtectedConnector)
    await captured_connector.close()


@pytest.mark.asyncio
async def test_run_blocking_waits_for_active_thread_on_cancellation():
    """Cancellation remains pending until already-running blocking work finishes."""
    started = threading.Event()
    release = threading.Event()

    def work() -> str:
        started.set()
        assert release.wait(timeout=2)
        return "finished"

    operation = asyncio.create_task(run_blocking(work))
    while not started.is_set():
        await asyncio.sleep(0.01)

    operation.cancel()
    await asyncio.sleep(0.01)
    assert not operation.done()
    operation.cancel()
    await asyncio.sleep(0.01)
    assert not operation.done()

    release.set()
    with pytest.raises(asyncio.CancelledError):
        await operation


@pytest.mark.asyncio
async def test_run_blocking_preserves_asyncio_timeout():
    """A timeout is raised only after its active blocking call has returned."""
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.01):
            await run_blocking(time.sleep, 0.05)
    assert time.monotonic() - started >= 0.05


def _task(task_type: TaskType = TaskType.GENERIC):
    return SimpleNamespace(
        task_type=task_type,
        input_payload={"files": [{"name": "build.log", "content": "failed"}]},
        request_size=128,
        response_metrics_id=None,
        generation=3,
    )


@pytest.mark.parametrize("task_type", [TaskType.GENERIC, TaskType.TFT_SUITE])
@pytest.mark.asyncio
async def test_run_task_publishes_direct_result(monkeypatch, task_type):
    """A direct result is published through the application generation fence."""
    task_id = uuid4()
    response = APIResponse(explanation="done")
    monkeypatch.setattr(TaskAnalysis, "mark_started", AsyncMock(return_value=_task(task_type)))
    metadata = KojiTaskMetadata(task_id=123, log_file_name="build.log")
    execute = AsyncMock(return_value=TaskOutcome(response=response, metadata=metadata))
    monkeypatch.setattr(task_execution, "execute_task", execute)
    publish = AsyncMock(return_value=True)
    monkeypatch.setattr(TaskAnalysis, "publish_result", publish)

    await run_task(str(task_id), 42)

    execute.assert_awaited_once()
    publish.assert_awaited_once_with(
        task_id=task_id,
        job_id=42,
        generation=3,
        response=response,
        task_metadata=metadata,
        retention_days=task_execution.SERVER_CONFIG.task_queue.retention_days,
    )


@pytest.mark.asyncio
async def test_run_task_completes_gitlab_without_result(monkeypatch):
    """An intentionally ignored GitLab webhook is still completed durably."""
    monkeypatch.setattr(
        TaskAnalysis, "mark_started", AsyncMock(return_value=_task(TaskType.GITLAB))
    )
    monkeypatch.setattr(
        task_execution,
        "execute_task",
        AsyncMock(return_value=TaskOutcome(response=None, metadata=None)),
    )
    complete = AsyncMock(return_value=True)
    monkeypatch.setattr(TaskAnalysis, "complete_without_result", complete)

    await run_task(str(uuid4()), 43)

    complete.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_task_dispatches_gitlab_resolver_and_closes_client(monkeypatch):
    """Resolution uses the shared lifecycle and closes GitLab before completion."""
    task_id = uuid4()
    forge = Forge.gitlab_com
    job_hook = JobHook(
        object_kind="build", build_id=101, pipeline_id=202, build_name="build_rpm",
        build_status="success", project_id=42,
    )
    task = _task(TaskType.RESOLVE_GITLAB_THREADS)
    task.input_payload = {"forge": forge.value, "job_hook": job_hook.model_dump(mode="json")}
    monkeypatch.setattr(TaskAnalysis, "mark_started", AsyncMock(return_value=task))
    monkeypatch.setitem(
        task_execution.SERVER_CONFIG.gitlab.instances,
        forge.value,
        GitLabInstanceConfig(name="gitlab.com"),
    )
    connection = Mock()
    monkeypatch.setattr(task_execution, "Gitlab", Mock(return_value=connection))
    resolve_threads = AsyncMock()
    monkeypatch.setattr(task_execution, "resolve_prior_log_detective_threads", resolve_threads)
    get_chat_model = Mock()
    monkeypatch.setattr(task_execution, "get_chat_model", get_chat_model)
    artifact_session = Mock()
    monkeypatch.setattr(task_execution.aiohttp, "ClientSession", artifact_session)

    async def complete(**_kwargs):
        connection.session.close.assert_called_once_with()
        return True

    complete_task = AsyncMock(side_effect=complete)
    monkeypatch.setattr(TaskAnalysis, "complete_without_result", complete_task)

    await run_task(str(task_id), 43)

    resolve_threads.assert_awaited_once()
    actual_connection, actual_forge, actual_hook, timeout = resolve_threads.await_args.args
    assert (actual_connection, actual_forge, actual_hook) == (connection, forge, job_hook)
    assert isinstance(timeout, asyncio.Timeout)
    get_chat_model.assert_not_called()
    artifact_session.assert_not_called()
    complete_task.assert_awaited_once_with(
        task_id=task_id, job_id=43, generation=task.generation,
        retention_days=task_execution.SERVER_CONFIG.task_queue.retention_days,
    )


@pytest.mark.asyncio
async def test_run_task_acknowledges_cancellation(monkeypatch):
    """A cancelled Procrastinate coroutine acknowledges cancellation in the model."""
    task_id = uuid4()
    entered = asyncio.Event()

    async def execute(*_args):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(TaskAnalysis, "mark_started", AsyncMock(return_value=_task()))
    monkeypatch.setattr(task_execution, "execute_task", execute)
    confirm = AsyncMock(return_value=True)
    monkeypatch.setattr(TaskAnalysis, "confirm_cancelled", confirm)

    operation = asyncio.create_task(run_task(str(task_id), 44))
    await entered.wait()
    operation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await operation

    confirm.assert_awaited_once_with(
        task_id,
        44,
        task_execution.SERVER_CONFIG.task_queue.retention_days,
    )


@pytest.mark.asyncio
async def test_run_task_publishes_safe_error(monkeypatch):
    """Execution failures are logged durably with a stable public message."""
    task_id = uuid4()
    monkeypatch.setattr(TaskAnalysis, "mark_started", AsyncMock(return_value=_task()))
    monkeypatch.setattr(
        task_execution,
        "execute_task",
        AsyncMock(side_effect=ValueError("private detail")),
    )
    publish = AsyncMock(return_value=True)
    monkeypatch.setattr(TaskAnalysis, "publish_error", publish)

    with pytest.raises(RuntimeError, match="analysis_error"):
        await run_task(str(task_id), 45)

    publish.assert_awaited_once_with(
        task_id=task_id,
        job_id=45,
        generation=3,
        code="analysis_error",
        message="Analysis could not be completed",
        retention_days=task_execution.SERVER_CONFIG.task_queue.retention_days,
    )


@pytest.mark.parametrize("task_type", [TaskType.GENERIC, TaskType.TFT_SUITE])
@pytest.mark.parametrize("trigger", ["agent_timeout", "cancel"])
@pytest.mark.asyncio
async def test_nested_beeai_cleanup_precedes_terminal_publication(monkeypatch, trigger, task_type):
    """Real nested BeeAI runners cannot outlive a terminal timeout/cancellation."""
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def work():
        started.set()
        try:
            assert release.wait(timeout=3)
        finally:
            finished.set()

    class Agent:  # pylint: disable=too-few-public-methods
        """Exercise the same RunContext nesting used by agent-directed tools."""
        emitter = Emitter.root().child(namespace=["cleanup_test"])

        def run(self, _prompt, *, signal, **_kwargs):
            async def tool(_context):
                await run_blocking(work)
                return SimpleNamespace(output_structured={"explanation": {"text": "done"}})

            async def agent(_context):
                return await RunContext.enter(self, tool)

            return RunContext.enter(self, agent, signal=signal)

    task = _task(task_type)
    monkeypatch.setattr(task_execution.SERVER_CONFIG.general, "analysis_timeout",
                        0.08 if trigger == "agent_timeout" else 10)
    monkeypatch.setattr(TaskAnalysis, "mark_started", AsyncMock(return_value=task))

    async def execute(*_args):
        async with analysis_attempt(_args[4].when()) as attempt:
            await run_agent(Agent(), "analyze", attempt=attempt)
        return TaskOutcome(response=APIResponse(explanation="done"), metadata=None)

    monkeypatch.setattr(task_execution, "execute_task", execute)
    error = AsyncMock(return_value=True)
    cancelled = AsyncMock(return_value=True)
    result = AsyncMock(return_value=True)
    monkeypatch.setattr(TaskAnalysis, "publish_error", error)
    monkeypatch.setattr(TaskAnalysis, "confirm_cancelled", cancelled)
    monkeypatch.setattr(TaskAnalysis, "publish_result", result)
    operation = asyncio.create_task(run_task(str(uuid4()), 42))
    try:
        async with asyncio.timeout(2):
            while not started.is_set():
                await asyncio.sleep(0.001)
        if trigger == "cancel":
            operation.cancel()
            await asyncio.sleep(0.01)
            operation.cancel()
        await asyncio.sleep(0.12)
        assert not operation.done()
        error.assert_not_awaited()
        cancelled.assert_not_awaited()
        result.assert_not_awaited()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError if trigger == "cancel" else RuntimeError):
            await operation
    assert finished.is_set()
    if trigger == "cancel":
        cancelled.assert_awaited_once()
        error.assert_not_awaited()
    else:
        error.assert_awaited_once()
        assert error.await_args.kwargs["code"] == "timeout"
        cancelled.assert_not_awaited()
    result.assert_not_awaited()
