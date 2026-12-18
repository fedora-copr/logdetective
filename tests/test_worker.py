"""Worker process startup behavior."""

from importlib.util import find_spec, module_from_spec
from unittest.mock import patch

import pytest
import responses

from logdetective import config, constants, utils, worker
from logdetective.models import GitLabInstanceConfig


def test_config_import_does_not_require_prompts(monkeypatch, tmp_path):
    """Execute config in a fresh module without changing the shared config."""
    monkeypatch.setattr(constants, "PROMPT_PATH", str(tmp_path))
    spec = find_spec(config.__name__)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module_from_spec(spec))


def test_maintenance_worker_starts_without_prompts():
    """Starting the maintenance queue does not load prompts."""
    config.get_prompt_manager.cache_clear()
    with (
        patch.object(worker.app, "run_worker"),
        patch.object(
            config, "PromptManager", side_effect=AssertionError("Worker startup loaded prompts")
        ) as prompt_manager,
    ):
        worker.main("maintenance")
    prompt_manager.assert_not_called()


@pytest.mark.parametrize("dsn", [None, "https://public@example.com/1"])
@pytest.mark.parametrize("queue", ["analysis", "maintenance", "gitlab-resolution"])
def test_worker_initializes_sentry_before_running_jobs(monkeypatch, dsn, queue):
    """Each worker consumes only its queue and initializes shared Sentry."""
    monkeypatch.setattr(config.SERVER_CONFIG.general, "sentry_dsn", dsn)
    monkeypatch.setattr(config.SERVER_CONFIG.task_queue, "concurrency", 3)

    with (
        patch.object(utils.sentry_sdk, "init") as sentry_init,
        patch.object(worker, "check_gitlab_connections") as check_gitlab,
        patch.object(worker.app, "run_worker") as run_worker,
    ):
        worker.main(queue)

    if dsn is None:
        sentry_init.assert_not_called()
    else:
        sentry_init.assert_called_once_with(dsn=dsn, traces_sample_rate=1.0)
    assert check_gitlab.call_count == (1 if queue == "gitlab-resolution" else 0)
    run_worker.assert_called_once_with(
        queues=[queue],
        concurrency=3 if queue == "analysis" else 1,
        shutdown_graceful_timeout=(
            config.SERVER_CONFIG.task_queue.shutdown_graceful_timeout
        ),
        stalled_worker_timeout=config.SERVER_CONFIG.task_queue.stalled_worker_timeout,
    )


@pytest.mark.parametrize("with_instance", [False, True])
def test_resolver_requires_gitlab_credentials(monkeypatch, with_instance):
    """Missing configuration or a missing token prevents queue startup."""
    instance = GitLabInstanceConfig(name="GitLab")
    instances = {instance.url: instance} if with_instance else {}
    monkeypatch.setattr(config.SERVER_CONFIG.gitlab, "instances", instances)

    with responses.RequestsMock() as api, patch.object(worker.app, "run_worker") as run_worker:
        if with_instance:
            api.get(f"{instance.url}/api/v4/user", status=401, json={"message": "401 Unauthorized"})

        with pytest.raises(SystemExit) as error:
            worker.main("gitlab-resolution")

        assert len(api.calls) == int(with_instance)

    assert error.value.code == 1
    run_worker.assert_not_called()


@pytest.mark.parametrize("statuses", [(200, 200), (200, 401), (200, 429), (401, 200), (401, 429)])
def test_resolver_checks_every_gitlab_instance_before_running(monkeypatch, statuses):
    """Probe each GitLab API with its token and start if any probe succeeds."""
    instances = {
        url: GitLabInstanceConfig(name=name, url=url, api_token=token)
        for name, url, token in (
            ("First", "https://first.example.invalid", "first-token"),
            ("Second", "https://second.example.invalid", "second-token"),
        )
    }
    monkeypatch.setattr(config.SERVER_CONFIG.gitlab, "instances", instances)

    with responses.RequestsMock() as api:
        for instance, status in zip(instances.values(), statuses, strict=True):
            api.get(
                f"{instance.url}/api/v4/user", status=status, json={"id": 1},
                match=[responses.matchers.header_matcher({"PRIVATE-TOKEN": instance.api_token})],
                headers={"Retry-After": "0"},
            )
        with patch.object(worker.app, "run_worker") as run_worker:
            if 200 in statuses:
                worker.main("gitlab-resolution")
                run_worker.assert_called_once()
            else:
                with pytest.raises(SystemExit) as error:
                    worker.main("gitlab-resolution")
                assert error.value.code == 1
                run_worker.assert_not_called()

        assert len(api.calls) == 2
