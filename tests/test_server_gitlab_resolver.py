import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest
import responses
from gitlab import Gitlab

from logdetective.database.models import Forge, GitlabMergeRequestJobs
from logdetective.gitlab import resolve_prior_log_detective_threads
from logdetective.models import JobHook
from tests.test_helpers import mock_config


@pytest.fixture
def gitlab_resolution_api():
    # Exercise the standalone handler before success webhook admission is enabled.
    job_hook = JobHook.model_construct(
        object_kind="build", build_id=101, pipeline_id=202,
        build_name="build_rpm", build_status="success", project_id=42,
    )
    project_url = "https://gitlab.com/api/v4/projects/42"
    with responses.RequestsMock() as api:
        api.get(project_url, json={"id": 42, "name": "a project", "web_url": project_url})
        api.get(f"{project_url}/jobs/101", json={
            "id": 101,
            "created_at": "2026-11-01T12:00:00Z", "web_url": f"{project_url}/jobs/101",
        })
        api.get(f"{project_url}/pipelines/202", json={
            "id": 202, "source": "merge_request_event", "ref": "refs/merge-requests/99/head",
        })
        api.get(f"{project_url}/merge_requests/99", json={"iid": 99})
        yield api, f"{project_url}/merge_requests/99", job_hook


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_on_update", [False, True])
async def test_resolve_gitlab_threads_skips_missing_discussion(
    gitlab_resolution_api, mock_config, caplog, missing_on_update,
):
    api, mr_url, job_hook = gitlab_resolution_api
    discussion_url = f"{mr_url}/discussions"
    open_note = {"resolvable": True, "resolved": False}
    missing_url = f"{discussion_url}/missing"
    if missing_on_update:
        api.get(missing_url, json={"id": "missing", "notes": [open_note]})
        api.put(missing_url, status=404)
    else:
        api.get(missing_url, status=404)
    api.get(f"{discussion_url}/resolved", json={
        "id": "resolved", "notes": [{"resolvable": True, "resolved": True}],
    })
    api.get(f"{discussion_url}/unresolvable", json={
        "id": "unresolvable", "notes": [{"resolvable": False, "resolved": False}],
    })
    api.get(f"{discussion_url}/open", json={"id": "open", "notes": [open_note]})
    api.put(f"{discussion_url}/open", json={"id": "open"}, match=[
        responses.matchers.json_params_matcher({"resolved": True}),
    ])

    with patch.object(
        GitlabMergeRequestJobs, "get_discussions_for_mr", new_callable=AsyncMock,
        return_value=["missing", "resolved", "unresolvable", "open"],
    ) as lookup, caplog.at_level("INFO", logger="logdetective"):
        await resolve_prior_log_detective_threads(
            Gitlab(url="https://gitlab.com"), Forge.gitlab_com, job_hook,
            asyncio.get_running_loop().time() + 10,
        )

    lookup.assert_awaited_once_with(
        Forge.gitlab_com, 42, 99, datetime(2026, 11, 1, 12, tzinfo=timezone.utc)
    )
    assert "GitLab discussion missing not found in project a project MR !99. Skipping." in (
        caplog.messages
    )
    assert [
        message for message in caplog.messages if message.startswith("Resolved GitLab discussion ")
    ] == ["Resolved GitLab discussion open after job 101"]
