import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest
import responses
from gitlab import Gitlab
from gitlab.exceptions import GitlabUpdateError

from logdetective.database.models import (
    AnalyzeRequestMetrics,
    Comments,
    Forge,
    GitlabMergeRequestJobs,
)
from logdetective.gitlab import comment_on_mr, resolve_prior_log_detective_threads
from logdetective.models import APIResponse, JobHook
from tests.test_helpers import DatabaseFactory, mock_config


@pytest.fixture
def gitlab_resolution_api():
    job_hook = JobHook(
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
@pytest.mark.parametrize(
    "discussion_state", ["open", "recorded_after_cutoff", "already_resolved"]
)
async def test_resolve_recorded_gitlab_discussion(
    gitlab_resolution_api, mock_config, discussion_state,
):
    """Only eligible, unresolved discussions selected from PostgreSQL are updated."""
    api, mr_url, job_hook = gitlab_resolution_api
    discussion_url = f"{mr_url}/discussions/recorded"
    late = discussion_state == "recorded_after_cutoff"
    resolved = discussion_state == "already_resolved"
    if not late:
        api.get(discussion_url, json={
            "id": "recorded", "notes": [{"resolvable": True, "resolved": resolved}],
        })
    if discussion_state == "open":
        api.put(discussion_url, json={"id": "recorded"}, match=[
            responses.matchers.json_params_matcher({"resolved": True}),
        ])

    async with DatabaseFactory().make_new_db() as session_factory:
        async with session_factory.begin() as session:
            session.add(Comments(
                forge=Forge.gitlab_com,
                comment_id="recorded",
                created_at=datetime(2026, 11, 1, 13 if late else 11, tzinfo=timezone.utc),
                merge_request_job=GitlabMergeRequestJobs(
                    forge=Forge.gitlab_com, project_id=42, mr_iid=99, job_id=100,
                ),
            ))
        async with asyncio.timeout(10) as timeout:
            await resolve_prior_log_detective_threads(
                Gitlab(url="https://gitlab.com"), Forge.gitlab_com, job_hook, timeout,
            )

    discussion_calls = [
        (call.request.method, call.request.url)
        for call in api.calls if call.request.url.startswith(f"{mr_url}/discussions")
    ]
    expected_calls = {
        "open": [("GET", discussion_url), ("PUT", discussion_url)],
        "recorded_after_cutoff": [],
        "already_resolved": [("GET", discussion_url)],
    }
    assert discussion_calls == expected_calls[discussion_state]


@pytest.mark.asyncio
async def test_resolver_propagates_discussion_permission_error(gitlab_resolution_api, mock_config):
    """A failed update remains an error unless the discussion has disappeared."""
    api, mr_url, job_hook = gitlab_resolution_api
    discussion_url = f"{mr_url}/discussions/forbidden"
    api.get(discussion_url, json={
        "id": "forbidden", "notes": [{"resolvable": True, "resolved": False}],
    })
    api.put(discussion_url, status=403)

    with patch.object(
        GitlabMergeRequestJobs, "get_discussions_for_mr", new_callable=AsyncMock,
        return_value=["forbidden"],
    ):
        with pytest.raises(GitlabUpdateError) as error:
            async with asyncio.timeout(10) as timeout:
                await resolve_prior_log_detective_threads(
                    Gitlab(url="https://gitlab.com"), Forge.gitlab_com, job_hook, timeout,
                )

    assert error.value.response_code == 403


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
        async with asyncio.timeout(10) as timeout:
            await resolve_prior_log_detective_threads(
                Gitlab(url="https://gitlab.com"), Forge.gitlab_com, job_hook, timeout,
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


@pytest.mark.asyncio
async def test_late_comment_is_resolved_by_pass_in_older_pipeline():
    project_url = "https://gitlab.com/api/v4/projects/42"
    mr_url = f"{project_url}/merge_requests/99"
    discussion_url = f"{mr_url}/discussions/late"
    project = Gitlab(url="https://gitlab.com").projects.get(42, lazy=True)
    project.name = "a project"
    failed_job = project.jobs.get(101, lazy=True)
    failed_job.created_at = "2026-11-01T10:00:00Z"
    response = APIResponse(explanation="Build failed", snippets=[])

    with (
        responses.RequestsMock() as api,
        patch.object(Comments, "get_latest_comment", return_value=None),
        patch.object(AnalyzeRequestMetrics, "get_metric_by_id", return_value=None),
        patch.object(Comments, "create") as create_comment,
        patch("logdetective.gitlab.generate_mr_comment", return_value="Build failed"),
        patch("logdetective.gitlab.asyncio.sleep", new_callable=AsyncMock),
    ):
        def record_comment(*_args):
            assert api.calls[-1].request.method == "PUT"
            assert api.calls[-1].request.url == f"{discussion_url}/notes/1"

        def list_pipelines(_request):
            create_comment.assert_awaited_once_with(Forge.gitlab_com, 42, 99, 101, "late", None)
            return 200, {"Content-Type": "application/json"}, '[{"id": 303}, {"id": 202}]'

        create_comment.side_effect = record_comment
        api.get(mr_url, json={"iid": 99, "project_id": 42, "head_pipeline": {"id": 303}})
        api.post(f"{mr_url}/discussions", json={"id": "late", "notes": [{"id": 1}]})
        api.get(f"{discussion_url}/notes/1", json={"id": 1, "body": "Build failed"})
        api.put(f"{discussion_url}/notes/1", json={"id": 1})
        api.add_callback(responses.GET, f"{mr_url}/pipelines", callback=list_pipelines)
        api.get(f"{project_url}/pipelines/303/jobs", json=[
            {"id": 100, "name": "build_rpm", "created_at": "2026-11-01T09:00:00Z"},
            {"id": 103, "name": "lint", "created_at": "2026-11-01T12:00:00Z"},
        ])
        api.get(f"{project_url}/pipelines/202/jobs", json=[
            {"id": 102, "name": "build_rpm", "created_at": "2026-11-01T11:00:00Z"},
        ])
        api.get(discussion_url, json={
            "id": "late", "notes": [{"id": 1, "resolvable": True, "resolved": False}],
        })
        api.put(discussion_url, json={"id": "late"}, match=[
            responses.matchers.json_params_matcher({"resolved": True}),
        ])

        await comment_on_mr(
            Forge.gitlab_com, project, 99, failed_job, "job.log", response, 1,
        )
