import asyncio
import json
from datetime import datetime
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
from logdetective.gitlab import (
    comment_on_mr,
    resolve_prior_log_detective_threads,
    suppress_discussion,
)
from logdetective.models import APIResponse, JobHook
from tests.test_helpers import DatabaseFactory, mock_config


GITLAB_URL = "https://gitlab.example.invalid"
PROJECT_URL = f"{GITLAB_URL}/api/v4/projects/42"
MR_URL = f"{PROJECT_URL}/merge_requests/99"
DISCUSSIONS_URL = f"{MR_URL}/discussions"
FORGE = Forge.gitlab_com
PROJECT_ID = 42
MR_IID = 99
FAILED_JOB_ID = 100
PASSING_JOB_ID = 101
PASSING_PIPELINE_ID = 202
COMMENT_BODY = "Build failed"
RESOLVE_MATCH = responses.matchers.json_params_matcher({"resolved": True})


def timestamp(time):
    return f"2026-11-01T{time}:00Z"


class GitLabResolutionAPI:
    def __init__(self, api):
        self.api = api
        self.client = Gitlab(url=GITLAB_URL)
        self.recorded_discussions = []
        self.passing_job = None
        api.get(PROJECT_URL, json={"id": PROJECT_ID, "name": "a project", "web_url": PROJECT_URL})
        api.get(MR_URL, json={"iid": MR_IID, "project_id": PROJECT_ID})
        api.get(f"{MR_URL}/pipelines", json=[])

    def report_failure(self, job_id, *, created_at):
        self.api.get(f"{PROJECT_URL}/jobs/{job_id}", json={
            "id": job_id, "name": "build_rpm", "status": "failed",
            "created_at": timestamp(created_at),
        })

    def create_passing_job(self, *, created_at, in_older_pipeline=False):
        self.passing_job = {
            "id": PASSING_JOB_ID, "name": "build_rpm", "created_at": timestamp(created_at),
            "web_url": f"{PROJECT_URL}/jobs/{PASSING_JOB_ID}",
        }
        self.api.get(self.passing_job["web_url"], json=self.passing_job)
        self.api.get(f"{PROJECT_URL}/pipelines/{PASSING_PIPELINE_ID}", json={
            "id": PASSING_PIPELINE_ID, "source": "merge_request_event",
            "ref": f"refs/merge-requests/{MR_IID}/head",
        })
        pipelines = [{"id": PASSING_PIPELINE_ID, "project_id": PROJECT_ID}]
        if in_older_pipeline:
            pipelines.insert(0, {"id": 303, "project_id": PROJECT_ID})
            self.api.get(f"{PROJECT_URL}/pipelines/303/jobs", json=[
                {"id": 102, "name": "build_rpm", "created_at": timestamp("10:00")},
                {"id": 103, "name": "lint", "created_at": timestamp("13:00")},
            ])
        self.api.replace(responses.GET, f"{MR_URL}/pipelines", json=pipelines)
        self.api.get(f"{PROJECT_URL}/pipelines/{PASSING_PIPELINE_ID}/jobs", json=[])

    async def report_pass(self):
        self.api.replace(
            responses.GET, f"{PROJECT_URL}/pipelines/{PASSING_PIPELINE_ID}/jobs",
            json=[{**self.passing_job, "status": "success"}],
        )
        job_hook = JobHook(
            object_kind="build", build_id=PASSING_JOB_ID, pipeline_id=PASSING_PIPELINE_ID,
            build_name="build_rpm", build_status="success", project_id=PROJECT_ID,
        )
        async with asyncio.timeout(10) as timeout:
            await resolve_prior_log_detective_threads(self.client, FORGE, job_hook, timeout)

    def mock_open_discussion(self, discussion_id):
        url = f"{DISCUSSIONS_URL}/{discussion_id}"
        self.api.get(url, json={
            "id": discussion_id,
            "notes": [{"id": 1, "body": COMMENT_BODY, "resolvable": True, "resolved": False}],
        })
        self.api.put(url, json={"id": discussion_id}, match=[RESOLVE_MATCH])

    async def publish(self, job_id, discussion_id):
        project = self.client.projects.get(PROJECT_ID)
        job = project.jobs.get(job_id)
        job.project_name = project.name
        job.project_id = PROJECT_ID
        job.mr_iid = MR_IID

        self.mock_open_discussion(discussion_id)
        self.api.post(DISCUSSIONS_URL, json={"id": discussion_id, "notes": [{"id": 1}]})
        note_url = f"{DISCUSSIONS_URL}/{discussion_id}/notes/1"
        self.api.get(note_url, json={"id": 1, "body": COMMENT_BODY})
        self.api.put(
            note_url, json={"id": 1},
            match=[responses.matchers.json_params_matcher({"body": COMMENT_BODY})],
        )

        await comment_on_mr(
            FORGE, project, MR_IID, job, "job.log",
            APIResponse(explanation=COMMENT_BODY, snippets=[]), 1,
        )
        assert (discussion_id, job_id) in self.recorded_discussions

    def record_comment(self, *args):
        forge, project_id, mr_iid, job_id, discussion_id, metric = args
        assert (forge, project_id, mr_iid, metric) == (FORGE, PROJECT_ID, MR_IID, None)
        call = self.api.calls[-1]
        assert (call.request.method, call.request.url, call.response.status_code) == (
            "PUT", f"{DISCUSSIONS_URL}/{discussion_id}/notes/1", 200,
        )
        self.recorded_discussions.append((discussion_id, job_id))

    def assert_resolve_requests(self, *expected):
        requests = [
            (call.request.url.split("/")[-1], getattr(call.response, "status_code", None))
            for call in self.api.calls
            if all((
                call.request.method == "PUT",
                call.request.url.startswith(f"{DISCUSSIONS_URL}/"),
                "/notes/" not in call.request.url,
            ))
        ]
        assert requests == list(expected)


@pytest.fixture
def gitlab_resolution_api(mock_config):
    with responses.RequestsMock(assert_all_requests_are_fired=False) as api:
        yield GitLabResolutionAPI(api)


@pytest.fixture
def gitlab_comment_api(gitlab_resolution_api):
    with (
        patch.object(AnalyzeRequestMetrics, "get_metric_by_id", return_value=None),
        patch("logdetective.gitlab.generate_mr_comment", return_value=COMMENT_BODY),
        patch("logdetective.gitlab.asyncio", wraps=asyncio, sleep=AsyncMock()),
    ):
        yield gitlab_resolution_api


@pytest.fixture
def gitlab_publication(gitlab_comment_api):
    gitlab = gitlab_comment_api

    def get_discussions_for_mr(forge, project_id, mr_iid):
        assert (forge, project_id, mr_iid) == (FORGE, PROJECT_ID, MR_IID)
        return list(gitlab.recorded_discussions)

    with (
        patch.object(Comments, "create", new_callable=AsyncMock, side_effect=gitlab.record_comment),
        patch.object(
            GitlabMergeRequestJobs, "get_discussions_for_mr",
            new_callable=AsyncMock, side_effect=get_discussions_for_mr,
        ),
    ):
        yield gitlab


@pytest.mark.asyncio
@pytest.mark.parametrize("reply_resolved", [True, False])
async def test_suppress_collapsed_discussion(gitlab_resolution_api, reply_resolved):
    gitlab = gitlab_resolution_api
    discussion_url = f"{DISCUSSIONS_URL}/failure"
    gitlab.api.get(discussion_url, json={
        "id": "failure",
        "notes": [
            {
                "id": 1,
                "body": "This comment has been superseded by a newer Log Detective analysis.",
                "resolvable": True,
                "resolved": True,
            },
            {"id": 2, "body": "Reply", "resolvable": True, "resolved": reply_resolved},
        ],
    })
    gitlab.api.put(discussion_url, json={"id": "failure"}, match=[RESOLVE_MATCH])
    project = gitlab.client.projects.get(PROJECT_ID, lazy=True)
    merge_request = project.mergerequests.get(MR_IID, lazy=True)

    await suppress_discussion(merge_request, "failure")

    expected_calls = [("GET", discussion_url)]
    if not reply_resolved:
        expected_calls.append(("PUT", discussion_url))
    assert [(call.request.method, call.request.url) for call in gitlab.api.calls] == expected_calls


@pytest.mark.asyncio
async def test_order_fail_post_start_pass(gitlab_publication):
    """A fails -> A posts -> B starts -> B passes and resolves A's discussion."""
    gitlab = gitlab_publication
    gitlab.report_failure(FAILED_JOB_ID, created_at="09:00")
    await gitlab.publish(FAILED_JOB_ID, "failure")
    gitlab.assert_resolve_requests()

    gitlab.create_passing_job(created_at="12:00")
    await gitlab.report_pass()
    gitlab.assert_resolve_requests(("failure", 200))


@pytest.mark.asyncio
async def test_order_fail_start_post_pass(gitlab_comment_api):
    """A fails -> B starts -> A posts -> B passes and resolves it."""
    gitlab = gitlab_comment_api
    gitlab.report_failure(FAILED_JOB_ID, created_at="11:00")
    gitlab.create_passing_job(created_at="12:00")

    async with DatabaseFactory().make_new_db() as session_factory:
        async def record_comment(*args):
            gitlab.record_comment(*args)
            discussion_id, job_id = gitlab.recorded_discussions[-1]
            async with session_factory.begin() as session:
                session.add(Comments(
                    forge=FORGE, comment_id=discussion_id,
                    created_at=datetime.fromisoformat(timestamp("13:00")),
                    merge_request_job=GitlabMergeRequestJobs(
                        forge=FORGE, project_id=PROJECT_ID, mr_iid=MR_IID, job_id=job_id,
                    ),
                ))

        with patch.object(Comments, "create", new_callable=AsyncMock, side_effect=record_comment):
            await gitlab.publish(FAILED_JOB_ID, "failure")
        gitlab.assert_resolve_requests()

        await gitlab.report_pass()

    gitlab.assert_resolve_requests(("failure", 200))


@pytest.mark.asyncio
async def test_order_fail_start_pass_post(gitlab_publication):
    """A fails -> B starts -> B passes -> A posts and resolves itself."""
    gitlab = gitlab_publication
    gitlab.report_failure(FAILED_JOB_ID, created_at="11:00")
    gitlab.create_passing_job(created_at="12:00", in_older_pipeline=True)
    await gitlab.report_pass()
    assert not gitlab.recorded_discussions
    gitlab.assert_resolve_requests()

    await gitlab.publish(FAILED_JOB_ID, "failure")
    gitlab.assert_resolve_requests(("failure", 200))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failed_created_at", "state", "expected"),
    [
        pytest.param("09:00", "open", [("failure", 200)], id="fail_starts_before_pass"),
        pytest.param("11:00", "open", [], id="fail_starts_after_pass"),
        pytest.param("10:00", "open", [], id="jobs_start_together"),
        pytest.param("09:00", "missing-job", [], id="failed_job_missing"),
        pytest.param(
            "09:00", "missing-on-fetch", [("other", 200)], id="discussion_missing_on_fetch",
        ),
        pytest.param(
            "09:00", "missing-on-update", [("failure", 404), ("other", 200)],
            id="discussion_missing_on_update",
        ),
        pytest.param("09:00", "forbidden", [("failure", 403)], id="resolution_forbidden"),
        pytest.param(
            "09:00", "transient", [("failure", 503), ("failure", 200)],
            id="resolution_retries_transient_error",
        ),
        pytest.param(
            "09:00", "unavailable", [("failure", 503), ("failure", 503), ("other", 200)],
            id="resolution_continues_after_retry_exhaustion",
        ),
    ],
)
async def test_order_start_fail_post_pass(
    gitlab_publication, caplog, failed_created_at, state, expected,
):
    """B starts -> A fails -> A posts -> B passes resolves eligible open discussions."""
    gitlab = gitlab_publication
    gitlab.create_passing_job(created_at="10:00")
    gitlab.report_failure(FAILED_JOB_ID, created_at=failed_created_at)
    await gitlab.publish(FAILED_JOB_ID, "failure")
    gitlab.assert_resolve_requests()

    discussion_url = f"{DISCUSSIONS_URL}/failure"
    if state == "missing-job":
        gitlab.api.replace(responses.GET, f"{PROJECT_URL}/jobs/{FAILED_JOB_ID}", status=404)
    if state == "missing-on-fetch":
        gitlab.api.replace(responses.GET, discussion_url, status=404)
    if state == "missing-on-update":
        gitlab.api.replace(responses.PUT, discussion_url, status=404, match=[RESOLVE_MATCH])
    if state == "forbidden":
        gitlab.api.replace(responses.PUT, discussion_url, status=403, match=[RESOLVE_MATCH])
    if state in ("transient", "unavailable"):
        gitlab.api.replace(responses.PUT, discussion_url, status=503, match=[RESOLVE_MATCH])
    if state == "transient":
        gitlab.api.put(discussion_url, json={"id": "failure"}, match=[RESOLVE_MATCH])

    if state in ("missing-on-fetch", "missing-on-update", "unavailable"):
        gitlab.recorded_discussions.extend([
            ("resolved", 102), ("unresolvable", 103), ("other", 104),
        ])
        gitlab.api.get(f"{DISCUSSIONS_URL}/resolved", json={
            "id": "resolved", "notes": [{"resolvable": True, "resolved": True}],
        })
        gitlab.api.get(f"{DISCUSSIONS_URL}/unresolvable", json={
            "id": "unresolvable", "notes": [{"resolvable": False, "resolved": False}],
        })
        gitlab.report_failure(104, created_at="09:01")
        gitlab.mock_open_discussion("other")

    if state == "forbidden":
        with pytest.raises(GitlabUpdateError) as error:
            await gitlab.report_pass()
        assert error.value.response_code == 403
    else:
        with caplog.at_level("INFO", logger="logdetective"):
            await gitlab.report_pass()

    gitlab.assert_resolve_requests(*expected)
    if state in ("missing-on-fetch", "missing-on-update"):
        assert "GitLab discussion failure not found in project a project MR !99. Skipping." in (
            caplog.messages
        )
        fetched = {
            call.request.url for call in gitlab.api.calls if call.request.method == "GET"
        }
        assert f"{DISCUSSIONS_URL}/resolved" in fetched
        assert f"{DISCUSSIONS_URL}/unresolvable" in fetched


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failed_created_at", "should_resolve"),
    [
        pytest.param("09:00", True, id="fail_starts_before_pass"),
        pytest.param("11:00", False, id="fail_starts_after_pass"),
    ],
)
async def test_order_start_fail_pass_post(gitlab_publication, failed_created_at, should_resolve):
    """B starts -> A fails -> B passes -> A posts and resolves only if A started earlier."""
    gitlab = gitlab_publication
    gitlab.create_passing_job(created_at="10:00")
    gitlab.report_failure(FAILED_JOB_ID, created_at=failed_created_at)
    await gitlab.report_pass()
    assert not gitlab.recorded_discussions
    gitlab.assert_resolve_requests()

    await gitlab.publish(FAILED_JOB_ID, "failure")
    expected = [("failure", 200)] if should_resolve else []
    gitlab.assert_resolve_requests(*expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failed_created_at", "should_resolve"),
    [
        pytest.param("09:00", True, id="fail_starts_before_pass"),
        pytest.param("11:00", False, id="fail_starts_after_pass"),
    ],
)
async def test_order_start_pass_fail_post(gitlab_publication, failed_created_at, should_resolve):
    """B starts -> B passes -> A fails -> A posts and resolves only if A started earlier."""
    gitlab = gitlab_publication
    gitlab.create_passing_job(created_at="10:00")
    await gitlab.report_pass()
    assert not gitlab.recorded_discussions
    gitlab.assert_resolve_requests()

    gitlab.report_failure(FAILED_JOB_ID, created_at=failed_created_at)
    await gitlab.publish(FAILED_JOB_ID, "failure")
    expected = [("failure", 200)] if should_resolve else []
    gitlab.assert_resolve_requests(*expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("events", "b_created_at"),
    [
        pytest.param(
            ("fail A", "fail B", "post B", "post A"), "11:00", id="fail_fail_post_b_post_a",
        ),
        pytest.param(
            ("fail A", "fail B", "post A", "post B"), "11:00", id="fail_fail_post_a_post_b",
        ),
        pytest.param(
            ("fail A", "post A", "fail B", "post B"), "11:00", id="fail_post_fail_post",
        ),
        pytest.param(
            ("fail A", "fail B", "post B", "post A"), "10:00", id="equal_creation_times",
        ),
    ],
)
async def test_order_two_failures(gitlab_publication, events, b_created_at):
    """Resolve the earlier job's discussion, breaking ties by job ID."""
    gitlab = gitlab_publication
    jobs = {"A": (FAILED_JOB_ID, "10:00"), "B": (104, b_created_at)}
    superseded_body = (
        "This comment has been superseded by a newer Log Detective analysis."
        f"\n<details>\n{COMMENT_BODY}\n</details>"
    )
    note_url = f"{DISCUSSIONS_URL}/A/notes/1"
    gitlab.api.put(
        note_url, json={"id": 1},
        match=[responses.matchers.json_params_matcher({"body": superseded_body})],
    )

    publication_order = []
    for event in events:
        action, build = event.split()
        job_id, job_created_at = jobs[build]
        if action == "fail":
            gitlab.report_failure(job_id, created_at=job_created_at)
        else:
            await gitlab.publish(job_id, build)
            publication_order.append(build)
            if len(publication_order) == 1:
                gitlab.assert_resolve_requests()

    gitlab.assert_resolve_requests(("A", 200))
    note_edits = [
        (call.request.url, json.loads(call.request.body), call.response.status_code)
        for call in gitlab.api.calls
        if call.request.method == "PUT" and "/notes/" in call.request.url
    ]
    expected_edits = [
        (f"{DISCUSSIONS_URL}/{discussion_id}/notes/1", {"body": COMMENT_BODY}, 200)
        for discussion_id in publication_order
    ]
    expected_edits.append((note_url, {"body": superseded_body}, 200))
    assert note_edits == expected_edits


@pytest.mark.asyncio
@pytest.mark.parametrize("second_attempt_expires", [False, True])
async def test_late_analysis_retries_passing_job_lookup(
    gitlab_publication, second_attempt_expires,
):
    gitlab = gitlab_publication
    gitlab.report_failure(FAILED_JOB_ID, created_at="11:00")
    gitlab.create_passing_job(created_at="12:00")
    await gitlab.report_pass()

    timeouts = [asyncio.timeout(0), asyncio.timeout(0 if second_attempt_expires else 10)]
    with patch("logdetective.gitlab.asyncio.timeout", side_effect=timeouts) as timeout:
        await gitlab.publish(FAILED_JOB_ID, "failure")

    assert timeout.call_count == 2
    expected = [] if second_attempt_expires else [("failure", 200)]
    gitlab.assert_resolve_requests(*expected)
