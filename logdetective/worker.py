"""Executable Procrastinate worker entry point."""

from argparse import ArgumentParser

from gitlab import Gitlab
from gitlab.exceptions import GitlabError
from requests.exceptions import RequestException

from logdetective.config import LOG, SERVER_CONFIG
from logdetective.tasks import app
from logdetective.utils import init_sentry


def check_gitlab_connections() -> None:
    """Require an authenticated GitLab API response from at least one instance."""
    instances = SERVER_CONFIG.gitlab.instances.values()
    if not instances:
        LOG.error("GitLab resolution requires at least one configured GitLab instance")
        raise SystemExit(1)

    failed_count = 0
    for instance in instances:
        try:
            with Gitlab(
                url=instance.url,
                private_token=instance.api_token,
                timeout=instance.timeout,
            ) as connection:
                user = connection.http_get("/user", max_retries=0)
        except (GitlabError, RequestException) as exc:
            LOG.warning(
                "GitLab startup check failed for %s (%s, HTTP status %s)",
                instance.name, type(exc).__name__, getattr(exc, "response_code", None),
            )
            failed_count += 1
            continue

        if not isinstance(user, dict) or user.get("id") is None:
            LOG.warning(
                "GitLab instance %s returned an invalid response to GET /user",
                instance.name
            )
            failed_count += 1

    if len(instances) == failed_count:
        LOG.error("No working GitLab instance")
        raise SystemExit(1)


def main(queue: str) -> None:
    """Initialize Sentry and run one queue with its worker limit.

    Maintenance and GitLab resolution each have a dedicated job slot.

    Args:
        queue: ``analysis``, ``maintenance``, or ``gitlab-resolution``.

    Returns:
        ``None`` after the Procrastinate worker shuts down. During normal service
        operation, the call blocks while jobs are consumed.
    """
    init_sentry()
    if queue == "gitlab-resolution":
        check_gitlab_connections()
    app.run_worker(
        queues=[queue],
        concurrency=(SERVER_CONFIG.task_queue.concurrency if queue == "analysis" else 1),
        shutdown_graceful_timeout=(
            SERVER_CONFIG.task_queue.shutdown_graceful_timeout
        ),
        stalled_worker_timeout=SERVER_CONFIG.task_queue.stalled_worker_timeout,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description="Run one Log Detective worker queue")
    parser.add_argument("queue", choices=("analysis", "maintenance", "gitlab-resolution"))
    main(parser.parse_args().queue)
