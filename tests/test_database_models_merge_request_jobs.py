import datetime

import pytest

from sqlalchemy.exc import IntegrityError

from tests.test_helpers import (
    DatabaseFactory,
)

from logdetective.database.models import (
    Forge,
    GitlabMergeRequestJobs,
    Comments,
)


@pytest.mark.asyncio
async def test_create_and_get_GitlabMergeRequestJobs():
    async with DatabaseFactory().make_new_db() as _:
        forge = Forge.gitlab_com
        id_ = await GitlabMergeRequestJobs.create(
            forge, project_id=123, mr_iid=456, job_id=11
        )
        assert id_
        prev_id = id_

        # no same project/mr/job within same forge
        # but we can have same project/mr/job in different forges
        with pytest.raises(IntegrityError):
            await GitlabMergeRequestJobs.create(
                forge, project_id=123, mr_iid=456, job_id=11
            )
        id_ = await GitlabMergeRequestJobs.create(
            Forge.gitlab_cee_redhat_com, project_id=123, mr_iid=456, job_id=11
        )
        assert id_ > prev_id
        prev_id = id_

        id_ = await GitlabMergeRequestJobs.create(
            forge, project_id=123, mr_iid=456, job_id=22
        )
        assert id_ > prev_id
        prev_id = id_

        # job_id is unique within the gitlab instance,
        # can't be associated with two project_ids or two mr_iids
        with pytest.raises(IntegrityError):
            await GitlabMergeRequestJobs.create(
                forge, project_id=124, mr_iid=456, job_id=11
            )
        with pytest.raises(IntegrityError):
            await GitlabMergeRequestJobs.create(
                forge, project_id=123, mr_iid=457, job_id=11
            )

        mr = await GitlabMergeRequestJobs.get_by_details(forge, 123, 456, 11)
        assert mr.id == 1

        mr = await GitlabMergeRequestJobs.get_by_details(forge, 123, 456, 1)
        assert mr is None


@pytest.mark.asyncio
async def test_create_and_get_Comments():
    async with DatabaseFactory().make_new_db() as _:
        forge = Forge.gitlab_com
        mr_id = await GitlabMergeRequestJobs.create(
            forge, project_id=123, mr_iid=456, job_id=11
        )
        assert mr_id == 1
        comment_db_id = await Comments.create(
            forge,
            project_id=123,
            mr_iid=456,
            job_id=11,
            comment_id="789",
        )
        assert comment_db_id == 1

        # create a new mr (implicitly) if it does not exist
        comment_db_id = await Comments.create(
            forge,
            project_id=123,
            mr_iid=456,
            job_id=21,
            comment_id="7890",
        )
        assert comment_db_id == 2

        # no more than 1 comment for 1 job
        with pytest.raises(IntegrityError):
            await Comments.create(
                forge,
                project_id=123,
                mr_iid=456,
                job_id=21,
                comment_id="7891",
            )

        # no more than 1 comment_id for the same forge
        with pytest.raises(IntegrityError):
            await Comments.create(
                forge,
                project_id=111,
                mr_iid=222,
                job_id=33,
                comment_id="7890",
            )

        # one more comment for the same merge request
        comment_db_id = await Comments.create(
            forge,
            project_id=123,
            mr_iid=456,
            job_id=23,
            comment_id="7892",
        )
        assert comment_db_id

        comment = await Comments.get_latest_comment(forge, 123, 456)
        assert comment.id == comment_db_id

        # Try to get a comment on an MR that doesn't exist
        comment = await Comments.get_latest_comment(forge, 123, 457)
        assert comment is None

        # Try to create a comment associated with a job of very
        # high ID ( > 31 bits)
        await Comments.create(
            forge=forge,
            project_id=111,
            mr_iid=222,
            job_id=30000000000,
            comment_id="7893",
        )


@pytest.mark.asyncio
async def test_get_discussions_for_mr() -> None:
    """Scope discussion IDs to one merge request and apply an inclusive cutoff."""
    first_recorded_at = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
    second_recorded_at = first_recorded_at + datetime.timedelta(minutes=1)
    forge = Forge.gitlab_com
    discussions = [
        (forge, 123, 456, "first", first_recorded_at),
        (forge, 123, 456, "second", second_recorded_at),
        (Forge.gitlab_cee_redhat_com, 123, 456, "other-forge", first_recorded_at),
        (forge, 124, 456, "other-project", first_recorded_at),
        (forge, 123, 457, "other-mr", first_recorded_at),
    ]
    async with DatabaseFactory().make_new_db() as session_factory:
        async with session_factory.begin() as session:
            for job_id, discussion in enumerate(discussions, start=1):
                row_forge, project_id, mr_iid, discussion_id, recorded_at = discussion
                session.add(
                    Comments(
                        forge=row_forge,
                        comment_id=discussion_id,
                        created_at=recorded_at,
                        merge_request_job=GitlabMergeRequestJobs(
                            forge=row_forge,
                            project_id=project_id,
                            mr_iid=mr_iid,
                            job_id=job_id,
                        ),
                    )
                )

        assert await GitlabMergeRequestJobs.get_discussions_for_mr(
            forge, 123, 456, first_recorded_at - datetime.timedelta(seconds=1)
        ) == []
        assert await GitlabMergeRequestJobs.get_discussions_for_mr(
            forge, 123, 456, first_recorded_at
        ) == ["first"]
        result = await GitlabMergeRequestJobs.get_discussions_for_mr(
            forge, 123, 456, second_recorded_at + datetime.timedelta(seconds=1)
        )
        assert sorted(result) == ["first", "second"]
