from __future__ import annotations
import enum
from datetime import datetime, timezone
from typing import Optional, List, TYPE_CHECKING

from sqlalchemy import (
    Integer,
    String,
    DateTime,
    Enum,
    func,
    select,
    ForeignKey,
    literal_column,
    extract,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.ext.asyncio import AsyncSession

from logdetective.database.base import (
    Base,
    enum_values,
    transaction,
    retry_database_error,
)
from logdetective.database.models.merge_request_jobs import (
    GitlabMergeRequestJobs,
)
from logdetective.exceptions import LogDetectiveMetricsError


if TYPE_CHECKING:
    from logdetective.database.models.tasks import TaskAnalysis


class EndpointType(enum.Enum):
    """Different analyze endpoints"""

    ANALYZE = "analyze"
    ANALYZE_GITLAB_JOB = "analyze_gitlab_job"
    ANALYZE_KOJI_TASK = "analyze_koji_task"
    ANALYZE_TFT = "analyze_tft"
    RESOLVE_GITLAB_THREADS = "resolve_gitlab_threads"


class TimePeriod(enum.Enum):
    """Time periods for metrics aggregation"""

    HOUR = "hour"
    DAY = "day"
    MONTH = "month"


class AnalyzeRequestMetrics(Base):
    """Store data related to received requests and given responses"""

    __tablename__ = "analyze_request_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    endpoint: Mapped[EndpointType] = mapped_column(
        Enum(EndpointType, values_callable=enum_values),
        nullable=False,
        index=True,
        comment="The service endpoint that was called",
    )
    request_received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
        default=datetime.now(timezone.utc),
        comment="Timestamp when the request was received",
    )
    analysis_completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        index=True,
        nullable=True,
        comment="Timestamp when the analysis was completed",
    )
    response_sent_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="Timestamp when the response was sent back",
    )
    response_length: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True, comment="Length of the response in chars"
    )
    api_token_name: Mapped[Optional[str]] = mapped_column(
        String,
        nullable=True,
        index=True,
        comment="Non-secret name of the API token used for the request",
    )

    merge_request_job_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("gitlab_merge_request_jobs.id"),
        nullable=True,
        index=False,
        comment="Is this an analyze request coming from a merge request?",
    )

    mr_job: Mapped[Optional["GitlabMergeRequestJobs"]] = relationship(
        "GitlabMergeRequestJobs", back_populates="request_metrics"
    )

    analysis_tasks: Mapped[List["TaskAnalysis"]] = relationship(
        "TaskAnalysis",
        back_populates="analysis_metrics",
    )

    @classmethod
    async def create_in_session(
        cls,
        session: AsyncSession,
        endpoint: EndpointType,
        request_received_at: datetime | None = None,
        api_token_name: str | None = None,
    ) -> AnalyzeRequestMetrics | None:
        """Create metrics inside a caller-owned admission transaction.

        Args:
            session: Database session whose transaction owns task admission.
            endpoint: API endpoint for which the request was accepted.
            request_received_at: Optional request timestamp; current UTC time is used
                when omitted.
            api_token_name: Non-secret name of the token that authorized the request.

        Returns:
            The flushed metrics record, or ``None`` if the database did not assign
            its primary key.
        """
        metrics = cls(
            endpoint=endpoint,
            request_received_at=request_received_at or datetime.now(timezone.utc),
            api_token_name=api_token_name,
        )
        session.add(metrics)
        await session.flush()
        return metrics if metrics.id is not None else None

    @classmethod
    @retry_database_error
    async def create(
        cls,
        endpoint: EndpointType,
        request_received_at: Optional[datetime] = None,
        api_token_name: Optional[str] = None,
    ) -> int:
        """Create AnalyzeRequestMetrics record with data about received request"""
        async with transaction(commit=True) as session:
            metrics = AnalyzeRequestMetrics()
            metrics.endpoint = endpoint
            metrics.request_received_at = request_received_at or datetime.now(
                timezone.utc
            )
            metrics.api_token_name = api_token_name
            session.add(metrics)
            await session.flush()
            await session.refresh(metrics)
            return metrics.id

    @classmethod
    @retry_database_error
    async def update(
        cls,
        id_: int,
        response_sent_at: datetime,
        response_length: Optional[int] = None,
    ) -> None:
        """Record a delivered analysis response and its serialized length.

        The first delivery timestamp is preserved if the response is delivered
        more than once. A missing response length leaves a previously recorded
        length intact.
        """
        async with transaction(commit=True) as session:
            metric = await session.scalar(
                select(cls).where(cls.id == id_).with_for_update()
            )
            if metric is None:
                raise LogDetectiveMetricsError("Returned `AnalyzeRequestMetrics` table is empty.")
            if metric.response_sent_at is None:
                metric.response_sent_at = response_sent_at
            if response_length is not None:
                metric.response_length = response_length
            session.add(metric)

    @classmethod
    @retry_database_error
    async def get_metric_by_id(
        cls,
        id_: int,
    ) -> "AnalyzeRequestMetrics":
        """Get a row with data related to the given response"""
        query = select(AnalyzeRequestMetrics).filter(AnalyzeRequestMetrics.id == id_)
        async with transaction(commit=True) as session:
            query_result = await session.execute(query)
            metric = query_result.scalars().first()
            if metric is None:
                raise LogDetectiveMetricsError("Returned `AnalyzeRequestMetrics` table is empty.")
            return metric

    @classmethod
    async def get_requests_stats_for_period(
        cls,
        start_time: datetime,
        end_time: datetime,
        time_period: TimePeriod = TimePeriod.DAY,
        endpoint: EndpointType = EndpointType.ANALYZE,
        api_token_name: Optional[str] = None,
    ) -> list[list]:
        """
        Get request counts, average response times and response lengths
        grouped by time units within a specified period.

        Args:
            start_time (datetime): The start of the time period to query
            end_time (datetime): The end of the time period to query
            time_period (TimePeriod):
                Granularity of the aggregation, 'day' by default.
            endpoint (EndpointType): The analyze API endpoint to query
            api_token_name (str): Optional named-token filter

        Returns:
            list[list]: aggregated metrics for the given time period
        """
        query = (
            select(
                func.date_trunc(  # pylint: disable=not-callable
                    time_period.value, AnalyzeRequestMetrics.request_received_at
                ).label("period_start"),
                func.count(AnalyzeRequestMetrics.id).label("total_count"),  # pylint: disable=not-callable
                extract(  # Convert time.timedelta to a second float
                    "epoch",
                    func.avg(
                        AnalyzeRequestMetrics.response_sent_at - AnalyzeRequestMetrics.request_received_at  # pylint: disable=line-too-long
                    ),
                ).label("average_response_time"),
                func.avg(cls.response_length).label("average_response_length"),
                extract(  # Convert time.timedelta to a second float
                    "epoch",
                    func.avg(
                        AnalyzeRequestMetrics.analysis_completed_at - AnalyzeRequestMetrics.request_received_at  # pylint: disable=line-too-long
                    ),
                ).label("average_completion_time"),
            )
            .where(AnalyzeRequestMetrics.request_received_at >= start_time)
            .where(AnalyzeRequestMetrics.request_received_at < end_time)
            .where(AnalyzeRequestMetrics.endpoint == endpoint)
            .group_by(
                literal_column("period_start")  # Group by col we have labeled
            )
            .order_by(
                literal_column("period_start")  # Order from the oldest
            )
        )
        if api_token_name is not None:
            query = query.where(AnalyzeRequestMetrics.api_token_name == api_token_name)
        async with transaction(commit=False) as session:
            query_results = await session.execute(query)
            query_results = query_results.all()
        if query_results:
            return [list(col) for col in zip(*query_results)]
        return [[], [], [], [], []]
