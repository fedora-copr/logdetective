import datetime
import enum
import ipaddress
import re
import socket
import subprocess as sp
from typing import List, Dict, Optional, Any, Union, Sequence, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    RootModel,
    Field,
    model_validator,
    field_validator,
    NonNegativeFloat,
    HttpUrl,
    ConfigDict,
    PositiveInt,
    SecretStr,
    UUID4,
    IPvAnyNetwork,
)

from logdetective.constants import (
    DEFAULT_TEMPERATURE,
    SYSTEM_ROLE_DEFAULT,
    DEFAULT_MAXIMUM_ARTIFACT_MIB,
    MINIMUM_SNIPPET_TRUNCATION_LEN,
)
from logdetective.exceptions import DuplicateAPITokenNameError
from logdetective.yaml_utils import DuplicateKeyMapping


class APITokens(RootModel[dict[str, SecretStr]]):
    """Named bearer tokens loaded from the separate API token file."""

    model_config = ConfigDict(strict=True)

    @model_validator(mode="before")
    @classmethod
    def validate_names(cls, value):
        """Require unique, non-empty token names before mapping validation."""
        if isinstance(value, DuplicateKeyMapping) and value.duplicate_keys:
            raise DuplicateAPITokenNameError(value.duplicate_keys[0])
        if isinstance(value, dict) and any(not name for name in value):
            raise ValueError("API token names must be non-empty strings.")
        return value

    @model_validator(mode="after")
    def validate_tokens(self):
        """Require usable, unique secret values in a populated mapping."""
        if not self.root:
            raise ValueError("API token file must contain a non-empty YAML mapping.")

        token_values = [token.get_secret_value() for token in self.root.values()]
        if any(not token for token in token_values):
            raise ValueError("API token values must be non-empty strings.")
        if any(token != token.strip() for token in token_values):
            raise ValueError("API token values must not contain surrounding whitespace.")
        if len(set(token_values)) != len(token_values):
            raise ValueError("API token values must be unique.")
        return self


class PromptReference(BaseModel):
    """Reference to some web-source, passed to the system prompt"""

    name: str
    link: HttpUrl


class PromptConfig(BaseModel):
    """Model for prompt configuration of log detective."""

    references: list[PromptReference] = Field(default_factory=list)

    @field_validator("references", mode="before")
    @classmethod
    def make_references_optional(cls, v: Any) -> Any:
        """Convert undefined references to an empty list."""
        return [] if v is None else v


class SkipPattern(BaseModel):
    """One loaded skip pattern. If `files` is None, pattern is skipped from every file."""

    pattern: re.Pattern
    files: set[str] | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("pattern", mode="after")
    @classmethod
    def apply_dotall_flag(cls, pattern: re.Pattern) -> re.Pattern:
        """Default re.Pattern pydantic model does not apply re.DOTALL flag"""
        return re.compile(pattern.pattern, pattern.flags | re.DOTALL)


class SkipSnippets(BaseModel):
    """Regular expressions defining snippets we should not analyze/pass to LLM."""

    snippet_patterns: dict[str, SkipPattern] = {}


class CSGrepEvent(BaseModel):
    """`csgrep` splits error and warning messages into individual events."""

    file_name: str  # references the source file which compilation error talks about
    line: int  # line number in the source file
    event: str
    message: str
    input_file: str  # references the name of the compilation log (absolute path)
    input_line: int  # line number in the compilation log
    verbosity_level: int


class CSGrepDefect(BaseModel):
    """Defects detected by `csgrep`"""

    checker: str
    language: str
    tool: str
    key_event_idx: int
    events: list[CSGrepEvent]


class CSGrepOutput(BaseModel):
    """Parsed output of `gsgrep`"""

    defects: list[CSGrepDefect]


class ArtifactBase(BaseModel):
    """Base build artifact model."""

    model_config = ConfigDict(hide_input_in_errors=True, extra="forbid")

    name: str = Field(min_length=1, max_length=255, pattern=r"^[a-zA-Z0-9._\-\/ ]+$")


class ArtifactFile(ArtifactBase):
    """Model of one artifact as raw data"""

    content: str = Field(description="Artifact file content as a string")


class RemoteArtifactFile(ArtifactBase):
    """Model of artifact linked with URL. By default, request size is limited to 50 MiB.
    This can affect what kind of artifacts can be submitted."""

    url: HttpUrl = Field(description="URL of artifact.")


class BuildMetadata(BaseModel):
    """Model of additional information provided about the build."""

    specfile: Optional[str] = Field(
        description="Contents of package spec file as a string.", default=None
    )
    last_patch: Optional[str] = Field(
        description="Contents of last patch applied as a string.", default=None
    )
    commentary: Optional[str] = Field(
        description="Comment attached to the triggered build, such as PR description.",
        default=None,
    )
    infra_status: Optional[str] = Field(
        description="State of build infrastructure as a string.", default=None
    )


class AnalysisRequest(BaseModel):
    """Model of the request body for /analyze endpoint"""

    model_config = ConfigDict(hide_input_in_errors=True, extra="forbid")
    id: UUID4 | None = Field(
        default=None,
        description="Optional client-generated public task id used for safe retries.",
    )
    files: Sequence[Union[ArtifactFile, RemoteArtifactFile]] = Field(
        description="List of artifacts",
        min_length=1,
        max_length=15,
    )
    build_metadata: Optional[BuildMetadata] = Field(
        description="Optional build metadata.",
        default=None,
    )

    @model_validator(mode="after")
    def check_unique_filenames(self) -> "AnalysisRequest":
        """Check that files do not have duplicate names."""
        names = [f.name for f in (self.files or [])]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate filenames detected in 'files' list")
        return self


class TestingFarmEnvironment(BaseModel):
    """Non-secret environment fields exposed by the tmt result serializer."""

    model_config = ConfigDict(extra="forbid")
    compose: str | None = None
    arch: str | None = None
    pool: str | None = None


class TestingFarmCheck(BaseModel):
    """Selected tmt check or subresult evidence, without local paths."""

    model_config = ConfigDict(extra="forbid")
    name: str
    result: str | None = None
    event: str | None = None
    original_result: str | None = None
    artifact_refs: list[str] = Field(default_factory=list)


class TestingFarmGuest(BaseModel):
    """Safe context for one provisioned or requested suite guest."""

    model_config = ConfigDict(extra="forbid")
    role: str | None = None
    requested_environment: TestingFarmEnvironment | None = None
    provisioned_environment: TestingFarmEnvironment | None = None


class TestingFarmConfig(BaseModel):
    """Runtime limits for one indivisible Testing Farm suite."""

    max_artifacts_per_case: int = Field(default=10, gt=0, strict=True)
    max_shared_artifacts: int = Field(default=10, gt=0, strict=True)
    max_total_artifacts: int = Field(default=120, gt=0, strict=True)


class TestingFarmCase(BaseModel):
    """One failed testcase in a populated tmt suite."""

    model_config = ConfigDict(extra="forbid")
    case_id: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9._-]+$")
    name: str = Field(min_length=1)
    result: Literal["failed", "error", "needs_inspection"]
    serial_number: int | None = None
    guest_name: str | None = None
    notes: list[str] = Field(default_factory=list)
    checks: list[TestingFarmCheck] = Field(default_factory=list)
    subresults: list[TestingFarmCheck] = Field(default_factory=list)
    artifacts: list[RemoteArtifactFile] = Field(
        default_factory=list,
        description=("Limited at runtime by testing_farm.max_artifacts_per_case "
                     "and max_total_artifacts."),
    )


class TestingFarmSuiteContext(BaseModel):
    """One schedule entry's context available after tmt serialization."""

    model_config = ConfigDict(extra="forbid")
    plan: str = Field(min_length=1)
    result: str | None = None
    state: str | None = None
    stage: str | None = None
    error_stage: str | None = None
    error_guest_setup_stage: str | None = None
    error_message: str | None = None
    requested_environment: TestingFarmEnvironment | None = None
    provisioned_environment: TestingFarmEnvironment | None = None


class TestingFarmSuiteRequest(BaseModel):
    """One indivisible tmt suite with scoped artifact and guest references."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    id: UUID4 | None = None
    suite: TestingFarmSuiteContext
    guests: dict[str, TestingFarmGuest] = Field(default_factory=dict)
    shared_artifacts: list[RemoteArtifactFile] = Field(
        default_factory=list,
        description=("Limited at runtime by testing_farm.max_shared_artifacts "
                     "and max_total_artifacts."),
    )
    cases: list[TestingFarmCase]

    def shared_artifacts_by_ref(self) -> dict[str, RemoteArtifactFile]:
        """Index shared artifacts by scoped reference, preserving submission order."""
        return {f"shared/{log.name}": log for log in self.shared_artifacts}

    def validate_limits(self, config: TestingFarmConfig) -> None:
        """Count submitted entries, including cached URLs, without exposing inputs."""
        if len(self.shared_artifacts) > config.max_shared_artifacts:
            raise ValueError("testing_farm.max_shared_artifacts exceeded")
        if any(len(case.artifacts) > config.max_artifacts_per_case for case in self.cases):
            raise ValueError("testing_farm.max_artifacts_per_case exceeded")
        total = len(self.shared_artifacts) + sum(len(case.artifacts) for case in self.cases)
        if total > config.max_total_artifacts:
            raise ValueError("testing_farm.max_total_artifacts exceeded")

    @model_validator(mode="after")
    def validate_suite(self) -> "TestingFarmSuiteRequest":
        """Keep identifiers and artifact names unambiguous without dropping cases."""
        ids = [case.case_id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate case_id")
        if not self.cases and not any((
            self.suite.state == "error",
            self.suite.result in ("failed", "error"),
            self.suite.error_stage,
            self.suite.error_guest_setup_stage,
            self.suite.error_message,
        )):
            raise ValueError("Zero cases require a suite failure")
        artifact_groups = [self.shared_artifacts, *(case.artifacts for case in self.cases)]
        for group in artifact_groups:
            names = [log.name for log in group]
            if len(names) != len(set(names)):
                raise ValueError("Duplicate artifact names in one scope")
        shared = self.shared_artifacts_by_ref().keys()
        for case in self.cases:
            if case.guest_name is not None and case.guest_name not in self.guests:
                raise ValueError("Unknown case guest_name")
            allowed = shared | {f"case/{case.case_id}/{log.name}" for log in case.artifacts}
            for check in (*case.checks, *case.subresults):
                if any(ref not in allowed for ref in check.artifact_refs):
                    raise ValueError("Check artifact_refs must reference own or shared artifacts")
        return self


class KojiAnalysisRequest(BaseModel):
    """Request an analysis of a build from a configured Koji instance."""

    model_config = ConfigDict(
        hide_input_in_errors=True, extra="forbid", populate_by_name=True
    )
    id: UUID4 | None = None
    koji_instance: str = Field(alias="kojiInstance", min_length=1)
    task_id: int = Field(alias="taskId", gt=0)


class JobHook(BaseModel):
    """Model of Job Hook events sent from GitLab.
    Full details of the specification are available at
    https://docs.gitlab.com/user/project/integrations/webhook_events/#job-events
    This model implements only the fields that we care about. The webhook
    sends many more fields that we will ignore."""

    # The unique job ID on this GitLab instance.
    build_id: int

    # The identifier of the job. We only care about 'build_rpm' and
    # 'build_centos_stream_rpm' jobs.
    build_name: str = Field(pattern=r"^build.*rpm$")

    # Failed jobs are analyzed, successful jobs resolve prior comments.
    build_status: str = Field(pattern=r"^(?:failed|success)$")

    # The kind of webhook message. We are only interested in 'build' messages
    # which represents job tasks in a pipeline.
    object_kind: str = Field(pattern=r"^build$")

    # The unique ID of the enclosing pipeline on this GitLab instance.
    pipeline_id: int

    # The unique ID of the project triggering this event
    project_id: int


class Explanation(BaseModel):
    """Model of snippet or general artifact explanation from Log Detective"""

    text: str

    def __str__(self):
        """Return text of the Explanation"""
        return self.text


class Solution(BaseModel):
    """Proposed solution to the issue Log Detective found."""

    text: str

    def __str__(self):
        """Return text of the Solution"""
        return self.text


class Snippet(BaseModel):
    """Model for snippets created by extractors.

    text: original snippet text
    line_number: location of snippet in the original build artifact
    source_file: name of the original build artifact
    """

    text: str
    line_number: int
    source_file: Optional[str]


class AnalyzedSnippet(Snippet):
    """Model for extracted snippets with an attached description.

    snippet_analysis: description from the LLM
    """

    snippet_analysis: str


class AgentResponse(BaseModel):
    """Model for the final agent response, containing explanation,
    proposed solution and a flag indicating if any issue has been found.

    explanation: Explanation
    solution: Proposed solution to the detected issue
    no_issue_found: Set to true if no issue was detected
    """

    explanation: Explanation
    solution: Optional[Solution] = None
    no_issue_found: bool = False


class APIResponse(AgentResponse):
    """Model of data returned by Log Detective API

    explanation: Plain text explanation
    snippets: List of extracted snippets
    solution: Optional plain text solution to the detected issue
    no_issue_found: Set to true if no issue was detected
    """

    explanation: str
    solution: Optional[str] = None
    snippets: Optional[List[Union[AnalyzedSnippet, Snippet]]] = None


# A location may have distinct snippets from multiple extractors.
TestingFarmEvidenceIndex = dict[str, list[Snippet]]


class TestingFarmAgentDiagnosis(BaseModel):
    """One diagnosis; evidence is attached by the application, not the model."""

    explanation: str | None = None
    solution: str | None = None
    no_issue_found: bool = False


class TestingFarmAgentCase(TestingFarmAgentDiagnosis):
    """A diagnosis for an identified testcase."""

    case_id: str


class TestingFarmAgentOutput(BaseModel):
    """Agent output; duplicate and unknown IDs are checked against the request."""

    cases: list[TestingFarmAgentCase] = Field(default_factory=list)
    suite_fallback: TestingFarmAgentDiagnosis | None = None


class TestingFarmCaseResponse(APIResponse):
    """Own snippets inline, with file references to suite-level shared variants."""

    shared_snippet_refs: list[str] = Field(default_factory=list)


class TestingFarmCaseOutcome(BaseModel):
    """A case's successful analysis or safe retrieval/output error."""

    status: Literal["done", "error"]
    analysis: TestingFarmCaseResponse | None = None
    error: "TaskError | None" = None

    @model_validator(mode="after")
    def validate_outcome(self) -> "TestingFarmCaseOutcome":
        """A case publishes exactly one analysis or error."""
        if (self.status == "done") != (self.analysis is not None) or (
            (self.status == "error") != (self.error is not None)
        ):
            raise ValueError("Case outcome must have only its matching analysis or error")
        return self


class TestingFarmRetrievalWarning(BaseModel):
    """Safe diagnostic for an unavailable namespaced artifact."""

    code: str
    source_file: str
    message: str


class TestingFarmSuiteResponse(BaseModel):
    """Terminal per-case result, or one pre-test suite fallback."""

    cases: dict[str, TestingFarmCaseOutcome] = Field(default_factory=dict)
    suite_fallback: TestingFarmCaseResponse | None = None
    shared_snippets: TestingFarmEvidenceIndex = Field(default_factory=dict)
    retrieval_warnings: list[TestingFarmRetrievalWarning] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_shared_references(self) -> "TestingFarmSuiteResponse":
        """Never publish or decode references absent from the shared evidence index."""
        analyses = [outcome.analysis for outcome in self.cases.values()]
        analyses.append(self.suite_fallback)
        for analysis in analyses:
            if analysis is not None and any(
                ref not in self.shared_snippets for ref in analysis.shared_snippet_refs
            ):
                raise ValueError("Unknown shared snippet reference")
        return self


class TaskMetadata(BaseModel):
    """Base model for validated, task-specific metadata persisted as JSON."""

    model_config = ConfigDict(extra="forbid")


class KojiTaskMetadata(TaskMetadata):
    """Metadata required to construct the public result of a Koji task."""

    task_id: int
    log_file_name: str


class KojiResponse(BaseModel):
    """Model of data returned by Log Detective API when called when a Koji build
    analysis is requested. Contains list of reponses to prompts for individual
    snippets.
    """

    task_id: int
    log_file_name: str
    response: APIResponse


class AnalysisState(str, enum.Enum):
    """Lifecycle labels for an analysis operation."""

    SCHEDULED = "scheduled"
    IN_PROGRESS = "in_progress"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    DONE = "done"
    ERROR = "error"


class TaskType(str, enum.Enum):
    """Kinds of durable work dispatched through Procrastinate."""

    GENERIC = "generic"
    KOJI = "koji"
    GITLAB = "gitlab"
    TFT_SUITE = "tft_suite"
    RESOLVE_GITLAB_THREADS = "resolve_gitlab_threads"


class TaskError(BaseModel):
    """Safe public error information for an asynchronous task."""

    code: str
    message: str


class TaskResponse(BaseModel):
    """Stable response envelope used from admission through termination."""

    model_config = ConfigDict(populate_by_name=True)
    id: UUID
    task_type: TaskType = Field(alias="taskType")
    created_at: datetime.datetime = Field(alias="createdAt")
    status: AnalysisState
    error: TaskError | None = None
    result: KojiResponse | TestingFarmSuiteResponse | APIResponse | None = None


class InferenceConfig(BaseModel):  # pylint: disable=too-many-instance-attributes
    """Model for inference configuration of logdetective server."""

    max_tokens: int = -1
    api_timeout: float = 30.0
    # Format: "provider:model_id", e.g. "openai:gpt-4o", "vertexai:gemini-2.0-flash"
    model: str = "openai:default-model"
    temperature: NonNegativeFloat = DEFAULT_TEMPERATURE
    system_role: str = SYSTEM_ROLE_DEFAULT
    allow_parallel_tool_calls: bool = False
    total_max_retries: int = 10
    max_retries_per_step: int = 3
    # Provider-specific settings passed to the beeai backend via the settings dict.
    # Keys are beeai internal setting names (e.g. api_key, base_url, vertex_project, ...).
    provider_settings: dict[str, Any] = {}
    # Retry settings for transient LLM API errors (timeouts, rate limits).
    # Uses exponential backoff (with jitter). Set retry_max_tries to 1 to disable.
    retry_max_tries: int = 3
    retry_max_time: int = 120


class ExtractorConfig(BaseModel):
    """Model for extractor configuration of logdetective server."""

    max_clusters: int = 8
    verbose: bool = False
    max_snippet_len: int = Field(
        description="Maximum length of extracted snippets",
        ge=MINIMUM_SNIPPET_TRUNCATION_LEN,
        default=2000
    )
    csgrep: bool = False
    csgrep_timeout: float = 1.0
    python_traceback: bool = False

    @field_validator("csgrep", mode="before")
    @classmethod
    def verify_csgrep(cls, v: bool):
        """Verify presence of csgrep binary if csgrep extractor is requested."""
        if not v:
            return v
        try:
            result = sp.run(
                ["csgrep", "--version"],
                text=True,
                check=True,
                shell=False,
                capture_output=True,
                timeout=1.0,
            )
        except (FileNotFoundError, sp.TimeoutExpired, sp.CalledProcessError) as ex:
            raise ValueError(f"Required binary `csgrep` was not found in path: {ex}") from ex
        if result.returncode == 0:
            return v
        raise ValueError(f"Issue was encountered while calling `csgrep`: {result.stderr}")


class GitLabInstanceConfig(BaseModel):  # pylint: disable=too-many-instance-attributes
    """Model for GitLab configuration of logdetective server."""

    name: str
    url: str = "https://gitlab.com"
    # Path to API of the gitlab instance, assuming `url` as prefix.
    api_path: str = "/api/v4"
    api_token: Optional[str] = None

    # This is a list to support key rotation.
    # When the key is being changed, we will add the new key as a new entry in
    # the configuration and then remove the old key once all of the client
    # webhook configurations have been updated.
    # If this option is left empty or unspecified, all requests will be
    # considered authorized.
    webhook_secrets: Optional[List[str]] = None

    timeout: float = 5.0

    # Maximum size of artifacts.zip (default: 50 MiB)
    # In config, the unit is in MiB, but this max_artifact_size attribute will be in bytes
    max_artifact_size: int = DEFAULT_MAXIMUM_ARTIFACT_MIB * 1024**2

    @field_validator("max_artifact_size", mode="before")
    @classmethod
    def megabytes_to_bytes(cls, v: Any):
        """Convert max_artifact_size from megabytes to bytes."""
        return (v if isinstance(v, int) else DEFAULT_MAXIMUM_ARTIFACT_MIB) * 1024**2


class GitLabConfig(BaseModel):
    """Model for GitLab configuration of logdetective server."""

    instances: Dict[str, GitLabInstanceConfig] = {}

    @model_validator(mode="before")
    @classmethod
    def set_gitlab_instance_configs(cls, data: Any):
        """Initialize configuration for each GitLab instance"""
        if not isinstance(data, dict):
            return data

        instances = {}
        for instance_name, instance_data in data.items():
            instance = GitLabInstanceConfig(name=instance_name, **instance_data)
            instances[instance.url] = instance

        return {"instances": instances}


class KojiInstanceConfig(BaseModel):
    """Model for Koji configuration of logdetective server."""

    name: str = ""
    xmlrpc_url: str = "https://koji.fedoraproject.org/kojihub"
    tokens: List[str] = []


class KojiConfig(BaseModel):
    """Model for Koji configuration of logdetective server."""

    instances: Dict[str, KojiInstanceConfig] = {}
    # Timeout of Koji API call
    api_timeout: int = 15
    # Aggregate timeout for all retrieval operations, must be > api_timeout
    retrieval_timeout: float = Field(default=20.0, ge=0)

    # in yaml config, this is given in MiB, but we use bytes in code (same as gitlab)
    max_artifact_size: int = DEFAULT_MAXIMUM_ARTIFACT_MIB * 1024**2

    @field_validator("max_artifact_size", mode="before")
    @classmethod
    def megabytes_to_bytes(cls, v: Any):
        """Convert max_artifact_size from megabytes to bytes."""
        return (v if isinstance(v, int) else DEFAULT_MAXIMUM_ARTIFACT_MIB) * 1024**2

    @model_validator(mode="before")
    @classmethod
    def set_koji_instance_configs(cls, data: Any):
        """Initialize configuration for each Koji instance."""
        if isinstance(data, dict):
            instances = {}
            for instance_name, instance_data in data.get("instances", {}).items():
                instances[instance_name] = KojiInstanceConfig(
                    name=instance_name, **instance_data
                )
            data["instances"] = instances
        return data


class LogConfig(BaseModel):
    """Logging configuration"""

    name: str = "logdetective"
    level_stream: str | int = "INFO"
    level_file: str | int = "INFO"
    path: str | None = None
    format: str = "%(levelname)s:%(name)s:%(asctime)s:%(message)s"
    datefmt: str = "%Y-%m-%d %H:%M:%S"


# Upstream references for these protective defaults are linked beside the
# ranges in docs/api.md; deployments must replace them with their actual CIDRs.
DEFAULT_SSRF_BLOCKED_CLUSTER_CIDRS = (
    "10.96.0.0/12",  # Kubernetes Service
    "172.30.0.0/16",  # OpenShift Service
    "10.128.0.0/14",  # OpenShift Pod
    "10.0.0.0/16",  # Common OpenShift node network
    "100.64.0.0/16",  # OpenShift OVN internal
    "100.88.0.0/16",  # OpenShift OVN internal
)


def normalize_ssrf_hostname(hostname: str) -> str:
    """Canonicalize an exact DNS hostname for the SSRF allow-list.

    A single terminal dot and DNS case are insignificant; IP literals, wildcard
    patterns, and malformed DNS labels are not valid allow-list entries.
    """
    if not isinstance(hostname, str) or not hostname:
        raise ValueError("SSRF allowed hostname must be a non-empty DNS name")
    name = hostname.removesuffix(".").lower()
    if not name or len(name) > 253 or any(
        not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
        for label in name.split(".")
    ):
        raise ValueError("SSRF allowed hostname must be a valid DNS name")
    try:
        ipaddress.ip_address(name)
    except ValueError:
        try:
            # inet_aton also recognizes legacy IPv4 forms such as 127.1 and
            # 0x7f000001, which a system resolver may interpret as literals.
            socket.inet_aton(name)
        except OSError:
            return name
    raise ValueError("SSRF allowed hostname must not be an IP address")


class SSRFProtectionConfig(BaseModel):
    """Policy for user-supplied remote log downloads."""

    allowed_hostnames: list[str] = Field(default_factory=list)
    # Replacing this list, including with [], replaces every protective default.
    blocked_cluster_cidrs: list[IPvAnyNetwork] = Field(
        default_factory=lambda: [
            ipaddress.ip_network(cidr) for cidr in DEFAULT_SSRF_BLOCKED_CLUSTER_CIDRS
        ]
    )

    @field_validator("allowed_hostnames")
    @classmethod
    def validate_allowed_hostnames(cls, hostnames: list[str]) -> list[str]:
        """Reject ambiguous entries and store normalized exact DNS names."""
        return [normalize_ssrf_hostname(hostname) for hostname in hostnames]


class GeneralConfig(BaseModel):
    """General config options for Log Detective"""

    packages: List[str] = []
    excluded_packages: List[str] = []
    sentry_dsn: HttpUrl | None = None
    # max_artifact_size in config.yml is in MiBs, here (GeneralConfig class) is in bytes
    max_artifact_size: int = DEFAULT_MAXIMUM_ARTIFACT_MIB * 1024**2
    # Enables SSRF address checks for user-supplied generic and Testing Farm remote-log URLs.
    block_localhost_urls: bool = True
    ssrf_protection: SSRFProtectionConfig = Field(default_factory=SSRFProtectionConfig)
    generate_solution: bool = True
    delay_artifact_download: bool = False
    log_source_request_timeout: float = Field(default=10, gt=0)
    # Timeout for execution of analysis in seconds
    analysis_timeout: int = Field(default=1200, gt=0)
    annotation_lookup_tool: bool = False
    max_annotations: int = 3
    # Limits onnxruntime intra/inter-op threads per embedding model instance.
    # Each gunicorn worker loads its own model, so with many workers this
    # must stay low to avoid exhausting the process/thread limit.
    embedding_model_threads: PositiveInt = 4

    @field_validator("max_artifact_size", mode="before")
    @classmethod
    def megabytes_to_bytes(cls, v: Any):
        """Convert max_artifact_size from megabytes to bytes."""
        return (v if isinstance(v, int) else DEFAULT_MAXIMUM_ARTIFACT_MIB) * 1024**2


class TaskQueueConfig(BaseModel):
    """Log Detective policy layered over Procrastinate's worker mechanics."""

    retry_after: int = Field(default=5, ge=1)
    concurrency: int = Field(default=1, ge=1)
    retention_days: int = Field(default=30, ge=1)
    shutdown_graceful_timeout: float = Field(default=30, gt=0)
    stalled_worker_timeout: float = Field(default=30, gt=0)


class Config(BaseModel):
    """Model for configuration of logdetective server."""

    log: LogConfig = Field(default_factory=LogConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    # TODO(jpodivin): Extend to work with multiple extractor configs
    extractor: ExtractorConfig = Field(default_factory=ExtractorConfig)
    gitlab: GitLabConfig = Field(default_factory=GitLabConfig)
    koji: KojiConfig = Field(default_factory=KojiConfig)
    general: GeneralConfig = Field(default_factory=GeneralConfig)
    task_queue: TaskQueueConfig = Field(default_factory=TaskQueueConfig)
    testing_farm: TestingFarmConfig = Field(default_factory=TestingFarmConfig)
    prompts: PromptConfig = Field(default_factory=PromptConfig)

    @field_validator("prompts", mode="before")
    @classmethod
    def make_prompts_optional(cls, v: Any) -> Any:
        """Convert undefined into an empty dict."""
        return {} if v is None else v


class MetricsData(BaseModel):
    """Requested metrics"""

    endpoint: str
    period_start: list[datetime.datetime]
    total_count: list[int]
    average_response_time: list[float | None]
    average_response_len: list[float | None]
    average_completion_time: list[float | None]


class MetricResponse(BaseModel):
    """Requested metrics"""

    metrics: list[MetricsData]


class ContributionSnippet(BaseModel):
    """Annotated log snippet from the user contribution to logdetective.com."""
    text: str = Field(min_length=1)
    user_comment: str = Field(min_length=1)


class ContributionLog(BaseModel):
    """Log file entry containing annotated snippets."""
    snippets: list[ContributionSnippet] = []

    @field_validator("snippets", mode="before")
    @classmethod
    def filter_invalid_snippets(cls, v):
        """Keep only well-formed snippet dicts; silently drop the rest."""
        if not isinstance(v, list):
            return []
        return [
            i for i in v if isinstance(i, dict) and i.get("text") and i.get("user_comment")
        ]


class ContributionBuild(BaseModel):
    """User contribution from logdetective.com with annotated build failure and snippets."""
    fail_reason: str = Field(min_length=1)
    how_to_fix: str = Field(min_length=1)
    logs: dict[str, ContributionLog]

    @field_validator("logs", mode="before")
    @classmethod
    def filter_invalid_log_entries(cls, v):
        """Keep only valid log entries; silently drop the rest."""
        if not isinstance(v, dict):
            raise ValueError("logs must be a dict")
        return {k: entry for k, entry in v.items() if isinstance(entry, dict)}

    @model_validator(mode="after")
    def check_has_valid_snippets(self) -> "ContributionBuild":
        """We need at least 1 valid snippet in a contribution to be able to look up anything."""
        if sum(len(entry.snippets) for entry in self.logs.values()) == 0:
            raise ValueError("no valid snippets found")
        return self
