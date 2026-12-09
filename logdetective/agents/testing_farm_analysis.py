"""One agent invocation (with whole-suite transient retries) per Testing Farm suite."""

from itertools import chain

from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.agents.requirement.events import RequirementAgentStartEvent
from beeai_framework.context import RunContext
from beeai_framework.emitter import EmitterOptions, EventMeta
from beeai_framework.tools.errors import ToolInputValidationError
from pydantic import ValidationError
from beeai_framework.backend import ChatModel
from beeai_framework.memory import UnconstrainedMemory
from beeai_framework.cache import UnconstrainedCache

from logdetective.agents.common import (
    AnalysisAttempt, analysis_attempt, build_tool_setup, inference_retry, run_agent,
)
from logdetective.agents.tools import DrainExtractorTool, ExtractorTool
from logdetective.config import SERVER_CONFIG, SKIP_SNIPPETS_CONFIG, get_prompt_manager
from logdetective.models import (
    Snippet, TestingFarmAgentOutput, TestingFarmEvidenceIndex, TestingFarmSuiteRequest,
)
from logdetective.utils import run_blocking


async def _preextract_suite_evidence(
    artifacts: dict[str, str], attempt: AnalysisAttempt,
) -> dict[str, Snippet]:
    """Extract each log within the attempt budget, joining any active thread."""
    evidence: dict[str, Snippet] = {}
    for name, content in artifacts.items():
        attempt.check_deadline()
        extractor = DrainExtractorTool(
            extractor_config=SERVER_CONFIG.extractor,
            available_artifacts={name: content},
            skip_snippets=SKIP_SNIPPETS_CONFIG,
            options={"cache": UnconstrainedCache()},
        )
        snippets = await run_blocking(extractor.extractor, content, filename=name)
        attempt.check_deadline()
        for line, snippet_text in snippets:
            evidence[f"{name}:{line}"] = Snippet(
                text=snippet_text, line_number=line, source_file=name
            )
    return evidence


def _collect_suite_evidence(
    preextracted: dict[str, Snippet], extractors: list[ExtractorTool],
) -> TestingFarmEvidenceIndex:
    """Retain every distinct variant at a location without changing the retry baseline."""
    evidence: TestingFarmEvidenceIndex = {}
    for snippet in chain(
        preextracted.values(),
        chain.from_iterable(tool.extracted_snippets for tool in extractors),
    ):
        variants = evidence.setdefault(f"{snippet.source_file}:{snippet.line_number}", [])
        if not any(existing.text == snippet.text for existing in variants):
            variants.append(snippet)
    return evidence


def _validate_suite_answer(eligible_ids: set[str], *, has_cases: bool):
    """Attach validation to the run-local final answer before it can complete the agent."""
    async def validate(context: RunContext) -> None:
        # Run before the tool handler, not in an emitter callback: BeeAI wraps
        # callback exceptions, which would hide the recoverable validation error.
        try:
            answer = TestingFarmAgentOutput.model_validate(context.run_params["input"])
        except ValidationError as exc:
            raise ToolInputValidationError("Invalid final answer format", cause=exc) from exc
        fallback = answer.suite_fallback
        if not has_cases:
            if answer.cases or fallback is None or not (fallback.explanation or "").strip():
                raise ToolInputValidationError(
                    "Leave cases empty and provide suite_fallback with a nonblank explanation."
                )
            return
        if fallback is not None:
            raise ToolInputValidationError(
                f"Put diagnoses in cases using eligible case IDs {sorted(eligible_ids)}; "
                "omit suite_fallback or set it to null."
            )
        ids = [case.case_id for case in answer.cases]
        if len(ids) != len(set(ids)) or not eligible_ids.issuperset(ids):
            raise ToolInputValidationError(
                f"Use only these eligible case IDs, at most once each: {sorted(eligible_ids)}"
            )

    async def attach(event: RequirementAgentStartEvent, _meta: EventMeta) -> None:
        event.request.final_answer.middlewares.append(validate)

    async def watch_agent(context: RunContext) -> None:
        context.emitter.on("start", attach, EmitterOptions(once=True))

    return watch_agent


async def _run_suite_attempt(
    artifacts: dict[str, str], chat_model: ChatModel,
    request: TestingFarmSuiteRequest, evidence: dict[str, Snippet],
    eligible_case_ids: set[str],
    attempt: AnalysisAttempt,
) -> tuple[TestingFarmAgentOutput, TestingFarmEvidenceIndex]:
    """Rebuild agent/tool state for a transient retry of the entire suite."""
    setup = await build_tool_setup(
        artifacts, require_drain=False, include_annotation=False,
        preextracted_evidence=bool(evidence),
    )
    attempt.check_deadline()
    drain = next(
        (tool for tool in setup.extractors if isinstance(tool, DrainExtractorTool)), None
    )
    if drain is not None:
        drain.extracted_snippets.extend(evidence.values())
    prompts = get_prompt_manager()
    agent = RequirementAgent(
        llm=chat_model, memory=UnconstrainedMemory(),
        name="testing-farm-suite-agent",
        middlewares=[_validate_suite_answer(eligible_case_ids, has_cases=bool(request.cases))],
        instructions=prompts.testing_farm_system_prompt,
        role=SERVER_CONFIG.inference.system_role,
        tools=setup.tools, requirements=setup.requirements,
    )
    prompt = prompts.testing_farm_suite_start_prompt(
        request, [snippet.model_dump() for snippet in evidence.values()],
        {tool.name for tool in setup.tools}, set(artifacts), eligible_case_ids,
    )
    output = await run_agent(agent, prompt, TestingFarmAgentOutput, attempt=attempt)
    return output, _collect_suite_evidence(evidence, setup.extractors)


async def analyze_testing_farm_suite(
    artifacts: dict[str, str], chat_model: ChatModel,
    request: TestingFarmSuiteRequest,
    *, eligible_case_ids: set[str],
    deadline: float,
) -> tuple[TestingFarmAgentOutput, TestingFarmEvidenceIndex]:
    """Diagnose eligible IDs in one run with every submitted case as context."""
    # Cache even an empty baseline across retries, but never across suites.
    evidence = None
    async for retry_attempt in inference_retry.copy():
        with retry_attempt:
            async with analysis_attempt(deadline) as attempt:
                if evidence is None:
                    evidence = await _preextract_suite_evidence(artifacts, attempt)
                attempt.check_deadline()
                return await _run_suite_attempt(
                    artifacts, chat_model, request, evidence, eligible_case_ids, attempt,
                )
