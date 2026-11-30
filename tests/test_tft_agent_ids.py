"""Final-answer validation within the real Testing Farm agent loop."""

import asyncio
import json
from contextvars import ContextVar

import pytest
from beeai_framework.agents.errors import AgentError
from litellm.types.utils import ModelResponse

from logdetective.agents.testing_farm_analysis import analyze_testing_farm_suite
from logdetective.config import SERVER_CONFIG, get_chat_model
from logdetective.models import InferenceConfig, TestingFarmSuiteRequest as TFTSuiteRequest


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["duplicate", "sibling", "ineligible", "exhaust"])
async def test_suite_corrects_case_ids(monkeypatch, invalid):
    """Two simultaneous suites each receive their own validation feedback."""
    current_suite = ContextVar("current_suite")
    requests = {"left": [], "right": []}
    monkeypatch.setattr(SERVER_CONFIG.general, "annotation_lookup_tool", False)
    monkeypatch.setattr(SERVER_CONFIG.inference, "total_max_retries", 1)
    monkeypatch.setattr(SERVER_CONFIG.inference, "max_retries_per_step", 1)

    async def complete(messages, **_kwargs):
        case_id = current_suite.get()
        history = requests[case_id]
        history.append(messages)
        ids = [case_id]
        if len(history) == 1 or invalid == "exhaust":
            ids = {
                "duplicate": [case_id, case_id], "ineligible": ["no-log"],
                "sibling": ["right" if case_id == "left" else "left"],
                "exhaust": [f"unknown-{len(history)}"],
            }[invalid]
        answer = {"cases": [{"case_id": value, "explanation": "cause"} for value in ids]}
        content = json.dumps({"name": "final_answer", "parameters": answer})
        return ModelResponse(choices=[{
            "message": {"role": "assistant", "content": content}, "finish_reason": "stop",
        }])

    monkeypatch.setattr("beeai_framework.adapters.litellm.chat.acompletion", complete)
    model = get_chat_model(InferenceConfig(
        model="openai:gpt-4o", provider_settings={"api_key": "unused"},
    ))

    async def analyze(case_id):
        current_suite.set(case_id)
        request = TFTSuiteRequest(suite={"plan": "/plan"}, cases=[
            {"case_id": value, "name": value, "result": "failed"} for value in (case_id, "no-log")
        ])
        operation = analyze_testing_farm_suite(
            {}, model, request, eligible_case_ids={case_id},
            deadline=asyncio.get_running_loop().time() + 30,
        )
        if invalid == "exhaust":
            with pytest.raises(AgentError, match="global retries"):
                await operation
        else:
            output, _ = await operation
            assert [case.case_id for case in output.cases] == [case_id]
        first, second = requests[case_id]
        feedback = f"Use only these eligible case IDs, at most once each: {[case_id]}"
        assert feedback not in str(first)
        assert any(feedback in str(message.get("content", "")) for message in second)

    await asyncio.gather(analyze("left"), analyze("right"))
