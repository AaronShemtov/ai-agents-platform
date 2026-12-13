"""The loop's side of files: sending one back, and a file the model will not take.

files__send is dispatched by the loop itself, into an outbox the front door empties
after the answer. A refused image or PDF must not stay in the transcript, where it would
be sent and refused again on every step and every turn: it is replaced by a note and the
step asked again, once.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agentcore.attachments import ATTACHMENTS_KEY, Incoming, user_message
from agentcore.config import Settings
from agentcore.llm.base import LLMError, LLMResponse, ToolCall
from agentcore.localtools import SEND_FILE
from agentcore.loop import AgentLoop
from agentcore.memory import ChatMemory
from agentcore.policy import Decision, Policy


class FakeAudit:
    agent = "lead"

    def turn(self, **_kwargs):
        pass

    def tool_call(self, **_kwargs):
        pass

    def denied(self, **_kwargs):
        pass


class ScriptedLLM:
    """Answers from a script; an exception in it is raised instead of answered."""

    def __init__(self, script):
        self.script = list(script)
        self.requests: list[list[dict]] = []

    async def complete(self, *, model, messages, tools=None):
        self.requests.append([dict(m) for m in messages])
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


class NoPool:
    async def list_tools(self, force_refresh: bool = False):
        return []

    async def call_tool(self, _name, _arguments):  # pragma: no cover - never reached
        raise AssertionError("no remote tool should be called")


def make_loop(script) -> tuple[AgentLoop, ScriptedLLM]:
    llm = ScriptedLLM(script)
    profile = SimpleNamespace(
        id="lead",
        max_steps=5,
        max_tokens_per_turn=100_000,
        system_prompt="s",
        tool_allowed=lambda _name: True,
    )
    loop = AgentLoop(
        profile=profile,
        settings=Settings(telegram_allowed_users="42"),
        llm=llm,
        pool=NoPool(),
        policy=Policy(Settings()),
    )
    return loop, llm


def send_call(**arguments) -> LLMResponse:
    return LLMResponse(
        content=None, tool_calls=[ToolCall(id="c1", name=SEND_FILE, arguments=arguments)]
    )


def run(loop, chat=None, **kwargs):
    return asyncio.run(
        loop.run(
            chat=chat or ChatMemory(chat_id=1),
            user_text=kwargs.pop("user_text", "сделай файл"),
            model="m",
            audit=FakeAudit(),
            **kwargs,
        )
    )


# -- sending a file -------------------------------------------------------------------


def test_a_sent_file_comes_back_with_the_answer() -> None:
    loop, _ = make_loop(
        [
            send_call(filename="deploy.yaml", content="replicas: 1\n", caption="манифест"),
            LLMResponse(content="Готово, манифест в файле."),
        ]
    )
    result = run(loop, files=True)
    assert result.text.startswith("Готово, манифест в файле.")
    [file] = result.files
    assert (file.name, file.data, file.caption) == ("deploy.yaml", b"replicas: 1\n", "манифест")


def test_the_tool_is_offered_only_where_a_file_can_be_sent() -> None:
    loop, _ = make_loop([])
    assert SEND_FILE in asyncio.run(loop.catalog(files=True)).names()
    assert SEND_FILE not in asyncio.run(loop.catalog()).names()


def test_a_turn_without_a_chat_sends_nothing_even_if_the_model_insists() -> None:
    loop, llm = make_loop([send_call(filename="a.txt", content="x"), LLMResponse(content="ok")])
    result = run(loop)
    assert result.files == []
    # The model was told the tool does not exist rather than that a file went out.
    tool_reply = llm.requests[1][-1]
    assert tool_reply["role"] == "tool"
    assert "не существует" in tool_reply["content"]


def test_a_bad_file_is_refused_to_the_model_not_sent() -> None:
    loop, llm = make_loop([send_call(filename="a.txt", content=""), LLMResponse(content="ok")])
    result = run(loop, files=True)
    assert result.files == []
    assert "нужен content" in llm.requests[1][-1]["content"]


def test_sending_a_file_needs_no_button() -> None:
    assert Policy(Settings()).evaluate(SEND_FILE, {"filename": "a"}).decision is Decision.ALLOW


def test_the_lead_may_send_files_and_the_workers_may_not(agents_dir) -> None:
    from agentcore.profiles import load_profile

    assert load_profile("lead", agents_dir).tool_allowed(SEND_FILE)
    assert not load_profile("coder", agents_dir).tool_allowed(SEND_FILE)
    assert not load_profile("reviewer", agents_dir).tool_allowed(SEND_FILE)


# -- a file the model will not take ---------------------------------------------------

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


def photo_message() -> dict:
    message, _ = user_message("что тут?", [Incoming("photo.jpg", "image/jpeg", PNG)])
    return message


def test_a_refused_image_is_replaced_by_a_note_and_the_step_asked_again() -> None:
    loop, llm = make_loop(
        [
            LLMError("BadRequestError: Error code: 400 - {'error': 'Invalid image data'}"),
            LLMResponse(content="Картинку модель не приняла, но вот что я могу сказать."),
        ]
    )
    chat = ChatMemory(chat_id=1)
    result = run(loop, chat=chat, user_message=photo_message())
    assert result.stopped_because == "completed"
    assert len(llm.requests) == 2
    assert result.steps == 1  # the retried step is not counted twice
    asked_again = llm.requests[1][-1]
    assert ATTACHMENTS_KEY not in asked_again
    assert "файлы не переданы модели (photo.jpg)" in asked_again["content"]
    # Out of the transcript itself, so the next turn does not send it again.
    assert ATTACHMENTS_KEY not in chat.messages[0]


def test_a_failure_that_is_not_a_refusal_keeps_the_files() -> None:
    loop, llm = make_loop([LLMError("RateLimitError: Error code: 429 - slow down")])
    chat = ChatMemory(chat_id=1)
    result = run(loop, chat=chat, user_message=photo_message())
    assert result.stopped_because == "llm_error"
    assert len(llm.requests) == 1
    assert ATTACHMENTS_KEY in chat.messages[0]


def test_a_second_refusal_ends_the_turn_instead_of_looping() -> None:
    refusal = LLMError("BadRequestError: Error code: 400 - bad")
    loop, llm = make_loop([refusal, refusal])
    result = run(loop, user_message=photo_message())
    assert result.stopped_because == "llm_error"
    assert len(llm.requests) == 2


def test_the_user_message_the_front_door_built_is_the_one_in_the_transcript() -> None:
    loop, llm = make_loop([LLMResponse(content="вижу")])
    message = photo_message()
    run(loop, user_message=message, user_text="что тут?")
    assert llm.requests[0][-1][ATTACHMENTS_KEY] == message[ATTACHMENTS_KEY]
