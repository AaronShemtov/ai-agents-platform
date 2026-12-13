"""Files on their way out of the client: the shape each endpoint takes, and the line a
model without eyes gets instead.

The part shapes are the ones measured against the live resource on 2026-12-13 (see
attachments.py): images and PDFs answered on both endpoints, on luna, sol and codex.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agentcore.attachments import ATTACHMENTS_KEY, Incoming, user_message
from agentcore.llm.azure import AzureFoundryClient, to_responses_input

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
PDF = b"%PDF-1.4\n<< /Type /Page >>\n%%EOF"


def transcript() -> list[dict]:
    message, _ = user_message(
        "что здесь?",
        [Incoming("a.png", "image/png", PNG), Incoming("r.pdf", "application/pdf", PDF)],
    )
    return [{"role": "system", "content": "s"}, message]


class FakeMessage:
    content = "ok"
    tool_calls = None

    def model_dump(self, **_kwargs):
        return {"role": "assistant", "content": self.content}


class Recorder:
    def __init__(self, reply):
        self.kwargs = None
        self._reply = reply

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return self._reply


def client(*, attachments: bool = True, responses: set[str] | None = None):
    c = AzureFoundryClient(
        base_url="https://example.invalid/openai/v1/",
        api_key="k",
        responses_models=responses or set(),
        attachments=attachments,
    )
    chat = Recorder(
        SimpleNamespace(
            choices=[SimpleNamespace(message=FakeMessage(), finish_reason="stop")], usage=None
        )
    )
    resp = Recorder(SimpleNamespace(output=[], usage=None, status="completed"))
    c._client = SimpleNamespace(chat=SimpleNamespace(completions=chat), responses=resp)
    return c, chat, resp


def test_responses_input_carries_the_files_as_input_parts() -> None:
    instructions, items = to_responses_input(transcript())
    assert instructions == "s"
    [user] = items
    assert [p["type"] for p in user["content"]] == ["input_text", "input_image", "input_file"]
    assert user["content"][2]["filename"] == "r.pdf"


def test_chat_completions_gets_parts_and_no_bookkeeping_key() -> None:
    c, chat, _ = client()
    messages = transcript()
    asyncio.run(c.complete(model="gpt-5.6-sol", messages=messages))
    sent = chat.kwargs["messages"][-1]
    assert ATTACHMENTS_KEY not in sent
    assert [p["type"] for p in sent["content"]] == ["text", "image_url", "file"]
    # The transcript itself still has the files for the next step.
    assert ATTACHMENTS_KEY in messages[-1]


def test_a_backend_without_files_gets_a_line_per_file() -> None:
    c, chat, _ = client(attachments=False)
    asyncio.run(c.complete(model="qwen", messages=transcript()))
    sent = chat.kwargs["messages"][-1]
    assert isinstance(sent["content"], str)
    assert "файлы не переданы модели (a.png, r.pdf)" in sent["content"]


def test_a_responses_model_gets_the_files_on_responses() -> None:
    c, chat, resp = client(responses={"gpt-5.6-luna"})
    asyncio.run(c.complete(model="gpt-5.6-luna", messages=transcript()))
    assert chat.kwargs is None
    [user] = resp.kwargs["input"]
    assert user["content"][1]["type"] == "input_image"
