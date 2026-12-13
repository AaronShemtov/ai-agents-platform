"""Files through the Telegram front door: what is taken, what is refused, what goes back.

Driven with real `Update` objects, so python-telegram-bot's own parsing of photos,
documents and albums — and its routing of a reply into a topic — is what is tested,
against a fake bot that serves downloads and records what was sent.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from telegram import Update

from agentcore.attachments import ATTACHMENTS_KEY, OutgoingFile
from agentcore.config import Settings
from agentcore.memory import MemoryStore
from agentcore.ui import TelegramUI

GROUP = -1001234567890
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


class FakeFile:
    def __init__(self, data: bytes) -> None:
        self._data = data

    async def download_as_bytearray(self) -> bytearray:
        return bytearray(self._data)


class FakeBot:
    defaults = None

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.files = files or {}
        self.downloaded: list[str] = []
        self.sent: list[dict[str, Any]] = []
        self.documents: list[dict[str, Any]] = []

    async def get_file(self, file_id: str) -> FakeFile:
        self.downloaded.append(file_id)
        return FakeFile(self.files[file_id])

    async def send_message(self, **kwargs: Any) -> SimpleNamespace:
        self.sent.append(kwargs)
        return SimpleNamespace(message_id=1000 + len(self.sent))

    async def send_document(self, **kwargs: Any) -> SimpleNamespace:
        self.documents.append(kwargs)
        return SimpleNamespace(message_id=2000 + len(self.documents))

    async def edit_message_text(self, **kwargs: Any) -> None:
        return None

    async def delete_message(self, **kwargs: Any) -> None:
        return None


class FakeStore:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    async def history(self, **_kwargs: Any) -> list[dict[str, Any]]:
        return []

    async def append(self, *, message: dict[str, Any], **_kwargs: Any) -> None:
        self.rows.append(message)

    async def facts(self, **_kwargs: Any) -> list:
        return []

    async def conversations(self, **_kwargs: Any) -> list:
        return []


class FakeLoop:
    max_steps = 5

    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []
        self.files: list[OutgoingFile] = []
        self.gate: asyncio.Event | None = None

    async def run(self, *, chat, user_text, user_message=None, files=False, **_kwargs: Any):
        self.runs.append({"text": user_text, "message": user_message, "files": files})
        chat.append(user_message or {"role": "user", "content": user_text})
        if self.gate is not None:
            await self.gate.wait()
        chat.append({"role": "assistant", "content": "ответ"})
        return SimpleNamespace(text="ответ", files=self.files)


def make_ui() -> tuple[TelegramUI, FakeLoop, FakeStore]:
    loop, store = FakeLoop(), FakeStore()
    profile = SimpleNamespace(
        id="lead", name="Lead", description="", model=None, tool_allowed=lambda _n: True
    )
    ui = TelegramUI(
        settings=Settings(telegram_allowed_users="42"),
        profile=profile,
        agent_loop=loop,
        memory=MemoryStore(),
        store=store,
    )
    ui.ALBUM_WAIT = 0
    return ui, loop, store


def update(bot: FakeBot, *, message_id: int = 10, thread: int | None = None, **fields: Any) -> Update:
    message: dict[str, Any] = {
        "message_id": message_id,
        "date": 1_700_000_000,
        "chat": {"id": GROUP, "type": "supergroup", "title": "agents", "is_forum": True},
        "from": {"id": 42, "is_bot": False, "first_name": "A"},
        **fields,
    }
    if thread is not None:
        message["message_thread_id"] = thread
        message["is_topic_message"] = True
    return Update.de_json({"update_id": message_id, "message": message}, bot)


def photo(file_id: str = "big", size: int = 5_000) -> list[dict[str, Any]]:
    return [
        {"file_id": "small", "file_unique_id": "s", "width": 90, "height": 90, "file_size": 500},
        {"file_id": file_id, "file_unique_id": file_id, "width": 1280, "height": 960, "file_size": size},
    ]


def document(file_id: str, name: str, mime: str = "", size: int = 100) -> dict[str, Any]:
    return {"file_id": file_id, "file_unique_id": file_id, "file_name": name,
            "mime_type": mime, "file_size": size}


def ctx(bot: FakeBot) -> SimpleNamespace:
    return SimpleNamespace(bot=bot, args=[])


def texts(bot: FakeBot) -> list[str]:
    return [m["text"] for m in bot.sent]


# -- taking files ---------------------------------------------------------------------


async def test_a_photo_reaches_the_model_with_its_caption() -> None:
    ui, loop, _ = make_ui()
    bot = FakeBot({"big": PNG})
    await ui.on_files(update(bot, photo=photo(), caption="что на фото?"), ctx(bot))
    assert bot.downloaded == ["big"]  # the largest size, not the thumbnail
    [run] = loop.runs
    assert run["text"] == "что на фото?"
    assert run["files"] is True
    assert run["message"]["content"].startswith("что на фото?")
    [image] = run["message"][ATTACHMENTS_KEY]
    assert image["kind"] == "image"


async def test_a_text_file_without_a_caption_is_read_into_the_message() -> None:
    ui, loop, _ = make_ui()
    bot = FakeBot({"d1": b"replicas: 1\n"})
    await ui.on_files(update(bot, document=document("d1", "deploy.yaml")), ctx(bot))
    [run] = loop.runs
    assert "replicas: 1" in run["message"]["content"]
    assert ATTACHMENTS_KEY not in run["message"]


async def test_a_voice_message_is_answered_without_a_turn() -> None:
    ui, loop, _ = make_ui()
    bot = FakeBot()
    voice = {"file_id": "v", "file_unique_id": "v", "duration": 3}
    await ui.on_files(update(bot, voice=voice), ctx(bot))
    assert loop.runs == []
    assert any("Голосовые" in t for t in texts(bot))
    assert bot.downloaded == []


async def test_a_file_over_20_mb_is_refused_without_downloading_it() -> None:
    ui, loop, _ = make_ui()
    bot = FakeBot()
    big = document("d2", "dump.sql", size=25 * 1024 * 1024)
    await ui.on_files(update(bot, document=big), ctx(bot))
    assert loop.runs == [] and bot.downloaded == []
    assert any("20 МБ" in t for t in texts(bot))


async def test_a_format_it_cannot_read_says_what_to_send_instead() -> None:
    ui, loop, _ = make_ui()
    bot = FakeBot()
    await ui.on_files(update(bot, document=document("x", "budget.xlsx")), ctx(bot))
    assert loop.runs == [] and bot.downloaded == []
    assert any("CSV" in t for t in texts(bot))


async def test_an_album_is_answered_as_one_message() -> None:
    ui, loop, _ = make_ui()
    bot = FakeBot({"p1": PNG, "p2": PNG})
    first = update(bot, message_id=11, photo=photo("p1"), media_group_id="g1", caption="сравни")
    second = update(bot, message_id=12, photo=photo("p2"), media_group_id="g1")
    await ui.on_files(first, ctx(bot))
    await ui.on_files(second, ctx(bot))
    await asyncio.gather(*ui._album_tasks)
    [run] = loop.runs
    assert run["text"] == "сравни"
    assert len(run["message"][ATTACHMENTS_KEY]) == 2


async def test_files_sent_while_busy_are_not_taken_and_the_chat_is_not_freed() -> None:
    ui, loop, _ = make_ui()
    bot = FakeBot({"big": PNG, "d1": b"x"})
    loop.gate = asyncio.Event()
    running = asyncio.create_task(
        ui.on_files(update(bot, photo=photo(), caption="первое"), ctx(bot))
    )
    await asyncio.sleep(0.01)
    await ui.on_files(update(bot, message_id=13, document=document("d1", "a.txt")), ctx(bot))
    assert any("занят" in t for t in texts(bot))
    assert GROUP in ui._running  # the first turn still holds the chat
    loop.gate.set()
    await running
    assert len(loop.runs) == 1
    assert GROUP not in ui._running


# -- what is stored -------------------------------------------------------------------


async def test_the_stored_message_keeps_the_text_and_says_the_files_are_not_kept() -> None:
    ui, _, store = make_ui()
    bot = FakeBot({"big": PNG})
    await ui.on_files(update(bot, photo=photo(), caption="что на фото?"), ctx(bot))
    user = store.rows[0]
    assert ATTACHMENTS_KEY not in user
    assert user["content"].startswith("что на фото?")
    assert "сами файлы в истории не хранятся" in user["content"]


# -- sending files back ---------------------------------------------------------------


async def test_a_file_the_agent_sent_arrives_after_the_answer_in_the_topic() -> None:
    ui, loop, _ = make_ui()
    loop.files = [OutgoingFile("deploy.yaml", b"replicas: 1\n", "манифест")]
    bot = FakeBot()
    await ui.on_message(update(bot, text="сделай манифест", thread=7), ctx(bot))
    [doc] = bot.documents
    assert doc["filename"] == "deploy.yaml"
    assert doc["document"] == b"replicas: 1\n"
    assert doc["caption"] == "манифест"
    assert doc["message_thread_id"] == 7
    assert loop.runs[0]["files"] is True


async def test_a_text_message_is_still_a_plain_turn() -> None:
    ui, loop, _ = make_ui()
    bot = FakeBot()
    await ui.on_message(update(bot, text="привет"), ctx(bot))
    [run] = loop.runs
    assert run["message"] is None
    assert run["text"] == "привет"
