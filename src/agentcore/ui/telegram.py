"""Telegram front door.

Telegram is the UI, not a tool: the agent never "calls Telegram", it talks *through*
it. So this stays a plain python-telegram-bot application rather than another MCP
server.

Two things here are load-bearing rather than stylistic:

  * `concurrent_updates(True)` — without it the Application handles updates one at a
    time, so /cancel would queue up behind the very turn it is meant to cancel, and
    an approval button press could not be delivered while the loop awaits it.
  * edit throttling — Telegram rate-limits message edits to roughly one per second per
    chat. An unthrottled progress indicator gets the bot flood-limited within a few
    tool calls.
"""

from __future__ import annotations

import asyncio
import contextlib
import html
import json
import logging
import re
import time
import uuid
from typing import Any

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.error import BadRequest, Forbidden, TelegramError
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from agentcore import export, recall
from agentcore.attachments import (
    ATTACHMENTS_KEY,
    MAX_FILE_BYTES,
    Incoming,
    OutgoingFile,
    refusal_for,
    stored_content,
    user_message,
)
from agentcore.audit import AuditLog
from agentcore.config import Settings
from agentcore.localtools import (
    LIST_CONVERSATIONS,
    READ_CONVERSATION,
    SEARCH_CONVERSATIONS,
)
from agentcore.loop import AgentLoop
from agentcore.memory import ChatMemory, ConversationKey, MemoryStore
from agentcore.profiles import AgentProfile
from agentcore.store import AdbStore, StoreUnavailable
from agentcore.ui import tgmd

logger = logging.getLogger(__name__)

# Telegram's hard limit is 4096 characters; leave room for the HTML wrapper.
MAX_MESSAGE = 3800
EDIT_INTERVAL = 1.2  # seconds between progress edits
APPROVAL_TIMEOUT = 600.0  # seconds to wait for a button press

# What Telegram sends a bot for a file, a photo or a recording. Commands never carry
# one, but a caption can start with "/", so they are excluded the same way as for text.
FILE_MESSAGES = (
    filters.PHOTO
    | filters.Document.ALL
    | filters.VOICE
    | filters.AUDIO
    | filters.VIDEO
    | filters.VIDEO_NOTE
    | filters.Sticker.ALL
)

# Telegram's id for the General topic of a forum. It is never a topic in an incoming
# message and sending to it is refused ("message thread not found"), so seeing it
# means "no topic".
GENERAL_TOPIC_ID = 1

# The tools whose results are stored as RECALL_STUB, by the end of the name the model
# called them by: the catalogue may shorten a long name, and these are short.
RECALL_TOOL_SUFFIXES = tuple(
    name.partition("__")[2]
    for name in (SEARCH_CONVERSATIONS, READ_CONVERSATION, LIST_CONVERSATIONS)
)

# What a tool result that read another conversation is stored as. The full text stays
# in this process's transcript; stored, it would be a copy of that conversation's words
# filed under this one, which /new there would not remove and which this conversation
# would replay after every restart.
RECALL_STUB = (
    "[прочитано из других разговоров; текст не сохраняется — если понадобится снова, "
    "перечитай]"
)

# How much of the facts a local model without tools gets, in characters of fact text.
# Its whole prompt is a few hundred tokens of a 1,000-token budget, and the facts are
# the one part of it that grows by itself.
LOCAL_FACTS_CHARS = 600

# Appended to the system prompt inside a topic, after the facts, when the agent cannot
# read the other conversations — no database, a profile without memory__*, a local
# model with no tools. The model otherwise has no way to know the topic is one of
# several, and an empty history in a new topic reads as "we have not talked", which
# invites a guess about what was said elsewhere. When it can read them, recall.RECALL_NOTE
# says so instead.
TOPIC_NOTE = (
    "Этот разговор идёт в отдельной теме группы. Других тем ты не видишь и не "
    "помнишь: если человек ссылается на то, что обсуждали в другой теме, скажи, что "
    "её не видишь, и уточни, что нужно. Факты выше общие для всех тем; если разговор "
    "в этой теме им противоречит, верь разговору."
)


def thread_of(message: Any) -> int:
    """The forum topic a message was written in, or 0 when it was written in none.

    `message_thread_id` alone is not the answer. Telegram also sets it on a chain of
    replies in an ordinary group, to the id of the first message in the chain, and
    there it names no topic: only `is_topic_message` says it does. python-telegram-bot's
    own `reply_text` applies the same test before it routes an answer into a thread.
    The General topic of a forum arrives with neither, so it is 0 like a private chat
    and an ordinary group, and everything stored before topics were told apart.
    """
    if message is None or not getattr(message, "is_topic_message", None):
        return 0
    thread = int(getattr(message, "message_thread_id", None) or 0)
    return thread if thread > GENERAL_TOPIC_ID else 0


def _is_general(update: Update, thread_id: int) -> bool:
    """The General topic of a forum: no topic id, in a chat that has topics."""
    return not thread_id and bool(getattr(update.effective_chat, "is_forum", None))


def _scope(update: Update, thread_id: int) -> str:
    """What to call this conversation in a reply, so /new does not sound like more
    than it did."""
    if thread_id:
        return "этой темы"
    if _is_general(update, thread_id):
        return "темы General"
    return "этого чата"


class ProgressReporter:
    """Single status message, edited as the turn proceeds."""

    def __init__(self, bot: Any, chat_id: int, message_id: int) -> None:
        self._bot = bot
        self._chat_id = chat_id
        self._message_id = message_id
        self._lines: list[str] = []
        self._last_edit = 0.0

    async def __call__(self, event: str) -> None:
        self._lines.append(event)
        # Keep the message short: the tail is what the user cares about.
        if len(self._lines) > 8:
            self._lines = ["…", *self._lines[-7:]]
        await self._flush()

    async def _flush(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_edit < EDIT_INTERVAL:
            return
        self._last_edit = now
        body = "\n".join(html.escape(line) for line in self._lines)
        # An edit cannot be split, so this has to fit. The failure it replaces
        # was silent: BadRequest is suppressed below, so an over-long body left
        # the status message frozen with no explanation anywhere.
        if tgmd.utf16_len(body) > tgmd.MAX_MESSAGE:
            body = body[: tgmd.MAX_MESSAGE // 2] + "\n…"
        with contextlib.suppress(BadRequest):
            # BadRequest is expected when the text has not changed since the last edit.
            await self._bot.edit_message_text(
                chat_id=self._chat_id,
                message_id=self._message_id,
                text=body or "…",
                parse_mode=ParseMode.HTML,
            )

    async def finish(self) -> None:
        with contextlib.suppress(Exception):
            await self._bot.delete_message(chat_id=self._chat_id, message_id=self._message_id)


class SkippedFile(Exception):
    """A file that will not be read, with the line that tells the person why."""


class TelegramUI:
    # Several photos or files sent at once arrive as separate messages sharing a
    # media_group_id, within a fraction of a second of each other. Each one would
    # start a turn of its own, and every turn after the first would be told the chat
    # is busy; so the group is collected for this long and answered as one message.
    ALBUM_WAIT = 1.5

    def __init__(
        self,
        *,
        settings: Settings,
        profile: AgentProfile,
        agent_loop: AgentLoop,
        memory: MemoryStore,
        store: AdbStore | None = None,
    ) -> None:
        self._s = settings
        self._profile = profile
        self._loop = agent_loop
        self._memory = memory
        # None means memory lives only in this process, as it did before there
        # was anywhere durable to put it.
        self._store = store
        self._pending: dict[str, asyncio.Future[bool]] = {}
        self._running: dict[int, asyncio.Event] = {}
        # media_group_id -> the updates of an album collected so far; see ALBUM_WAIT.
        self._albums: dict[str, list[Update]] = {}
        # The tasks that answer an album once it is complete, kept so they are not
        # garbage-collected half way.
        self._album_tasks: set[asyncio.Task[None]] = set()

    # -- durable memory ------------------------------------------------------

    async def _hydrate(self, chat: ChatMemory) -> None:
        """Load a conversation's history from the database, once per process.

        `hydrated` is set before the read, not after, so a database that is down
        costs one attempt rather than one per message. Losing history is bad;
        adding ten seconds to every reply because of it is worse.
        """
        if chat.hydrated or self._store is None:
            return
        chat.hydrated = True
        history = await self._store.history(
            agent=self._profile.id,
            chat_id=chat.chat_id,
            thread_id=chat.thread_id,
            limit=self._s.memory_history_messages,
        )
        if history:
            chat.adopt(history)
            logger.info(
                "restored %d messages for chat %s topic %s",
                len(history),
                chat.chat_id,
                chat.thread_id,
            )

    async def _persist(self, chat: ChatMemory) -> None:
        """Write whatever this turn added.

        Only the new messages: the transcript is rewritten in memory on every
        step (trimming, tool results), and re-storing all of it would duplicate
        the conversation a little more each turn.
        """
        if self._store is None:
            return
        for message in _storable(chat.unpersisted()):
            await self._store.append(
                agent=self._profile.id,
                chat_id=chat.chat_id,
                thread_id=chat.thread_id,
                message=message,
            )
        chat.mark_persisted()

    async def _facts_prompt(self, *, tools: bool = True) -> str:
        """The facts, as a block appended to the system prompt.

        All of them, unsearched — a few dozen cost about a thousand tokens, and
        an agent that knows things only when a search happens to surface them is
        harder to work with than one that knows nothing.

        The instruction to keep new facts is returned even when there are none
        yet. Gating it on a non-empty list is how the table would have stayed
        empty for good: the model was told it could remember things only inside
        the block that appears once it already has.
        """
        if self._store is None:
            return ""

        if not tools:
            # A local model with no tools: asking it to call memory__remember is asking
            # for something it cannot do, and its prompt is the wall its turn hits
            # (Settings.local_system_prompt), so only as many facts as LOCAL_FACTS_CHARS.
            lines: list[str] = []
            used = 0
            for f in await self._store.facts():
                if used + len(f.fact) > LOCAL_FACTS_CHARS:
                    break
                lines.append(f"- {f.fact}")
                used += len(f.fact)
            return ("Что ты знаешь о человеке:\n" + "\n".join(lines)) if lines else ""

        keeping = (
            "Если узнаёшь устойчивый факт о нём или его проектах — такой, который "
            "пригодится и в следующих разговорах, — сохрани его сам, вызовом "
            "memory__remember, не спрашивая разрешения и не откладывая на потом. "
            "Узнал точнее — вызови ещё раз с тем же ключом, это заменит старое. "
            "Разовые детали текущей задачи запоминать не надо: они и так в истории "
            "этого разговора. Если спрашивают, что ты о нём знаешь или что у тебя в "
            "памяти, — перечисли факты и разговоры (memory__list_conversations) и "
            "подскажи: /memories показывает всё это по порядку, /export присылает "
            "каждое сохранённое сообщение файлом в личку."
        )

        facts = await self._store.facts()
        if not facts:
            return keeping

        # The key in brackets: remember replaces a fact and forget removes one by its key,
        # and without seeing them the model guessed — a second copy of a fact under a new
        # key, or "nothing to forget" about a fact that was there.
        lines = "\n".join(f"- [{f.key}] {f.fact}" for f in facts)
        return (
            "Что ты знаешь о человеке, с которым говоришь, — заметки, которые ты сам "
            "сохранил в прошлых разговорах (в скобках ключ: по нему факт заменяют и "
            "удаляют):\n"
            f"{lines}\n\n" + keeping
        )

    async def _extra_system(self, key: ConversationKey, model: str) -> str:
        """What goes after the profile's prompt: the facts, then where this conversation
        stands among the others. Its own history follows in the transcript, so the order
        the model reads is the facts, the note and the index of the other conversations,
        then this one — first priority by being the history itself."""
        if not self._recall_offered(model):
            tools = not (self._s.is_local_model(model) and not self._s.local_tools)
            parts = [await self._facts_prompt(tools=tools), TOPIC_NOTE if key.thread_id else ""]
        else:
            parts = list(
                await asyncio.gather(self._facts_prompt(), self._recall_prompt(key))
            )
        return "\n\n".join(part for part in parts if part)

    def _recall_offered(self, model: str) -> bool:
        """Whether this turn's model will hold the tools the recall note points at.

        A note about tools the catalogue does not have sends the model looking for
        them, and it then reports that it cannot see the other topics in a stranger way
        than TOPIC_NOTE says it plainly.
        """
        if self._store is None or not self._profile.tool_allowed(SEARCH_CONVERSATIONS):
            return False
        # Mirrors AgentLoop.catalog: with more than one person allowed, the tools that
        # read every conversation are not offered.
        if len(self._s.allowed_user_ids()) != 1:
            return False
        # Mirrors AgentLoop.run, which withholds every tool from such a model.
        return not (self._s.is_local_model(model) and not self._s.local_tools)

    async def _recall_prompt(self, key: ConversationKey) -> str:
        """The recall note and the index of the other conversations.

        Never raises. It runs before every turn, so a failure here would end every
        conversation at once over a list that is only there to help; without the list
        the note still stands, and the tools may work by the time they are called.
        """
        try:
            conversations = await self._store.conversations(agent=self._profile.id)
        except Exception as exc:  # broad on purpose, see above
            logger.warning("could not list the other conversations: %s", exc)
            conversations = None
        today = time.strftime("%Y-%m-%d", time.gmtime())
        return recall.prompt_block(conversations, key, today=today)

    @staticmethod
    def _key(update: Update) -> ConversationKey:
        """The conversation an update belongs to. The only place the key is built, so
        the rule for what counts as a topic is written once."""
        return ConversationKey(update.effective_chat.id, thread_of(update.effective_message))

    # -- authorisation -------------------------------------------------------

    def _authorised(self, update: Update) -> bool:
        """Fail-closed: an empty allowlist refuses everyone, including the owner."""
        user = update.effective_user
        if user is None:
            return False
        return user.id in self._s.allowed_user_ids()

    async def _refuse(self, update: Update) -> None:
        user = update.effective_user
        logger.warning("refused user id=%s", getattr(user, "id", "?"))
        if update.effective_message:
            await update.effective_message.reply_text(
                f"Нет доступа. Твой Telegram id: {getattr(user, 'id', '?')}"
            )

    # -- commands ------------------------------------------------------------

    async def cmd_start(self, update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorised(update):
            return await self._refuse(update)
        await update.effective_message.reply_text(
            f"Привет. Я <b>{html.escape(self._profile.name)}</b>.\n"
            f"{html.escape(self._profile.description)}\n\n"
            "Просто напиши, что нужно сделать. /help — список команд.",
            parse_mode=ParseMode.HTML,
        )

    async def cmd_help(self, update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorised(update):
            return await self._refuse(update)
        await update.effective_message.reply_text(
            "<b>Команды</b>\n"
            "/new — забыть контекст этой темы (в чате без тем — всего чата)\n"
            "/memories — всё, что я о тебе храню: факты и разговоры\n"
            "/export — выгрузить всё это файлом, каждое сообщение (пришлю в личку)\n"
            "/forget &lt;ключ&gt; — удалить один факт о тебе\n"
            "/model &lt;имя&gt; — сменить модель для этого чата\n"
            "/models — какие модели доступны\n"
            "/tools — какие инструменты подключены\n"
            "/status — режимы записи и лимиты\n"
            "/cancel — прервать текущую задачу\n\n"
            "<b>Файлы</b>\n"
            "Присылай фото, картинки, PDF, текстовые файлы (код, конфиги, логи, CSV) и "
            ".docx — с вопросом в подписи или без. Несколько сразу — одним сообщением. "
            "Файлы в ответ присылаю документом.",
            parse_mode=ParseMode.HTML,
        )

    async def cmd_new(self, update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorised(update):
            return await self._refuse(update)
        key = self._key(update)
        scope = _scope(update, key.thread_id)
        self._memory.reset(key)
        stored = True
        if self._store is not None:
            # Otherwise the next message would restore everything /new was
            # meant to get rid of.
            stored = await self._store.clear(
                agent=self._profile.id, chat_id=key.chat_id, thread_id=key.thread_id
            )
        if not stored:
            # Said, not hidden: the rows are still there and the next restart
            # replays them, which is the opposite of what was asked.
            await update.effective_message.reply_text(
                f"Контекст {scope} очищен в памяти, но удалить его из базы не вышло: "
                "после перезапуска он вернётся. Причина — в логе агента."
            )
            return
        # The General topic holds everything written before topics were told apart, so
        # clearing it clears all of that, not only what was said in General.
        before = (
            "Это и вся история, записанная до разделения по темам. "
            if _is_general(update, key.thread_id)
            else ""
        )
        await update.effective_message.reply_text(
            f"Контекст {scope} очищен — и в памяти, и в базе. {before}"
            "Факты о тебе не тронуты, их показывает /memories."
        )

    async def cmd_memories(self, update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        """Everything the agent keeps about the user, and how to remove any of it.

        The point of putting memory in a database was that it can be read back
        and actually deleted. Without this command that is a claim nobody can
        check. It used to show the facts alone, and with none stored it answered
        "nothing is recorded about you" over a thousand stored messages.
        """
        if not self._authorised(update):
            return await self._refuse(update)
        if self._store is None:
            await update.effective_message.reply_text(
                "Долговременная память не подключена — я помню только текущий разговор."
            )
            return
        try:
            conversations = await self._store.conversations(agent=self._profile.id)
        except StoreUnavailable as exc:
            logger.warning("could not list conversations for /memories: %s", exc)
            await update.effective_message.reply_text(
                "Не смог прочитать базу памяти, причина — в логе агента. Попробуй позже."
            )
            return
        # Markdown through _send_long, which renders, escapes, and splits on tag
        # boundaries. Assembling HTML here and slicing it at a character offset
        # meant a cut could land inside <code> — and Telegram answers 400 to
        # that, so the whole list went missing rather than arriving in halves.
        # updated_at also went out unescaped. Backticks keep the key
        # copy-pasteable into /forget.
        await self._send_long(update, export.overview(await self._store.facts(), conversations))

    async def cmd_export(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        """Every stored row about the user, as a text file, in the private chat.

        Always the private chat, also when asked in the group: the file holds the
        private chat's messages and tool results, and a group may have other readers.
        """
        if not self._authorised(update):
            return await self._refuse(update)
        if self._store is None:
            await update.effective_message.reply_text(
                "Долговременная память не подключена — выгружать нечего."
            )
            return
        user_id = update.effective_user.id
        now = time.gmtime()
        try:
            text, conversations, rows = await export.export_text(
                self._store,
                agent=self._profile.id,
                now=time.strftime("%Y-%m-%d %H:%M", now),
            )
        except StoreUnavailable as exc:
            logger.warning("export failed: %s", exc)
            await update.effective_message.reply_text(
                "Не смог прочитать базу памяти, причина — в логе агента. Попробуй позже."
            )
            return
        try:
            await ctx.bot.send_document(
                chat_id=user_id,
                document=text.encode("utf-8"),
                filename=f"memory-{self._profile.id}-{time.strftime('%Y-%m-%d', now)}.txt",
                caption=(
                    f"Всё, что я о тебе храню: {conversations} разговоров, {rows} записей "
                    "и факты. Пароли и токены заменены на <REDACTED>."
                ),
            )
        except (Forbidden, BadRequest) as exc:
            # The bot can write to a private chat only after the person has started it.
            logger.warning("could not send the export to the private chat: %s", exc)
            await update.effective_message.reply_text(
                "Не могу написать тебе в личку. Открой личный чат со мной, нажми Start "
                "и повтори /export."
            )
            return
        if update.effective_chat.id != user_id:
            await update.effective_message.reply_text(
                "Отправил файлом в личку: в группе его увидели бы все."
            )

    async def cmd_forget(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorised(update):
            return await self._refuse(update)
        if self._store is None:
            await update.effective_message.reply_text("Долговременная память не подключена.")
            return
        key = " ".join(ctx.args).strip() if ctx.args else ""
        if not key:
            await update.effective_message.reply_text(
                "Нужен ключ факта: /forget ключ. Список — /memories."
            )
            return
        try:
            removed = await self._store.forget(key)
        # Broad on purpose: the user gets the reason, not a stack trace.
        except Exception as exc:
            logger.exception("forget failed")
            await update.effective_message.reply_text(
                f"Не смог удалить: {html.escape(type(exc).__name__)}",
                parse_mode=ParseMode.HTML,
            )
            return
        # Escaping without parse_mode is what showed the entity to the reader:
        # with no renderer there is nothing to turn it back into a character.
        await update.effective_message.reply_text(
            f"Удалено: {html.escape(key)}"
            if removed
            else f"Такого ключа нет: {html.escape(key)}",
            parse_mode=ParseMode.HTML,
        )

    async def cmd_models(self, update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorised(update):
            return await self._refuse(update)
        current = (
            self._memory.model_for(update.effective_chat.id)
            or self._profile.model
            or self._s.model_default
        )
        lines = [
            ("• <b>" + html.escape(m) + "</b>" if m == current else "• " + html.escape(m))
            for m in self._s.allowed_models()
        ]
        await update.effective_message.reply_text(
            "Доступные модели (жирным — текущая):\n" + "\n".join(lines),
            parse_mode=ParseMode.HTML,
        )

    async def cmd_model(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorised(update):
            return await self._refuse(update)
        if not ctx.args:
            return await self.cmd_models(update, ctx)
        requested = ctx.args[0].strip()
        allowed = self._s.allowed_models()
        if requested not in allowed:
            await update.effective_message.reply_text(
                f"Модель {html.escape(requested)} не в списке разрешённых.\n"
                f"Доступны: {', '.join(html.escape(m) for m in allowed)}\n\n"
                "Чтобы добавить новую — создай deployment в Azure AI Foundry "
                "и допиши его имя в MODEL_ALLOWLIST.",
                parse_mode=ParseMode.HTML,
            )
            return
        self._memory.set_model(update.effective_chat.id, requested)
        await update.effective_message.reply_text(f"Модель для этого чата: {requested}")

    async def cmd_tools(self, update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorised(update):
            return await self._refuse(update)
        # files=True: a turn here may send files, so the list shows what it is offered.
        catalog = await self._loop.catalog(force_refresh=True, files=True)
        if not catalog.specs:
            await update.effective_message.reply_text(
                "Ни одного инструмента не доступно — проверь, что MCP-серверы подняты."
            )
            return
        by_server: dict[str, list[str]] = {}
        for spec in catalog.specs:
            name = spec["function"]["name"]
            server, _, bare = name.partition("__")
            by_server.setdefault(server, []).append(bare or name)
        # Markdown, not HTML: _send_long renders and escapes it. Handing it
        # ready-made tags is what made this arrive with visible entities — the
        # escape pass downstream had no way to know the tags were ours.
        chunks = [
            f"**{server}** ({len(names)}): " + ", ".join(sorted(names))
            for server, names in sorted(by_server.items())
        ]
        await self._send_long(update, "\n\n".join(chunks))

    async def cmd_status(self, update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorised(update):
            return await self._refuse(update)
        key = self._key(update)
        chat = self._memory.get(key)
        if chat.hydrated or self._store is None:
            count = len(chat.messages)
        else:
            # Not loaded yet, as right after a restart. Say what the next message will
            # load rather than a zero that looks like lost memory, but do not load it
            # here: a load started by a command races the turn that follows it, and
            # the late result would replace a transcript that had already moved on.
            count = len(
                await self._store.history(
                    agent=self._profile.id,
                    chat_id=key.chat_id,
                    thread_id=key.thread_id,
                    limit=self._s.memory_history_messages,
                )
            )
        model = (
            self._memory.model_for(key.chat_id) or self._profile.model or self._s.model_default
        )
        await update.effective_message.reply_text(
            f"Профиль: <b>{html.escape(self._profile.id)}</b>\n"
            f"Модель: <b>{html.escape(model)}</b>\n"
            f"GitHub: <code>{self._s.github_write_mode.value}</code>\n"
            f"Cloudflare: <code>{self._s.cloudflare_write_mode.value}</code>\n"
            f"Защищённые репо: <code>{html.escape(self._s.protected_repos) or '—'}</code>\n"
            f"Лимит шагов: {self._loop.max_steps}\n"
            f"Сообщений в контексте {_scope(update, key.thread_id)}: {count}"
            + (f"\nТема: {key.thread_id}" if key.thread_id else ""),
            parse_mode=ParseMode.HTML,
        )

    async def cmd_cancel(self, update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorised(update):
            return await self._refuse(update)
        event = self._running.get(update.effective_chat.id)
        if event is None:
            await update.effective_message.reply_text("Сейчас ничего не выполняется.")
            return
        event.set()
        await update.effective_message.reply_text("Останавливаюсь после текущего шага…")

    # -- main message handler ------------------------------------------------

    async def on_message(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorised(update):
            return await self._refuse(update)

        chat_id = update.effective_chat.id
        if chat_id in self._running:
            await update.effective_message.reply_text(
                "Я ещё занят предыдущей задачей. /cancel — прервать."
            )
            return

        text = (update.effective_message.text or "").strip()
        if not text:
            return
        # Belt and braces. The MessageHandler filter is `TEXT & ~COMMAND`, so this
        # should be unreachable — but the audit log once showed four model turns for
        # three messages right after a /new, which is what a command reaching here
        # looks like. Sending "/new" to the model costs a full turn and answers
        # nothing, so drop it rather than trust the filter alone.
        if text.startswith("/"):
            logger.warning("command %r reached the message handler; ignoring", text.split()[0])
            return

        await self._turn(update, ctx, text=text)

    async def on_files(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        """A photo, a file or a recording, with or without a caption.

        Several sent at once — an album — are collected first and answered as one
        message; see ALBUM_WAIT.
        """
        if not self._authorised(update):
            return await self._refuse(update)
        group = update.effective_message.media_group_id
        if group:
            album = self._albums.setdefault(group, [])
            album.append(update)
            if len(album) == 1:
                task = asyncio.create_task(self._answer_album(group, ctx))
                self._album_tasks.add(task)
                task.add_done_callback(self._album_tasks.discard)
            return
        await self._files_turn([update], ctx)

    async def _answer_album(self, group: str, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        await asyncio.sleep(self.ALBUM_WAIT)
        updates = self._albums.pop(group, [])
        if not updates:
            return
        try:
            await self._files_turn(updates, ctx)
        except Exception:  # a task nobody awaits: an escaping exception would vanish
            logger.exception("album turn failed")

    async def _files_turn(self, updates: list[Update], ctx: ContextTypes.DEFAULT_TYPE) -> None:
        """Download the files of one message (or one album), and answer them as a turn.

        The chat is marked busy before the downloads, not after: they take seconds, and
        a second message in that window would otherwise start a turn of its own.
        """
        first = updates[0]
        chat_id = first.effective_chat.id
        if chat_id in self._running:
            await first.effective_message.reply_text(
                "Я ещё занят предыдущей задачей, файлы не взял. Пришли их снова, когда "
                "отвечу, или /cancel — прервать."
            )
            return
        cancel = asyncio.Event()
        self._running[chat_id] = cancel
        handed_over = False
        try:
            # In an album only one item usually carries the caption, the first or not.
            text = "\n\n".join(
                caption
                for caption in ((u.effective_message.caption or "").strip() for u in updates)
                if caption
            )
            files: list[Incoming] = []
            problems: list[str] = []
            for update in updates:
                try:
                    files.append(await self._download(update.effective_message, ctx))
                except SkippedFile as skipped:
                    problems.append(str(skipped))
            message, unreadable = user_message(text, files)
            problems += unreadable
            if problems:
                await first.effective_message.reply_text("\n".join(problems))
            if message is None:
                return
            handed_over = True
            await self._turn(first, ctx, text=text, message=message, cancel=cancel)
        finally:
            if not handed_over:
                self._running.pop(chat_id, None)

    async def _download(self, message: Any, ctx: ContextTypes.DEFAULT_TYPE) -> Incoming:
        """The file a message carries, or SkippedFile saying why it was not taken."""
        if message.photo:
            # Telegram keeps several sizes of a photo; the last is the largest.
            photo = message.photo[-1]
            file_id, size = photo.file_id, photo.file_size
            name, mime = f"photo-{message.message_id}.jpg", "image/jpeg"
        elif message.document:
            document = message.document
            file_id, size = document.file_id, document.file_size
            name = document.file_name or f"file-{message.message_id}"
            mime = document.mime_type or ""
        elif message.voice or message.audio or message.video or message.video_note:
            raise SkippedFile("🎤 Голосовые, аудио и видео я пока не понимаю — напиши текстом.")
        elif message.sticker:
            raise SkippedFile("Стикеры я не читаю.")
        else:
            raise SkippedFile("Такое сообщение я не понимаю.")

        refusal = refusal_for(name, mime)
        if refusal:
            raise SkippedFile(refusal)
        if size and size > MAX_FILE_BYTES:
            raise SkippedFile(
                f"{name}: больше 20 МБ — Telegram не даёт ботам скачивать такие файлы."
            )
        try:
            remote = await ctx.bot.get_file(file_id)
            data = bytes(await remote.download_as_bytearray())
        except TelegramError as exc:
            logger.warning("could not download %s: %s", name, exc)
            raise SkippedFile(f"{name}: не смог скачать файл из Telegram.") from exc
        return Incoming(name=name, mime=mime, data=data)

    async def _turn(
        self,
        update: Update,
        ctx: ContextTypes.DEFAULT_TYPE,
        *,
        text: str,
        message: dict[str, Any] | None = None,
        cancel: asyncio.Event | None = None,
    ) -> None:
        """One turn of the agent, for a text or for files, answered in the same place.

        `message` is the user message when files came with it; `cancel` is the busy
        flag when the caller set it already, as _files_turn does.
        """
        chat_id = update.effective_chat.id
        cancel = cancel or asyncio.Event()
        self._running[chat_id] = cancel
        try:
            status = await update.effective_message.reply_text("Думаю…")
        except Exception:
            self._running.pop(chat_id, None)
            raise
        progress = ProgressReporter(ctx.bot, chat_id, status.message_id)

        # The conversation is the topic, not the chat; the busy flag, /cancel and the
        # model stay per chat, as they were.
        key = self._key(update)
        chat = self._memory.get(key)
        await self._hydrate(chat)
        model = self._memory.model_for(chat_id) or self._profile.model or self._s.model_default
        audit = AuditLog(agent=self._profile.id, chat_id=chat_id, thread_id=key.thread_id)

        try:
            result = await self._loop.run(
                chat=chat,
                user_text=text,
                model=model,
                audit=audit,
                progress=progress,
                approver=self._make_approver(ctx, chat_id, key.thread_id),
                cancel=cancel,
                extra_system=await self._extra_system(key, model),
                user_message=message,
                files=True,
            )
            await progress.finish()
            await self._send_long(update, result.text or "(пустой ответ)")
            await self._send_files(update, getattr(result, "files", None) or [])
        except Exception as exc:  # a crash in one turn must not kill the poller
            logger.exception("turn failed")
            await progress.finish()
            await update.effective_message.reply_text(
                # Truncate first, escape second. The other order can cut an
                # entity in half and make the crash report undeliverable.
                f"Сломалось: {html.escape(type(exc).__name__)}: "
                f"{html.escape(str(exc)[:500])}",
                parse_mode=ParseMode.HTML,
            )
        finally:
            self._running.pop(chat_id, None)
            # In `finally` deliberately. A turn that crashed still asked a
            # question and may have run tools; dropping that half would leave
            # the next turn reading a transcript that jumps from one user
            # message straight to another.
            await self._persist(chat)

    # -- approvals -----------------------------------------------------------

    def _make_approver(
        self, ctx: ContextTypes.DEFAULT_TYPE, chat_id: int, thread_id: int = 0
    ):
        async def approver(tool: str, arguments: dict[str, Any], reason: str) -> bool:
            token = uuid.uuid4().hex[:8]
            future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
            self._pending[token] = future

            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("✅ Выполнить", callback_data=f"ap:{token}:y"),
                        InlineKeyboardButton("✖ Отклонить", callback_data=f"ap:{token}:n"),
                    ]
                ]
            )
            await self._ask_approval(
                ctx,
                chat_id,
                tool=tool,
                arguments=arguments,
                reason=reason,
                keyboard=keyboard,
                thread_id=thread_id,
            )
            try:
                return await asyncio.wait_for(future, timeout=APPROVAL_TIMEOUT)
            except TimeoutError:
                return False
            finally:
                self._pending.pop(token, None)

        return approver

    async def on_callback(self, update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if query is None:
            return
        # Re-check authorisation: anyone who can see the message can press the button.
        if not self._authorised(update):
            await query.answer("Нет доступа", show_alert=True)
            return

        await query.answer()
        _, _, rest = (query.data or "").partition(":")
        token, _, verdict = rest.partition(":")
        future = self._pending.get(token)
        if future is None or future.done():
            await query.edit_message_text("Этот запрос уже неактуален.")
            return

        approved = verdict == "y"
        future.set_result(approved)
        await query.edit_message_text("✅ Подтверждено." if approved else "✖ Отклонено.")

    # -- helpers -------------------------------------------------------------

    async def _ask_approval(
        self,
        ctx: ContextTypes.DEFAULT_TYPE,
        chat_id: int,
        *,
        tool: str,
        arguments: dict[str, Any],
        reason: str,
        keyboard: InlineKeyboardMarkup,
        thread_id: int = 0,
    ) -> None:
        """Ask for approval, showing the arguments in full.

        They used to be one line: the first six arguments, sixty characters each.
        For `coder__ask` that line is the entire request — `task` and `context`
        are two long strings — so what arrived was the first sentence of the task
        and an ellipsis. Approving an instruction you cannot read is not
        approving it, so the arguments now go out whole, across as many messages
        as they take, with the buttons on the last one.

        The prompt goes to the topic the request came from. A bare `send_message` into
        a forum lands in General, where nobody was looking, and the turn then waited
        out APPROVAL_TIMEOUT for a button nobody saw.
        """
        head = (
            "<b>Подтверди действие</b>\n"
            f"Инструмент: <code>{html.escape(tool)}</code>\n"
            "Аргументы:\n"
        )
        tail = f"\n{html.escape(reason)}" if reason else ""

        # Escaping grows the text (& becomes &amp;) and the head and reason ride
        # along, so the per-chunk budget is deliberately well under the limit.
        budget = max(MAX_MESSAGE - len(head) - len(tail) - 200, 500)
        chunks = _split(_format_arguments(arguments), budget)
        # Left out, never 0: 0 means "no topic" here, and a thread Telegram does not
        # know is answered with 400 "message thread not found".
        topic = {"message_thread_id": thread_id} if thread_id else {}

        for index, chunk in enumerate(chunks):
            last = index == len(chunks) - 1
            await ctx.bot.send_message(
                chat_id=chat_id,
                text=(
                    (head if index == 0 else "")
                    + f"<pre>{html.escape(chunk)}</pre>"
                    + (tail if last else "")
                ),
                parse_mode=ParseMode.HTML,
                # Only the final message decides anything. Buttons on an earlier
                # chunk would let someone approve a task they are still reading.
                reply_markup=keyboard if last else None,
                **topic,
            )

    async def _send_files(self, update: Update, files: list[OutgoingFile]) -> None:
        """The files the agent sent with files__send, after its answer, in the same
        chat and topic — reply_document routes into a topic the way reply_text does."""
        for file in files:
            try:
                await update.effective_message.reply_document(
                    document=file.data,
                    filename=file.name,
                    caption=file.caption or None,
                )
            except TelegramError as exc:
                logger.warning("could not send file %s: %s", file.name, exc)
                await update.effective_message.reply_text(
                    f"Не смог прислать файл {file.name}: {str(exc)[:200]}"
                )

    async def _send_long(self, update: Update, text: str) -> None:
        """Send Markdown as Telegram-renderable HTML, in as many messages as it takes.

        This used to html.escape() the text and post it with parse_mode=HTML,
        which is not a translation: `**bold**` and `###` are not HTML, so
        Telegram found no markup to render and printed the source characters.
        Rendering, escaping and splitting belong together and now live in tgmd.

        Falls back to plain text if Telegram refuses the markup. A message the
        reader sees unformatted beats the silence of a 400 nobody logs.
        """
        for chunk in tgmd.render(text):
            try:
                await update.effective_message.reply_text(
                    chunk, parse_mode=ParseMode.HTML
                )
            except BadRequest:
                logger.warning("telegram rejected rendered HTML; sending as text")
                await update.effective_message.reply_text(
                    _strip_tags(chunk), parse_mode=None
                )

    def build_application(self) -> Application:
        app = (
            Application.builder()
            .token(self._s.telegram_bot_token)
            # See module docstring: /cancel and approval buttons must not queue behind
            # the turn they are meant to interrupt.
            .concurrent_updates(True)
            .build()
        )
        app.add_handler(CommandHandler("start", self.cmd_start))
        app.add_handler(CommandHandler("help", self.cmd_help))
        app.add_handler(CommandHandler("new", self.cmd_new))
        app.add_handler(CommandHandler("memories", self.cmd_memories))
        app.add_handler(CommandHandler("export", self.cmd_export))
        app.add_handler(CommandHandler("forget", self.cmd_forget))
        app.add_handler(CommandHandler("model", self.cmd_model))
        app.add_handler(CommandHandler("models", self.cmd_models))
        app.add_handler(CommandHandler("tools", self.cmd_tools))
        app.add_handler(CommandHandler("status", self.cmd_status))
        app.add_handler(CommandHandler("cancel", self.cmd_cancel))
        app.add_handler(CallbackQueryHandler(self.on_callback, pattern=r"^ap:"))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.on_message))
        app.add_handler(MessageHandler(FILE_MESSAGES, self.on_files))
        return app


def _storable(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages as they go into the database: a result of a tool that read another
    conversation replaced by RECALL_STUB, everything else as it is.

    The call is told apart by the name the assistant used for it; the result keeps its
    tool_call_id, so the stored history still pairs every call with an answer and stays
    replayable.
    """
    reading: set[str] = set()
    out: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                name = str((call.get("function") or {}).get("name") or "")
                if name.endswith(RECALL_TOOL_SUFFIXES):
                    reading.add(str(call.get("id")))
        if message.get("role") == "tool" and str(message.get("tool_call_id")) in reading:
            message = {**message, "content": RECALL_STUB}
        if message.get(ATTACHMENTS_KEY):
            # Images and PDFs are not stored, only the message text with a line per
            # file; the stored text says so, for the model reading it after a restart.
            message = {k: v for k, v in message.items() if k != ATTACHMENTS_KEY} | {
                "content": stored_content(message)
            }
        out.append(message)
    return out


def _format_arguments(arguments: dict[str, Any]) -> str:
    """Every argument, in full, one block each.

    A value that is not a string is shown as JSON rather than as its Python
    repr: `{'repo': 'x'}` and `{"repo": "x"}` differ by exactly the quoting that
    makes the second one worth pasting anywhere.
    """
    if not arguments:
        return "—"
    blocks = []
    for key, value in arguments.items():
        shown = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
        blocks.append(f"{key}:\n{shown}")
    return "\n\n".join(blocks)


def _strip_tags(html_text: str) -> str:
    """Last-resort plain text, for when Telegram refuses the markup.

    Only reached on the fallback path. The tags are ours and few, so unwrapping
    them and turning the entities back into characters is enough to make the
    message readable without pulling in a parser.
    """
    text = re.sub(r"<[^>]+>", "", html_text)
    return (
        text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", chr(34))
        .replace("&amp;", "&")
    )


def _split(text: str, size: int) -> list[str]:
    if len(text) <= size:
        return [text]
    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= size:
            chunks.append(remaining)
            break
        cut = remaining.rfind("\n", 0, size)
        if cut < size // 2:
            cut = size
        chunks.append(remaining[:cut])
        remaining = remaining[cut:].lstrip("\n")
    return chunks
