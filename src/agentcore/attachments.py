"""Files in a conversation: the ones a person sends, and the ones the agent sends back.

Incoming
--------
A file arrives as bytes with a name and, usually, a MIME type. What happens to it
depends on what a model can do with it, measured on this Azure resource on 2026-12-13
from the lead's pod, on both endpoints:

    images (png, jpeg, webp, gif)   ->  /responses input_image, /chat/completions image_url
    PDF                             ->  /responses input_file,  /chat/completions file

so images and PDFs go to the model as they are, and the model reads them itself.
Text files (code, configs, logs, CSV, Markdown) and .docx are turned into text here
and written into the message, where every model, local ones included, can read them.

The binary ones ride along on the user message under `_attachments`, as base64, the way
`_raw_output` rides on an assistant message: our own key, turned into the provider's
content parts at the last moment (`chat_content`, `responses_content`) and never
written to the database. `store.append` keeps only `content`, so what is stored is the
message text with a line per file, and after a restart the model sees that a file was
there but no longer the file. `stored_content` says so in the stored text.

A file a model refuses must not stay in the transcript: the same request would be
replayed with it on every following turn and fail every time. `drop_binary` replaces
such files with a note, and the loop retries the step once without them.

Outgoing
--------
The agent sends a file with the in-process tool `files__send`: a name and the text of
the file. `outgoing` checks the arguments; the front door sends the file after the
answer, into the same chat and topic.
"""

from __future__ import annotations

import base64
import html
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

ATTACHMENTS_KEY = "_attachments"

# What a Telegram bot may download at all; larger files are refused by Telegram itself.
MAX_FILE_BYTES = 20 * 1024 * 1024
# Images and PDFs of one message together. They travel as base64, a third larger, in
# every request of the turn and of the turns after it while they stay in the history.
MAX_MESSAGE_BINARY_BYTES = 30 * 1024 * 1024
# Text taken from one file, and from all files of one message. 60,000 characters is
# roughly 17,000 tokens: a long config or a day of logs fits, a whole database dump not.
MAX_FILE_TEXT = 60_000
MAX_MESSAGE_TEXT = 150_000

# Rough tokens a file costs a model, for trimming the history only (memory.py). Being
# wrong costs a little context, not correctness.
IMAGE_TOKENS = 1_000
PDF_PAGE_TOKENS = 1_500

IMAGE_MIMES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
IMAGE_EXTENSIONS = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                    ".webp": "image/webp", ".gif": "image/gif"}
PDF_MIME = "application/pdf"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

TEXT_MIMES = frozenset({
    "application/json", "application/xml", "application/x-yaml", "application/yaml",
    "application/javascript", "application/x-javascript", "application/x-sh",
    "application/x-shellscript", "application/sql", "application/toml",
    "application/x-python", "application/x-python-code", "application/x-ndjson",
    "application/csv", "application/x-csv", "image/svg+xml", "application/x-terraform",
    "application/x-httpd-php", "application/ld+json", "application/graphql",
})
TEXT_EXTENSIONS = frozenset({
    ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".jsonl", ".ndjson",
    ".yaml", ".yml", ".xml", ".html", ".htm", ".css", ".scss", ".less", ".js", ".mjs",
    ".cjs", ".ts", ".tsx", ".jsx", ".vue", ".svelte", ".py", ".ipynb", ".go", ".java",
    ".kt", ".kts", ".scala", ".rb", ".php", ".pl", ".lua", ".r", ".rs", ".c", ".h",
    ".cc", ".cpp", ".hpp", ".cs", ".swift", ".m", ".sh", ".bash", ".zsh", ".fish",
    ".ps1", ".psm1", ".bat", ".cmd", ".sql", ".tf", ".tfvars", ".hcl", ".ini", ".cfg",
    ".conf", ".cnf", ".toml", ".properties", ".gradle", ".env", ".log", ".out", ".err",
    ".diff", ".patch", ".svg", ".graphql", ".gql", ".proto", ".dockerfile", ".j2",
    ".jinja", ".tpl", ".tmpl", ".mk", ".cmake", ".nginx", ".service", ".srt", ".vtt",
})
TEXT_NAMES = frozenset({
    "dockerfile", "makefile", "jenkinsfile", "vagrantfile", "procfile", "gemfile",
    "readme", "license", "changelog", ".gitignore", ".dockerignore", ".editorconfig",
    ".env", ".bashrc", ".zshrc", ".profile", "codeowners",
})
# Formats a person might reasonably send that this cannot read yet; named in the
# refusal so it says what to do instead of "unsupported".
NOT_YET = {
    ".xlsx": "таблицы Excel пока не читаю — сохрани как CSV и пришли",
    ".xls": "таблицы Excel пока не читаю — сохрани как CSV и пришли",
    ".pptx": "презентации пока не читаю — сохрани как PDF и пришли",
    ".doc": "старый формат Word (.doc) не читаю — сохрани как .docx или PDF",
    ".heic": "HEIC не принимает модель — пришли как фото, а не файлом, или в JPEG/PNG",
    ".heif": "HEIF не принимает модель — пришли как фото, а не файлом, или в JPEG/PNG",
    ".zip": "архивы не распаковываю — пришли нужные файлы по отдельности",
    ".rar": "архивы не распаковываю — пришли нужные файлы по отдельности",
    ".7z": "архивы не распаковываю — пришли нужные файлы по отдельности",
    ".tar": "архивы не распаковываю — пришли нужные файлы по отдельности",
    ".gz": "архивы не распаковываю — пришли нужные файлы по отдельности",
}


@dataclass(frozen=True)
class Incoming:
    """A file as the front door received it."""

    name: str
    mime: str
    data: bytes


@dataclass(frozen=True)
class OutgoingFile:
    """A file the agent asked to send."""

    name: str
    data: bytes
    caption: str = ""


# -- what a file is ---------------------------------------------------------------


def extension(name: str) -> str:
    return PurePosixPath(name.replace("\\", "/")).suffix.lower()


def refusal_for(name: str, mime: str = "") -> str | None:
    """Why a file is not even worth downloading, or None when it might be readable."""
    reason = NOT_YET.get(extension(name))
    if reason is None and mime.lower() in ("image/heic", "image/heif"):
        reason = NOT_YET[".heic"]
    return f"{name}: {reason}" if reason else None


def classify(name: str, mime: str, data: bytes) -> str | None:
    """'image', 'pdf', 'docx' or 'text' — or None when it is none of those."""
    ext = extension(name)
    mime = (mime or "").lower().split(";")[0].strip()
    if mime in IMAGE_MIMES or ext in IMAGE_EXTENSIONS:
        return "image"
    if mime == PDF_MIME or ext == ".pdf" or data.startswith(b"%PDF-"):
        return "pdf"
    if mime == DOCX_MIME or ext == ".docx":
        return "docx"
    bare = PurePosixPath(name.replace("\\", "/")).name.lower()
    if (
        mime.startswith("text/")
        or mime in TEXT_MIMES
        or ext in TEXT_EXTENSIONS
        or bare in TEXT_NAMES
        or bare.startswith(("dockerfile", "makefile"))
    ):
        return "text"
    # A name and a type that say nothing — application/octet-stream, no extension —
    # but bytes that read as text are text. The common case is a log or a config
    # saved without an extension.
    if decode_text(data) is not None:
        return "text"
    return None


def decode_text(data: bytes) -> str | None:
    """The bytes as text, or None when they are not text.

    UTF-8 first (with or without a BOM), UTF-16 when a BOM says so, then cp1251, the
    encoding a Russian Windows machine saves "plain text" in. NUL bytes without a
    UTF-16 BOM mean binary.
    """
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            return None
    if b"\x00" in data[:8192]:
        return None
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return None


def docx_text(data: bytes) -> str | None:
    """The text of a .docx: paragraphs as lines, tabs and table cells as tabs.

    A .docx is a zip of XML, and word/document.xml holds the body. Reading it with the
    standard library keeps a parsing dependency out of the image for a format that
    is, for this purpose, text with tags around it.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            xml = archive.read("word/document.xml").decode("utf-8", errors="replace")
    except (zipfile.BadZipFile, KeyError, OSError):
        return None
    # A table cell holds paragraphs of its own: its last one ends the cell, not a line.
    xml = re.sub(r"</w:p>\s*</w:tc>", "</w:tc>", xml)
    xml = re.sub(r"</w:tc>", "\t", xml)
    xml = re.sub(r"</w:tr>|</w:p>", "\n", xml)
    xml = re.sub(r"<w:(?:br|cr)\b[^>]*/>", "\n", xml)
    xml = re.sub(r"<w:tab\b[^>]*/>", "\t", xml)
    text = html.unescape(re.sub(r"<[^>]+>", "", xml))
    text = re.sub(r"\t+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def pdf_pages(data: bytes) -> int:
    """Pages of a PDF, counted from its page objects; 0 when they are compressed away.

    Only for the note and the token estimate, so a miss is harmless.
    """
    return len(re.findall(rb"/Type\s*/Page(?![s\w])", data))


def _number(value: int) -> str:
    """60 000, with the space Russian text groups digits by."""
    return f"{value:,}".replace(",", " ")


def human_size(size: int) -> str:
    if size < 1024:
        return f"{size} Б"
    if size < 1024 * 1024:
        return f"{size / 1024:.0f} КБ"
    return f"{size / (1024 * 1024):.1f} МБ".replace(".", ",")


# -- the user message ---------------------------------------------------------------


def user_message(text: str, files: list[Incoming]) -> tuple[dict[str, Any] | None, list[str]]:
    """The user message for a text and its files, and what could not be used.

    Returns None as the message when nothing is left to send: no text and no file that
    could be read. The problems are for the person, one line per file.
    """
    problems: list[str] = []
    lines: list[str] = []
    blocks: list[str] = []
    binary: list[dict[str, Any]] = []
    binary_bytes = 0
    text_chars = 0

    for item in files:
        kind = classify(item.name, item.mime, item.data)
        size = human_size(len(item.data))
        if kind is None:
            problems.append(
                f"{item.name}: такой формат я не читаю. Могу фото и картинки, PDF, "
                "текстовые файлы (код, конфиги, логи, CSV) и .docx."
            )
            continue
        if kind in ("image", "pdf"):
            if len(item.data) > MAX_FILE_BYTES:
                problems.append(f"{item.name}: больше 20 МБ, такой файл я не возьму.")
                continue
            if binary_bytes + len(item.data) > MAX_MESSAGE_BINARY_BYTES:
                problems.append(
                    f"{item.name}: не влез — вместе с остальными файлами этого сообщения "
                    "больше 30 МБ. Пришли его отдельно."
                )
                continue
            binary_bytes += len(item.data)
            if kind == "image":
                mime = _image_mime(item)
                binary.append(_binary("image", item.name, mime, item.data, IMAGE_TOKENS))
                lines.append(f"- {item.name} — изображение, {size}")
            else:
                pages = pdf_pages(item.data)
                tokens = pages * PDF_PAGE_TOKENS if pages else max(PDF_PAGE_TOKENS, len(item.data) // 200)
                binary.append(_binary("pdf", item.name, PDF_MIME, item.data, tokens))
                counted = f", {pages} стр." if pages else ""
                lines.append(f"- {item.name} — PDF{counted}, {size}")
            continue

        body = docx_text(item.data) if kind == "docx" else decode_text(item.data)
        if body is None:
            problems.append(f"{item.name}: не смог прочитать текст файла.")
            continue
        room = min(MAX_FILE_TEXT, MAX_MESSAGE_TEXT - text_chars)
        if room <= 0:
            problems.append(
                f"{item.name}: не влез — текста в файлах этого сообщения уже больше "
                f"{_number(MAX_MESSAGE_TEXT)} символов. Пришли его отдельно."
            )
            continue
        cut = ""
        if len(body) > room:
            cut = f" (показаны первые {_number(room)} из {_number(len(body))} символов)"
            body = body[:room]
        text_chars += len(body)
        what = "документ Word" if kind == "docx" else "текст"
        lines.append(f"- {item.name} — {what}, {size}, содержимое ниже{cut}")
        blocks.append(f"----- {item.name} -----\n{body}\n----- конец {item.name} -----")

    text = text.strip()
    if not lines and not text:
        return None, problems

    parts = [text or "(сообщение без текста — только файлы)"]
    if lines:
        parts.append("📎 Вложения:\n" + "\n".join(lines))
    parts.extend(blocks)
    message: dict[str, Any] = {"role": "user", "content": "\n\n".join(parts)}
    if binary:
        message[ATTACHMENTS_KEY] = binary
    return message, problems


def _image_mime(item: Incoming) -> str:
    mime = (item.mime or "").lower().split(";")[0].strip()
    if mime in IMAGE_MIMES:
        return mime
    return IMAGE_EXTENSIONS.get(extension(item.name), "image/jpeg")


def _binary(kind: str, name: str, mime: str, data: bytes, tokens: int) -> dict[str, Any]:
    return {
        "kind": kind,
        "name": name,
        "mime": mime,
        "size": len(data),
        "tokens": tokens,
        "data": base64.b64encode(data).decode("ascii"),
    }


# -- into the provider's shape ------------------------------------------------------


def binary_of(message: dict[str, Any]) -> list[dict[str, Any]]:
    return list(message.get(ATTACHMENTS_KEY) or [])


def has_binary(messages: list[dict[str, Any]]) -> bool:
    return any(binary_of(m) for m in messages)


def token_estimate(message: dict[str, Any]) -> int:
    return sum(int(item.get("tokens") or IMAGE_TOKENS) for item in binary_of(message))


def _data_url(item: dict[str, Any]) -> str:
    return f"data:{item['mime']};base64,{item['data']}"


def chat_content(message: dict[str, Any]) -> Any:
    """The message's content for /chat/completions: text, then each file."""
    files = binary_of(message)
    if not files:
        return message.get("content")
    parts: list[dict[str, Any]] = [{"type": "text", "text": message.get("content") or ""}]
    for item in files:
        if item["kind"] == "image":
            parts.append({"type": "image_url", "image_url": {"url": _data_url(item)}})
        else:
            parts.append(
                {"type": "file", "file": {"filename": item["name"], "file_data": _data_url(item)}}
            )
    return parts


def responses_content(message: dict[str, Any]) -> Any:
    """The message's content for /responses: input_text, then each file."""
    files = binary_of(message)
    if not files:
        return message.get("content")
    parts: list[dict[str, Any]] = [{"type": "input_text", "text": message.get("content") or ""}]
    for item in files:
        if item["kind"] == "image":
            parts.append({"type": "input_image", "image_url": _data_url(item)})
        else:
            parts.append(
                {"type": "input_file", "filename": item["name"], "file_data": _data_url(item)}
            )
    return parts


def for_chat(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The transcript for /chat/completions, files as content parts. Copies only the
    messages that carry files; the rest go through as they are."""
    out: list[dict[str, Any]] = []
    for message in messages:
        if binary_of(message):
            copy = {k: v for k, v in message.items() if k != ATTACHMENTS_KEY}
            copy["content"] = chat_content(message)
            out.append(copy)
        else:
            out.append(message)
    return out


def as_text_only(messages: list[dict[str, Any]], why: str) -> list[dict[str, Any]]:
    """The transcript for a backend that takes no files: each file becomes a line."""
    out: list[dict[str, Any]] = []
    for message in messages:
        files = binary_of(message)
        if not files:
            out.append(message)
            continue
        copy = {k: v for k, v in message.items() if k != ATTACHMENTS_KEY}
        copy["content"] = _with_note(message.get("content") or "", files, why)
        out.append(copy)
    return out


def drop_binary(messages: list[dict[str, Any]], why: str) -> bool:
    """Take the files out of the transcript itself, each replaced by a note.

    In place, on purpose: the transcript is rebuilt from these messages on every step
    and every turn, and a file the model refused would otherwise be sent again with
    every one of them. Returns whether there was anything to drop.
    """
    dropped = False
    for message in messages:
        files = binary_of(message)
        if not files:
            continue
        message["content"] = _with_note(message.get("content") or "", files, why)
        message.pop(ATTACHMENTS_KEY, None)
        dropped = True
    return dropped


def _with_note(content: str, files: list[dict[str, Any]], why: str) -> str:
    names = ", ".join(item["name"] for item in files)
    return f"{content}\n\n[файлы не переданы модели ({names}): {why}]"


def stored_content(message: dict[str, Any]) -> Any:
    """What goes into the database for a message: its text, and for one that carried
    files, a line saying they are not kept."""
    content = message.get("content")
    if binary_of(message):
        return f"{content or ''}\n\n[сами файлы в истории не хранятся: после перезапуска агента их уже нет]"
    return content


# -- outgoing -------------------------------------------------------------------------

MAX_OUTGOING_BYTES = 5 * 1024 * 1024
MAX_OUTGOING_FILES = 10
MAX_CAPTION = 900  # Telegram allows 1024 characters in a caption, minus room for markup

_UNSAFE_NAME = re.compile(r'[\x00-\x1f<>:"/\\|?*]+')


def safe_filename(raw: Any) -> str:
    """A file name Telegram and every desktop will take: no path, no reserved
    characters, at most 100 characters with the extension kept."""
    name = str(raw or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = _UNSAFE_NAME.sub("_", name).strip(" .")
    if not name:
        return "file.txt"
    if len(name) > 100:
        suffix = PurePosixPath(name).suffix[:15]
        name = name[: 100 - len(suffix)] + suffix
    return name


def outgoing(arguments: dict[str, Any]) -> tuple[OutgoingFile | None, str]:
    """A file from the arguments of `files__send`, or None and what was wrong."""
    content = arguments.get("content")
    if not isinstance(content, str) or not content:
        return None, "нужен content — полный текст файла"
    data = content.encode("utf-8")
    if len(data) > MAX_OUTGOING_BYTES:
        return None, (
            f"файл слишком большой: {human_size(len(data))}, можно до "
            f"{human_size(MAX_OUTGOING_BYTES)}. Раздели на части."
        )
    name = safe_filename(arguments.get("filename"))
    caption = " ".join(str(arguments.get("caption") or "").split())[:MAX_CAPTION]
    return OutgoingFile(name=name, data=data, caption=caption), (
        f"файл {name} ({human_size(len(data))}) будет отправлен в чат вместе с ответом. "
        "Не пересказывай его целиком в ответе — скажи главное."
    )
