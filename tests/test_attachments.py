"""Files in a conversation: what a file is, the message it becomes, and its way to a model.

Images and PDFs ride on the user message as base64 and turn into the provider's parts
only at the last moment; text files and .docx become text in the message. The shapes
the provider parts take were measured against the live resource (attachments.py), so
these tests pin them.
"""

from __future__ import annotations

import base64
import io
import zipfile

from agentcore.attachments import (
    ATTACHMENTS_KEY,
    MAX_FILE_TEXT,
    MAX_MESSAGE_BINARY_BYTES,
    Incoming,
    as_text_only,
    chat_content,
    classify,
    decode_text,
    docx_text,
    drop_binary,
    for_chat,
    outgoing,
    pdf_pages,
    refusal_for,
    responses_content,
    safe_filename,
    stored_content,
    token_estimate,
    user_message,
)
from agentcore.memory import estimate_tokens

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
PDF = b"%PDF-1.4\n1 0 obj << /Type /Page >> endobj\n2 0 obj << /Type /Page >> endobj\n%%EOF"


def docx(*paragraphs: str, table: tuple[str, str] | None = None) -> bytes:
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    if table:
        body += (
            "<w:tbl><w:tr>"
            + "".join(f"<w:tc><w:p><w:r><w:t>{cell}</w:t></w:r></w:p></w:tc>" for cell in table)
            + "</w:tr></w:tbl>"
        )
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="w"><w:body>'
        + body
        + "</w:body></w:document>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", xml)
    return buffer.getvalue()


# -- what a file is -------------------------------------------------------------------


def test_images_pdfs_documents_and_text_are_told_apart() -> None:
    assert classify("photo.jpg", "image/jpeg", PNG) == "image"
    assert classify("diagram.PNG", "application/octet-stream", PNG) == "image"
    assert classify("report.pdf", "", PDF) == "pdf"
    assert classify("noname", "application/octet-stream", PDF) == "pdf"  # by its magic
    assert classify("cv.docx", "", docx("x")) == "docx"
    assert classify("deploy.yaml", "application/octet-stream", b"a: 1") == "text"
    assert classify("Dockerfile", "", b"FROM alpine") == "text"
    assert classify("notes", "", "просто текст".encode()) == "text"  # sniffed


def test_binary_without_a_known_type_is_nothing() -> None:
    assert classify("blob.bin", "application/octet-stream", b"\x00\x01\x02\x03") is None


def test_formats_it_cannot_read_are_refused_before_downloading_with_what_to_do() -> None:
    assert "CSV" in refusal_for("budget.xlsx")
    assert "JPEG" in refusal_for("IMG_0001.HEIC")
    assert "JPEG" in refusal_for("photo", "image/heic")
    assert refusal_for("deploy.yaml") is None


def test_text_is_read_in_the_encodings_people_actually_save_in() -> None:
    assert decode_text("привет".encode()) == "привет"
    assert decode_text(b"\xef\xbb\xbfhello") == "hello"  # UTF-8 with a BOM
    assert decode_text("привет".encode("cp1251")) == "привет"
    assert decode_text("hi".encode("utf-16")) == "hi"
    assert decode_text(b"PK\x03\x04\x00\x00") is None


def test_a_docx_becomes_its_paragraphs_and_table_cells() -> None:
    text = docx("Первый абзац", "Second &amp; last", table=("A", "B"))
    assert docx_text(text) == "Первый абзац\nSecond & last\nA\tB"
    assert docx_text(b"not a zip") is None


def test_pdf_pages_are_counted_from_their_page_objects() -> None:
    assert pdf_pages(PDF) == 2
    assert pdf_pages(b"%PDF-1.4 /Type /Pages") == 0


# -- the user message ------------------------------------------------------------------


def test_a_photo_and_a_csv_make_one_message_with_the_photo_beside_it() -> None:
    message, problems = user_message(
        "что тут?",
        [
            Incoming("photo-1.jpg", "image/jpeg", PNG),
            Incoming("data.csv", "text/csv", b"a,b\n1,2"),
        ],
    )
    assert problems == []
    assert message["role"] == "user"
    content = message["content"]
    assert content.startswith("что тут?")
    assert "photo-1.jpg — изображение" in content
    assert "data.csv — текст" in content
    assert "----- data.csv -----\na,b\n1,2\n----- конец data.csv -----" in content
    [image] = message[ATTACHMENTS_KEY]
    assert image["kind"] == "image"
    assert image["mime"] == "image/jpeg"
    assert base64.b64decode(image["data"]) == PNG


def test_files_without_a_caption_still_make_a_message() -> None:
    message, _ = user_message("", [Incoming("deploy.yaml", "", b"replicas: 1")])
    assert message["content"].startswith("(сообщение без текста — только файлы)")
    assert ATTACHMENTS_KEY not in message  # nothing binary, nothing beside the text


def test_an_unreadable_file_is_reported_and_nothing_is_sent_for_it() -> None:
    message, problems = user_message("", [Incoming("blob.bin", "", b"\x00\x01\x02")])
    assert message is None
    assert problems and "blob.bin" in problems[0]


def test_a_caption_survives_a_file_that_could_not_be_read() -> None:
    message, problems = user_message("посмотри", [Incoming("blob.bin", "", b"\x00\x01")])
    assert message == {"role": "user", "content": "посмотри"}
    assert len(problems) == 1


def test_long_text_is_cut_and_says_how_much_was_shown() -> None:
    message, _ = user_message("", [Incoming("big.log", "", b"x" * (MAX_FILE_TEXT + 10))])
    assert "показаны первые 60 000 из 60 010 символов" in message["content"]


def test_images_beyond_the_message_limit_are_refused_by_name() -> None:
    big = PNG + b"\x00" * (MAX_MESSAGE_BINARY_BYTES // 2)
    message, problems = user_message(
        "", [Incoming("a.png", "image/png", big), Incoming("b.png", "image/png", big),
             Incoming("c.png", "image/png", big)]
    )
    assert len(message[ATTACHMENTS_KEY]) == 1
    assert [p.split(":")[0] for p in problems] == ["b.png", "c.png"]


# -- into the provider's shape ---------------------------------------------------------


def _with_files() -> dict:
    message, _ = user_message(
        "смотри", [Incoming("a.png", "image/png", PNG), Incoming("r.pdf", "application/pdf", PDF)]
    )
    return message


def test_chat_completions_gets_text_then_image_url_then_file() -> None:
    parts = chat_content(_with_files())
    assert parts[0]["type"] == "text" and parts[0]["text"].startswith("смотри")
    assert parts[1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(PNG).decode()},
    }
    assert parts[2]["type"] == "file"
    assert parts[2]["file"]["filename"] == "r.pdf"
    assert parts[2]["file"]["file_data"].startswith("data:application/pdf;base64,")


def test_responses_gets_input_text_then_input_image_then_input_file() -> None:
    parts = responses_content(_with_files())
    assert [p["type"] for p in parts] == ["input_text", "input_image", "input_file"]
    assert parts[1]["image_url"].startswith("data:image/png;base64,")
    assert parts[2]["filename"] == "r.pdf"


def test_a_message_without_files_keeps_its_plain_content() -> None:
    plain = {"role": "user", "content": "hi"}
    assert chat_content(plain) == "hi"
    assert responses_content(plain) == "hi"
    assert for_chat([plain])[0] is plain


def test_for_chat_copies_and_leaves_the_transcript_alone() -> None:
    message = _with_files()
    [shaped] = for_chat([message])
    assert ATTACHMENTS_KEY not in shaped
    assert isinstance(shaped["content"], list)
    assert ATTACHMENTS_KEY in message  # still there for the next step


def test_a_model_without_eyes_gets_a_line_per_file() -> None:
    [shaped] = as_text_only([_with_files()], "нет глаз")
    assert isinstance(shaped["content"], str)
    assert "[файлы не переданы модели (a.png, r.pdf): нет глаз]" in shaped["content"]
    assert ATTACHMENTS_KEY not in shaped


def test_dropping_takes_the_files_out_of_the_transcript_itself() -> None:
    message = _with_files()
    transcript = [{"role": "system", "content": "s"}, message]
    assert drop_binary(transcript, "отказ") is True
    assert ATTACHMENTS_KEY not in message
    assert "отказ" in message["content"]
    assert drop_binary(transcript, "again") is False


def test_what_is_stored_says_the_files_are_not_kept() -> None:
    assert "сами файлы в истории не хранятся" in stored_content(_with_files())
    assert stored_content({"role": "user", "content": "hi"}) == "hi"


def test_files_count_towards_the_history_budget_in_tokens() -> None:
    message = _with_files()
    assert token_estimate(message) == 1_000 + 2 * 1_500  # an image and a two-page PDF
    assert estimate_tokens([message]) >= token_estimate(message)


# -- outgoing -------------------------------------------------------------------------


def test_a_file_name_loses_its_path_and_reserved_characters() -> None:
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("C:\\temp\\a:b?.txt") == "a_b_.txt"
    assert safe_filename("") == "file.txt"
    long = safe_filename("x" * 300 + ".yaml")
    assert len(long) == 100 and long.endswith(".yaml")


def test_an_outgoing_file_is_its_text_in_utf8() -> None:
    file, said = outgoing({"filename": "отчёт.md", "content": "# Итог", "caption": "  вот \n он "})
    assert file.name == "отчёт.md"
    assert file.data == "# Итог".encode()
    assert file.caption == "вот он"
    assert "будет отправлен" in said


def test_an_outgoing_file_needs_content_and_a_sane_size() -> None:
    assert outgoing({"filename": "a.txt"})[0] is None
    assert outgoing({"filename": "a.txt", "content": ""})[0] is None
    too_big, said = outgoing({"filename": "a.txt", "content": "x" * (6 * 1024 * 1024)})
    assert too_big is None and "слишком большой" in said
