"""Screen settings that matter for privacy. Skipped without the `ui` extra, as in CI."""

import pytest

gr = pytest.importorskip("gradio")


def test_the_chat_cannot_publish_or_fetch():
    from hisaab.ui.app import build_ui

    ui = build_ui(graph=None, mode="hybrid")
    [chat] = [block for block in ui.blocks.values() if isinstance(block, gr.Chatbot)]

    assert chat.buttons == ["copy"]  # no "share": it posts the conversation to Hugging Face
    assert chat.sanitize_html and not chat.allow_file_downloads and chat.latex_delimiters == []
