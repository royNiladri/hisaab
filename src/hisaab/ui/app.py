"""Minimal Gradio chat over the same compiled graph as `hisaab ask`.

    uv sync --group dev --extra ui
    uv run hisaab ui

Local only: bound to 127.0.0.1, no public share link, no authentication. Anyone who can use
this machine's loopback address can use it. BETA: synthetic data only.

All logic lives in session.py; this file draws it.
"""

from __future__ import annotations

import os

# set before importing gradio, which reads them: no usage analytics or version check
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import gradio as gr  # noqa: E402

from hisaab.ui.session import ChatSession, Turn, safe_markdown  # noqa: E402

BANNER = (
    "**BETA. Use synthetic data only.** Privacy masking has known gaps (see the README). "
    "In hybrid mode, masked text, amounts, dates and categories are sent to the cloud model."
)
EXAMPLES = [
    "How much did we spend on dining and food delivery in August 2026?",
    "How much money did I send to Rahul Kumar in total?",
    "Are there any prepayment charges on my home loan?",
    "Set a monthly budget cap of 15000 rupees for dining and delivery.",
]


def build_ui(graph, mode: str) -> gr.Blocks:
    # one agent run at a time: sessions share two SQLite connections, and the privacy
    # nodes use the vault outside the tools' lock
    serial = {"concurrency_limit": 1, "concurrency_id": "agent", "api_visibility": "private"}

    with gr.Blocks(title="Hisaab", analytics_enabled=False) as ui:
        session = gr.State(None)  # one ChatSession per browser tab, created on first use
        gr.Markdown(f"# Hisaab\n{BANNER}\n\nPrivacy mode: `{mode}`")
        chat = gr.Chatbot(
            height=420,
            show_label=False,
            buttons=["copy"],  # the default includes "share", which posts the chat to Hugging Face
            sanitize_html=True,
            allow_tags=False,
            allow_file_downloads=False,
            latex_delimiters=[],
        )
        with gr.Group(visible=False) as approval_box:
            pending = gr.JSON(label="Waiting for your approval")
            with gr.Row():
                approve = gr.Button("Approve", variant="primary")
                reject = gr.Button("Reject", variant="stop")
        with gr.Row():
            question = gr.Textbox(placeholder="Ask about your money", show_label=False, scale=6)
            send = gr.Button("Ask", variant="primary", scale=1)
        gr.Examples(EXAMPLES, inputs=question)
        with gr.Accordion("What the model works with (masked conversation)", open=False):
            # a Textbox shows plain text: nothing in it is rendered
            masked = gr.Textbox(show_label=False, lines=12, max_lines=30, interactive=False)

        outputs = [session, chat, question, send, masked, approval_box, pending]

        def view(chat_session, history, turn: Turn):
            waiting = turn.approval is not None
            reply = safe_markdown(turn.reply)
            if turn.meta:
                reply += f"\n\n*{safe_markdown(turn.meta)}*"
            return (
                chat_session,
                [*history, {"role": "assistant", "content": reply}],
                gr.update(value="", interactive=not waiting),
                gr.update(interactive=not waiting),
                turn.masked or gr.update(),
                gr.update(visible=waiting),
                turn.approval,
            )

        def on_ask(text, history, chat_session):
            if not text.strip():
                yield (chat_session, history, *[gr.update()] * 5)
                return
            chat_session = chat_session or ChatSession(graph)
            history = [*history, {"role": "user", "content": safe_markdown(text)}]
            yield (chat_session, history, gr.update(interactive=False), gr.update(interactive=False)) + (
                gr.update(),
            ) * 3
            yield view(chat_session, history, chat_session.send(text))

        def decider(approved: bool):
            def on_decide(history, chat_session):
                if chat_session is None:
                    return (chat_session, history, *[gr.update()] * 5)
                label = "Approved" if approved else "Rejected"
                history = [*history, {"role": "user", "content": label}]
                return view(chat_session, history, chat_session.decide(approved))

            return on_decide

        for trigger in (send.click, question.submit):
            trigger(on_ask, [question, chat, session], outputs, **serial)
        approve.click(decider(True), [chat, session], outputs, **serial)
        reject.click(decider(False), [chat, session], outputs, **serial)

    return ui


def launch(graph, mode: str, port: int = 7860) -> None:
    system_fonts = gr.themes.Default(  # the default theme can ask the browser to fetch web fonts
        font=["system-ui", "sans-serif"], font_mono=["ui-monospace", "Consolas", "monospace"]
    )
    build_ui(graph, mode).queue().launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,  # explicit: GRADIO_SHARE must not be able to publish this
        mcp_server=False,
        ssr_mode=False,
        enable_monitoring=False,
        run_history=False,  # would keep questions and answers (real names) in the browser
        footer_links=[],
        strict_cors=True,
        theme=system_fonts,
    )
