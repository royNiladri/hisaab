"""Phase 5 (only if time): minimal Gradio chat over the same compiled graph.

    import gradio as gr
    def respond(message, history, request: gr.Request):
        cfg = {"configurable": {"thread_id": request.session_hash}}
        state = app.invoke({"messages": [HumanMessage(message)]}, cfg)
        if "__interrupt__" in state:
            p = state["__interrupt__"][0].value
            return f"Approval needed: {p}. Reply 'yes' or 'no'."   # next message -> Command(resume=...)
        return state["answer"]
    gr.ChatInterface(respond, title="Hisaab").launch()

Show the route (cloud / local_fallback) under each answer. It makes the privacy
boundary visible in the screenshot for the README.
"""
