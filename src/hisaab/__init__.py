import os

# LangSmith ships with langchain-core and is switched on by an env var alone. It would send
# graph inputs and outputs (raw question, rehydrated answer) to a hosted service without
# passing the egress guard. Force it off here, before anything reads these (they're cached).
# Assignment, not setdefault: a stray shell or .env value must not win.
for _var in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
    os.environ[_var] = "false"
