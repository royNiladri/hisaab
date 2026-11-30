FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1
COPY pyproject.toml uv.lock .python-version README.md LICENSE ./
RUN uv sync --locked --no-install-project
COPY src ./src
COPY scripts ./scripts
COPY eval ./eval
RUN uv sync --locked
ENTRYPOINT ["uv", "run", "--no-sync", "hisaab"]
