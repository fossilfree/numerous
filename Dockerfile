FROM python:3.15.2-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /usr/local/bin/uv
WORKDIR /numerous
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-install-project
COPY README.md LICENSE.txt ./
COPY numerous/ numerous/
RUN uv sync --locked
ENV PATH="/numerous/.venv/bin:$PATH"
