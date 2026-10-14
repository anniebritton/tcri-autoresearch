# Images for the two sandboxed halves of the agent loop.
#
#   runner  executes one candidate against a label-free bundle, with no network.
#   agent   runs one headless Claude Code session against a scratch directory.
#
# Neither image contains the tcri package, the repository, or any study data. The
# only study-derived content that ever enters a container is what the harness mounts
# for that one run. See agu-26/reports/agent-isolation.md.
#
# Build with `uv run python -m tcri.cli sandbox-build`, which records image digests.

ARG PYTHON_IMAGE=python:3.12.11-slim-bookworm
ARG NODE_IMAGE=node:22.20.0-bookworm-slim

FROM ${NODE_IMAGE} AS node

FROM ${PYTHON_IMAGE} AS base
# Library versions and hashes are exported from uv.lock, never re-resolved here.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && useradd --create-home --uid 10001 --shell /bin/bash agent

FROM base AS runner
# The runner is the one project file in this image. It imports numpy and the
# standard library only, so tcri itself is not importable here either.
COPY candidate_runner.py /opt/runner/candidate_runner.py
USER agent
WORKDIR /io
ENTRYPOINT ["python", "/opt/runner/candidate_runner.py"]

FROM base AS agent
ARG CLAUDE_CODE_VERSION=2.1.285
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && npm install --global --no-fund --no-audit "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}" \
    && npm cache clean --force
LABEL org.quantumrise.tcri.claude-code-version="${CLAUDE_CODE_VERSION}"
USER agent
WORKDIR /work
ENV CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
    DISABLE_AUTOUPDATER=1 \
    DISABLE_TELEMETRY=1 \
    DISABLE_ERROR_REPORTING=1

FROM alpine:3.20 AS egress
# Forward proxy for the agent's only permitted destination. The agent container sits
# on an internal Docker network with no route out; this proxy is its single exit.
RUN apk add --no-cache tinyproxy
COPY tinyproxy.conf /etc/tinyproxy/tinyproxy.conf
COPY egress-allowlist.txt /etc/tinyproxy/allowlist
USER tinyproxy
ENTRYPOINT ["tinyproxy", "-d", "-c", "/etc/tinyproxy/tinyproxy.conf"]
