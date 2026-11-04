# Images for the two sandboxed halves of the agent loop.
#
#   runner  executes one candidate against a label-free bundle, with no network.
#   agent   runs one headless Claude Code session against a scratch directory.
#
# Neither image contains the tcri package, the repository, or any study data. The
# only study-derived content that ever enters a container is what the harness mounts
# for that one run. See docs/safeguards.md.
#
# Build with `uv run python -m tcri.cli sandbox-build`, which records image digests.

# Base images are pinned by digest; the tag is kept for readability only.
ARG PYTHON_IMAGE=python:3.12.11-slim-bookworm@sha256:519591d6871b7bc437060736b9f7456b8731f1499a57e22e6c285135ae657bf7
ARG NODE_IMAGE=node:22.20.0-bookworm-slim@sha256:b21fe589dfbe5cc39365d0544b9be3f1f33f55f3c86c87a76ff65a02f8f5848e
ARG ALPINE_IMAGE=alpine:3.20@sha256:d9e853e87e55526f6b2917df91a2115c36dd7c696a35be12163d44e6e2a4b6bc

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
# Fit and every prediction batch run in separate containers; a fixed hash seed gives
# them one iteration order for sets of strings (config.RUNNER_HASH_SEED).
ENV PYTHONHASHSEED=0
ENTRYPOINT ["python", "/opt/runner/candidate_runner.py"]

FROM base AS agent-install
ARG CLAUDE_CODE_VERSION=2.1.285
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && npm install --prefix /opt/claude --global --no-fund --no-audit "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}"

FROM base AS agent
# Node and npm stay in the install stage. The CLI lives under /opt/claude, off PATH,
# so the agent's shell has no `claude`, `node`, or `npm` to start a second session or
# install anything with.
ARG CLAUDE_CODE_VERSION=2.1.285
COPY --from=agent-install /opt/claude /opt/claude
COPY start-agent.sh /opt/tcri/start-agent.sh
# The PreToolUse hook and the settings file that registers it, read-only to the agent.
COPY boundary_hook.py /opt/tcri/boundary_hook.py
COPY agent-settings.json /opt/tcri/agent-settings.json
RUN chmod 0555 /opt/tcri/start-agent.sh \
    && chmod 0444 /opt/tcri/boundary_hook.py /opt/tcri/agent-settings.json
LABEL org.quantumrise.tcri.claude-code-version="${CLAUDE_CODE_VERSION}"
USER agent
WORKDIR /work
ENV CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
    DISABLE_AUTOUPDATER=1 \
    DISABLE_TELEMETRY=1 \
    DISABLE_ERROR_REPORTING=1
ENTRYPOINT ["/opt/tcri/start-agent.sh"]

FROM ${ALPINE_IMAGE} AS egress
# Forward proxy for the agent's only permitted destination. The agent container sits
# on an internal Docker network with no route out; this proxy is its single exit.
RUN apk add --no-cache tinyproxy=1.11.2-r0
COPY tinyproxy.conf /etc/tinyproxy/tinyproxy.conf
COPY egress-allowlist.txt /etc/tinyproxy/allowlist
USER tinyproxy
ENTRYPOINT ["tinyproxy", "-d", "-c", "/etc/tinyproxy/tinyproxy.conf"]
