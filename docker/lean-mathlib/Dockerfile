# SPDX-License-Identifier: Apache-2.0
# Pre-baked Lean 4 + Mathlib .olean + lean4checker evaluation container.
# Built ONCE on trusted `main` via .github/workflows/build-lean-image.yml.
# PR runs MUST mount /opt/lean-cache read-only under `--network=none` and MUST
# NEVER rebuild Mathlib from source.

FROM debian:bookworm-slim AS builder

ARG LEAN_TOOLCHAIN=leanprover/lean4:v4.16.0
ARG MATHLIB_REV=v4.16.0
ARG LEAN4CHECKER_REV=v4.16.0

ENV DEBIAN_FRONTEND=noninteractive \
    ELAN_HOME=/opt/lean-cache/elan \
    LAKE_HOME=/opt/lean-cache/lake \
    PATH="/opt/lean-cache/elan/bin:/opt/lean-cache/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
      build-essential \
      libgmp-dev \
      pkg-config \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/lean-cache/elan /opt/lean-cache/lake /opt/lean-cache/bin /opt/lean-cache/mathlib-ws

# Install elan and pinned Lean toolchain without interactive prompts
RUN curl --proto '=https' --tlsv1.2 -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
      -o /tmp/elan-init.sh \
    && sh /tmp/elan-init.sh -y --no-modify-path --default-toolchain "${LEAN_TOOLCHAIN}" \
    && rm -f /tmp/elan-init.sh \
    && lean --version

# Fetch pre-compiled Mathlib .olean cache ONCE at image build time (never rebuild from source on PRs)
WORKDIR /opt/lean-cache/mathlib-ws
RUN printf '%s\n' "${LEAN_TOOLCHAIN}" > lean-toolchain \
    && printf 'name = "hub_mathlib_cache"\ndefaultTargets = []\n\n[[require]]\nname = "mathlib"\ngit = "https://github.com/leanprover-community/mathlib4.git"\nrev = "%s"\n' "${MATHLIB_REV}" > lakefile.toml \
    && lake update mathlib \
    && lake exe cache get \
    && find /opt/lean-cache/mathlib-ws/.lake/packages -name ".git" -type d -prune -exec rm -rf {} + \
    && rm -rf /opt/lean-cache/mathlib-ws/.lake/build/ir

# Build lean4checker at pinned revision and install into /opt/lean-cache/bin
RUN git clone --depth 1 --branch "${LEAN4CHECKER_REV}" https://github.com/leanprover/lean4checker.git /tmp/lean4checker \
    && cd /tmp/lean4checker \
    && lake build lean4checker \
    && cp .lake/build/bin/lean4checker /opt/lean-cache/bin/lean4checker \
    && rm -rf /tmp/lean4checker

# Seal /opt/lean-cache read-only ONCE in builder (avoid duplicating layer in final stage)
RUN find /opt/lean-cache -type f -exec chmod 0444 {} + \
    && find /opt/lean-cache -type d -exec chmod 0555 {} + \
    && chmod 0555 /opt/lean-cache/bin/lean4checker /opt/lean-cache/elan/bin/* \
    && find /opt/lean-cache/elan/toolchains -path "*/bin/*" -type f -exec chmod 0555 {} +

FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive \
    ELAN_HOME=/opt/lean-cache/elan \
    LAKE_HOME=/opt/lean-cache/lake \
    PATH="/opt/lean-cache/bin:/opt/lean-cache/elan/bin:${PATH}" \
    HOME=/tmp

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      python3 \
      libgmp10 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder --chown=root:root /opt/lean-cache /opt/lean-cache

LABEL org.opencontainers.image.title="SwarmCNS Hub Lean 4 Evaluator" \
      org.opencontainers.image.description="Pre-baked Lean 4 toolchain, read-only Mathlib .olean cache, and lean4checker" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.source="https://github.com/swarmcns/hub-evaluator"

USER 65534:65534
WORKDIR /workspace
CMD ["lean", "--version"]
