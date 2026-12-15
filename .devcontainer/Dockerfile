FROM node:22-bookworm-slim AS codex
RUN npm install --global @openai/codex && codex --version

FROM python:3.15.3-slim-bookworm AS python

FROM rocker/r-ver:4.6.2
ARG TARGETARCH
ARG QUARTO_VERSION=1.8.27
COPY --from=codex /usr/local/bin/node /usr/local/bin/node
COPY --from=codex /usr/local/lib/node_modules/@openai /usr/local/lib/node_modules/@openai
RUN ln -s /usr/local/lib/node_modules/@openai/codex/bin/codex.js /usr/local/bin/codex \
    && codex --version \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       curl git openssh-client libuv1-dev libsqlite3-0 libexpat1 libffi8 libbz2-1.0 liblzma5 \
       libpng-dev pkg-config libxml2-dev libicu-dev libgomp1 texlive-latex-extra texlive-luatex \
       texlive-fonts-recommended lmodern \
    && rm -rf /var/lib/apt/lists/* \
    && (id ubuntu || useradd -m -s /bin/bash ubuntu)

RUN curl -fsSL -o /tmp/quarto.deb \
       "https://github.com/quarto-dev/quarto-cli/releases/download/v${QUARTO_VERSION}/quarto-${QUARTO_VERSION}-linux-${TARGETARCH}.deb" \
    && dpkg -i /tmp/quarto.deb && rm /tmp/quarto.deb && quarto --version

COPY --from=python /usr/local/ /usr/local/
RUN ldconfig

USER ubuntu
ENV VIRTUAL_ENV=/home/ubuntu/venv \
    RENV_PATHS_LIBRARY=/home/ubuntu/renv-library \
    MPLBACKEND=Agg
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}" RETICULATE_PYTHON="${VIRTUAL_ENV}/bin/python"
RUN python3.15 -m venv "$VIRTUAL_ENV"
