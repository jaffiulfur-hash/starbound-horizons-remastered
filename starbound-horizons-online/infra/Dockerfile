# The backend, the match worker and the admin tool in one image; the command chooses. The game client isn't in it.
ARG BASE=python:3.13-slim-trixie
FROM ${BASE}
WORKDIR /app
COPY requirements/server.txt requirements/
RUN pip install --no-cache-dir --require-hashes -r requirements/server.txt
COPY pyproject.toml ./
COPY config config
COPY starbound_online starbound_online
RUN pip install --no-cache-dir --no-deps --no-build-isolation -e . && useradd --system --uid 10001 sho && mkdir /outbox && chown sho /outbox
ENV PYTHONUNBUFFERED=1
USER sho
CMD ["starbound-online-server"]
