FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1

RUN groupadd -g 65532 sandbox \
    && useradd -u 65532 -g 65532 -M -s /usr/sbin/nologin sandbox \
    && mkdir -p /opt/alpha /app /input \
    && chmod 0755 /opt/alpha /app /input

COPY container_runner.py /opt/alpha/container_runner.py
RUN chmod 0555 /opt/alpha/container_runner.py

USER 65532:65532
WORKDIR /tmp
