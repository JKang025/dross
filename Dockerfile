FROM python:3.11-slim

RUN useradd -m -u 1000 agentuser

USER 1000:1000
WORKDIR /work
