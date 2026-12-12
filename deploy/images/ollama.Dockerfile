# Ollama with nemotron-mini baked in (Ask AI / RAG chat of the :8086 viewer) - release image (Dec 11 2026).
#
# Bakes the model so the cluster needs no access to registry.ollama.ai at install time.
# Named context: --build-context ollama=ollama-data/models (the dev stack's model store with nemotron-mini)
# ollama/ollama 0.16.2 (the version running in the dev stack), pinned by digest
ARG BASE=ollama/ollama@sha256:0764cf55b4a33bcecca10f718394d097ef7d464b75669a14f0cd4ac1a8b9a0c5
FROM ${BASE}

COPY --from=ollama manifests/registry.ollama.ai/library/nemotron-mini /root/.ollama/models/manifests/registry.ollama.ai/library/nemotron-mini
COPY --from=ollama blobs /root/.ollama/models/blobs
ENV OLLAMA_HOST=0.0.0.0:11434 \
    OLLAMA_KEEP_ALIVE=10m
EXPOSE 11434
