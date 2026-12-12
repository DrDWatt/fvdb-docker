# Reality Engine :8086 viewer - release image for the Helm charts (WWT ATC, Dec 11 2026).
#
# Thin layer on the SuperSplat viewer image (supersplat-viewer/Dockerfile: pinned SuperSplat v1.27.1 build,
# torch nightly cu130 for GB10 sm_121, SAM3 weights) that adds the service code the docker-compose stack
# bind-mounts, including shared/viewer_common. Built by deploy/images/build-and-push.sh with named contexts:
#   --build-context viewer=supersplat-viewer --build-context common=shared/viewer_common
ARG BASE=supersplat-viewer:latest
FROM ${BASE}

COPY --from=viewer supersplat_service.py /app/supersplat_service.py
COPY --from=viewer features /app/features
COPY --from=viewer web /app/web
COPY --from=common . /app/viewer_common

# Tier selected by each Helm chart: view | analyze | reconstruct
ENV VIEWER_PROFILE=view \
    VIEWER_PORT=8086 \
    MODEL_DIR=/app/splat-models \
    SAM3_MODEL_DIR=/app/models/sam3
EXPOSE 8086
CMD ["python3", "supersplat_service.py"]
