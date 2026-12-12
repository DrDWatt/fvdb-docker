# PLY model service (:8001) - release image for the Helm charts (WWT ATC, Dec 11 2026).
#
# The :8086 viewer keeps per-model documents (Upload Info -> model summary used by Ask AI) here.
# Thin layer on fvdb-rendering-minimal with the code docker-compose bind-mounts.
# Named context: --build-context rendering=rendering-service
ARG BASE=fvdb-rendering-minimal:latest
FROM ${BASE}

COPY --from=rendering rendering_service_clean.py /app/rendering_service.py
EXPOSE 8001
CMD ["uvicorn", "rendering_service:app", "--host", "0.0.0.0", "--port", "8001"]
