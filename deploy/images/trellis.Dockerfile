# TRELLIS.2 image-to-3D service - release image for the Helm charts (WWT ATC, Dec 11 2026).
#
# Thin layer on trellis-service (trellis-service/Dockerfile: TRELLIS.2-4B, DINOv3 mirror and BiRefNet weights
# baked in) that adds the current service code and the TRELLIS-image-large sub-model TRELLIS.2 also loads
# (ckpts/ss_dec_conv3d_16l8_fp16, missing from images built before 2026-12-11), so loads run fully offline.
# Named contexts: --build-context trellis=trellis-service --build-context hfcache=trellis-data/hf-cache
ARG BASE=trellis-service:latest
FROM ${BASE}

COPY --from=trellis trellis_service.py /app/trellis_service.py
COPY --from=trellis static /app/static
COPY --from=hfcache models--microsoft--TRELLIS-image-large /app/model_cache/hub/models--microsoft--TRELLIS-image-large

# Memory budget that fits next to other GPU services on a DGX Spark (see trellis_service.py, 2026-12-11)
ENV HF_HOME=/app/model_cache \
    HF_HUB_OFFLINE=1 \
    TRELLIS_PIPELINE_TYPE=512 \
    TRELLIS_TEXTURE_SIZE=2048 \
    TRELLIS_GPU_MEMORY_GB=24 \
    TRELLIS_MIN_FREE_GB=40 \
    TRELLIS_GENERATE_MIN_FREE_GB=16 \
    TRELLIS_MEMORY_FLOOR_GB=12 \
    TRELLIS_LOAD_TIMEOUT_MINUTES=10 \
    ATTN_BACKEND=xformers
EXPOSE 8013
