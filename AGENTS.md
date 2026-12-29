# Agent notes – fvdb-docker

## Splat viewers
| Port | Container | Code | Compose file |
|---|---|---|---|
| 8085 | `fvdb-viewer` | `fvdb-viewer/image_viewer_service.py` (server-rendered frames, fVDB) | `docker-compose.master.yml` |
| 8086 | `supersplat-viewer` | `supersplat-viewer/supersplat_service.py` + `features/` (routers) + `web/` (JS/CSS) | `docker-compose.workflow.yml` |

- Related (not in this repo): :8089 `artifixer-viewer` in `~/artifixer-service` (`viewer/`, its own docker-compose) plays
  ArtiFixer3D+ comparison videos; its `service/publish.sh` copies ArtiFixer PLYs (with the fVDB cameras attached) into `./models`.
- :8086 Cosmos activity + ArtiFixer panels (2026-11-16): `features/cosmos_activity.py` (`/cosmos/activity`, from the Cosmos
  gateway `http://cosmos-gateway:8093` on cosmos-shared: Brev login, NIM state, recent prompts/responses) + `web/cosmos_activity.js`
  under Measure; `features/artifixer_jobs.py` (`/artifixer/*`, proxy to the ArtiFixer controller `http://100.105.59.33:8092`) +
  `web/artifixer.js` (run ArtiFixer3D+ / quick cleanup on the loaded PLY, jobs, logs). Swagger: :8093/docs (Cosmos), :8092/docs
  (ArtiFixer, MCP at :8092/mcp). Measurement timeouts on Nov 12 + Nov 16 = expired Brev CLI login (`~/.local/bin/brev login`).
- Code shared by both viewers lives in `shared/viewer_common/` (mounted at `/app/viewer_common`):
  `camera_path.py` (smoothed constant-speed flythrough path, `MIN_VIDEO_SECONDS = 30`),
  `video.py` (H.264 MP4 writer), `rag.py` (document text extraction + Ollama chat).
- Viewer code is bind-mounted: after editing, `docker restart <container>`; after changing
  mounts/env, `docker compose -f <file> up -d --no-deps <service>`.
- MP4 export needs `imageio-ffmpeg` (static ffmpeg with libx264; the OpenCV FFmpeg builds lack it).
  :8085 gets it from the host conda env (`/home/dwatkins3/miniforge3/envs/fvdb`, mounted as `/host-fvdb`);
  :8086 from its image (`supersplat-viewer/requirements.txt`).
- :8086 relies on the SuperSplat viewer API (`window.scrubTo`, `window.captureFrame`, settings.json
  `animTracks`) and on `patch_viewer.py` (`window.getCameraMatrices`, `?orient=`) applied at image build.
  The viewer is pinned in `supersplat-viewer/Dockerfile` to v1.27.1+2 (e9fd177); v1.37.0 stalled on its
  loading splash in macOS Chrome (2026-10-16). It is built in a node:22 stage (apt nodejs is v18).
- :8086 measurement (`features/measure.py`, `web/measure.js`): questions go to Splat Blueprints
  (~/splat-blueprints) on the external `cosmos-shared` network as jobs; the bearer token is the compose secret
  `blueprints_token` (~/splat-blueprints/secrets/viewer.token) and never reaches the browser. RAG material
  (Upload Info + object notes/files) is sent as measurement references.
- Model downloads (`features/model_files.py`) report progress (`/models-progress/<ply>`), log MB/s per client,
  support Range resumes and browser caching. The Mac on Wi-Fi measured ~2 MB/s (2026-10-18), 0.23-0.85 MB/s
  (2026-12-10): new_peacock.ply (2.4 GB, 10 M splats) then takes 40-60 min. PLYs are served original and
  uncompressed (user decision 2026-12-10: no SOG, no compression). `/models-progress` lists recent `downloads`
  per model with `last_chunk_at`/`aborted`; `web/loading.js` follows its own one, has no time limit while
  bytes arrive, and shows a warning + Retry on a stall (2 min no data) instead of fading to a black canvas.
- One splat per tab: `/?model=<ply>` opens that model (iframe, selected option, `currentModel`, Info via
  `/info?model=`), the URL follows the dropdown and the select is `autocomplete="off"` so a reload can't show
  a different splat than the dropdown. Verified 2026-12-10 with two host-Chromium tabs (new_peacock +
  Tesla ArtiFixer3D) loaded, orbited and switched at once. Still server-wide (one at a time across tabs):
  SAM3 masks in `cache/`, GARField/TRELLIS jobs, RAG scene state.
- PLYs without trained cameras get an up-axis estimate (`features/orientation.py`) passed as `?orient=` and a
  sweep around the least floater-blocked view (`flythrough._arc_track`).
- The fVDB PLYs store trained cameras as extra PLY elements (`camera_to_world_matrices`,
  `projection_matrices`, `image_sizes`, `median_depths`); `supersplat-viewer/features/flythrough.py` reads them with numpy.
  The SuperSplat viewer displays splats rotated (0, 0, 180): viewer = (-x, -y, z).

## SAM3 in :8086
- Loaded on the first segmentation (~10 s), unloaded after 10 idle min. Weights: `SAM3_MODEL_DIR/sam3.pt` if present
  (baked into the image; the dev compose mount `cache/sam3` hides it), else the Hugging Face cache/download.
- Load watchdog `SAM3_LOAD_TIMEOUT_MINUTES=2`: a load hung in `model.cuda()` on 2026-12-28 and blocked all
  segmentation. On timeout: clear error in the panel, /health 503, process exits, Docker restarts it (in-memory
  object metadata, masks and extraction list are lost). Tests: `test_sam3_watchdog.py`.
- Cause of the hang not found. It recurred once in 5 test loads that evening (stuck > 2 min; the others took ~12 s).
  Lead: `NVRM: Out of memory` was logged during a load with 1.5 GB MemFree but 34 GB MemAvailable (page cache).
- ECR `viewer-1.0.0` was republished under the same tag on 2026-12-28: the Dec 11 build ignored its baked SAM3 weights and
  needed a Hugging Face token. Tested with `--network none` and no token: segmentation and GARField extraction work.
- `trellis` / `trellis-1.0.0` in ECR carry the build-time HF_TOKEN in the image history (`ARG HF_TOKEN` in
  `trellis-service/Dockerfile`; it should be a BuildKit secret, as in the viewer Dockerfile). Revoke the token, rebuild.

## WWT ATC delivery: viewer profiles, release images, Helm charts (Dec 11 2026)
- `VIEWER_PROFILE` (`supersplat-viewer/features/profiles.py`): `view` | `analyze` | `reconstruct` (cumulative tiers)
  | `full` (dev default: + Cosmos measure, ArtiFixer). Disabled features are not rendered and `profile_gate` answers
  404 for their routes (`ROUTE_FEATURES`). Tests: `tests/unit/viewer_8086/test_profiles.py`.
- Release images (linux/arm64): `deploy/images/build-and-push.sh [--no-push] [component...]` -> ECR
  `reality-engine:<component>-1.0.0` (viewer, trellis, rendering, ollama [nemotron-mini baked], blueprints-api,
  mongo-7.0.15). Thin layers on the compose images; builds use `--builder default` (the selected buildx builder
  `multiarch` is a container builder that cannot see local images). Uplink to ECR measured ~4-5 MB/s.
- Charts: `deploy/helm/reality-engine-{view,analyze,reconstruct}` on library `reality-engine-lib` (templates +
  defaults in `_defaults.tpl`). After editing the lib: `helm dependency update deploy/helm/<chart>` (vendored tgz
  in `charts/`, gitignored). Validate: `helm lint --strict`, `helm template | kubeconform -strict`. Push:
  `helm package` + `helm push <tgz> oci://172176423313.dkr.ecr.us-east-1.amazonaws.com/reality-engine-charts`.
  Tools in `~/.local/bin` (helm v4.3.2, kubeconform, kind, kubectl; not on the non-login PATH).
- Live chart test: kind cluster with `deploy/helm/ci/kind-values.yaml` (no GPU, images via `kind load`); needs
  `sudo sysctl -w fs.inotify.max_user_instances=1024` (default 128 -> kube-proxy "too many open files").
- Docs for ATC: `doc/DGX-SPARK-DEPLOYMENT.md`, `doc/HELM-INSTALL.md`, `doc/architecture.md`; Word versions with
  rendered Mermaid: `python3 doc/tools/build_word.py` (needs `npm pack mermaid@12.4.0` in /tmp/mermaid-pkg);
  docs site image `doc/Dockerfile.docs` -> `reality-engine:docs-1.0.0`.

## TRELLIS.2 (:8013, `trellis-reconstructor`, `trellis-service/`, `docker-compose.master.yml`)
- GB10 unified memory: on 2026-12-11 two jobs at 1024_cascade/4096 ran the driver out of memory next to
  vLLM (`--gpu-memory-utilization 0.32`) - kernel `NVRM: Out of memory` at 13:57 and 18:07 - and the whole
  Spark froze (power cycle). Check with `journalctl -b -1 | grep NVRM`.
- Now budgeted: `TRELLIS_PIPELINE_TYPE=512`, `TEXTURE_SIZE=2048` (~20 GB), PyTorch cap
  `TRELLIS_GPU_MEMORY_GB=24`, load needs 40 GB free, generation re-checks 16 GB free, `MemoryGuard` kills
  the process below `TRELLIS_MEMORY_FLOOR_GB=12` (Docker restarts it), `mem_limit: 48g` without swap.
  Use 1024_cascade/4096 only with vLLM stopped.
- Model load watchdog `TRELLIS_LOAD_TIMEOUT_MINUTES=10` (normal load 80-127 s): fails the job, /health 503,
  process exits. `HF_HUB_OFFLINE=1`: all weights local; `ckpts/ss_dec_conv3d_16l8_fp16` from
  TRELLIS-image-large is bind-mounted from `trellis-data/hf-cache/` (older images lack it; Dockerfile fixed).
- Unit tests: `tests/unit/trellis` (pipeline faked). Apply compose changes with
  `docker compose -f docker-compose.master.yml up -d --no-deps trellis-service`.

## Tests (`tests/`, `docker-compose.test.yml`)
| Suite | Where | Command |
|---|---|---|
| Unit: Python (`tests/unit`, GPU parts faked) + JS (`tests/js`, node:test) | runner container | `docker compose -f docker-compose.test.yml run --rm viewer-tests` |
| Integration (`tests/integration`, real GPU services) | isolated test stack | `docker compose -f docker-compose.test.yml --profile integration up -d` then `docker compose -f docker-compose.test.yml run --rm viewer-tests pytest -m "integration and not slow"` |
| TRELLIS.2 mesh (`-m slow`, ~5 min, needs ~40 GB free) | test stack + shared TRELLIS | `... run --rm viewer-tests pytest -m slow` |
| Browser E2E (`tests/browser`, host Chromium + GPU) | host | `node --test --test-concurrency=1 tests/browser/` |
- The test stack (`fvdb-test` project: ports 18085/18086, own `./test-models`, own rendering service) never
  touches the dev viewers; tests seed `APL-copter-ultra_model.ply` into `./test-models`.
  Tear down with `docker compose -f docker-compose.test.yml --profile integration down`.
- Each capability is covered for both viewers: navigation, segmentation, 3D extraction/reconstruction,
  typed + uploaded object/extraction metadata, RAG document upload, RAG chat, PLY upload/download,
  flythrough, 30 s+ H.264 MP4 export.

## Verification
- Health: `curl localhost:8085/health`, `curl localhost:8086/health`
- Export (≥30 s, H.264 High yuv420p): `curl -X POST -o f.mp4 "localhost:8085/flythrough/export?duration=30&fps=30"`,
  then inspect with the bundled ffmpeg: `$(python -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())") -i f.mp4`
- RAG: `curl localhost:808{5,6}/rag/status`; Ollama model `nemotron-mini`.
- :8086 Upload Info dialog has "Crawl a website" (`web/crawl.js`, `features/rag_crawl.py` -> Blueprints /rag/*).
  Crawled pages that best match the question are added to Ask AI context (<= 6000 chars) and to the Cosmos 3
  measurement references. Flip/rotate orientation: `web/orient.js`, `features/orient_override.py`.
