# Reality Engine — Architecture

Two views of the platform:

1. **ATC deployment (Kubernetes / Helm)**: the three viewer configurations shipped to WWT ATC on a DGX Spark.
2. **Development stack (docker compose)**: the containers running on the Reality Engine DGX Spark today.

Both run on an NVIDIA DGX Spark (GB10 Grace Blackwell, arm64, 128 GB unified CPU+GPU memory, one GPU).

---

## 1. ATC deployment — three Helm configurations

Each chart deploys the SuperSplat viewer (:8086) with `VIEWER_PROFILE` = its configuration. The viewer
renders splats in the user's browser (WebGL); the server holds the files and runs the AI features. Disabled
features are not rendered in the page and their APIs answer 404.

```mermaid
graph TB
    USER["Browser<br/>http://spark:30086"]

    subgraph C1["reality-engine-view (configuration 1)"]
        V1["viewer :8086<br/>profile=view<br/>navigation · flythrough · MP4"]
    end

    subgraph C2["reality-engine-analyze (configuration 2)"]
        V2["viewer :8086 (GPU)<br/>profile=analyze<br/>+ upload · SAM3 · Ask AI · metadata · crawler"]
        R2["rendering :8001<br/>model documents"]
        O2["ollama :11434 (GPU)<br/>nemotron-mini"]
        B2["blueprints :8000<br/>web crawler · RAG refs"]
        M2[("mongo :27017")]
        V2 -->|"Upload Info / summaries"| R2
        V2 -->|"Ask AI chat"| O2
        V2 -->|"crawl · references (bearer token)"| B2
        B2 --> M2
    end

    subgraph C3["reality-engine-reconstruct (configuration 3)"]
        V3["viewer :8086 (GPU)<br/>profile=reconstruct<br/>+ GARField extraction"]
        T3["trellis :8013 (GPU)<br/>TRELLIS.2 image → GLB<br/>NodePort 30813"]
        BK3["rendering · ollama · blueprints · mongo<br/>(as configuration 2)"]
        V3 -->|"reconstruct (masked crop)"| T3
        V3 --> BK3
    end

    USER --> V1
    USER --> V2
    USER --> V3
    USER -.->|"View 3D"| T3

    PVC[("PVC re-models<br/>.ply splats (kept on uninstall)")]
    PVC -.- V1
    PVC -.- V2
    PVC -.- R2
    PVC -.- V3
```

| Component | Image (`reality-engine:` tag) | Port | GPU | Volumes | In configuration |
|-----------|-------------------------------|------|-----|---------|------------------|
| viewer | `viewer-1.0.0` (14 GB download, SuperSplat v1.27.1, SAM3) | 8086 (NodePort 30086) | 2, 3 | models, viewer-work | 1, 2, 3 |
| rendering | `rendering-1.0.0` | 8001 | – | models | 2, 3 |
| ollama | `ollama-1.0.0` (nemotron-mini baked in) | 11434 | yes | – | 2, 3 |
| blueprints | `blueprints-api-1.0.0` | 8000 | – | blueprints-data | 2, 3 |
| mongo | `mongo-7.0.15` | 27017 | – | mongo-data | 2, 3 |
| trellis | `trellis-1.0.0` (28 GB download, TRELLIS.2-4B) | 8013 (NodePort 30813) | yes | trellis-outputs | 3 |

Viewer functions per configuration:

| Function | 1 view | 2 analyze | 3 reconstruct |
|----------|:------:|:---------:|:-------------:|
| Orbit / fly / zoom, model picker, `/?model=` per tab | ✓ | ✓ | ✓ |
| Flythrough playback + 30 s H.264 MP4 export | ✓ | ✓ | ✓ |
| PLY upload / delete, orientation fix | | ✓ | ✓ |
| SAM3 text segmentation | | ✓ | ✓ |
| Ask AI (RAG chat), object/model metadata, Upload Info documents | | ✓ | ✓ |
| Web crawler (site → RAG documents) | | ✓ | ✓ |
| GARField 3D extraction | | | ✓ |
| TRELLIS.2 mesh reconstruction | | | ✓ |
| Cosmos 3 measurement, ArtiFixer3D+ | | | |

Charts: `deploy/helm/reality-engine-{view,analyze,reconstruct}` built on the library chart
`reality-engine-lib` (all templates and defaults). Installation: [HELM-INSTALL.md](HELM-INSTALL.md).

---

## 2. Development stack on the Reality Engine Spark (docker compose)

Active containers (Dec 11 2026). Compose files: `docker-compose.master.yml` and `docker-compose.workflow.yml`
in this repository; related stacks in `~/splat-blueprints`, `~/Cosms3-mcp` and `~/artifixer-service`.

| Container | Image | Port | Role |
|-----------|-------|------|------|
| supersplat-viewer | supersplat-viewer | 8086 | **Primary UI**: SuperSplat viewer, SAM3, GARField, Ask AI, crawler, Cosmos measure, ArtiFixer jobs (`full` profile) |
| fvdb-viewer | fvdb-training-gpu | 8085 | fVDB server-rendered viewer (legacy) |
| fvdb-training-gpu | fvdb-training-gpu | 8000 | Gaussian splat training + workflow UI |
| fvdb-rendering | fvdb-rendering-minimal | 8001 | PLY model service, model documents |
| usd-pipeline | fvdb-docker-usd-pipeline | 8002 | PLY → USD |
| colmap-processor | cuvslam-service | 8003 | Structure from motion / poses |
| sam2-segmentation | sam2-service | 8004 | SAM-2 (used by :8085) |
| garfield-extraction | garfield-service | 8006 | GARField (used by :8085) |
| svo-converter, isaac-sim, isaac-lab, isaac-viewer | … | 8009–8012 | ZED SVO → ROSBAG, Isaac robotics (not in the ATC charts) |
| trellis-reconstructor | trellis-service | 8013 | TRELLIS.2, memory-budgeted |
| ollama-llm | ollama/ollama | 11435 | nemotron-mini for Ask AI |
| streaming-server | omniverse-streaming-server | 8090 (host) | WebRTC USD streaming |
| blueprints-api / -mcp / -ui / -mongo | splat-blueprints-* | 18770–18772, 17017 | Crawler, RAG references, Cosmos measurement jobs |
| cosmos-gateway / cosmos3-mcp / cosmos-brev | … | 8093, 18765, 18767 | Cosmos 3 Reason endpoint (Brev NIM) |
| artifixer-controller / -viewer / -mongo | … | 8092, 8089, 17018 | ArtiFixer3D+ jobs and comparison viewer |
| registry | registry:2 | 7000 | Local image registry |

```mermaid
graph LR
    U["Browser"] --> SS["supersplat-viewer :8086"]
    U --> FV["fvdb-viewer :8085"]
    U --> WF["training workflow :8000"]
    U --> AV["artifixer-viewer :8089"]
    U --> TV["trellis viewer :8013"]

    SS -->|"model summaries"| RS["fvdb-rendering :8001"]
    SS -->|"Ask AI"| OL["ollama :11435"]
    SS -->|"reconstruct"| TR["trellis :8013"]
    SS -->|"crawl · RAG refs · measure jobs"| BP["blueprints-api :18770"]
    SS -->|"activity · NIM state"| CG["cosmos-gateway :8093"]
    SS -->|"ArtiFixer jobs"| AC["artifixer-controller :8092"]
    BP --> BM[("blueprints-mongo")]
    BP -->|"Cosmos 3 controller"| CM["cosmos3-mcp :18765"]
    CG --> CB["cosmos-brev :18767<br/>Brev NIM"]
    BP -->|"import PLY"| RS

    FV --> SAM2["sam2 :8004"]
    FV --> GF["garfield :8006"]
    FV --> OL
    WF --> TRN["training :8000"]
    TRN --> CO["colmap :8003"]
    TRN -->|"trained PLY"| MODELS[("./models")]
    RS --> USD["usd-pipeline :8002"] --> ST["streaming :8090"]
    AC -->|"publish PLY"| MODELS
    MODELS -.- SS
    MODELS -.- RS
```

---

## 3. Memory on the GB10

GPU and CPU share 128 GB. On the development Spark, vLLM (`--gpu-memory-utilization 0.32`) and the viewers
leave ~65 GB available. TRELLIS.2 at 1024_cascade / 4096 textures (~37 GB + load) ran the driver out of memory
on 2026-12-11 and froze the Spark; it now runs at 512 / 2048 (~34 GB peak, measured) with a PyTorch cap,
free-memory checks and a guard that stops the job before the system runs out. Details:
[HELM-INSTALL.md § 8](HELM-INSTALL.md#8-memory-budget-dgx-spark-128-gb-unified-cpugpu-memory).
