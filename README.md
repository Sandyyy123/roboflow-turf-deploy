> **⚠️ Proprietary — All Rights Reserved.** © 2026 Sandeep Grover. This repository is licensed to Sandeep Grover and may **not** be used, run, copied, modified, distributed, or used to train models without prior written permission. Public visibility does not grant a license. See [LICENSE](LICENSE).

---

# roboflow-turf-deploy

Deploy a Roboflow **RF-DETR Small** instance-segmentation model (single class:
**artificial turf**, on satellite / aerial imagery) as a cloud inference
endpoint, plus a reusable **data-prep / cleaning pipeline** for the training set.

This is a working demo of the architecture I'd build out for the engagement.
It runs end-to-end with **no GPU, no weights, and no credentials** (DEMO mode),
and switches to real Roboflow inference when you provide them.

```
   satellite/aerial tiles
            │
            ▼
   ┌──────────────────┐      ┌─────────────────────────┐
   │ data-prep pipeline│ ──► │ versioned clean dataset │ ──► (re)train in Roboflow
   │  (clean_dataset)  │      └─────────────────────────┘
   └──────────────────┘
            │ model export (RF-DETR)
            ▼
   ┌──────────────────┐      ┌─────────────────────────┐
   │ Dockerised server │ ──► │ AWS SageMaker / GCP     │ ──► authenticated /predict
   │  (FastAPI)        │      │ Vertex AI / Cloud Run   │      mask + polygon + conf
   └──────────────────┘      └─────────────────────────┘
```

## Quick start

```bash
pip install -r requirements.txt   # or just: pip install fastapi uvicorn pillow python-multipart
python main.py                    # smoke test: demo inference + dataset cleaning
```

Run the API:

```bash
uvicorn app.server:app --port 8080
curl localhost:8080/health
curl -F "file=@tile.png" "localhost:8080/predict?confidence=0.4"
```

## Real (Roboflow) mode

```bash
export ROBOFLOW_API_KEY=...        # your workspace key
export ROBOFLOW_MODEL_ID=project/version   # e.g. turf-seg/3
uvicorn app.server:app --port 8080
```

The server loads the model only when both vars are set; otherwise it serves
deterministic DEMO predictions so the request/response contract and the Docker
image can be validated without secrets.

## Data-cleaning pipeline

```bash
python -m pipeline.clean_dataset --images ./tiles --out report.json
```

Techniques implemented:

| Technique | What it catches |
|-----------|-----------------|
| Perceptual-hash de-duplication | exact + near-duplicate tiles |
| Blur / low-information detection | out-of-focus or empty tiles |
| Mask-geometry validation | sliver / degenerate annotation polygons |
| Class-balance reporting | over/under-represented tiles |
| Geography-aware split | **leak-free** train/val/test (split by scene, not random) |

## Deploy

```bash
docker build -t turf-seg .
docker run -p 8080:8080 turf-seg
# push to ECR + SageMaker, or Artifact Registry + Cloud Run / Vertex AI
```

---
Dr. Sandeep Grover — PhD Data Science · ML model deployment · reproducible data pipelines
