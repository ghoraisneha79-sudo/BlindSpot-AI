# BlindSpot AI

> **See what your AI can't see.** An uncertainty-aware deep learning reliability workbench for image classification.

BlindSpot AI combines calibrated predictions, stochastic inference, energy-based OOD scoring, selective prediction and interactive corruption tests in a local-first research application. It estimates when predictions may be unreliable; it cannot independently know whether an unseen prediction is wrong.

**Status:** working backend research prototype; model training and full benchmark results are not bundled. Demo mode performs genuine image transformations and diagnostics without pretending to classify images. Frontend source is provided; see [verification](docs/VERIFICATION.md) for what was actually run.

## Quick start (Docker)

Install Docker Desktop or Docker Engine with Compose. Extract the ZIP, open a terminal in the repository root, then run:

```bash
cp .env.example .env
mkdir -p backend/checkpoints backend/reports backend/runtime
docker compose up --build
```

Open **http://localhost:3000** for the dashboard, **http://localhost:8000/docs** for interactive API documentation. Choose **Use sample**, select a corruption, then **Run analysis**. The example is a locally drawn illustration, not a benchmark sample. Docker uses CPU inference. On Windows, copy `.env.example` manually or use `Copy-Item .env.example .env` in PowerShell. If using the first run without weights, the dashboard is in demo mode.

## Run without Docker

Use Python 3.11 or 3.12 and Node.js 22. From repository root:

**Terminal 1 (backend):**

```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m uvicorn blindspot.api:app --host 127.0.0.1 --port 8000
```

For a CUDA GPU, install a compatible torch/torchvision pair using the PyTorch install selector before installing requirements. The server uses CPU by default; set `INFERENCE_DEVICE=cuda` for a CUDA-enabled environment. 

**Terminal 2 (frontend):**

```bash
cd frontend
npm install
npm run dev
```

Open localhost:3000. For a different API URL set `NEXT_PUBLIC_API_URL` in `frontend/.env.local` before building, and set matching backend `CORS_ORIGINS`. Keep API access local unless adding authentication, request limits and a deployment security review.

## Train real checkpoints

All commands below run inside `backend/` in the Python environment. Training downloads CIFAR-10 automatically. Use a GPU if available; runtime varies by architecture and hardware.

```bash
python -m blindspot.train --model resnet18 --seed 42 --epochs 30
python -m blindspot.train --model efficientnet_b0 --seed 42 --epochs 30
python -m blindspot.train --model vit_tiny --seed 42 --epochs 50
# Independent seeds for a deep ensemble:
python -m blindspot.train --model resnet18 --seed 43 --epochs 30
python -m blindspot.train --model resnet18 --seed 44 --epochs 30
```

Weights are written as `checkpoints/<architecture>-<seed>.pt`. Refresh system status in the dashboard, select a checkpoint, and switch among calibrated single model, MC dropout and ensemble. The API automatically chooses up to two additional same-architecture checkpoints for an ensemble. Only use trusted locally produced weights. The checkpoint marker is a format guard, not proof of training provenance.

GPU alternative: upload `notebooks/BlindSpot_GPU_Training.ipynb` to Google Colab, select a GPU runtime, upload this repository ZIP when prompted, then run cells. Copy downloaded checkpoints into `backend/checkpoints/` and reports into `backend/reports/`.

## Benchmark and compare

```bash
# Download OOD data and optional 2.9 GB corruption archive (requires several GB storage).
python -m blindspot.download --ood --corruptions
# Clean + OOD + selected corruptions at all five severities.
python -m blindspot.evaluate --checkpoint checkpoints/resnet18-42.pt --ood svhn cifar100 --corruptions fog gaussian_noise brightness
# Full 15 x 5 corruption benchmark, no sample limit.
python -m blindspot.evaluate --checkpoint checkpoints/efficientnet_b0-42.pt --ood svhn cifar100 --all-corruptions
python -m blindspot.evaluate --checkpoint checkpoints/vit_tiny-42.pt --ood svhn cifar100
# MC dropout and ensemble evaluation.
python -m blindspot.evaluate --checkpoint checkpoints/resnet18-42.pt --method mc --passes 10 --ood svhn
python -m blindspot.evaluate --checkpoint checkpoints/resnet18-42.pt checkpoints/resnet18-43.pt checkpoints/resnet18-44.pt --method ensemble --ood svhn
```

For a quick smoke benchmark add `--limit 100`; such reports are marked limited and are not publishable full benchmark results. Reports are stored in `reports/` as JSON. Refresh **Model arena** to view actual metrics, confusion matrices, reliability and risk-coverage plots, and corruption comparisons. No reports are shipped with this repository. To compare fairly use identical evaluation scope, device and method settings.

### MLflow

From repository root, `docker compose --profile tracking up --build` also starts MLflow at localhost:5000. Alternatively run `mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db` inside the backend virtualenv. Append `--mlflow http://localhost:5000` to training or evaluation commands. Training logs loss, temperature, cutoff and checkpoint; evaluation logs metrics and report artifact.

## Architecture

```mermaid
flowchart LR
  U[Next.js dashboard] -->|multipart image + parameters| A[FastAPI]
  A --> S[OpenCV corruption lab]
  A --> R[Checkpoint registry]
  R --> M[PyTorch models]
  S --> M
  M --> C[Calibration / MC dropout / ensemble]
  C --> O[Entropy + energy + abstention]
  M --> X[Grad-CAM / ViT saliency]
  O --> H[(SQLite history)]
  O --> U
  X --> U
  T[Training CLI] --> R
  T --> F[MLflow]
  R --> E[Evaluation CLI]
  E --> F
  E --> J[JSON reports]
  J --> A
```

| Directory | Purpose |
|---|---|
| `backend/blindspot/` | models, data, training, calibration, inference, API, attribution, metrics |
| `backend/tests/` | backend unit and integration tests |
| `frontend/` | responsive animated Next.js dashboard, Plotly reports |
| `notebooks/` | Colab GPU workflow |
| `docs/` | research protocol, model card, API and verification |
| `.github/workflows/` | CI for Python tests and frontend build |

## Research and responsible use

Read [research protocol](docs/RESEARCH.md), [model card](docs/MODEL_CARD.md), [API guide](docs/API.md), and [verification](docs/VERIFICATION.md). The implementation uses established methods, not a claim of novel scientific invention. Research evaluation is needed before publishing performance claims. Do not use it in autonomous driving, clinical diagnosis, or other safety-critical decisions. No upload images are saved to the history DB; exported JSON may contain uploaded image data. The MIT license covers the project source, not third-party datasets, libraries or weights. See dataset terms separately.

## Publish on GitHub

After extraction, open a terminal in the project root. Create an empty repository on GitHub, then:

```bash
 git init
 git add .
 git commit -m "Initial BlindSpot AI research workbench"
 git branch -M main
 git remote add origin https://github.com/YOUR_USERNAME/BlindSpot-AI.git
 git push -u origin main
```

Commit a generated npm lockfile after the first successful `npm install`. Do not commit credentials, data, local history or large model weights. Publish real measured results only after training and evaluation.
