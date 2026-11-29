# API reference

Interactive OpenAPI docs: `http://localhost:8000/docs`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service status, device, discovered checkpoint IDs |
| POST | `/analyze` | Multipart image transformation and optional prediction |
| GET | `/history` | Up to 50 recent metadata-only analyses |
| GET | `/reports` | Up to 30 recent locally produced evaluation reports |

`POST /analyze` form fields: `file` (PNG/JPEG/WebP, 8 MiB and 20 megapixel limit), `model` (`demo` or checkpoint stem), `method` (`single`, `mc`, `ensemble`), `corruption` (`none`, `blur`, `noise`, `darkness`, `fog`, `rotation`, `jpeg`, `pixelate`), `severity` (0–5), `passes` (2–30), `confidence_min` (0–1), `entropy_max` (0–1), optional `energy_max`, `explain` (boolean), and deterministic noise `seed`.

```bash
curl -F 'file=@example.png' -F 'model=demo' -F 'corruption=blur' -F 'severity=3' http://localhost:8000/analyze
```

Response includes original and stressed image data URLs, brightness/contrast/sharpness and nullable prediction objects. Demo predictions are always null. Trained inference adds probabilities, raw and calibrated/aggregate confidence, entropy, MI, energy, cutoff, latency, reasons and optional attribution. Response code 400: unreadable/invalid image or corruption; 409: missing/invalid checkpoint or ensemble; 422: form validation error.

History stores up to 500 rows in local SQLite, excluding image and attribution data. No authentication, rate limiting, multi-user tenancy or public-facing security hardening is provided. Restrict access to trusted local users; inference is serialized in one process, and only trusted model files should be added. External deployments need reverse-proxy body limits, auth, resource quotas, TLS, audit/retention controls, dependency scanning, and load tests.
