# Verification and release limitations

## Executed checks in the artifact generation environment

| Check | Outcome |
|---|---|
| Python pytest suite | 7 passed |
| All three architecture forward passes | Passed on CPU using synthetic tensors |
| MC dropout and attribution for all three architectures | Passed on CPU using synthetic tensors |
| Energy, temperature scaling, entropy, calibration metrics, OOD AUROC | Unit tests passed |
| Demo API, image validation, SQLite history, missing weights, checkpoint format guard | Tests passed |
| Single, MC and ensemble inference API | Passed using temporary one-optimizer-step synthetic fixtures; not evidence of CIFAR accuracy |
| Python compilation | Passed |
| TypeScript/TSX syntax transpilation | Passed using installed TypeScript compiler |
| Colab notebook structure | Validated with nbformat |

Environment: Python 3.13.5, PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu, Node 22.16.0. Recommended installation target is Python 3.11/3.12 and Node 22. CI also tests Python 3.11 with a matching CPU wheel pair, but CI was not run remotely.

## Not executed / known limitations

- npm registry DNS resolution failed (`EAI_AGAIN`), so frontend dependencies could not be installed. Full TypeScript typecheck, Next.js build, browser rendering, animation and frontend integration tests were not executed. No npm lockfile was generated; run `npm install` and commit the generated lockfile locally.
- Docker is not installed in this environment; images and Compose were not built or launched. MLflow is not installed here, so tracking integration was not executed.
- Full CIFAR-10 training, CIFAR-10-C download, OOD benchmark, GPU/Colab execution and scientific result validation were not performed. No dataset, trained checkpoint, benchmark report or made-up result is included.
- Current architecture is a local research prototype, not a security-hardened internet service. No public authentication, role isolation, rate limiting, load testing or production SLA. Dependency ranges require a resolved lockfile and security review before deployment.
- The default confidence and entropy thresholds are illustrative; energy cutoff is validation-derived. The dashboard does not certify correctness. The risk-coverage plot uses confidence ranking, not the full rejection policy. Ensemble temperature scaling is member-wise only.

## Reproduce verification

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest -q
cd ../frontend
npm install
npm run typecheck
npm run build
```

Then run the API and UI, choose the synthetic sample, run a demo corruption, train a real checkpoint, refresh status and run a trained comparison. Generate reports with `blindspot.evaluate` to populate the Model arena. No accuracy claims should be made until those experiments are complete.
