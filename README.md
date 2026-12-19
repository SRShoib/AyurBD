# Ayurveda Thesis

Bangladesh-aware Ayurvedic information system:
1. Disease → Ayurvedic remedy (RAG over Bangladeshi and Indian sources, safety rules, citations)
2. Medicinal plant identification (AyurLeaf-ProtoNet: knowledge-guided, source-invariant, open-set)

Backend: FastAPI. Frontend: Next.js.

- How to work on this with Claude Code: `PROMPTS.md`
- Build plan and progress: `docs/PLAN.md`
- Rules for Claude and contributors: `CLAUDE.md`

## Project-local model cache

Model downloads (Hugging Face, torch hub, rembg) are kept inside the project in `model_cache/`
(not in git), so other projects on the machine are not affected and nothing is set globally.
`.venv/Lib/site-packages/sitecustomize.py` sets the cache variables, and `PIP_NO_CACHE_DIR=1`,
whenever Python starts from this `.venv`. It lives inside `.venv`, so it is lost if the
environment is rebuilt. To recreate it, save this as `.venv/Lib/site-packages/sitecustomize.py`
(Linux/macOS: `.venv/lib/python3.X/site-packages/`; the `parents[3]` below then becomes `parents[4]`
because of the extra `python3.X` folder):

```python
import os
from pathlib import Path

_root = Path(__file__).resolve().parents[3]  # site-packages -> Lib -> .venv -> project root
_cache = _root / "model_cache"

os.environ.setdefault("HF_HOME", str(_cache / "hf"))
os.environ.setdefault("TORCH_HOME", str(_cache / "torch"))
os.environ.setdefault("REMBG_HOME", str(_cache / "rembg"))
os.environ.setdefault("PIP_NO_CACHE_DIR", "1")
```

Layout: `model_cache/hf/hub/` (Hugging Face and timm weights), `model_cache/torch/hub/`,
`model_cache/rembg/models/<name>/<name>.onnx`. Models are downloaded on first use; the ones
already needed (isnet-general-use, u2net, bge-m3, densenet121) were copied in once.
