# Changelog

All notable changes to this project will be documented here.

---

## [v0.2.0] - Save Point
### Added
- `/rebuild` admin endpoint in `main.py`, protected by `X-API-Key`.
- `.gitignore` with sensible defaults (venv, cache, pyc, logs, etc.).
- Added `huggingface_hub[hf_xet]>=0.24.0` to `requirements.txt`.

### Updated
- `README.md` tagged with **v0.2.0 Save Point** and expanded instructions for `/rebuild` endpoint.

---

## [v0.1.0]
### Added
- `rag_bible.py` CLI with:
  - Persistent FAISS cache
  - Config.json + `--model` flag
  - OpenAI optional embeddings/LLM
- `main.py` FastAPI wrapper with `/health`, `/meta`, `/search`, `/query`.
- `estimate_tokens.py` for token and cost estimation.
- `requirements.txt`, `pyproject.toml`, `config.json` template.
- `README.md` with usage instructions (CLI, API).
- `Makefile` with shortcuts.
- `Dockerfile` + `.dockerignore`.
- `docker-compose.yml` for one-command dev/prod startup.
