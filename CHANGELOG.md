# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-04-08

### Added
- Initial implementation of `subtitle_translate.py` single-file script.
- SRT parsing with lenient input handling (BOM, dot timestamps, gaps).
- Token-budget-aware chunking with dynamic halving on failure.
- Ollama and llama.cpp backend support via httpx.
- JSON-only model output with native `format: "json"` / `response_format`.
- 4-tier retry state machine (retry, seed-change, repair prompt, chunk split).
- Line-fallback mode for ultimate reliability.
- Term memory for cross-chunk translation consistency.
- HTML tag stripping/re-wrapping around translation.
- Markup subtitle detection and passthrough.
- Bilingual output mode (`--bilingual`).
- Resume support with SHA256 manifest validation.
- Progress reporting to stderr.
- Full final integrity check (idx/timecode preservation).
- Test fixtures covering normal, edge, and adversarial SRT files.
- Mock-based unit and integration tests.
- Quality gates: ruff lint/format, pytest.
