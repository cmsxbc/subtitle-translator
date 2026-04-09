# Development Log

## Session 1 — 2026-04-08

### Goal
Implement the full v0.1.0 of the high-reliability subtitle translation script per the approved plan.

### Changes
- Created project scaffold: git repo, directory structure, documentation templates.
- Implemented `subtitle_translate.py` with all plan-specified functions and CLI.
- Generated SRT test fixtures for normal, edge-case, and adversarial scenarios.
- Built mock-based test suite (`tests/test_translate.py`).
- Set up quality gates (ruff, pytest).

### Risks
- Token estimation is heuristic; may over- or under-estimate for some languages.
- Term memory extraction is basic; may miss some entity types.

### Next Steps
- Run live integration test against `http://192.168.66.103:11918/`.
- Tune prompts based on real model output quality.
- Consider adding mypy strict type checking.

## Session 2 — 2026-04-09

### Goal
Implement translation guidance (topic + style) with user-priority behavior and advanced reusable config support.

### Changes
- Added `GuidanceConfig` and guidance merge logic (`defaults <- guidance file <- explicit CLI`).
- Added CLI guidance options:
  - `--style-preset`, `--style-notes`
  - `--topic-mode`, `--topic-notes`, `--topic-sample-size`
  - `--guidance-file`
- Added prompt guidance sections:
  - `Translation Intent`
  - `User Priority Guidance`
  - `Auto Topic Summary (Reference Only)`
- Added topic summary pipeline with `off|sampled|full` routing and safe fallback handling.
- Added guidance token-budget truncation and persisted `topic_guidance.json`.
- Expanded tests for guidance behavior, CLI validation, and main wiring with mocks.

### Risks
- Topic auto-summary quality depends on model reliability and may still be noisy on low-quality subtitle samples.
- Additional prompt content may impact translation quality for very small context windows despite truncation logic.

### Next Steps
- Run targeted live evaluations on movie/dialogue vs keynote subtitles to tune guidance wording.
- Consider adding optional fixed-schema output for topic summary confidence and domain tags.
