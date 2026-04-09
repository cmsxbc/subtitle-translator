# Translation Guidance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add topic/style translation guidance with user-priority semantics, optional auto topic summary, and reusable JSON guidance files while preserving backward compatibility.

**Architecture:** Introduce a `GuidanceConfig` dataclass and build a single guidance pipeline in `main()` that merges defaults, optional JSON guidance file, and explicit CLI values. Feed the resulting guidance object into prompt generation and optional topic summarization helpers with robust fallback behavior and token-budget truncation.

**Tech Stack:** Python 3.11, argparse, dataclasses, httpx, pytest, ruff

---

## File Structure

- Modify: `subtitle_translate.py`
  - Add `GuidanceConfig`
  - Add CLI args for style/topic/guidance file
  - Add guidance file loading/validation
  - Add guidance merge precedence logic
  - Add topic summary generation (`off|sampled|full`)
  - Add prompt guidance sections and conflict-priority instruction
  - Add guidance token-budget truncation
- Modify: `tests/test_translate.py`
  - Add failing/passing tests for guidance parsing, precedence, prompt sections, topic modes, fallback
- Modify: `README.md`
  - Add new parameter documentation and usage examples
- Modify: `CHANGELOG.md`
  - Add next version entry for translation guidance
- Modify: `docs/TEST_CASES.md`
  - Add guidance behavior test matrix items
- Modify: `docs/DEVLOG.md`
  - Add development notes for this feature

### Task 1: Add Guidance Core Model and Prompt Integration

**Files:**
- Modify: `subtitle_translate.py`
- Test: `tests/test_translate.py`

- [ ] **Step 1: Write the failing test for style preset prompt section**

```python
class TestGuidancePrompt:
    def test_build_user_prompt_includes_style_preset_section(self) -> None:
        guidance = st.GuidanceConfig(
            style_preset="natural",
            style_notes="",
            topic_mode="off",
            topic_notes="",
            topic_sample_size=80,
            topic_auto_summary=None,
        )
        payload = [{"id": "1", "text": "Hello, everyone."}]
        prompt = st.build_user_prompt(payload, "auto", "zh-CN", {}, guidance)
        assert "### Translation Intent" in prompt
        assert "natural" in prompt.lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest -q tests/test_translate.py::TestGuidancePrompt::test_build_user_prompt_includes_style_preset_section`
Expected: FAIL with `AttributeError: module 'subtitle_translate' has no attribute 'GuidanceConfig'` or signature mismatch for `build_user_prompt`.

- [ ] **Step 3: Add minimal GuidanceConfig and preset mapping implementation**

```python
@dataclass
class GuidanceConfig:
    style_preset: str
    style_notes: str
    topic_mode: str
    topic_notes: str
    topic_sample_size: int
    topic_auto_summary: str | None


def _style_preset_intent(style_preset: str) -> str:
    mapping = {
        "accurate": "Prioritize semantic accuracy and avoid unnecessary additions.",
        "literal": "Stay close to original wording and sentence structure when possible.",
        "natural": "Prioritize natural expression in target language over word-for-word matching.",
        "expressive": "Allow moderate rhetorical flourish while preserving original meaning.",
    }
    return mapping.get(style_preset, mapping["accurate"])
```

- [ ] **Step 4: Update build_user_prompt signature and guidance section output**

```python
def build_user_prompt(
    payload: list[dict[str, str]],
    source_lang: str,
    target_lang: str,
    term_memory: dict[str, str],
    guidance: GuidanceConfig,
) -> str:
    parts: list[str] = []
    parts.append(f"Translate the following subtitles from {source_lang} to {target_lang}.")
    parts.append("")
    parts.append("### Translation Intent")
    parts.append(f"- style_preset: {guidance.style_preset}")
    parts.append(f"- intent: {_style_preset_intent(guidance.style_preset)}")
    parts.append("")
    parts.append("### Example")
    parts.append('Input: [{"id":"1","text":"Hello, how are you?"}]')
    parts.append('Output: {"translations":[{"id":"1","text":"你好，你好吗？"}]}')
```

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest -q tests/test_translate.py::TestGuidancePrompt::test_build_user_prompt_includes_style_preset_section`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add subtitle_translate.py tests/test_translate.py
git commit -m "feat: add guidance config and style intent prompt section"
```

### Task 2: Add CLI Parameters and Guidance Merge Precedence

**Files:**
- Modify: `subtitle_translate.py`
- Test: `tests/test_translate.py`

- [ ] **Step 1: Write failing tests for precedence and guidance-file parsing**

```python
class TestGuidanceConfigMerge:
    def test_cli_overrides_guidance_file_values(self, tmp_path: Path) -> None:
        cfg = tmp_path / "guidance.json"
        cfg.write_text(
            json.dumps(
                {
                    "style_preset": "literal",
                    "style_notes": "file note",
                    "topic_mode": "sampled",
                    "topic_notes": "file topic",
                    "topic_sample_size": 30,
                }
            ),
            encoding="utf-8",
        )
        args = st.argparse.Namespace(
            style_preset="natural",
            style_notes="cli note",
            topic_mode="full",
            topic_notes="cli topic",
            topic_sample_size=80,
            guidance_file=str(cfg),
        )
        guidance = st.resolve_guidance_config(args)
        assert guidance.style_preset == "natural"
        assert guidance.style_notes == "cli note"
        assert guidance.topic_mode == "full"
        assert guidance.topic_notes == "cli topic"
        assert guidance.topic_sample_size == 80
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest -q tests/test_translate.py::TestGuidanceConfigMerge::test_cli_overrides_guidance_file_values`
Expected: FAIL with missing `resolve_guidance_config`.

- [ ] **Step 3: Add argparse options with safe defaults**

```python
parser.add_argument("--style-preset", choices=["accurate", "literal", "natural", "expressive"], default="accurate")
parser.add_argument("--style-notes", default="", help="User style guidance (free text)")
parser.add_argument("--topic-mode", choices=["off", "sampled", "full"], default="off")
parser.add_argument("--topic-notes", default="", help="User topic guidance (free text)")
parser.add_argument("--topic-sample-size", type=int, default=80, help="Sample size for topic-mode=sampled")
parser.add_argument("--guidance-file", default=None, help="JSON file with reusable guidance settings")
```

- [ ] **Step 4: Implement guidance file loader and merge resolver**

```python
def _load_guidance_file(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise ValueError(f"guidance-file not found: {path}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid guidance-file JSON: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("guidance-file root must be a JSON object")
    return data


def resolve_guidance_config(args: argparse.Namespace) -> GuidanceConfig:
    base = {
        "style_preset": "accurate",
        "style_notes": "",
        "topic_mode": "off",
        "topic_notes": "",
        "topic_sample_size": 80,
    }
    if args.guidance_file:
        base.update(_load_guidance_file(args.guidance_file))
    # CLI explicit values always override merged base
    base.update(
        {
            "style_preset": args.style_preset,
            "style_notes": args.style_notes,
            "topic_mode": args.topic_mode,
            "topic_notes": args.topic_notes,
            "topic_sample_size": args.topic_sample_size,
        }
    )
    return GuidanceConfig(
        style_preset=str(base["style_preset"]),
        style_notes=str(base["style_notes"]),
        topic_mode=str(base["topic_mode"]),
        topic_notes=str(base["topic_notes"]),
        topic_sample_size=int(base["topic_sample_size"]),
        topic_auto_summary=None,
    )
```

- [ ] **Step 5: Add graceful error handling in main for guidance config errors**

```python
try:
    guidance = resolve_guidance_config(args)
except ValueError as e:
    print(f"ERROR: {e}", file=sys.stderr)
    return 1
```

- [ ] **Step 6: Run tests to verify pass**

Run: `uv run pytest -q tests/test_translate.py::TestGuidanceConfigMerge::test_cli_overrides_guidance_file_values`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add subtitle_translate.py tests/test_translate.py
git commit -m "feat: add guidance CLI options and merge precedence"
```

### Task 3: Add Topic Summary Generation Modes and Fallback

**Files:**
- Modify: `subtitle_translate.py`
- Test: `tests/test_translate.py`

- [ ] **Step 1: Write failing tests for topic-mode routing**

```python
class TestTopicSummaryModes:
    def test_topic_mode_off_returns_none(self, fixtures_dir: Path) -> None:
        items = st.normalize_srt_items(st.parse_srt(str(fixtures_dir / "short_normal.srt")))
        guidance = st.GuidanceConfig("accurate", "", "off", "", 80, None)
        out = st.generate_topic_summary(guidance, items, "auto", "zh-CN")
        assert out is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest -q tests/test_translate.py::TestTopicSummaryModes::test_topic_mode_off_returns_none`
Expected: FAIL with missing `generate_topic_summary`.

- [ ] **Step 3: Implement helper prompt and local summarization flow**

```python
def build_topic_summary_prompt(payload: list[dict[str, str]], source_lang: str, target_lang: str) -> str:
    return (
        f"Summarize the likely domain/topic of these subtitles from {source_lang} to {target_lang} context.\n"
        "Output strict JSON: {\"topic_summary\":\"concise topic summary\"}\n"
        f"Input:\n{json.dumps(payload, ensure_ascii=False)}"
    )
```

- [ ] **Step 4: Implement generate_topic_summary with off/sampled/full routing**

```python
def generate_topic_summary(
    guidance: GuidanceConfig,
    items: list[SubtitleItem],
    source_lang: str,
    target_lang: str,
    call_fn: Any | None = None,
) -> str | None:
    if guidance.topic_mode == "off":
        return None
    translatable = [i for i in items if not i.is_markup]
    if not translatable:
        return None
    # sampled
    if guidance.topic_mode == "sampled":
        sample = translatable[: guidance.topic_sample_size]
        payload = [{"id": str(i.idx), "text": i.text} for i in sample]
        raw = call_fn(payload, source_lang, target_lang) if call_fn else None
        return raw
    # full (batch aggregate)
    step = max(20, guidance.topic_sample_size)
    batches = [translatable[i : i + step] for i in range(0, len(translatable), step)]
    summaries: list[str] = []
    for batch in batches:
        payload = [{"id": str(i.idx), "text": i.text} for i in batch]
        piece = call_fn(payload, source_lang, target_lang) if call_fn else None
        if piece:
            summaries.append(piece)
    return " ".join(summaries).strip() or None
```

- [ ] **Step 5: Add fallback test for summarization errors**

```python
def test_topic_summary_error_does_not_abort_translation(self, fixtures_dir: Path) -> None:
    items = st.normalize_srt_items(st.parse_srt(str(fixtures_dir / "short_normal.srt")))
    guidance = st.GuidanceConfig("accurate", "", "sampled", "", 10, None)

    def boom(payload: list[dict[str, str]], source_lang: str, target_lang: str) -> str:
        raise RuntimeError("summary failed")

    result = st.safe_generate_topic_summary(guidance, items, "auto", "zh-CN", boom)
    assert result is None
```

- [ ] **Step 6: Implement safe wrapper and write `topic_guidance.json` artifact**

```python
def safe_generate_topic_summary(
    guidance: GuidanceConfig,
    items: list[SubtitleItem],
    source_lang: str,
    target_lang: str,
    call_fn: Any | None = None,
) -> str | None:
    try:
        return generate_topic_summary(guidance, items, source_lang, target_lang, call_fn=call_fn)
    except Exception as e:
        log.warning("topic summary generation failed: %s", e)
        return None
```

- [ ] **Step 7: Run tests for topic summary behavior**

Run: `uv run pytest -q tests/test_translate.py::TestTopicSummaryModes`
Expected: PASS

- [ ] **Step 8: Commit**

```bash
git add subtitle_translate.py tests/test_translate.py
git commit -m "feat: add topic summary modes with fallback behavior"
```

### Task 4: Add User-Priority Prompt Rules and Guidance Budget Truncation

**Files:**
- Modify: `subtitle_translate.py`
- Test: `tests/test_translate.py`

- [ ] **Step 1: Write failing tests for priority instruction and truncation order**

```python
class TestGuidancePriorityAndBudget:
    def test_prompt_contains_user_priority_rule(self) -> None:
        guidance = st.GuidanceConfig(
            style_preset="accurate",
            style_notes="prefer concise words",
            topic_mode="sampled",
            topic_notes="This is a conference keynote",
            topic_sample_size=80,
            topic_auto_summary="Likely an investor presentation.",
        )
        prompt = st.build_user_prompt([{"id": "1", "text": "Hello"}], "auto", "zh-CN", {}, guidance)
        assert "If conflict exists" in prompt
        assert "User Priority Guidance" in prompt
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest -q tests/test_translate.py::TestGuidancePriorityAndBudget::test_prompt_contains_user_priority_rule`
Expected: FAIL if rule text/section is absent.

- [ ] **Step 3: Implement guidance budget function and truncation order**

```python
def truncate_guidance_for_budget(guidance: GuidanceConfig, num_ctx: int) -> GuidanceConfig:
    budget = max(200, int(num_ctx * 0.1))
    topic_notes = guidance.topic_notes
    style_notes = guidance.style_notes
    auto = guidance.topic_auto_summary or ""
    while estimate_tokens("\n".join([topic_notes, style_notes, auto])) > budget and auto:
        auto = auto[:-80]
    while estimate_tokens("\n".join([topic_notes, style_notes, auto])) > budget and style_notes:
        style_notes = style_notes[:-80]
    while estimate_tokens("\n".join([topic_notes, style_notes, auto])) > budget and topic_notes:
        topic_notes = topic_notes[:-80]
    return GuidanceConfig(
        style_preset=guidance.style_preset,
        style_notes=style_notes.strip(),
        topic_mode=guidance.topic_mode,
        topic_notes=topic_notes.strip(),
        topic_sample_size=guidance.topic_sample_size,
        topic_auto_summary=auto.strip() or None,
    )
```

- [ ] **Step 4: Add user-priority and auto-summary sections in build_user_prompt**

```python
parts.append("### User Priority Guidance")
if guidance.topic_notes.strip():
    parts.append(f"- topic_notes: {guidance.topic_notes.strip()}")
if guidance.style_notes.strip():
    parts.append(f"- style_notes: {guidance.style_notes.strip()}")
parts.append("- If conflict exists, follow User Priority Guidance first.")
parts.append("")
if guidance.topic_auto_summary:
    parts.append("### Auto Topic Summary (Reference Only)")
    parts.append(guidance.topic_auto_summary)
    parts.append("")
```

- [ ] **Step 5: Run tests to verify pass**

Run: `uv run pytest -q tests/test_translate.py::TestGuidancePriorityAndBudget`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add subtitle_translate.py tests/test_translate.py
git commit -m "feat: enforce user-priority guidance and token-aware truncation"
```

### Task 5: Wire End-to-End Flow in main and Update Docs

**Files:**
- Modify: `subtitle_translate.py`
- Modify: `README.md`
- Modify: `CHANGELOG.md`
- Modify: `docs/TEST_CASES.md`
- Modify: `docs/DEVLOG.md`
- Test: `tests/test_translate.py`

- [ ] **Step 1: Write failing integration test for main guidance assembly**

```python
class TestGuidanceMainFlow:
    def test_retry_translate_chunk_uses_guidance_config(self, tmp_path: Path) -> None:
        payload = [{"id": "1", "text": "Hello"}]
        chunk = st.ChunkTask(chunk_id=0, item_ids=[1], payload=payload, estimated_tokens=20)
        guidance = st.GuidanceConfig("natural", "prefer colloquial phrasing", "off", "", 80, None)
        args = argparse.Namespace(
            backend="ollama",
            model="test",
            source_lang="auto",
            target_lang="zh-CN",
            num_ctx=4096,
            temperature=0.1,
            seed=42,
            timeout_sec=30,
            max_retries=2,
            line_fallback=False,
            chunk_token_budget=5000,
        )
        captured: dict[str, st.GuidanceConfig] = {}

        original = st.build_user_prompt

        def spy_build_user_prompt(payload, source_lang, target_lang, term_memory, g):
            captured["guidance"] = g
            return original(payload, source_lang, target_lang, term_memory, g)

        ok_content = '{"translations":[{"id":"1","text":"你好"}]}'
        transport = httpx.MockTransport(lambda req: make_ollama_response(ok_content))
        with patch.object(st, "build_user_prompt", side_effect=spy_build_user_prompt), _patch_client(transport), patch("time.sleep"):
            st.retry_translate_chunk(chunk, args, "http://localhost:11434", {}, tmp_path, [100], guidance)

        assert "guidance" in captured
        assert captured["guidance"].style_preset == "natural"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest -q tests/test_translate.py::TestGuidanceMainFlow::test_retry_translate_chunk_uses_guidance_config`
Expected: FAIL before main wiring changes.

- [ ] **Step 3: Wire guidance lifecycle in main**

```python
guidance = resolve_guidance_config(args)
summary = safe_generate_topic_summary(
    guidance,
    items,
    args.source_lang,
    args.target_lang,
    call_fn=lambda payload, source_lang, target_lang: call_topic_summary_model(
        args, base_url, payload, source_lang, target_lang
    ),
)
guidance.topic_auto_summary = summary
guidance = truncate_guidance_for_budget(guidance, args.num_ctx)
# pass guidance through retry_translate_chunk -> build_user_prompt
```

- [ ] **Step 4: Persist topic guidance artifact**

```python
(work_dir / "topic_guidance.json").write_text(
    json.dumps(
        {
            "topic_mode": guidance.topic_mode,
            "topic_notes": guidance.topic_notes,
            "topic_auto_summary": guidance.topic_auto_summary,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
```

- [ ] **Step 5: Update docs**

Run edits:
- `README.md`: add parameters and two usage examples (CLI-only and `--guidance-file`)
- `CHANGELOG.md`: add `[0.2.0]` entry with guidance capabilities
- `docs/TEST_CASES.md`: add guidance test matrix rows
- `docs/DEVLOG.md`: record implementation session notes

- [ ] **Step 6: Run full verification**

Run: `uv run ruff check . && uv run ruff format --check . && uv run pytest -q`
Expected: all commands pass, no lint/format/test failures.

- [ ] **Step 7: Commit**

```bash
git add subtitle_translate.py tests/test_translate.py README.md CHANGELOG.md docs/TEST_CASES.md docs/DEVLOG.md
git commit -m "feat: add translation guidance with topic summary and reusable configs"
```

## Plan Self-Review

- Spec coverage: all spec capabilities are mapped to Tasks 1-5.
- Placeholder scan: no TBD/TODO placeholders remain in task steps.
- Type consistency: `GuidanceConfig` and `build_user_prompt(payload, source_lang, target_lang, term_memory, guidance)` signatures are consistent across tasks.
- Scope check: plan remains in a single subsystem (translation guidance), no unrelated refactor introduced.
