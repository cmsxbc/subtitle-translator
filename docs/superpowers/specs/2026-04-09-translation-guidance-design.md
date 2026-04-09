# Translation Guidance Design

## Context and Objective

This project currently translates SRT files with strong structure guarantees but does not allow explicit control over translation style or domain/topic disambiguation. The goal is to add a guidance layer that reduces ambiguity and supports personalized style preferences without breaking existing reliability guarantees.

Primary goals:

1. Add topic guidance from either user input or optional model-generated summary.
2. Add style guidance from preset modes and free-text notes.
3. Keep user-provided guidance higher priority than automatically inferred guidance.
4. Preserve backward compatibility and default behavior for existing users.

## Scope

In scope:

- CLI-based guidance input (default path for all users).
- Optional advanced guidance file for reusable batch workflows.
- Optional automatic topic summary in `off`, `sampled`, and `full` modes.
- Prompt construction changes that inject guidance with deterministic priority.
- Token-budget-aware truncation and graceful degradation when guidance generation fails.
- Test coverage for guidance logic, fallback behavior, and parameter precedence.

Out of scope:

- Interactive UI workflows.
- Persistent profile management beyond `--guidance-file`.
- Non-JSON guidance file formats in first iteration.

## Requirements

### Functional Requirements

1. Users can configure style with both preset and free-text notes.
2. Users can configure topic with manual notes and optional automatic summary.
3. Manual guidance always overrides automatic guidance when conflicts exist.
4. Automatic topic summary supports both lightweight (`sampled`) and richer (`full`) modes.
5. The translator continues even if automatic summary generation fails.
6. Advanced users can reuse guidance through a JSON guidance file.

### Non-Functional Requirements

1. Preserve existing reliability pipeline and output integrity guarantees.
2. Keep default behavior effectively unchanged for existing commands.
3. Keep prompt growth bounded through budget-aware truncation.
4. Keep implementation aligned with current single-file architecture.

## Proposed Architecture

### New Data Unit: GuidanceConfig

Add a dataclass that carries effective guidance values for one run:

- `style_preset`
- `style_notes`
- `topic_mode`
- `topic_notes`
- `topic_sample_size`
- `topic_auto_summary`

`GuidanceConfig` is assembled once in `main()` and passed to prompt-building functions to avoid repeated merge logic.

### Input Sources and Precedence

Three input layers produce a final guidance configuration:

1. Defaults (lowest priority)
2. `--guidance-file` values
3. Explicit CLI arguments (highest priority)

Within prompt semantics:

- User guidance (`topic_notes`, `style_notes`, and selected style preset intent) has higher priority than auto summary text.

### Topic Summary Pipeline

New function flow:

1. `generate_topic_summary()` receives run args, URL, and parsed subtitle items.
2. It selects source material based on `topic_mode`:
   - `off`: skip and return `None`
   - `sampled`: summarize a bounded sample (`topic_sample_size`)
   - `full`: summarize in batches, then aggregate into one final summary
3. Output is stored at `work_dir/topic_guidance.json` for observability and reproducibility.

Failure handling:

- If summary generation fails (timeout, bad JSON, API error), log warning and continue with manual guidance only.

### Prompt Construction Changes

Update `build_user_prompt()` to accept `guidance: GuidanceConfig` and emit guidance sections in deterministic order:

1. `### Translation Intent` (style preset intent)
2. `### User Priority Guidance` (manual topic/style notes)
3. `### Auto Topic Summary (Reference Only)` (if available)
4. Existing terminology, input, and output sections

The prompt includes explicit instruction:

- If conflict exists, follow `User Priority Guidance` first; use auto summary only for ambiguity resolution.

### Budget and Truncation Strategy

Guidance text is bounded by a budget slice of context (target 8%-12% of `num_ctx`). If over budget, truncate in this order:

1. Keep user `topic_notes`
2. Keep user `style_notes`
3. Keep style preset intent
4. Truncate or remove auto summary last

This preserves the user-priority design under constrained context.

## CLI and File Interface

### New CLI Parameters

- `--style-preset` (`accurate|literal|natural|expressive`, default `accurate`)
- `--style-notes` (free text)
- `--topic-mode` (`off|sampled|full`, default `off`)
- `--topic-notes` (free text)
- `--topic-sample-size` (int, default `80`)
- `--guidance-file` (path to JSON)

### Guidance File Shape

JSON keys align with CLI naming:

- `style_preset`
- `style_notes`
- `topic_mode`
- `topic_notes`
- `topic_sample_size`

Conflict rule: explicit CLI values override file values.

## Error Handling and Edge Cases

1. Invalid `guidance-file` path or malformed JSON:
   - Return parameter/config error (`exit 1`) with clear message.
2. Invalid field types in guidance JSON:
   - Return parameter/config error (`exit 1`) with field-level hint.
3. `sampled` mode with fewer subtitles than sample size:
   - Use all available translatable items.
4. No translatable items:
   - Skip summary generation and continue passthrough behavior.

## Testing Strategy

Add test coverage in `tests/test_translate.py` for:

1. Guidance merge precedence (CLI > file > defaults).
2. Prompt inclusion and ordering of guidance sections.
3. User-priority instruction always present when auto summary exists.
4. Topic mode routing (`off`, `sampled`, `full`).
5. Graceful degradation when summary generation fails.
6. Guidance truncation order under budget pressure.
7. Guidance file parsing validation (missing file, bad JSON, wrong types).

## Documentation Updates

1. `README.md`
   - Add new parameters and usage examples for standard and advanced paths.
2. `CHANGELOG.md`
   - Add new version entry for guidance capability.
3. `docs/TEST_CASES.md`
   - Add matrix rows for guidance behavior and error conditions.
4. `docs/DEVLOG.md`
   - Add implementation notes and remaining risks.

## Rollout and Compatibility

Backward compatibility is maintained because defaults keep prior behavior:

- `topic_mode=off`
- `style_preset=accurate`
- empty manual notes

Existing command lines continue working unchanged.

## Risks and Mitigations

1. Prompt bloat reduces translation quality:
   - Mitigated with guidance budget and deterministic truncation.
2. Topic summary hallucination:
   - Mitigated by explicit "reference only" and user-priority override.
3. Added complexity in single-file script:
   - Mitigated by clear function boundaries and a dedicated `GuidanceConfig` unit.

## Acceptance Criteria

1. Users can set style and topic guidance via CLI.
2. Users can optionally load reusable guidance from JSON file.
3. Automatic topic summary supports both `sampled` and `full`.
4. Manual guidance is always prioritized in prompt semantics.
5. Translation succeeds even when auto summary generation fails.
6. Existing behavior remains stable when new options are not used.
