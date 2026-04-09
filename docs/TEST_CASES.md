# Test Cases

## Coverage Matrix

| ID | Category | Description | Fixture | Validates |
|----|----------|-------------|---------|-----------|
| T01 | Parse | Normal short SRT (5 entries) | `short_normal.srt` | Basic parse/assemble roundtrip |
| T02 | Parse | Medium SRT (50 entries) | `medium_normal.srt` | Multi-chunk splitting |
| T03 | Parse | Long SRT (500 entries) | `long_normal.srt` | Chunk budget exhaustion |
| T04 | Parse-Edge | BOM header | `bom_header.srt` | BOM stripping |
| T05 | Parse-Edge | Dot timestamps | `dot_timestamps.srt` | Auto-correct `.` to `,` |
| T06 | Parse-Edge | Missing trailing newline | `no_trailing_newline.srt` | Tolerant parsing |
| T07 | Parse-Edge | Non-sequential indices | `gap_indices.srt` | Re-numbering |
| T08 | Markup | Music symbols and SFX | `markup_symbols.srt` | `is_markup` detection, passthrough |
| T09 | HTML | Italic/bold tags | `html_tags.srt` | Tag strip/re-wrap |
| T10 | Terms | Repeated proper nouns | `proper_nouns.srt` | Term memory consistency |
| T11 | Retry | Mock: bad JSON response | mock | JSON extraction + retry |
| T12 | Retry | Mock: missing IDs | mock | ID mismatch detection + retry |
| T13 | Retry | Mock: malformed/partial responses | mock | Retry flow robustness on bad outputs |
| T14 | Retry | Mock: untranslated text | mock | Suspected-untranslated detection |
| T15 | Chunk | Tiny context (budget < item) | mock | Dynamic halving |
| T16 | Resume | Re-run with existing results *(planned dedicated test)* | filesystem | Skip completed chunks |
| T17 | Integrity | Final output vs input | all | idx/timecode preservation |
| T18 | CLI | `--dry-run-parse` | `short_normal.srt` | Stats output, no API call |
| T19 | Health | Unreachable server | mock | Exit code 1, clear error |
| T20 | Guidance | Prompt style preset injection | unit | `### Translation Intent` section content |
| T21 | Guidance | CLI vs guidance-file precedence | unit | Explicit CLI overrides file/defaults |
| T22 | Guidance | Topic summary mode routing | fixture + unit | `off|sampled|full` behavior |
| T23 | Guidance | Topic summary failure fallback | fixture + unit | Summary failure does not abort flow |
| T24 | Guidance | User-priority + auto-summary prompt sections | unit | Conflict rule and section ordering |
| T25 | Guidance | Token-budget truncation order | unit | Drop auto summary before user notes |
| T26 | Guidance-CLI | Invalid guidance file path/JSON/type | CLI + unit | Clear error handling (`exit 1`) |
| T27 | Guidance-CLI | Topic sample size validator | CLI | Reject non-positive values |
| T28 | Guidance-Main | Guidance artifact persisted | CLI + mock integration | Writes `topic_guidance.json` with resolved fields |
