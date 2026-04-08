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
| T13 | Retry | Mock: timeout | mock | Exponential backoff |
| T14 | Retry | Mock: untranslated text | mock | Suspected-untranslated detection |
| T15 | Chunk | Tiny context (budget < item) | mock | Dynamic halving |
| T16 | Resume | Re-run with existing results | filesystem | Skip completed chunks |
| T17 | Integrity | Final output vs input | all | idx/timecode preservation |
| T18 | CLI | `--dry-run-parse` | `short_normal.srt` | Stats output, no API call |
| T19 | Health | Unreachable server | mock | Exit code 1, clear error |
