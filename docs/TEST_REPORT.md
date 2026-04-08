# Test Report

## v0.1.0 — 2026-04-08

### Test Environment
- Python 3.11+
- uv (latest)
- Mock backend (httpx.MockTransport)

### Test Execution
```
uv run pytest -q
```

### Results
| Suite | Passed | Failed | Skipped |
|-------|--------|--------|---------|
| Unit (parse/chunk/validate) | 39 | 0 | 0 |
| Integration (mock backend) | 16 | 0 | 0 |
| **Total** | **55** | **0** | **0** |

Execution time: 0.09s

### Live Integration (manual)
- Endpoint: `http://192.168.66.103:11918/`
- Command: `uv run subtitle_translate.py --input tests/fixtures/srt/short_normal.srt --output /tmp/out.srt --backend llamacpp --llamacpp-url http://192.168.66.103:11918 --model test`
- Status: pending
