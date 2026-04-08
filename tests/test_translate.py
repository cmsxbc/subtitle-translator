"""Comprehensive tests for subtitle_translate.py — unit + mock-integration."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

import subtitle_translate as st
from tests.conftest import (
    make_llamacpp_response,
    make_ok_response,
    make_ollama_response,
)


def _patch_client(transport: httpx.MockTransport):
    """Return a context manager that patches _http_client to create fresh clients per call."""
    return patch.object(
        st,
        "_http_client",
        side_effect=lambda timeout: httpx.Client(transport=transport),
    )


# ===================================================================
# T01–T07: SRT Parsing
# ===================================================================


class TestParseSrt:
    def test_short_normal(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "short_normal.srt"))
        items = st.normalize_srt_items(items)
        assert len(items) == 5
        assert items[0].idx == 1
        assert items[-1].idx == 5
        assert items[0].start_raw == "00:00:01,000"

    def test_medium_normal(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "medium_normal.srt"))
        items = st.normalize_srt_items(items)
        assert len(items) == 50

    def test_long_normal(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "long_normal.srt"))
        items = st.normalize_srt_items(items)
        assert len(items) == 500

    def test_bom_header(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "bom_header.srt"))
        items = st.normalize_srt_items(items)
        assert len(items) == 5
        assert items[0].idx == 1

    def test_dot_timestamps(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "dot_timestamps.srt"))
        items = st.normalize_srt_items(items)
        assert len(items) == 5
        assert "," in items[0].start_raw
        assert "." not in items[0].start_raw

    def test_no_trailing_newline(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "no_trailing_newline.srt"))
        items = st.normalize_srt_items(items)
        assert len(items) == 5

    def test_gap_indices(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "gap_indices.srt"))
        items = st.normalize_srt_items(items)
        assert len(items) == 5
        assert items[0].idx == 1
        assert items[4].idx == 5
        assert items[0].original_idx == 1
        assert items[4].original_idx == 100


# ===================================================================
# T08: Markup detection
# ===================================================================


class TestMarkupDetection:
    def test_markup_symbols(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "markup_symbols.srt"))
        items = st.normalize_srt_items(items)
        markup_items = [i for i in items if i.is_markup]
        non_markup = [i for i in items if not i.is_markup]
        # Pure markup: [music], (applause), [sound effect] = 3
        # Non-markup: items with actual dialogue text (including lyrics) = 5
        assert len(markup_items) >= 3
        assert len(non_markup) >= 3

    def test_pure_symbols(self) -> None:
        assert st._detect_markup("♪") is True
        assert st._detect_markup("♪♪♪") is True
        assert st._detect_markup("[music]") is True
        assert st._detect_markup("(applause)") is True
        assert st._detect_markup("Hello world") is False


# ===================================================================
# T09: HTML tag handling
# ===================================================================


class TestHtmlTags:
    def test_strip_and_rewrap(self) -> None:
        ctx = st.strip_html_tags("<i>Hello world</i>")
        assert ctx.stripped_text == "Hello world"
        assert ctx.prefix_tags == "<i>"
        assert ctx.suffix_tags == "</i>"
        result = st.rewrap_html_tags("你好世界", ctx)
        assert result == "<i>你好世界</i>"

    def test_nested_tags(self) -> None:
        ctx = st.strip_html_tags("<b><i>Bold italic</i></b>")
        assert ctx.stripped_text == "Bold italic"
        result = st.rewrap_html_tags("粗斜体", ctx)
        assert result == "<b><i>粗斜体</i></b>"

    def test_no_tags(self) -> None:
        ctx = st.strip_html_tags("Plain text")
        assert ctx.stripped_text == "Plain text"
        assert ctx.prefix_tags == ""
        assert ctx.suffix_tags == ""

    def test_html_srt_parse(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "html_tags.srt"))
        items = st.normalize_srt_items(items)
        assert len(items) == 6
        assert not items[0].is_markup


# ===================================================================
# Token estimation
# ===================================================================


class TestTokenEstimation:
    def test_ascii(self) -> None:
        tokens = st.estimate_tokens("hello")
        assert tokens >= 1

    def test_cjk(self) -> None:
        tokens = st.estimate_tokens("你好世界")
        assert tokens >= 4

    def test_mixed(self) -> None:
        tokens = st.estimate_tokens("Hello 你好")
        assert tokens > 0

    def test_empty(self) -> None:
        assert st.estimate_tokens("") == 0


# ===================================================================
# Chunking
# ===================================================================


class TestChunking:
    def test_single_chunk(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "short_normal.srt"))
        items = st.normalize_srt_items(items)
        chunks = st.plan_chunks(items, 50000, 120)
        assert len(chunks) == 1
        assert len(chunks[0].item_ids) == 5

    def test_multi_chunk(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "long_normal.srt"))
        items = st.normalize_srt_items(items)
        chunks = st.plan_chunks(items, 500, 10)
        assert len(chunks) > 1
        total_ids = sum(len(c.item_ids) for c in chunks)
        translatable = sum(1 for i in items if not i.is_markup)
        assert total_ids == translatable

    def test_max_items_constraint(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "medium_normal.srt"))
        items = st.normalize_srt_items(items)
        chunks = st.plan_chunks(items, 100000, 10)
        for chunk in chunks:
            assert len(chunk.item_ids) <= 10

    def test_markup_excluded(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "markup_symbols.srt"))
        items = st.normalize_srt_items(items)
        chunks = st.plan_chunks(items, 50000, 120)
        if chunks:
            all_ids = set()
            for c in chunks:
                all_ids.update(c.item_ids)
            for item in items:
                if item.is_markup:
                    assert item.idx not in all_ids

    def test_split_chunk(self) -> None:
        chunk = st.ChunkTask(
            chunk_id=0,
            item_ids=[1, 2, 3, 4],
            payload=[{"id": str(i), "text": f"text {i}"} for i in [1, 2, 3, 4]],
            estimated_tokens=100,
        )
        halves = st.split_chunk(chunk, 10)
        assert halves is not None
        assert len(halves) == 2
        assert len(halves[0].item_ids) == 2
        assert len(halves[1].item_ids) == 2

    def test_split_single_item_returns_none(self) -> None:
        chunk = st.ChunkTask(
            chunk_id=0,
            item_ids=[1],
            payload=[{"id": "1", "text": "text"}],
            estimated_tokens=10,
        )
        assert st.split_chunk(chunk, 10) is None


# ===================================================================
# JSON extraction & validation
# ===================================================================


class TestJsonExtraction:
    def test_plain_json(self) -> None:
        raw = '{"translations":[{"id":"1","text":"你好"}]}'
        result = st.extract_json_text(raw)
        assert json.loads(result)

    def test_fenced_json(self) -> None:
        raw = 'Here is the result:\n```json\n{"translations":[{"id":"1","text":"你好"}]}\n```\n'
        result = st.extract_json_text(raw)
        parsed = json.loads(result)
        assert "translations" in parsed

    def test_json_with_preamble(self) -> None:
        raw = 'Sure, here you go: {"translations":[{"id":"1","text":"你好"}]}'
        result = st.extract_json_text(raw)
        parsed = json.loads(result)
        assert "translations" in parsed


class TestParseModelJson:
    def test_dict_format(self) -> None:
        text = '{"translations":[{"id":"1","text":"你好"},{"id":"2","text":"世界"}]}'
        result = st.parse_model_json(text, ["1", "2"])
        assert result == {1: "你好", 2: "世界"}

    def test_list_format(self) -> None:
        text = '[{"id":"1","text":"你好"}]'
        result = st.parse_model_json(text, ["1"])
        assert result == {1: "你好"}


class TestValidateTranslationMap:
    def test_valid(self) -> None:
        st.validate_translation_map(
            {1: "你好", 2: "世界"},
            [1, 2],
            {1: "Hello", 2: "World"},
        )

    def test_missing_id(self) -> None:
        with pytest.raises(st.ValidationError, match="Missing IDs"):
            st.validate_translation_map(
                {1: "你好"},
                [1, 2],
                {1: "Hello", 2: "World"},
            )

    def test_extra_id(self) -> None:
        with pytest.raises(st.ValidationError, match="Extra IDs"):
            st.validate_translation_map(
                {1: "你好", 2: "世界", 3: "额外"},
                [1, 2],
                {1: "Hello", 2: "World"},
            )

    def test_empty_translation(self) -> None:
        with pytest.raises(st.ValidationError, match="Empty translation"):
            st.validate_translation_map(
                {1: "", 2: "世界"},
                [1, 2],
                {1: "Hello", 2: "World"},
            )

    def test_suspected_untranslated(self) -> None:
        with pytest.raises(st.ValidationError, match="identical to source"):
            st.validate_translation_map(
                {1: "Hello", 2: "World"},
                [1, 2],
                {1: "Hello", 2: "World"},
            )


# ===================================================================
# Prompt building
# ===================================================================


class TestPromptBuilding:
    def test_system_prompt(self) -> None:
        prompt = st.build_system_prompt()
        assert "JSON" in prompt
        assert "id" in prompt

    def test_user_prompt_with_terms(self) -> None:
        payload = [{"id": "1", "text": "Hello Winterfell"}]
        prompt = st.build_user_prompt(payload, "auto", "zh-CN", {"Winterfell": "临冬城"})
        assert "Winterfell" in prompt
        assert "临冬城" in prompt
        assert "Example" in prompt

    def test_user_prompt_without_terms(self) -> None:
        payload = [{"id": "1", "text": "Hello"}]
        prompt = st.build_user_prompt(payload, "auto", "zh-CN", {})
        assert "Terminology" not in prompt

    def test_repair_prompt(self) -> None:
        prompt = st.build_repair_prompt("bad json output", ["1", "2"])
        assert "1" in prompt
        assert "2" in prompt
        assert "fix" in prompt.lower() or "Fix" in prompt


# ===================================================================
# SRT assembly & integrity
# ===================================================================


class TestAssembly:
    def test_roundtrip(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "short_normal.srt"))
        items = st.normalize_srt_items(items)
        srt = st.assemble_srt(items, {})
        with tempfile.NamedTemporaryFile(mode="w", suffix=".srt", delete=False, encoding="utf-8") as f:
            f.write(srt)
            f.flush()
            reparsed = st.parse_srt(f.name)
            reparsed = st.normalize_srt_items(reparsed)
        assert len(reparsed) == len(items)
        for orig, rep in zip(items, reparsed):
            assert orig.idx == rep.idx
            assert orig.start_raw == rep.start_raw
            assert orig.end_raw == rep.end_raw
            assert orig.text == rep.text

    def test_bilingual_output(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "short_normal.srt"))
        items = st.normalize_srt_items(items)
        trans = {i.idx: f"翻译{i.idx}" for i in items}
        srt = st.assemble_srt(items, trans, bilingual=True)
        assert "翻译1" in srt
        assert items[0].text in srt

    def test_integrity_check_pass(self, fixtures_dir: Path) -> None:
        items = st.parse_srt(str(fixtures_dir / "short_normal.srt"))
        items = st.normalize_srt_items(items)
        trans = {i.idx: f"翻译{i.idx}" for i in items}
        srt = st.assemble_srt(items, trans)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".srt", delete=False, encoding="utf-8") as f:
            f.write(srt)
            f.flush()
            out_items = st.parse_srt(f.name)
            out_items = st.normalize_srt_items(out_items)
        st.final_integrity_check(items, out_items)

    def test_integrity_check_fail(self) -> None:
        orig = [st.SubtitleItem(1, 1, "00:00:01,000", "00:00:02,000", "Hi", False)]
        out = [st.SubtitleItem(1, 1, "00:00:01,000", "00:00:03,000", "你好", False)]
        with pytest.raises(st.ValidationError, match="End time mismatch"):
            st.final_integrity_check(orig, out)


# ===================================================================
# Term memory
# ===================================================================


class TestTermMemory:
    def test_basic_update(self) -> None:
        source_map = {
            1: "Lord Stark went to Winterfell.",
            2: "Lord Stark is wise.",
            3: "Winterfell is cold.",
        }
        trans_map = {
            1: "史塔克大人去了临冬城。",
            2: "史塔克大人很睿智。",
            3: "临冬城很冷。",
        }
        memory: dict[str, str] = {}
        memory = st.update_term_memory(source_map, trans_map, memory)
        assert isinstance(memory, dict)


# ===================================================================
# Mock integration: Ollama backend
# ===================================================================


class TestMockOllamaIntegration:
    def test_call_ollama_success(self) -> None:
        content = '{"translations":[{"id":"1","text":"你好"}]}'
        transport = httpx.MockTransport(lambda req: make_ollama_response(content))
        with _patch_client(transport):
            result = st.call_ollama(
                "http://localhost:11434",
                "test",
                [{"role": "user", "content": "hi"}],
                0.1,
                42,
                4096,
                30,
            )
        assert "你好" in result

    def test_call_ollama_bad_json_extraction(self) -> None:
        raw = 'Sure! ```json\n{"translations":[{"id":"1","text":"你好"}]}\n```'
        extracted = st.extract_json_text(raw)
        parsed = st.parse_model_json(extracted, ["1"])
        assert parsed[1] == "你好"


# ===================================================================
# Mock integration: llama.cpp backend
# ===================================================================


class TestMockLlamaCppIntegration:
    def test_call_llamacpp_success(self) -> None:
        content = '{"translations":[{"id":"1","text":"你好"}]}'
        transport = httpx.MockTransport(lambda req: make_llamacpp_response(content))
        with _patch_client(transport):
            result = st.call_llamacpp(
                "http://localhost:8080",
                "test",
                [{"role": "user", "content": "hi"}],
                0.1,
                42,
                4096,
                30,
            )
        assert "你好" in result


# ===================================================================
# Mock integration: Health check
# ===================================================================


class TestHealthCheck:
    def test_ollama_health_ok(self) -> None:
        transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"models": []}))
        with _patch_client(transport):
            st.check_server_health("ollama", "http://localhost:11434", 10)

    def test_llamacpp_health_ok(self) -> None:
        transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"status": "ok"}))
        with _patch_client(transport):
            st.check_server_health("llamacpp", "http://localhost:8080", 10)

    def test_health_connect_error(self) -> None:
        def raise_connect(req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        transport = httpx.MockTransport(raise_connect)
        with _patch_client(transport):
            with pytest.raises(SystemExit):
                st.check_server_health("ollama", "http://localhost:11434", 10)


# ===================================================================
# Mock integration: Full retry pipeline
# ===================================================================


class TestRetryPipeline:
    def _make_args(self, **overrides: object) -> object:
        import argparse

        defaults = {
            "backend": "ollama",
            "model": "test",
            "source_lang": "auto",
            "target_lang": "zh-CN",
            "num_ctx": 4096,
            "temperature": 0.1,
            "seed": 42,
            "timeout_sec": 30,
            "max_retries": 4,
            "line_fallback": False,
            "chunk_token_budget": 5000,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def test_success_first_try(self, tmp_path: Path) -> None:
        payload = [{"id": "1", "text": "Hello"}, {"id": "2", "text": "World"}]
        chunk = st.ChunkTask(chunk_id=0, item_ids=[1, 2], payload=payload, estimated_tokens=50)
        ok_content = make_ok_response(payload)
        transport = httpx.MockTransport(lambda req: make_ollama_response(ok_content))

        with _patch_client(transport), patch("time.sleep"):
            result = st.retry_translate_chunk(
                chunk,
                self._make_args(),
                "http://localhost:11434",
                {},
                tmp_path,
                [100],
            )
        assert result.status == "ok"
        assert result.attempts_used == 1
        assert 1 in result.translations
        assert 2 in result.translations

    def test_retry_on_bad_json(self, tmp_path: Path) -> None:
        payload = [{"id": "1", "text": "Hello"}]
        chunk = st.ChunkTask(chunk_id=0, item_ids=[1], payload=payload, estimated_tokens=20)
        ok_content = make_ok_response(payload)

        call_count = [0]

        def mock_handler(req: httpx.Request) -> httpx.Response:
            call_count[0] += 1
            if call_count[0] <= 1:
                return make_ollama_response("This is not JSON at all!")
            return make_ollama_response(ok_content)

        transport = httpx.MockTransport(mock_handler)
        with _patch_client(transport), patch("time.sleep"):
            result = st.retry_translate_chunk(
                chunk,
                self._make_args(),
                "http://localhost:11434",
                {},
                tmp_path,
                [100],
            )
        assert result.status == "ok"
        assert result.attempts_used == 2

    def test_retry_on_missing_id(self, tmp_path: Path) -> None:
        payload = [{"id": "1", "text": "Hello"}, {"id": "2", "text": "World"}]
        chunk = st.ChunkTask(chunk_id=0, item_ids=[1, 2], payload=payload, estimated_tokens=50)
        ok_content = make_ok_response(payload)
        partial_content = '{"translations":[{"id":"1","text":"你好"}]}'

        call_count = [0]

        def mock_handler(req: httpx.Request) -> httpx.Response:
            call_count[0] += 1
            if call_count[0] <= 1:
                return make_ollama_response(partial_content)
            return make_ollama_response(ok_content)

        transport = httpx.MockTransport(mock_handler)
        with _patch_client(transport), patch("time.sleep"):
            result = st.retry_translate_chunk(
                chunk,
                self._make_args(),
                "http://localhost:11434",
                {},
                tmp_path,
                [100],
            )
        assert result.status == "ok"
        assert result.attempts_used >= 2

    def test_all_retries_fail_no_split(self, tmp_path: Path) -> None:
        """Single-item chunk: cannot split, so it fails after max_retries."""
        payload = [{"id": "1", "text": "Hello"}]
        chunk = st.ChunkTask(chunk_id=0, item_ids=[1], payload=payload, estimated_tokens=20)

        transport = httpx.MockTransport(lambda req: make_ollama_response("NOT JSON"))
        with _patch_client(transport), patch("time.sleep"):
            result = st.retry_translate_chunk(
                chunk,
                self._make_args(max_retries=3),
                "http://localhost:11434",
                {},
                tmp_path,
                [100],
            )
        assert result.status == "failed"

    def test_line_fallback(self, tmp_path: Path) -> None:
        payload = [{"id": "1", "text": "Hello"}, {"id": "2", "text": "World"}]
        chunk = st.ChunkTask(chunk_id=0, item_ids=[1, 2], payload=payload, estimated_tokens=50)

        def mock_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            msgs = body.get("messages", [])
            user_msg = msgs[-1]["content"] if msgs else ""
            if '"id":"1"' in user_msg and '"id":"2"' in user_msg:
                return make_ollama_response("BROKEN")
            if '"id":"1"' in user_msg:
                return make_ollama_response('{"translations":[{"id":"1","text":"你好"}]}')
            if '"id":"2"' in user_msg:
                return make_ollama_response('{"translations":[{"id":"2","text":"世界"}]}')
            return make_ollama_response("BROKEN")

        transport = httpx.MockTransport(mock_handler)
        with _patch_client(transport), patch("time.sleep"):
            result = st.retry_translate_chunk(
                chunk,
                self._make_args(line_fallback=True, max_retries=2),
                "http://localhost:11434",
                {},
                tmp_path,
                [100],
            )
        assert result.status == "ok"
        assert 1 in result.translations
        assert 2 in result.translations


# ===================================================================
# CLI dry-run parse
# ===================================================================


class TestCli:
    def test_dry_run_parse(self, fixtures_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
        with patch(
            "sys.argv",
            [
                "subtitle_translate.py",
                "--input",
                str(fixtures_dir / "short_normal.srt"),
                "--output",
                "/dev/null",
                "--backend",
                "ollama",
                "--model",
                "test",
                "--dry-run-parse",
            ],
        ):
            code = st.main()
        assert code == 0
        captured = capsys.readouterr()
        assert "Entries: 5" in captured.out

    def test_missing_input_file(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch(
            "sys.argv",
            [
                "subtitle_translate.py",
                "--input",
                "/nonexistent/file.srt",
                "--output",
                "/dev/null",
                "--backend",
                "ollama",
                "--model",
                "test",
            ],
        ):
            code = st.main()
        assert code == 1
