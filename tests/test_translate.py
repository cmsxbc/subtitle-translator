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
        payload = [{"id": "1", "text": "Hello"}]
        prompt = st.build_user_prompt(payload, "auto", "zh-CN", {}, guidance)
        assert "### Translation Intent" in prompt
        assert "- style_preset: natural" in prompt
        assert "natural, idiomatic style" in prompt

    def test_build_user_prompt_falls_back_to_accurate_preset(self) -> None:
        guidance = st.GuidanceConfig(
            style_preset="unknown",
            style_notes="",
            topic_mode="off",
            topic_notes="",
            topic_sample_size=80,
            topic_auto_summary=None,
        )
        prompt = st.build_user_prompt([{"id": "1", "text": "Hello"}], "auto", "zh-CN", {}, guidance)
        assert "### Translation Intent" in prompt
        assert "- style_preset: accurate" in prompt
        assert "semantic accuracy" in prompt

    @pytest.mark.parametrize(
        ("preset", "expected_phrase"),
        [
            ("accurate", "semantic accuracy"),
            ("literal", "Stay close to original wording"),
            ("expressive", "moderately expressive phrasing"),
        ],
    )
    def test_build_user_prompt_supports_all_style_presets(self, preset: str, expected_phrase: str) -> None:
        guidance = st.GuidanceConfig(
            style_preset=preset,
            style_notes="",
            topic_mode="off",
            topic_notes="",
            topic_sample_size=80,
            topic_auto_summary=None,
        )
        prompt = st.build_user_prompt([{"id": "1", "text": "Hello"}], "auto", "zh-CN", {}, guidance)
        assert f"- style_preset: {preset}" in prompt
        assert expected_phrase in prompt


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

    def test_resolve_guidance_raises_for_invalid_json(self, tmp_path: Path) -> None:
        cfg = tmp_path / "bad.json"
        cfg.write_text("{invalid json", encoding="utf-8")
        args = st.argparse.Namespace(
            style_preset="accurate",
            style_notes="",
            topic_mode="off",
            topic_notes="",
            topic_sample_size=80,
            guidance_file=str(cfg),
        )
        with pytest.raises(ValueError, match="Invalid guidance-file JSON"):
            st.resolve_guidance_config(args)

    def test_resolve_guidance_raises_for_invalid_style_preset_type(self, tmp_path: Path) -> None:
        cfg = tmp_path / "bad_type.json"
        cfg.write_text(json.dumps({"style_preset": ["natural"]}), encoding="utf-8")
        args = st.argparse.Namespace(guidance_file=str(cfg))
        with pytest.raises(ValueError, match="style_preset in guidance-file must be a string"):
            st.resolve_guidance_config(args)

    def test_guidance_file_overrides_defaults_when_cli_not_explicit(self, tmp_path: Path) -> None:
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
        args = st.argparse.Namespace(guidance_file=str(cfg))
        guidance = st.resolve_guidance_config(args)
        assert guidance.style_preset == "literal"
        assert guidance.style_notes == "file note"
        assert guidance.topic_mode == "sampled"
        assert guidance.topic_notes == "file topic"
        assert guidance.topic_sample_size == 30


class TestTopicSummaryModes:
    def test_topic_mode_off_returns_none(self, fixtures_dir: Path) -> None:
        items = st.normalize_srt_items(st.parse_srt(str(fixtures_dir / "short_normal.srt")))
        guidance = st.GuidanceConfig("accurate", "", "off", "", 80, None)
        out = st.generate_topic_summary(guidance, items, "auto", "zh-CN")
        assert out is None

    def test_topic_mode_sampled_uses_limited_payload(self, fixtures_dir: Path) -> None:
        items = st.normalize_srt_items(st.parse_srt(str(fixtures_dir / "short_normal.srt")))
        guidance = st.GuidanceConfig("accurate", "", "sampled", "", 2, None)
        seen_payload_sizes: list[int] = []

        def fake_call(payload: list[dict[str, str]], source_lang: str, target_lang: str) -> str:
            seen_payload_sizes.append(len(payload))
            return "sample summary"

        out = st.generate_topic_summary(guidance, items, "auto", "zh-CN", call_fn=fake_call)
        assert out == "sample summary"
        assert seen_payload_sizes == [2]

    def test_topic_mode_full_aggregates_batches(self, fixtures_dir: Path) -> None:
        items = st.normalize_srt_items(st.parse_srt(str(fixtures_dir / "short_normal.srt")))
        guidance = st.GuidanceConfig("accurate", "", "full", "", 2, None)

        def fake_call(payload: list[dict[str, str]], source_lang: str, target_lang: str) -> str:
            return f"batch-{len(payload)}"

        out = st.generate_topic_summary(guidance, items, "auto", "zh-CN", call_fn=fake_call)
        assert out == "batch-2 batch-2 batch-1"

    def test_topic_mode_sampled_blank_summary_returns_none(self, fixtures_dir: Path) -> None:
        items = st.normalize_srt_items(st.parse_srt(str(fixtures_dir / "short_normal.srt")))
        guidance = st.GuidanceConfig("accurate", "", "sampled", "", 2, None)

        def fake_call(payload: list[dict[str, str]], source_lang: str, target_lang: str) -> str:
            return "   "

        out = st.generate_topic_summary(guidance, items, "auto", "zh-CN", call_fn=fake_call)
        assert out is None

    def test_topic_mode_full_continues_on_batch_failure(self, fixtures_dir: Path) -> None:
        items = st.normalize_srt_items(st.parse_srt(str(fixtures_dir / "medium_normal.srt")))
        guidance = st.GuidanceConfig("accurate", "", "full", "", 20, None)
        batch_count = {"n": 0}

        def fake_call(payload: list[dict[str, str]], source_lang: str, target_lang: str) -> str:
            batch_count["n"] += 1
            if batch_count["n"] == 2:
                raise RuntimeError("batch failure")
            return f"ok-{batch_count['n']}"

        out = st.generate_topic_summary(guidance, items, "auto", "zh-CN", call_fn=fake_call)
        assert out == "ok-1 ok-3"

    def test_safe_generate_topic_summary_returns_none_on_error(self, fixtures_dir: Path) -> None:
        items = st.normalize_srt_items(st.parse_srt(str(fixtures_dir / "short_normal.srt")))
        guidance = st.GuidanceConfig("accurate", "", "sampled", "", 2, None)

        def boom(payload: list[dict[str, str]], source_lang: str, target_lang: str) -> str:
            raise RuntimeError("summary failed")

        out = st.safe_generate_topic_summary(guidance, items, "auto", "zh-CN", boom)
        assert out is None

    def test_topic_mode_full_logs_batch_progress(self, fixtures_dir: Path, caplog: pytest.LogCaptureFixture) -> None:
        items = st.normalize_srt_items(st.parse_srt(str(fixtures_dir / "short_normal.srt")))
        guidance = st.GuidanceConfig("accurate", "", "full", "", 2, None)

        def fake_call(payload: list[dict[str, str]], source_lang: str, target_lang: str) -> str:
            return f"batch-{len(payload)}"

        caplog.set_level("INFO")
        out = st.generate_topic_summary(guidance, items, "auto", "zh-CN", call_fn=fake_call)
        assert out == "batch-2 batch-2 batch-1"
        logs = "\n".join(record.getMessage() for record in caplog.records)
        assert "[stage topic_summary] progress 1/3" in logs
        assert "[stage topic_summary] progress 2/3" in logs
        assert "[stage topic_summary] progress 3/3" in logs


class TestTopicSummaryModelCall:
    def _args(self, **overrides: object) -> object:
        import argparse

        base = {
            "backend": "ollama",
            "model": "test",
            "temperature": 0.1,
            "seed": 42,
            "num_ctx": 4096,
            "timeout_sec": 30,
            "think_mode": "backend-default",
        }
        base.update(overrides)
        return argparse.Namespace(**base)

    def test_call_topic_summary_model_parses_json_object(self) -> None:
        content = '{"topic_summary":"Technology keynote with product launch context."}'
        transport = httpx.MockTransport(lambda req: make_ollama_response(content))
        payload = [{"id": "1", "text": "Welcome to our annual event."}]
        with _patch_client(transport):
            summary = st.call_topic_summary_model(
                self._args(),
                "http://localhost:11434",
                payload,
                "auto",
                "zh-CN",
            )
        assert "Technology keynote" in summary

    def test_call_topic_summary_model_rejects_non_object(self) -> None:
        content = '["not-an-object"]'
        transport = httpx.MockTransport(lambda req: make_ollama_response(content))
        payload = [{"id": "1", "text": "Welcome to our annual event."}]
        with _patch_client(transport), pytest.raises(ValueError, match="JSON object"):
            st.call_topic_summary_model(
                self._args(),
                "http://localhost:11434",
                payload,
                "auto",
                "zh-CN",
            )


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
        assert "### User Priority Guidance" in prompt
        assert "If conflict exists, follow User Priority Guidance first." in prompt
        assert "### Auto Topic Summary (Reference Only)" in prompt

    def test_truncate_guidance_prefers_dropping_auto_summary_first(self) -> None:
        guidance = st.GuidanceConfig(
            style_preset="accurate",
            style_notes="style note",
            topic_mode="sampled",
            topic_notes="topic note",
            topic_sample_size=80,
            topic_auto_summary="x" * 2000,
        )
        trimmed = st.truncate_guidance_for_budget(guidance, num_ctx=400)
        assert trimmed.topic_notes == "topic note"
        assert trimmed.style_notes == "style note"
        assert trimmed.topic_auto_summary in (None, "") or len(trimmed.topic_auto_summary) < len(
            guidance.topic_auto_summary
        )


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

    def test_call_ollama_sets_think_option(self) -> None:
        content = '{"translations":[{"id":"1","text":"你好"}]}'

        def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            assert body["think"] is False
            return make_ollama_response(content)

        transport = httpx.MockTransport(handler)
        with _patch_client(transport):
            result = st.call_ollama(
                "http://localhost:11434",
                "test",
                [{"role": "user", "content": "hi"}],
                0.1,
                42,
                4096,
                30,
                think_mode="off",
            )
        assert "你好" in result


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
            "think_mode": "backend-default",
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def _guidance(self) -> st.GuidanceConfig:
        return st.GuidanceConfig(
            style_preset="accurate",
            style_notes="",
            topic_mode="off",
            topic_notes="",
            topic_sample_size=80,
            topic_auto_summary=None,
        )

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
                self._guidance(),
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
                self._guidance(),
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
                self._guidance(),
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
                self._guidance(),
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
                self._guidance(),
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

    def test_think_mode_rejected_when_backend_does_not_support(
        self,
        fixtures_dir: Path,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(st, "check_server_health", lambda backend, base_url, timeout: None)
        with patch(
            "sys.argv",
            [
                "subtitle_translate.py",
                "--input",
                str(fixtures_dir / "short_normal.srt"),
                "--output",
                str(tmp_path / "out.srt"),
                "--backend",
                "llamacpp",
                "--model",
                "test",
                "--think-mode",
                "off",
            ],
        ):
            code = st.main()
        assert code == 1
        captured = capsys.readouterr()
        assert "does not support --think-mode" in captured.err

    def test_invalid_guidance_file_path(self, fixtures_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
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
                "--guidance-file",
                str(fixtures_dir / "missing_guidance.json"),
                "--dry-run-parse",
            ],
        ):
            code = st.main()
        assert code == 1
        captured = capsys.readouterr()
        assert "guidance-file not found" in captured.err

    def test_invalid_topic_sample_size_rejected(self, fixtures_dir: Path) -> None:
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
                "--topic-sample-size",
                "0",
                "--dry-run-parse",
            ],
        ):
            with pytest.raises(SystemExit):
                st.main()

    def test_main_writes_topic_guidance_artifact(
        self,
        fixtures_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        out_path = tmp_path / "out.srt"
        work_dir = tmp_path / "work"

        monkeypatch.setattr(st, "check_server_health", lambda backend, base_url, timeout: None)
        monkeypatch.setattr(
            st,
            "call_topic_summary_model",
            lambda args, base_url, payload, source_lang, target_lang: "Auto summary context",
        )

        def fake_retry_translate_chunk(
            chunk: st.ChunkTask,
            args: object,
            base_url: str,
            term_memory: dict[str, str],
            work_dir: Path,
            next_sub_id: list[int],
            guidance: st.GuidanceConfig,
        ) -> st.ChunkResult:
            translations = {int(p["id"]): f"T-{p['id']}" for p in chunk.payload}
            return st.ChunkResult(
                chunk_id=chunk.chunk_id,
                translations=translations,
                attempts_used=1,
                status="ok",
            )

        monkeypatch.setattr(st, "retry_translate_chunk", fake_retry_translate_chunk)

        with patch(
            "sys.argv",
            [
                "subtitle_translate.py",
                "--input",
                str(fixtures_dir / "short_normal.srt"),
                "--output",
                str(out_path),
                "--backend",
                "ollama",
                "--model",
                "test",
                "--work-dir",
                str(work_dir),
                "--style-preset",
                "natural",
                "--style-notes",
                "prefer colloquial subtitles",
                "--topic-mode",
                "sampled",
                "--topic-notes",
                "This is a product keynote",
            ],
        ):
            code = st.main()

        assert code == 0
        guidance_artifact = work_dir / "topic_guidance.json"
        assert guidance_artifact.exists()
        data = json.loads(guidance_artifact.read_text(encoding="utf-8"))
        assert data["style_preset"] == "natural"
        assert data["topic_mode"] == "sampled"
        assert data["topic_notes"] == "This is a product keynote"
        assert data["topic_auto_summary"] == "Auto summary context"

    def test_default_work_dir_is_input_and_param_hash_scoped(
        self,
        fixtures_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        out_path = tmp_path / "out.srt"
        inp = fixtures_dir / "short_normal.srt"

        monkeypatch.setattr(st, "check_server_health", lambda backend, base_url, timeout: None)
        monkeypatch.setattr(st, "safe_generate_topic_summary", lambda *args, **kwargs: None)

        def fake_retry_translate_chunk(
            chunk: st.ChunkTask,
            args: object,
            base_url: str,
            term_memory: dict[str, str],
            work_dir: Path,
            next_sub_id: list[int],
            guidance: st.GuidanceConfig,
        ) -> st.ChunkResult:
            translations = {int(p["id"]): f"T-{p['id']}" for p in chunk.payload}
            return st.ChunkResult(
                chunk_id=chunk.chunk_id,
                translations=translations,
                attempts_used=1,
                status="ok",
            )

        monkeypatch.setattr(st, "retry_translate_chunk", fake_retry_translate_chunk)
        monkeypatch.chdir(tmp_path)

        with patch(
            "sys.argv",
            [
                "subtitle_translate.py",
                "--input",
                str(inp),
                "--output",
                str(out_path),
                "--backend",
                "ollama",
                "--model",
                "test",
                "--topic-mode",
                "sampled",
                "--topic-sample-size",
                "50",
            ],
        ):
            code = st.main()

        assert code == 0
        manifest_files = list(tmp_path.glob(".subtitle_translate_work/**/run_manifest.json"))
        assert len(manifest_files) == 1
        work_dir = manifest_files[0].parent
        assert "short_normal.srt" in str(work_dir)
        assert len(work_dir.name) == 12
        int(work_dir.name, 16)

    def test_main_writes_guidance_artifact_when_no_translatable_entries(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        inp = tmp_path / "markup_only.srt"
        inp.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\n[music]\n\n2\n00:00:03,000 --> 00:00:04,000\n(applause)\n",
            encoding="utf-8",
        )
        out_path = tmp_path / "out.srt"
        work_dir = tmp_path / "work"
        monkeypatch.setattr(st, "check_server_health", lambda backend, base_url, timeout: None)

        with patch(
            "sys.argv",
            [
                "subtitle_translate.py",
                "--input",
                str(inp),
                "--output",
                str(out_path),
                "--backend",
                "ollama",
                "--model",
                "test",
                "--work-dir",
                str(work_dir),
            ],
        ):
            code = st.main()

        assert code == 0
        guidance_artifact = work_dir / "topic_guidance.json"
        assert guidance_artifact.exists()
