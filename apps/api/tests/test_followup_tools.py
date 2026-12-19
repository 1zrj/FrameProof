from __future__ import annotations

import json
import uuid

import httpx
import pytest
from openai import AsyncOpenAI

from frameproof_api.config import Settings
from frameproof_api.db import get_session_factory
from frameproof_api.models.auth import User
from frameproof_api.models.media import MediaFile, VideoSegment
from frameproof_api.services.agent.llm import OpenAICompatibleLlmClient
from frameproof_api.services.followup import FollowUpService
from frameproof_api.services.retrieval import HybridRetrievalService


class Offline:
    async def embed(self, text):
        return None


async def seed(db):
    user = User(username=uuid.uuid4().hex[:12], password_hash="unused")
    db.add(user)
    await db.flush()
    media = MediaFile(user_id=user.id, storage_key=str(uuid.uuid4()), filename="talk.mp4")
    db.add(media)
    await db.flush()
    db.add_all(
        [
            VideoSegment(
                media_id=media.id,
                start_ms=0,
                end_ms=60000,
                transcript="介绍 Alpha Beta Gamma，提到了 slide",
                ocr_texts=["Alpha 75%"],
            ),
            VideoSegment(
                media_id=media.id,
                start_ms=60000,
                end_ms=120000,
                transcript="Beta 降低延迟，准确率为 80%",
                ocr_texts=["slide Beta 80%"],
                evidence_frames=[f"evidence-frames/{media.id}/frame_000065000_00001.jpg"],
            ),
            VideoSegment(
                media_id=media.id, start_ms=360000, end_ms=420000, transcript="Gamma 结尾"
            ),
        ]
    )
    await db.commit()
    return media


def toolbox(db, media, **kwargs):
    from frameproof_api.services.agent.followup_tools import FollowUpTools

    retrieval = HybridRetrievalService(
        db, embedder=Offline(), settings=Settings(retrieval_use_llm=False)
    )
    return FollowUpTools(db, media.id, retrieval, **kwargs)


async def test_scoped_detail_chapter_and_comparison():
    async with get_session_factory()() as db:
        media = await seed(db)
        tools = toolbox(
            db, media, chapters=[{"start_ms": 0, "end_ms": 120000, "title": "两个方案"}]
        )
        chapter = await tools.invoke("getChapterSummary", '{"timestamp_ms":65000}')
        assert chapter["title"] == "两个方案" and chapter["navigation_only"]
        assert "Beta" in str(chapter) and "Gamma 结尾" not in str(chapter)
        assert not tools.citations
        detail = await tools.invoke("getSegmentDetail", '{"timestamp_ms":65000}')
        assert detail["start_ms"] == 60000 and "Beta 降低延迟" in detail["text"]
        assert "evidence-frames" not in str(detail)
        result = await tools.invoke("compareSegments", '{"first_ms":800,"second_ms":65000}')
        assert result["first"]["start_ms"] == 0
        assert "80%" in result["second"]["text"]
        assert set(tools.citations) == {0, 60000}
        assert "error" in await tools.invoke("getSegmentDetail", '{"timestamp_ms":120000}')


async def test_ocr_search_inspection_and_claim_distinguish_exact_from_related():
    async with get_session_factory()() as db:
        media = await seed(db)
        tools = toolbox(db, media)
        visual = await tools.invoke("searchVisualEvidence", '{"query":"slide"}')
        assert [h["start_ms"] for h in visual["hits"]] == [60000]
        assert visual["hits"][0]["source"] == "OCR"
        frame = await tools.invoke("inspectFrame", '{"timestamp_ms":66000}')
        assert frame["frame_ms"] == 65000 and frame["segment_ocr"] == ["slide Beta 80%"]
        assert "evidence-frames" not in str(frame) and "description" not in frame
        exact = await tools.invoke("verifyClaim", '{"claim":"准确率为 80%"}')
        assert exact["status"] == "verbatim" and exact["hits"][0]["start_ms"] == 60000
        different = await tools.invoke("verifyClaim", '{"claim":"准确率为 98%"}')
        assert different["status"] == "insufficient" and different["hits"]
        assert "error" in await tools.invoke("inspectFrame", '{"timestamp_ms":365000}')


@pytest.mark.parametrize(
    "name,args",
    [
        ("deleteMedia", "{}"),
        ("searchEvidence", "null"),
        ("getSegmentDetail", '{"timestamp_ms":-1}'),
        ("inspectFrame", '{"timestamp_ms":true}'),
        ("verifyClaim", "{"),
        ("searchEvidence", '{"query":"  "}'),
        ("searchEvidence", '{"query":"Beta","media_id":"other"}'),
    ],
)
async def test_invalid_tools_cannot_select_media_or_create_citations(name, args):
    async with get_session_factory()() as db:
        tools = toolbox(db, await seed(db))
        assert "error" in await tools.invoke(name, args)
        assert not tools.citations


def calls(*pairs):
    return {
        "content": None,
        "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": args}}
            for i, (name, args) in enumerate(pairs)
        ],
    }


async def ask(db, media, question, answers, requests, **opts):
    async def respond(request):
        requests.append(json.loads(request.content))
        answer = answers.pop(0)
        msg = {"content": answer} if isinstance(answer, str) else answer
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", **msg},
                        "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop",
                    }
                ]
            },
        )

    settings = Settings(retrieval_use_llm=False, **opts)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as transport:
        model = OpenAICompatibleLlmClient(
            settings, client=AsyncOpenAI(api_key="unused", http_client=transport)
        )
        return await FollowUpService(
            db, llm_client=model, embedder=Offline(), settings=settings
        ).ask(
            user_id=media.user_id, media_id=media.id, goal="总结", mode="GENERAL", question=question
        )


async def test_resolve_then_retrieve_and_keep_only_current_valid_citations():
    requests = []
    async with get_session_factory()() as db:
        media = await seed(db)
        await ask(
            db,
            media,
            "哪三种？",
            [calls(("getSegmentDetail", '{"timestamp_ms":0}')), "Alpha、Beta、Gamma [00:00]"],
            requests,
        )
        assert {t["function"]["name"] for t in requests[0]["tools"]} == {
            "searchEvidence",
            "getSegmentDetail",
            "getChapterSummary",
            "inspectFrame",
            "searchVisualEvidence",
            "compareSegments",
            "verifyClaim",
        }
        requests.clear()
        turn = await ask(
            db,
            media,
            "第二个有什么优势？",
            [
                '{"question":"Beta 有什么优势？"}',
                calls(("verifyClaim", '{"claim":"Beta 降低延迟"}')),
                "<think>private</think>Beta 降低延迟 [01:00] [01:00] [99:59]",
            ],
            requests,
        )
        assert "Alpha、Beta、Gamma" in str(requests[0]["messages"])
        prompt = requests[1]["messages"][-1]["content"]
        assert "Beta 有什么优势" in prompt and "Beta 降低延迟" in prompt
        assert turn.question == "第二个有什么优势？"
        assert "99:59" not in turn.answer and "private" not in turn.answer
        assert [c["start_ms"] for c in turn.citations_json] == [60000]
        history = await FollowUpService(db).list_history(
            user_id=media.user_id, media_id=media.id, goal="总结", mode="GENERAL"
        )
        assert len(history) == 2 and history[-1].citations_json == turn.citations_json
        trace = history[-1].trace_json
        assert [c["name"] for c in trace["calls"]] == ["searchEvidence", "verifyClaim"]
        assert trace["calls"][-1]["timestamps"] == [60000]
        assert trace["vision_calls"] == 0 and trace["elapsed_ms"] >= 0
        assert "Beta" not in json.dumps(trace)


async def test_tool_budget_matches_every_sent_call_and_synthesizes_final_answer():
    requests = []
    async with get_session_factory()() as db:
        media = await seed(db)
        turn = await ask(
            db,
            media,
            "对比两段",
            [
                calls(
                    ("compareSegments", '{"first_ms":0,"second_ms":60000}'),
                    ("badTool", "{}"),
                    ("getChapterSummary", "{"),
                    *[("searchVisualEvidence", '{"query":"slide"}')] * 6,
                ),
                "Alpha [00:00] 和 Beta [01:00]",
            ],
            requests,
        )
        assert len(requests) == 2 and "tools" not in requests[-1]
        messages = requests[-1]["messages"]
        sent = next(m["tool_calls"] for m in messages if m["role"] == "assistant")
        replies = [m for m in messages if m["role"] == "tool"]
        assert len(sent) == len(replies) == 6
        assert [c["id"] for c in sent] == [m["tool_call_id"] for m in replies]
        assert "error" in replies[1]["content"] and "error" in replies[2]["content"]
        assert len(turn.citations_json) == 2
        assert [c["status"] for c in turn.trace_json["calls"]] == [
            "ok",
            "error",
            "error",
            "ok",
            "cached",
            "cached",
        ]


async def test_no_evidence_does_not_publish_invented_timestamps():
    async with get_session_factory()() as db:
        media = await seed(db)
        turn = await ask(db, media, "xylophone", ["完全确定 [09:59]", "完全确定 [09:59]"], [])
        assert not turn.citations_json and "完全确定" not in turn.answer


async def test_only_requested_saved_frame_is_sent_with_opt_in(tmp_path):
    from PIL import Image

    async with get_session_factory()() as db:
        media = await seed(db)
        folder = tmp_path / "evidence-frames" / str(media.id)
        folder.mkdir(parents=True)
        Image.new("RGB", (80, 50), "blue").save(folder / "frame_000065000_00001.jpg")
        requests = []
        turn = await ask(
            db,
            media,
            "画面是啥颜色？",
            [
                calls(
                    ("inspectFrame", '{"timestamp_ms":66000}'),
                    ("inspectFrame", '{"timestamp_ms":65000}'),
                ),
                "蓝色背景",
                "画面背景为蓝色 [01:05]",
            ],
            requests,
            followup_vision_model="vision-test",
            storage_dir=str(tmp_path),
        )
        assert len(requests) == 3 and requests[1]["model"] == "vision-test"
        assert "data:image/jpeg;base64," in str(requests[1])
        assert "base64" not in str(requests[2]) and "evidence-frames" not in str(requests[2])
        assert turn.citations_json[0]["source"] == "FRAME"
        assert turn.citations_json[0]["start_ms"] == 65000
        assert turn.trace_json["vision_calls"] == 1


async def test_failed_resolution_still_searches_and_specific_ocr_supersedes_initial_hit():
    async with get_session_factory()() as db:
        media = await seed(db)
        await ask(
            db,
            media,
            "有哪些方案？",
            [calls(("getSegmentDetail", '{"timestamp_ms":0}')), "Alpha、Beta、Gamma [00:00]"],
            [],
        )
        requests = []
        turn = await ask(
            db,
            media,
            "Beta",
            [
                "invalid JSON",
                calls(("searchVisualEvidence", '{"query":"slide"}')),
                "画面显示 80% [01:00]",
            ],
            requests,
        )
        assert "Beta 降低延迟" in requests[1]["messages"][-1]["content"]
        assert turn.citations_json[0]["source"] == "OCR"
        assert turn.citations_json[0]["snippet"] == "slide Beta 80%"


async def test_segment_pages_do_not_truncate_last_ocr_and_foreign_frames_are_ignored():
    from sqlalchemy import select

    async with get_session_factory()() as db:
        media = await seed(db)
        other = await seed(db)
        s = await db.scalar(
            select(VideoSegment).where(
                VideoSegment.media_id == media.id, VideoSegment.start_ms == 60000
            )
        )
        s.transcript = "原文" * 1800
        s.evidence_frames = [f"evidence-frames/{other.id}/frame_000065000_00001.jpg"]
        await db.commit()

        async def forbidden(_key):
            pytest.fail("a frame from another video was opened")

        tools = toolbox(db, media, read_frame=forbidden)
        first = await tools.invoke("getSegmentDetail", '{"timestamp_ms":61000}')
        second = await tools.invoke(
            "getSegmentDetail", json.dumps({"timestamp_ms": 61000, "offset": first["next_offset"]})
        )
        assert second["next_offset"] is None
        assert first["text"] + second["text"] == "ASR: " + s.transcript + "\nOCR: slide Beta 80%"
        result = await tools.invoke("inspectFrame", '{"timestamp_ms":66000}')
        assert result["frame_ms"] is None


async def test_missing_frame_falls_back_to_segment_ocr_without_vision_request(tmp_path):
    async with get_session_factory()() as db:
        media = await seed(db)
        requests = []
        turn = await ask(
            db,
            media,
            "幻灯片上写了什么？",
            [calls(("inspectFrame", '{"timestamp_ms":65000}')), "Beta 80% [01:00]"],
            requests,
            followup_vision_model="vision-test",
            storage_dir=str(tmp_path),
        )
        assert len(requests) == 2 and turn.citations_json[0]["source"] == "OCR"
        assert turn.trace_json["vision_calls"] == 0


async def test_claim_fallback_reuses_search_without_inventing_a_second_tool_call():
    async with get_session_factory()() as db:
        tools = toolbox(db, await seed(db))
        await tools.invoke("searchEvidence", '{"query":"Beta 98%"}')
        count = tools.retrieval.trace["query_count"]
        await tools.invoke("verifyClaim", '{"claim":"Beta 98%"}')
        assert tools.retrieval.trace["query_count"] == count
        assert [c["name"] for c in tools.calls] == ["searchEvidence", "verifyClaim"]
