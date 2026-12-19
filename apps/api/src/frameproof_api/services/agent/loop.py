from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from frameproof_api.config import Settings, get_settings
from frameproof_api.models.media import VideoSegment
from frameproof_api.schemas.analysis import (
    MODE_REQUIRED_SECTIONS,
    AgentPlan,
    AnalysisMode,
    AnalysisResultPayload,
    CriticFeedback,
    VerificationReport,
)
from frameproof_api.services.agent.citations import evidence_context
from frameproof_api.services.agent.diagnostics import round_diagnostics
from frameproof_api.services.agent.llm import LlmClient, format_segments_for_prompt
from frameproof_api.services.agent.verifier import EvidenceVerifier

logger = logging.getLogger(__name__)

StageCallback = Callable[[str, dict[str, object] | None], Awaitable[None]]
RefineCallback = Callable[
    [Sequence[VideoSegment], Sequence[int], Sequence[str]],
    Awaitable[list[VideoSegment]],
]


@dataclass(frozen=True, slots=True)
class AgentLoopOutcome:
    plan: AgentPlan
    result: AnalysisResultPayload
    critique: CriticFeedback
    verification: VerificationReport
    rounds_executed: int
    model: str
    estimated_tokens: int
    json_retries: int
    stage_duration_ms: dict[str, int]
    round_details: list[dict[str, Any]]
    planner_source: str


def _missing_mode_sections(mode: AnalysisMode, result: AnalysisResultPayload) -> list[str]:
    required = MODE_REQUIRED_SECTIONS.get(mode, ())
    missing: list[str] = []
    for key in required:
        val = result.sections.get(key)
        if not val or not any(str(v).strip() for v in val):
            missing.append(key)
    return missing


def _merge_hard_verification_into_critique(
    mode: AnalysisMode,
    llm_critique: CriticFeedback,
    verification: VerificationReport,
    result: AnalysisResultPayload,
) -> CriticFeedback:
    """Enforce deterministic EvidenceVerifier & mode-section bounds as non-negotiable gates."""
    missing_req = list(llm_critique.missing_requirements)
    unsupported = list(llm_critique.unsupported_claims)
    req_ts = list(llm_critique.required_timestamps)

    missing_sections = _missing_mode_sections(mode, result)
    for sec in missing_sections:
        note = f"缺少 {mode} 模式必需章节: {sec}"
        if note not in missing_req:
            missing_req.append(note)

    for idx in verification.invalid_evidence_indexes:
        if 0 <= idx < len(result.evidence):
            ev = result.evidence[idx]
            unsupported.append(f"引文 #{idx} 未在对应视频片段原文中找到: {ev.quote[:60]}")
            if ev.timestamp_ms not in req_ts:
                req_ts.append(ev.timestamp_ms)

    for assessment in verification.assessments:
        if assessment.status in ("CONTRADICTED", "UNVERIFIED", "MISSING"):
            unsupported.append(
                f"结论 #{assessment.claim_index} ({assessment.status}): {assessment.reason}"
            )

    passed = llm_critique.passed and verification.passed and not missing_sections
    feedback = llm_critique.feedback
    if not passed and not feedback:
        feedback = "部分结论或引文未通过确定性证据核验，请仅引用视频原文并补全缺失章节。"

    return CriticFeedback(
        passed=passed,
        feedback=feedback[:1000],
        missing_requirements=missing_req,
        unsupported_claims=unsupported,
        required_timestamps=req_ts,
        task_reviews=llm_critique.task_reviews,
    )


class AgentLoopRunner:
    """Bounded 2-round Planner -> Executor -> Critic loop with targeted Round-2 re-retrieval."""

    def __init__(
        self,
        llm_client: LlmClient,
        verifier: EvidenceVerifier | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.verifier = verifier or EvidenceVerifier()
        self.settings = settings or get_settings()

    async def run(
        self,
        *,
        goal: str,
        mode: AnalysisMode,
        initial_segments: Sequence[VideoSegment],
        all_segments: Sequence[VideoSegment],
        navigation: str | None = None,
        existing_plan: AgentPlan | None = None,
        existing_draft: AnalysisResultPayload | None = None,
        on_stage: StageCallback | None = None,
        on_refine: RefineCallback | None = None,
    ) -> AgentLoopOutcome:
        loop_started = time.perf_counter()
        max_rounds = max(1, self.settings.agent_max_rounds)
        max_duration = float(self.settings.agent_max_duration_seconds)
        max_tokens = self.settings.agent_max_estimated_tokens

        stage_durations: dict[str, int] = {}
        total_tokens = 0
        total_json_retries = 0
        model_name = self.settings.llm_model

        active_segments = list(initial_segments)
        context_text = format_segments_for_prompt(active_segments)

        # 1. Planner (reuse existing / user-revised plan if provided)
        planner_source = "reused" if existing_plan else "model"
        if existing_plan is not None:
            plan = existing_plan
        else:
            t_plan = time.perf_counter()
            try:
                plan, plan_tokens = await self.llm_client.plan_analysis(
                    goal=goal,
                    mode=mode,
                    context_text=navigation or context_text,
                )
                total_tokens += plan_tokens
            except Exception as exc:
                logger.warning("Planner failed, falling back to single-task plan: %s", exc)
                planner_source = "fallback"
                plan = AgentPlan(tasks=[goal], rationale="回退为直接执行用户目标")
            stage_durations["PLANNER"] = int((time.perf_counter() - t_plan) * 1000)

        if on_stage:
            await on_stage("PLAN_COMPLETED", {"plan": plan.model_dump(mode="json")})

        # 2. Bounded Executor -> Critic loop (up to max_rounds=2)
        previous_critique: CriticFeedback | None = None
        last_result: AnalysisResultPayload | None = None
        last_critique: CriticFeedback | None = None
        last_verification: VerificationReport | None = None
        rounds_executed = 0
        round_details = []
        refreshed = False
        repair = getattr(self.llm_client, "repair_citations", None)
        repair_indexes: list[int] = []

        for round_idx in range(1, max_rounds + 1):
            round_started = time.perf_counter()
            if round_idx > 1 and round_started - loop_started >= max_duration:
                round_details[-1]["retry_outcome"] = "budget_exhausted"
                break
            verification = None

            # Executor (resume from existing_draft on round 1 if checkpointed)
            if round_idx == 1 and existing_draft is not None:
                result = existing_draft
            else:
                if on_stage:
                    await on_stage("EXECUTOR_STARTED", None)
                catalog = evidence_context(active_segments)
                if repair_indexes and last_result is not None:
                    try:
                        remaining = max_duration - (time.perf_counter() - loop_started)
                        async with asyncio.timeout(remaining):
                            llm_res = await repair(last_result, repair_indexes, catalog)
                    except Exception as exc:
                        logger.warning("Citation repair failed (%s)", type(exc).__name__)
                        round_details[-1]["retry_outcome"] = "repair_failed"
                        break
                else:
                    llm_res = await self.llm_client.generate_analysis(
                        goal=goal,
                        mode=mode,
                        context_text=catalog,
                        plan=plan,
                        previous_critique=previous_critique,
                    )
                result = llm_res.payload
                model_name = llm_res.model
                total_tokens += llm_res.estimated_tokens
                total_json_retries += llm_res.json_retries
                stage = "CITATION_REPAIR" if repair_indexes else "EXECUTOR"
                stage_durations[stage] = stage_durations.get(stage, 0) + llm_res.duration_ms
                if repair_indexes:
                    verification = self.verifier.verify(result, all_segments)
                    if verification.invalid_evidence_indexes or not all(
                        verification.assessments[i].status == "DIRECT" for i in repair_indexes
                    ):
                        round_details[-1]["retry_outcome"] = "repair_rejected"
                        break
                if on_stage:
                    await on_stage(
                        "EXECUTOR_COMPLETED",
                        {"draft": result.model_dump(mode="json")},
                    )

            rounds_executed = round_idx
            # Critic + Deterministic Hard Evidence Verification
            if on_stage:
                await on_stage("CRITIC_STARTED", None)
            t_critic = time.perf_counter()
            if verification is None:
                verification = self.verifier.verify(result, all_segments)
            critic_available = True
            try:
                llm_critique, c_tokens = await self.llm_client.critique_analysis(
                    goal=goal,
                    mode=mode,
                    context_text=context_text,
                    plan=plan,
                    result=result,
                )
                total_tokens += c_tokens
            except Exception as exc:
                logger.warning("LLM Critic failed, relying on deterministic verifier: %s", exc)
                critic_available = False
                llm_critique = CriticFeedback(passed=verification.passed, feedback="")

            critique = _merge_hard_verification_into_critique(
                mode,
                llm_critique,
                verification,
                result,
            )
            stage_durations["CRITIC"] = stage_durations.get("CRITIC", 0) + int(
                (time.perf_counter() - t_critic) * 1000
            )

            last_result = result
            last_critique = critique
            last_verification = verification
            round_details.append(
                round_diagnostics(
                    active_segments,
                    verification,
                    critique,
                    refreshed=refreshed,
                    resumed=round_idx == 1 and existing_draft is not None,
                    critic_available=critic_available,
                )
            )
            round_details[-1]["execution"] = "citation_repair" if repair_indexes else "report"
            refreshed = False

            if critique.passed:
                if on_stage:
                    await on_stage(
                        "CRITIC_PASSED",
                        {"critique": critique.model_dump(mode="json")},
                    )
                break

            # Stop early if round limit, wall-clock budget, or token budget reached
            elapsed = time.perf_counter() - loop_started
            if round_idx >= max_rounds or elapsed >= max_duration or total_tokens >= max_tokens:
                round_details[-1]["retry_outcome"] = "budget_exhausted"
                break

            # For isolated grounding failures only replace the problematic bindings.
            # Never try to cure contradictions or missing content by swapping citations.
            repair_indexes = []
            if (
                repair and not critique.missing_requirements
                and not verification.contradicted_claims
            ):
                repair_indexes = [
                    a.claim_index for a in verification.assessments
                    if a.status in ("UNVERIFIED", "MISSING")
                ]
            if not repair_indexes:
                if verification.passed and not (
                    critique.missing_requirements or critique.unsupported_claims
                    or critique.required_timestamps
                ):
                    round_details[-1]["retry_outcome"] = "no_actionable_feedback"
                    break
                # Avoid starting another complete draft and audit when even the last
                # round's duration would exceed the remaining time budget.
                if time.perf_counter() - round_started > max_duration - elapsed:
                    round_details[-1]["retry_outcome"] = "insufficient_time"
                    break
            round_details[-1]["retry_outcome"] = "repair" if repair_indexes else "regenerate"

            if on_stage:
                await on_stage(
                    "CRITIC_RETRY_REQUIRED",
                    {"critique": critique.model_dump(mode="json")},
                )

            # Targeted Round-2 Re-Retrieval around required_timestamps & missing requirements
            if on_refine and (critique.required_timestamps or critique.missing_requirements):
                t_refresh = time.perf_counter()
                active_segments = await on_refine(
                    active_segments,
                    critique.required_timestamps,
                    critique.missing_requirements,
                )
                context_text = format_segments_for_prompt(active_segments)
                refreshed = True
                stage_durations["REFRESH"] = stage_durations.get("REFRESH", 0) + int(
                    (time.perf_counter() - t_refresh) * 1000
                )
                if on_stage:
                    await on_stage("EVIDENCE_REFRESHED", None)

            previous_critique = critique

        assert last_result is not None
        assert last_critique is not None
        assert last_verification is not None

        return AgentLoopOutcome(
            plan=plan,
            result=last_result,
            critique=last_critique,
            verification=last_verification,
            rounds_executed=rounds_executed,
            model=model_name,
            estimated_tokens=total_tokens,
            json_retries=total_json_retries,
            stage_duration_ms=stage_durations,
            round_details=round_details,
            planner_source=planner_source,
        )
