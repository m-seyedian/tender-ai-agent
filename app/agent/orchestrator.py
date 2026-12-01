import json
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Any, Literal

from anthropic import Anthropic

from app.agent.guardrails import TenderGuardrails
from app.agent.tool_executors import TenderToolExecutor
from app.agent.tools import AGENT_TOOLS_SCHEMA

logger = logging.getLogger("app.agent.orchestrator")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


PRODUCTION_SYSTEM_PROMPT = """Tu es un expert senior en réponse aux appels d'offres publics français (BOAMP / DCE).
Ton rôle est d'analyser l'éligibilité d'une entreprise face à un marché public en t'appuyant UNIQUEMENT sur les outils fournis.
Règles strictes :
1. Vérifie d'abord la date limite (`check_deadline`) et les détails du marché (`get_tender_details`).
2. Extrais les exigences clés via `extract_requirements` ou analyse le texte brut via `analyze_tender_document`.
3. Calcule le score de qualification via `score_qualification` avant toute recommandation Go / No-Go.
4. Cite toujours tes sources (fichier source et page) et n'invente jamais de donnée absente des outils.
5. Réponds de manière structurée : Synthèse, Exigences & Critères d'élimination, Risques, Score, Recommandation finale."""


PRICE_INPUT_PER_M = 3.00
PRICE_CACHE_WRITE_PER_M = 3.75
PRICE_CACHE_READ_PER_M = 0.30
PRICE_OUTPUT_PER_M = 15.00


@dataclass
class ToolCallLog:
    iteration: int
    tool_name: str
    tool_input: dict[str, Any]
    status: Literal["success", "error", "timeout"]
    duration_ms: float
    output_summary: str
    error_message: str | None = None


@dataclass
class AgentRunResult:
    final_answer: str
    status: Literal["completed", "max_iterations_reached", "blocked"]
    iterations_used: int
    trace_id: str = ""
    total_duration_ms: float = 0.0
    tool_logs: list[ToolCallLog] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    estimated_cost_usd: float = 0.0
    guardrail_reason: str | None = None

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "status": self.status,
            "iterations_used": self.iterations_used,
            "total_duration_ms": self.total_duration_ms,
            "tokens": {
                "input": self.total_input_tokens,
                "output": self.total_output_tokens,
                "cache_creation": self.cache_creation_tokens,
                "cache_read": self.cache_read_tokens,
            },
            "estimated_cost_usd": self.estimated_cost_usd,
            "steps": [
                {
                    "iteration": log.iteration,
                    "tool_name": log.tool_name,
                    "status": log.status,
                    "duration_ms": log.duration_ms,
                    "tool_input": log.tool_input,
                    "error_message": log.error_message,
                }
                for log in self.tool_logs
            ],
        }


def compute_run_cost_usd(
    input_tokens: int,
    output_tokens: int,
    cache_creation_tokens: int = 0,
    cache_read_tokens: int = 0,
) -> float:
    cost = (
        (input_tokens / 1_000_000) * PRICE_INPUT_PER_M
        + (cache_creation_tokens / 1_000_000) * PRICE_CACHE_WRITE_PER_M
        + (cache_read_tokens / 1_000_000) * PRICE_CACHE_READ_PER_M
        + (output_tokens / 1_000_000) * PRICE_OUTPUT_PER_M
    )
    return round(cost, 6)


class TenderAgentOrchestrator:
    """Production orchestrator with guardrails, distributed tracing, prompt caching, and cost tracking."""

    def __init__(
        self,
        executor: TenderToolExecutor | None = None,
        client: Any | None = None,
        model: str = "claude-sonnet-4-20250514",
        max_iterations: int = 6,
        tool_timeout_seconds: float = 15.0,
        enable_prompt_caching: bool = True,
        guardrails: TenderGuardrails | None = None,
    ):
        self.executor = executor or TenderToolExecutor()
        self.client = client or Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.model = model
        self.max_iterations = max_iterations
        self.tool_timeout_seconds = tool_timeout_seconds
        self.enable_prompt_caching = enable_prompt_caching
        self.guardrails = guardrails or TenderGuardrails()

    def _build_cached_system_and_tools(self) -> tuple[Any, list[dict[str, Any]]]:
        if not self.enable_prompt_caching:
            return PRODUCTION_SYSTEM_PROMPT, AGENT_TOOLS_SCHEMA

        system_blocks = [
            {
                "type": "text",
                "text": PRODUCTION_SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ]
        cached_tools = [dict(t) for t in AGENT_TOOLS_SCHEMA]
        if cached_tools:
            cached_tools[-1] = {**cached_tools[-1], "cache_control": {"type": "ephemeral"}}
        return system_blocks, cached_tools

    def _execute_tool_with_timeout(self, tool_name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.executor.dispatch, tool_name, tool_input)
            return future.result(timeout=self.tool_timeout_seconds)

    def run(self, user_goal: str) -> AgentRunResult:
        run_start = time.perf_counter()
        trace_id = f"trc-{uuid.uuid4().hex[:8]}"

        check = self.guardrails.validate_user_goal(user_goal)
        if not check.allowed:
            total_ms = round((time.perf_counter() - run_start) * 1000, 2)
            logger.warning("[%s] [Guardrail BLOCKED] duration_ms=%.2f reason=%s", trace_id, total_ms, check.reason)
            return AgentRunResult(
                final_answer=check.reason,
                status="blocked",
                iterations_used=0,
                trace_id=trace_id,
                total_duration_ms=total_ms,
                guardrail_reason=check.reason,
            )

        logger.info("[%s] [Agent Start] model=%s caching=%s", trace_id, self.model, self.enable_prompt_caching)
        messages: list[dict[str, Any]] = [{"role": "user", "content": check.sanitized_text}]
        tool_logs: list[ToolCallLog] = []
        total_in = 0
        total_out = 0
        cache_write = 0
        cache_read = 0
        system_payload, tools_payload = self._build_cached_system_and_tools()

        for iteration in range(1, self.max_iterations + 1):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1536,
                system=system_payload,
                tools=tools_payload,
                messages=messages,
            )
            usage = getattr(response, "usage", None)
            if usage:
                total_in += getattr(usage, "input_tokens", 0) or 0
                total_out += getattr(usage, "output_tokens", 0) or 0
                cache_write += getattr(usage, "cache_creation_input_tokens", 0) or 0
                cache_read += getattr(usage, "cache_read_input_tokens", 0) or 0

            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                final_text = "\n".join(
                    block.text for block in response.content if getattr(block, "type", None) == "text"
                ).strip()
                cost = compute_run_cost_usd(total_in, total_out, cache_write, cache_read)
                total_ms = round((time.perf_counter() - run_start) * 1000, 2)
                logger.info(
                    "[%s] [Agent Completed] iterations=%d duration_ms=%.2f in=%d out=%d cache_read=%d cost_usd=%.6f",
                    trace_id, iteration, total_ms, total_in, total_out, cache_read, cost,
                )
                return AgentRunResult(
                    final_answer=final_text,
                    status="completed",
                    iterations_used=iteration,
                    trace_id=trace_id,
                    total_duration_ms=total_ms,
                    tool_logs=tool_logs,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
                    cache_creation_tokens=cache_write,
                    cache_read_tokens=cache_read,
                    estimated_cost_usd=cost,
                )

            tool_results_blocks: list[dict[str, Any]] = []
            for block in response.content:
                if getattr(block, "type", None) != "tool_use":
                    continue

                start = time.perf_counter()
                try:
                    output = self._execute_tool_with_timeout(block.name, block.input)
                    duration_ms = round((time.perf_counter() - start) * 1000, 2)
                    serialized = json.dumps(output, ensure_ascii=False)
                    tool_logs.append(
                        ToolCallLog(
                            iteration=iteration,
                            tool_name=block.name,
                            tool_input=block.input,
                            status="success",
                            duration_ms=duration_ms,
                            output_summary=serialized[:240],
                        )
                    )
                    logger.info(
                        "[%s] [Tool OK] iter=%d tool=%s duration_ms=%.2f input=%s",
                        trace_id, iteration, block.name, duration_ms, json.dumps(block.input, ensure_ascii=False),
                    )
                    tool_results_blocks.append(
                        {"type": "tool_result", "tool_use_id": block.id, "content": serialized}
                    )
                except FuturesTimeoutError:
                    duration_ms = round((time.perf_counter() - start) * 1000, 2)
                    err_msg = f"Tool '{block.name}' timed out after {self.tool_timeout_seconds}s."
                    tool_logs.append(
                        ToolCallLog(
                            iteration=iteration,
                            tool_name=block.name,
                            tool_input=block.input,
                            status="timeout",
                            duration_ms=duration_ms,
                            output_summary="",
                            error_message=err_msg,
                        )
                    )
                    logger.error("[%s] [Tool TIMEOUT] iter=%d tool=%s err=%s", trace_id, iteration, block.name, err_msg)
                    tool_results_blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps({"error": err_msg}),
                            "is_error": True,
                        }
                    )
                except Exception as exc:
                    duration_ms = round((time.perf_counter() - start) * 1000, 2)
                    err_msg = f"{type(exc).__name__}: {exc}"
                    tool_logs.append(
                        ToolCallLog(
                            iteration=iteration,
                            tool_name=block.name,
                            tool_input=block.input,
                            status="error",
                            duration_ms=duration_ms,
                            output_summary="",
                            error_message=err_msg,
                        )
                    )
                    logger.error(
                        "[%s] [Tool ERROR] iter=%d tool=%s duration_ms=%.2f err=%s",
                        trace_id, iteration, block.name, duration_ms, err_msg,
                    )
                    tool_results_blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps({"error": err_msg}),
                            "is_error": True,
                        }
                    )

            messages.append({"role": "user", "content": tool_results_blocks})

        cost = compute_run_cost_usd(total_in, total_out, cache_write, cache_read)
        total_ms = round((time.perf_counter() - run_start) * 1000, 2)
        logger.warning("[%s] [Max Iterations] duration_ms=%.2f cost_usd=%.6f", trace_id, total_ms, cost)
        return AgentRunResult(
            final_answer="Limite maximale d'itérations atteinte avant la conclusion finale.",
            status="max_iterations_reached",
            iterations_used=self.max_iterations,
            trace_id=trace_id,
            total_duration_ms=total_ms,
            tool_logs=tool_logs,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            cache_creation_tokens=cache_write,
            cache_read_tokens=cache_read,
            estimated_cost_usd=cost,
        )
