import json
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Literal

from google import genai
from google.genai import types

from app.agent.guardrails import TenderGuardrails
from app.agent.tool_executors import TenderToolExecutor
from app.agent.tools import AGENT_TOOLS_SCHEMA
from app.core.config import settings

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


PRICE_INPUT_PER_M = 0.15
PRICE_CACHE_WRITE_PER_M = 0.0
PRICE_CACHE_READ_PER_M = 0.0375
PRICE_OUTPUT_PER_M = 0.60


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


def _clean_schema_for_gemini(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip JSON schema keywords unsupported by Gemini FunctionDeclaration parameters."""
    allowed_keys = {"type", "description", "properties", "required", "items", "enum"}
    cleaned: dict[str, Any] = {}
    for k, v in schema.items():
        if k not in allowed_keys:
            continue
        if k == "properties" and isinstance(v, dict):
            cleaned[k] = {prop_k: _clean_schema_for_gemini(prop_v) for prop_k, prop_v in v.items()}
        elif k == "items" and isinstance(v, dict):
            cleaned[k] = _clean_schema_for_gemini(v)
        else:
            cleaned[k] = v
    return cleaned


class GeminiAgentClientAdapter:
    """Adapter wrapping google-genai so TenderAgentOrchestrator executes tool loops via Gemini."""

    def __init__(self, api_key: str):
        self._genai_client = genai.Client(api_key=api_key)
        self.messages = self

    def _build_gemini_tools(self, tools_payload: list[dict[str, Any]]) -> list[types.Tool]:
        declarations = [
            types.FunctionDeclaration(
                name=tool["name"],
                description=tool.get("description", ""),
                parameters=_clean_schema_for_gemini(tool.get("input_schema", {"type": "object", "properties": {}})),
            )
            for tool in tools_payload
        ]
        return [types.Tool(function_declarations=declarations)]

    def _convert_messages(self, messages: list[dict[str, Any]]) -> list[types.Content]:
        contents: list[types.Content] = []
        id_to_name: dict[str, str] = {}

        for msg in messages:
            role = msg["role"]
            raw_content = msg["content"]

            if isinstance(raw_content, str):
                gemini_role = "user" if role == "user" else "model"
                contents.append(types.Content(role=gemini_role, parts=[types.Part.from_text(text=raw_content)]))
                continue

            if role == "assistant":
                raw_parts = getattr(raw_content, "_gemini_parts", None)
                if raw_parts is not None:
                    for block in raw_content:
                        if getattr(block, "type", None) == "tool_use":
                            id_to_name[block.id] = block.name
                    contents.append(types.Content(role="model", parts=raw_parts))
                else:
                    parts: list[types.Part] = []
                    for block in raw_content:
                        b_type = getattr(block, "type", None)
                        if b_type == "text" and getattr(block, "text", ""):
                            parts.append(types.Part.from_text(text=block.text))
                        elif b_type == "tool_use":
                            id_to_name[block.id] = block.name
                            parts.append(types.Part.from_function_call(name=block.name, args=block.input))
                    if parts:
                        contents.append(types.Content(role="model", parts=parts))
            elif role == "user" and isinstance(raw_content, list):
                parts = []
                for item in raw_content:
                    if item.get("type") == "tool_result":
                        tool_name = id_to_name.get(item["tool_use_id"], "unknown_tool")
                        try:
                            parsed_resp = json.loads(item["content"])
                        except Exception:
                            parsed_resp = {"result": item["content"]}
                        parts.append(types.Part.from_function_response(name=tool_name, response=parsed_resp))
                if parts:
                    contents.append(types.Content(role="user", parts=parts))

        return contents

    def create(
        self,
        model: str,
        max_tokens: int,
        system: Any,
        tools: list[dict[str, Any]],
        messages: list[dict[str, Any]],
    ) -> Any:
        system_text = (
            system
            if isinstance(system, str)
            else "\n".join(blk.get("text", "") for blk in system if isinstance(blk, dict))
        )
        gemini_contents = self._convert_messages(messages)
        gemini_tools = self._build_gemini_tools(tools)

        response = None
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                response = self._genai_client.models.generate_content(
                    model=model,
                    contents=gemini_contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_text,
                        tools=gemini_tools,
                        temperature=0.1,
                        max_output_tokens=max_tokens,
                    ),
                )
                break
            except Exception as exc:
                last_exc = exc
                err_str = str(exc)
                if ("503" in err_str or "429" in err_str or "UNAVAILABLE" in err_str) and attempt < 2:
                    logger.warning("Gemini temporary overload (attempt %d/3), retrying in %ds...", attempt + 1, (attempt + 1) * 2)
                    time.sleep((attempt + 1) * 2)
                    continue
                raise
        if response is None and last_exc is not None:
            raise last_exc

        content_blocks: list[Any] = []
        raw_parts: list[types.Part] = []
        has_tool_call = False

        if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
            for part in response.candidates[0].content.parts:
                raw_parts.append(part)
                if getattr(part, "function_call", None):
                    has_tool_call = True
                    fc = part.function_call
                    args_dict = dict(fc.args) if fc.args else {}
                    content_blocks.append(
                        SimpleNamespace(
                            type="tool_use",
                            id=f"call_{uuid.uuid4().hex[:12]}",
                            name=fc.name,
                            input=args_dict,
                        )
                    )
                elif getattr(part, "text", None):
                    content_blocks.append(SimpleNamespace(type="text", text=part.text))

        class _ContentList(list):
            pass

        wrapped_content = _ContentList(content_blocks)
        wrapped_content._gemini_parts = raw_parts

        usage_meta = getattr(response, "usage_metadata", None)
        usage = SimpleNamespace(
            input_tokens=getattr(usage_meta, "prompt_token_count", 0) or 0,
            output_tokens=getattr(usage_meta, "candidates_token_count", 0) or 0,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=getattr(usage_meta, "cached_content_token_count", 0) or 0,
        )

        return SimpleNamespace(
            stop_reason="tool_use" if has_tool_call else "end_turn",
            content=wrapped_content,
            usage=usage,
        )


class TenderAgentOrchestrator:
    """Production orchestrator with guardrails, distributed tracing, and Gemini/Anthropic tool execution."""

    def __init__(
        self,
        executor: TenderToolExecutor | None = None,
        client: Any | None = None,
        model: str = "gemini-2.5-flash",
        max_iterations: int = 6,
        tool_timeout_seconds: float = 15.0,
        enable_prompt_caching: bool = True,
        guardrails: TenderGuardrails | None = None,
    ):
        self.executor = executor or TenderToolExecutor()
        if client is not None:
            self.client = client
        else:
            gemini_key = settings.GEMINI_API_KEY or os.getenv("GEMINI_API_KEY")
            if not gemini_key:
                raise ValueError("GEMINI_API_KEY is required to run TenderAgentOrchestrator.")
            self.client = GeminiAgentClientAdapter(api_key=gemini_key)
        self.model = model
        self.max_iterations = max_iterations
        self.tool_timeout_seconds = tool_timeout_seconds
        self.enable_prompt_caching = enable_prompt_caching
        self.guardrails = guardrails or TenderGuardrails()

    def _build_cached_system_and_tools(self) -> tuple[Any, list[dict[str, Any]]]:
        if not self.enable_prompt_caching or isinstance(self.client, GeminiAgentClientAdapter):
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

