import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import asdict, dataclass, field
from typing import Any

from anthropic import Anthropic

from app.agent.tool_executors import TenderToolExecutor
from app.agent.tools import AGENT_TOOLS_SCHEMA
from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger(__name__)

DEFAULT_AGENT_SYSTEM_PROMPT = (
    "Tu es un expert senior des marchés publics français (BOAMP). "
    "Analyse les appels d'offres de façon méthodique en utilisant les outils disponibles : "
    "1) recherche ou récupère les détails du marché, "
    "2) vérifie impérativement la date limite (check_deadline) avant toute analyse lourde, "
    "3) extrais les exigences via le moteur RAG (extract_requirements), "
    "4) calcule le score et la décision Go/No-Go (score_qualification). "
    "Ne devine jamais une date, un budget ou une exigence : appuie-toi uniquement sur les résultats des outils."
)


@dataclass
class ToolCallRecord:
    iteration: int
    tool_name: str
    tool_input: dict[str, Any]
    duration_ms: float
    status: str  # "success" | "error" | "timeout"
    error_message: str | None = None


@dataclass
class AgentRunResult:
    final_answer: str
    status: str  # "completed" | "max_iterations_reached"
    iterations_used: int
    tool_logs: list[ToolCallRecord] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_answer": self.final_answer,
            "status": self.status,
            "iterations_used": self.iterations_used,
            "tool_logs": [asdict(log) for log in self.tool_logs],
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
        }


class TenderAgentOrchestrator:
    """Production agent loop with max_iterations guard, per-tool timeout, error recovery, and structured logging."""

    def __init__(
        self,
        executor: TenderToolExecutor | None = None,
        client: Any | None = None,
        model: str = "claude-3-5-sonnet-20241022",
        max_iterations: int = 6,
        tool_timeout_seconds: float = 10.0,
        system_prompt: str = DEFAULT_AGENT_SYSTEM_PROMPT,
    ):
        self.executor = executor or TenderToolExecutor()
        self._client = client
        self.model = model
        self.max_iterations = max_iterations
        self.tool_timeout_seconds = tool_timeout_seconds
        self.system_prompt = system_prompt

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        return self._client

    def _execute_tool_safely(
        self, iteration: int, tool_name: str, tool_input: dict[str, Any]
    ) -> tuple[str, bool, ToolCallRecord]:
        start_time = time.perf_counter()
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(self.executor.dispatch, tool_name, tool_input)
        try:
            output = future.result(timeout=self.tool_timeout_seconds)
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            record = ToolCallRecord(
                iteration=iteration,
                tool_name=tool_name,
                tool_input=tool_input,
                duration_ms=duration_ms,
                status="success",
            )
            logger.info(
                f"[Agent Tool OK] iter={iteration} tool={tool_name} duration_ms={duration_ms} input={json.dumps(tool_input, ensure_ascii=False)}"
            )
            return json.dumps(output, ensure_ascii=False), False, record

        except FuturesTimeoutError:
            future.cancel()
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            err_msg = f"Tool '{tool_name}' timed out after {self.tool_timeout_seconds}s."
            record = ToolCallRecord(
                iteration=iteration,
                tool_name=tool_name,
                tool_input=tool_input,
                duration_ms=duration_ms,
                status="timeout",
                error_message=err_msg,
            )
            logger.warning(f"[Agent Tool TIMEOUT] iter={iteration} tool={tool_name} duration_ms={duration_ms}")
            return json.dumps({"error": err_msg}), True, record

        except Exception as exc:
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            err_msg = f"{type(exc).__name__}: {exc}"
            record = ToolCallRecord(
                iteration=iteration,
                tool_name=tool_name,
                tool_input=tool_input,
                duration_ms=duration_ms,
                status="error",
                error_message=err_msg,
            )
            logger.error(f"[Agent Tool ERROR] iter={iteration} tool={tool_name} duration_ms={duration_ms} err={err_msg}")
            return json.dumps({"error": err_msg}), True, record

        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def run(self, user_goal: str) -> AgentRunResult:
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_goal}]
        tool_logs: list[ToolCallRecord] = []
        total_in = 0
        total_out = 0

        for iteration in range(1, self.max_iterations + 1):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1500,
                temperature=0.0,
                system=self.system_prompt,
                tools=AGENT_TOOLS_SCHEMA,
                messages=messages,
            )
            usage = getattr(response, "usage", None)
            if usage:
                total_in += getattr(usage, "input_tokens", 0)
                total_out += getattr(usage, "output_tokens", 0)

            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                final_text = "\n".join(
                    block.text for block in response.content if getattr(block, "type", None) == "text"
                ).strip()
                return AgentRunResult(
                    final_answer=final_text,
                    status="completed",
                    iterations_used=iteration,
                    tool_logs=tool_logs,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
                )

            tool_results_blocks: list[dict[str, Any]] = []
            for block in response.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                result_str, is_error, record = self._execute_tool_safely(
                    iteration=iteration,
                    tool_name=block.name,
                    tool_input=block.input,
                )
                tool_logs.append(record)
                tool_results_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_str,
                        "is_error": is_error,
                    }
                )

            messages.append({"role": "user", "content": tool_results_blocks})

        return AgentRunResult(
            final_answer="Arrêt de sécurité : nombre maximum d'itérations atteint avant la conclusion finale.",
            status="max_iterations_reached",
            iterations_used=self.max_iterations,
            tool_logs=tool_logs,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
        )
