from typing import Literal, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.agent.orchestrator import TenderAgentOrchestrator

router = APIRouter(prefix="/agent", tags=["Autonomous Agent"])


class AgentEvaluateRequest(BaseModel):
    query: str = Field(..., min_length=3, description="Instruction d'évaluation pour l'agent autonome")
    tender_id: Optional[str] = Field(default=None, description="Identifiant BOAMP optionnel (ex: 26-104520)")


class ToolStepResponse(BaseModel):
    iteration: int
    tool_name: str
    status: Literal["success", "error", "timeout"]
    duration_ms: float
    output_summary: str
    error_message: Optional[str] = None


class AgentEvaluateResponse(BaseModel):
    trace_id: str
    status: Literal["completed", "max_iterations_reached", "blocked"]
    final_answer: str
    iterations_used: int
    total_duration_ms: float
    estimated_cost_usd: float
    guardrail_reason: Optional[str] = None
    steps: list[ToolStepResponse] = Field(default_factory=list)
    tokens: dict[str, int] = Field(default_factory=dict)


def get_agent_orchestrator() -> TenderAgentOrchestrator:
    return TenderAgentOrchestrator()


@router.post(
    "/evaluate",
    response_model=AgentEvaluateResponse,
    status_code=status.HTTP_200_OK,
    summary="Évalue un appel d'offres via l'agent autonome Claude et retourne la trace des outils",
)
def evaluate_tender_with_agent(
    payload: AgentEvaluateRequest,
    orchestrator: TenderAgentOrchestrator = Depends(get_agent_orchestrator),
) -> AgentEvaluateResponse:
    prompt = payload.query.strip()
    if payload.tender_id and payload.tender_id.strip() not in prompt:
        prompt = f"[Marché cible: {payload.tender_id.strip()}] {prompt}"

    try:
        result = orchestrator.run(prompt)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Échec de l'exécution de l'agent: {exc}",
        ) from exc

    return AgentEvaluateResponse(
        trace_id=result.trace_id,
        status=result.status,
        final_answer=result.final_answer,
        iterations_used=result.iterations_used,
        total_duration_ms=round(result.total_duration_ms, 2),
        estimated_cost_usd=round(result.estimated_cost_usd, 6),
        guardrail_reason=result.guardrail_reason,
        steps=[
            ToolStepResponse(
                iteration=log.iteration,
                tool_name=log.tool_name,
                status=log.status,
                duration_ms=round(log.duration_ms, 2),
                output_summary=log.output_summary,
                error_message=log.error_message,
            )
            for log in result.tool_logs
        ],
        tokens={
            "input": result.total_input_tokens,
            "output": result.total_output_tokens,
            "cache_creation": result.cache_creation_tokens,
            "cache_read": result.cache_read_tokens,
        },
    )
