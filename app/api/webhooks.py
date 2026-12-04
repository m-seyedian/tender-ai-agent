import os
from datetime import datetime, timezone
from typing import Any, Literal, Optional
from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel, Field

from app.agent.orchestrator import TenderAgentOrchestrator
from app.api.dependencies import get_gemini_analyzer
from app.core.logger import get_logger
from app.schemas.tender import TenderBase
from app.services.gemini_client import GeminiTenderAnalyzer

logger = get_logger(__name__)

router = APIRouter(prefix="/webhooks/n8n", tags=["Webhooks n8n"])


class N8nTenderWebhookPayload(BaseModel):
    """Payload standard envoyé par un nœud HTTP Request dans n8n."""

    tender_id: str = Field(..., min_length=2, description="Identifiant BOAMP (ex: 26-104520)")
    title: str = Field(..., min_length=3, description="Objet / intitulé du marché public")
    buyer: str = Field(default="Acheteur public non précisé", description="Organisme acheteur")
    department: Optional[str] = Field(default=None, description="Code département (ex: 75, 92)")
    cpv_codes: list[str] = Field(default_factory=list, description="Codes CPV extraits")
    publication_date: Optional[str] = Field(default=None, description="Date de parution (YYYY-MM-DD)")
    deadline: Optional[str] = Field(default=None, description="Date limite de réponse (ISO-8601)")
    market_type: Optional[str] = Field(default="SERVICES", description="TRAVAUX, SERVICES ou FOURNITURES")
    estimated_budget_eur: Optional[float] = Field(default=None, description="Budget estimé en EUR")
    summary_text: Optional[str] = Field(default=None, description="Texte brut ou résumé de l'avis")
    run_full_agent: bool = Field(
        default=False,
        description="Si True, déclenche l'agent autonome complet en plus du scoring rapide.",
    )
    workflow_execution_id: Optional[str] = Field(
        default=None,
        description="ID d'exécution n8n ({{ $execution.id }}) pour traçabilité",
    )


class N8nWebhookResponse(BaseModel):
    status: Literal["processed"] = "processed"
    tender_id: str
    decision: str
    relevance_score: int
    notify_team: bool
    notification_message: str
    agent_trace_id: Optional[str] = None
    processed_at_utc: str
    raw_evaluation: dict[str, Any] = Field(default_factory=dict)


def verify_n8n_secret(x_webhook_secret: Optional[str] = Header(default=None)) -> None:
    expected = os.getenv("N8N_WEBHOOK_SECRET")
    if expected and x_webhook_secret != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Webhook-Secret header.",
        )


@router.post(
    "/tender",
    response_model=N8nWebhookResponse,
    status_code=status.HTTP_200_OK,
    summary="Réceptionne un nouvel appel d'offres depuis n8n et retourne la décision Go/No-Go",
    dependencies=[Depends(verify_n8n_secret)],
)
def receive_tender_from_n8n(
    payload: N8nTenderWebhookPayload,
    analyzer: GeminiTenderAnalyzer = Depends(get_gemini_analyzer),
) -> N8nWebhookResponse:
    logger.info(
        "Webhook n8n reçu | tender_id=%s | exec_id=%s | full_agent=%s",
        payload.tender_id,
        payload.workflow_execution_id,
        payload.run_full_agent,
    )

    pub_date = payload.publication_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    tender_obj = TenderBase(
        id_annonce=payload.tender_id,
        objet=payload.title,
        nomacheteur=payload.buyer,
        date_parution=pub_date,
        code_departement=payload.department,
        code_cpv=payload.cpv_codes,
        datelimitereponse=payload.deadline,
        type_marche=payload.market_type,
        description=payload.summary_text or payload.title,
    )

    quick_eval = analyzer.analyze_tender(tender_obj)
    score = quick_eval.relevance_score
    decision = "GO" if score >= 8 else ("REVIEW" if score >= 5 else "NO-GO")
    trace_id: Optional[str] = None
    raw_eval: dict[str, Any] = quick_eval.model_dump()

    if payload.run_full_agent:
        orchestrator = TenderAgentOrchestrator()
        agent_res = orchestrator.run(
            f"Évalue le marché {payload.tender_id} ({payload.title}) publié par {payload.buyer}."
        )
        trace_id = agent_res.trace_id
        raw_eval["agent_final_answer"] = agent_res.final_answer
        raw_eval["agent_steps"] = len(agent_res.tool_logs)

    notify = decision in {"GO", "REVIEW"}
    emoji = "🟢" if decision == "GO" else ("🟡" if decision == "REVIEW" else "🔴")
    msg = (
        f"{emoji} [{decision} — {score}/10] Marché {payload.tender_id} | "
        f"{payload.title[:90]} | Acheteur: {payload.buyer}"
    )

    return N8nWebhookResponse(
        tender_id=payload.tender_id,
        decision=decision,
        relevance_score=score,
        notify_team=notify,
        notification_message=msg,
        agent_trace_id=trace_id,
        processed_at_utc=datetime.now(timezone.utc).isoformat(),
        raw_evaluation=raw_eval,
    )
