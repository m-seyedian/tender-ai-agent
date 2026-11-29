from types import SimpleNamespace

from app.agent.orchestrator import TenderAgentOrchestrator
from app.agent.qualification import QualificationScorer
from app.agent.tool_executors import TenderToolExecutor


def test_real_tender_1_sovereign_cloud_ideal_go():
    scorer = QualificationScorer()
    report = scorer.evaluate(
        tender_id="26-104520",
        mandatory_requirements=["Qualification SecNumCloud", "Certification ISO 27001"],
        days_remaining=20.0,
        estimated_budget_eur=450000.0,
        tender_text="Infogérance d'une plateforme cloud souverain, PRA, cybersécurité et intelligence artificielle.",
    )
    assert report.decision == "GO"
    assert report.score >= 90
    assert report.breakdown.budget_score == 20.0
    assert report.breakdown.certifications_score == 30.0
    assert report.missing_gaps == []
    assert len(report.reasons) >= 3


def test_real_tender_2_health_data_missing_hds_triggers_review():
    scorer = QualificationScorer()
    report = scorer.evaluate(
        tender_id="26-208910",
        mandatory_requirements=["Certification ISO 27001", "Agrément HDS Hébergeur de Données de Santé"],
        days_remaining=14.0,
        estimated_budget_eur=320000.0,
        tender_text="Plateforme cloud souverain et data gouvernance pour établissement hospitalier.",
    )
    assert report.decision == "REVIEW"
    assert "Agrément HDS Hébergeur de Données de Santé" in report.missing_gaps
    assert any("non couvertes" in r for r in report.risks)


def test_real_tender_3_oversized_budget_and_tight_deadline():
    scorer = QualificationScorer()
    report = scorer.evaluate(
        tender_id="26-309115",
        mandatory_requirements=["ISO 27001"],
        days_remaining=4.0,
        estimated_budget_eur=4500000.0,
        tender_text="Refonte nationale du système d'information et supervision 24/7.",
    )
    assert report.decision in ("REVIEW", "NO-GO")
    assert report.breakdown.budget_score < 20.0
    assert report.breakdown.deadline_score < 15.0
    assert len(report.risks) >= 2


def test_real_tender_4_expired_deadline_immediate_nogo():
    scorer = QualificationScorer()
    report = scorer.evaluate(
        tender_id="26-401200",
        mandatory_requirements=["ISO 27001"],
        days_remaining=-2.0,
        estimated_budget_eur=200000.0,
        tender_text="Déploiement pipeline RAG et FastAPI en Python.",
    )
    assert report.decision == "NO-GO"
    assert report.score == 0
    assert "Délai expiré" in report.missing_gaps


def test_real_tender_5_agent_orchestrator_uses_rubric_qualification():
    executor = TenderToolExecutor()
    responses = [
        SimpleNamespace(
            stop_reason="tool_use",
            usage=SimpleNamespace(input_tokens=110, output_tokens=30),
            content=[
                SimpleNamespace(
                    type="tool_use",
                    id="q1",
                    name="score_qualification",
                    input={
                        "tender_id": "26-104520",
                        "company_capabilities": ["SecNumCloud", "ISO 27001"],
                        "mandatory_requirements": ["Certification SecNumCloud", "ISO 27001"],
                        "days_remaining": 18.0,
                    },
                )
            ],
        ),
        SimpleNamespace(
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=160, output_tokens=45),
            content=[SimpleNamespace(type="text", text="Recommandation : GO (100/100) avec 0 risque bloquant.")],
        ),
    ]
    fake_client = SimpleNamespace(
        messages=SimpleNamespace(create=lambda **kwargs: responses.pop(0))
    )

    orchestrator = TenderAgentOrchestrator(executor=executor, client=fake_client)
    result = orchestrator.run("Évalue la qualification pour le marché 26-104520.")

    assert result.status == "completed"
    assert result.tool_logs[0].status == "success"
    assert "GO" in result.final_answer
