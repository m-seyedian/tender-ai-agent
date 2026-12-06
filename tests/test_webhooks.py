from fastapi.testclient import TestClient

from app.api.dependencies import get_gemini_analyzer
from app.main import app
from app.schemas.tender import AITenderEvaluation


class FakeAnalyzer:
    def analyze_tender(self, tender):
        return AITenderEvaluation(
            cleaned_title=tender.objet,
            executive_summary="Marché Cloud & Cybersécurité très pertinent.",
            relevance_score=9,
            key_requirements=["ISO 27001", "SecNumCloud"],
            risks=["Délai court"],
            recommended_action="À étudier",
        )


def test_n8n_webhook_endpoint():
    app.dependency_overrides[get_gemini_analyzer] = lambda: FakeAnalyzer()
    client = TestClient(app)
    res = client.post(
        "/webhooks/n8n/tender",
        json={
            "tender_id": "26-104520",
            "title": "Hébergement Cloud Souverain SecNumCloud",
            "buyer": "Ministère de l'Intérieur",
            "department": "75",
            "cpv_codes": ["72267100"],
            "workflow_execution_id": "exec-991",
        },
    )
    app.dependency_overrides.clear()
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "processed"
    assert body["decision"] == "GO"
    assert body["relevance_score"] == 9
    assert body["notify_team"] is True
    assert "26-104520" in body["notification_message"]
