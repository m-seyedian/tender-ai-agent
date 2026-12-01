import json
from types import SimpleNamespace

from app.agent.orchestrator import TenderAgentOrchestrator
from app.agent.tool_executors import TenderToolExecutor


class StatefulClaudeAPIMock:
    """Stateful mock validating Anthropic message protocol and driving a full multi-tool E2E flow."""

    def __init__(self):
        self.calls: list[dict] = []
        self.days_remaining: float = 15.0
        self.extracted_mandatory: list[str] = []
        self.messages = SimpleNamespace(create=self._create)

    def _validate_protocol(self, kwargs: dict) -> None:
        assert "model" in kwargs
        assert "system" in kwargs
        assert "tools" in kwargs
        msgs = kwargs["messages"]
        assert msgs[0]["role"] == "user"
        for idx in range(1, len(msgs)):
            assert msgs[idx]["role"] != msgs[idx - 1]["role"], "Alternating user/assistant roles violated"

    def _create(self, **kwargs):
        self._validate_protocol(kwargs)
        turn = len(self.calls) + 1
        self.calls.append(kwargs)
        last_msg = kwargs["messages"][-1]

        # Turn 1: Inspect deadline and tender details first
        if turn == 1:
            return SimpleNamespace(
                stop_reason="tool_use",
                usage=SimpleNamespace(
                    input_tokens=320,
                    output_tokens=65,
                    cache_creation_input_tokens=1800,
                    cache_read_input_tokens=0,
                ),
                content=[
                    SimpleNamespace(
                        type="tool_use",
                        id="toolu_01_deadline",
                        name="check_deadline",
                        input={"tender_id": "26-104520"},
                    ),
                    SimpleNamespace(
                        type="tool_use",
                        id="toolu_02_details",
                        name="get_tender_details",
                        input={"tender_id": "26-104520"},
                    ),
                ],
            )

        # Turn 2: Verify real tool_results from Turn 1, then analyze CCTP clauses
        if turn == 2:
            tool_results = {b["tool_use_id"]: json.loads(b["content"]) for b in last_msg["content"]}
            assert "toolu_01_deadline" in tool_results
            assert "toolu_02_details" in tool_results
            assert tool_results["toolu_02_details"]["found"] is True
            assert tool_results["toolu_02_details"]["tender"]["tender_id"] == "26-104520"
            self.days_remaining = float(tool_results["toolu_01_deadline"]["days_remaining"])

            return SimpleNamespace(
                stop_reason="tool_use",
                usage=SimpleNamespace(
                    input_tokens=480,
                    output_tokens=75,
                    cache_creation_input_tokens=0,
                    cache_read_input_tokens=1800,
                ),
                content=[
                    SimpleNamespace(
                        type="tool_use",
                        id="toolu_03_doc",
                        name="analyze_tender_document",
                        input={
                            "tender_id": "26-104520",
                            "document_section": "CCTP Art. 5",
                            "document_text": (
                                "La qualification SecNumCloud est exigee a peine de rejet. "
                                "Le titulaire doit assurer une supervision 24/7 et un PRA. "
                                "Une penalite de retard de 800 EUR par jour sera appliquee."
                            ),
                        },
                    )
                ],
            )

        # Turn 3: Pass real extracted requirements & deadline into score_qualification
        if turn == 3:
            doc_res = json.loads(last_msg["content"][0]["content"])
            assert len(doc_res["elimination_criteria"]) == 1
            assert len(doc_res["requirements"]) == 1
            assert len(doc_res["risks"]) == 1
            self.extracted_mandatory = doc_res["elimination_criteria"] + doc_res["requirements"]

            return SimpleNamespace(
                stop_reason="tool_use",
                usage=SimpleNamespace(
                    input_tokens=610,
                    output_tokens=60,
                    cache_creation_input_tokens=0,
                    cache_read_input_tokens=1800,
                ),
                content=[
                    SimpleNamespace(
                        type="tool_use",
                        id="toolu_04_score",
                        name="score_qualification",
                        input={
                            "tender_id": "26-104520",
                            "company_capabilities": ["SecNumCloud", "ISO 27001", "supervision 24/7", "PRA"],
                            "mandatory_requirements": self.extracted_mandatory,
                            "days_remaining": self.days_remaining,
                        },
                    )
                ],
            )

        # Turn 4: Final Go / No-Go synthesis grounded in real score_qualification output
        score_res = json.loads(last_msg["content"][0]["content"])
        assert "recommendation" in score_res or "total_score" in score_res or "score" in score_res
        return SimpleNamespace(
            stop_reason="end_turn",
            usage=SimpleNamespace(
                input_tokens=740,
                output_tokens=140,
                cache_creation_input_tokens=0,
                cache_read_input_tokens=1800,
            ),
            content=[
                SimpleNamespace(
                    type="text",
                    text=(
                        "### Recommandation : GO\n"
                        "- **Marché :** 26-104520\n"
                        "- **Critère éliminatoire :** SecNumCloud validé\n"
                        "- **Risque identifié :** Pénalité de retard 800 EUR/jour (CCTP Art. 5)"
                    ),
                )
            ],
        )


def test_full_end_to_end_tender_evaluation_with_mocked_claude_and_tracing():
    mock_client = StatefulClaudeAPIMock()
    orchestrator = TenderAgentOrchestrator(
        executor=TenderToolExecutor(),
        client=mock_client,
        enable_prompt_caching=True,
    )

    result = orchestrator.run(
        "Évalue complètement le marché public 26-104520 (délais, exigences CCTP, risques et score Go/No-Go)."
    )

    assert result.status == "completed"
    assert result.iterations_used == 4
    assert result.trace_id.startswith("trc-")
    assert result.total_duration_ms > 0
    assert "GO" in result.final_answer

    # Verify full execution trace across all 4 tool invocations
    trace = result.to_trace_dict()
    assert trace["trace_id"] == result.trace_id
    assert [step["tool_name"] for step in trace["steps"]] == [
        "check_deadline",
        "get_tender_details",
        "analyze_tender_document",
        "score_qualification",
    ]
    assert all(step["status"] == "success" for step in trace["steps"])
    assert trace["tokens"]["cache_creation"] == 1800
    assert trace["tokens"]["cache_read"] == 5400
    assert trace["estimated_cost_usd"] > 0


def test_mocked_e2e_records_tool_error_in_trace_and_recovers():
    calls = []

    def fake_create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return SimpleNamespace(
                stop_reason="tool_use",
                usage=SimpleNamespace(input_tokens=150, output_tokens=30),
                content=[
                    SimpleNamespace(
                        type="tool_use",
                        id="toolu_err_01",
                        name="get_tender_details",
                        input={"tender_id": "99-UNKNOWN"},
                    )
                ],
            )
        tool_msg = kwargs["messages"][-1]["content"][0]
        assert tool_msg["tool_use_id"] == "toolu_err_01"
        assert tool_msg.get("is_error") is True
        return SimpleNamespace(
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=200, output_tokens=45),
            content=[
                SimpleNamespace(
                    type="text",
                    text="Le marché 99-UNKNOWN est introuvable dans la base BOAMP.",
                )
            ],
        )

    mock_client = SimpleNamespace(messages=SimpleNamespace(create=fake_create))
    orchestrator = TenderAgentOrchestrator(executor=TenderToolExecutor(), client=mock_client)
    result = orchestrator.run("Donne-moi les détails du marché 99-UNKNOWN")

    assert result.status == "completed"
    assert result.iterations_used == 2
    trace = result.to_trace_dict()
    assert len(trace["steps"]) == 1
    assert trace["steps"][0]["tool_name"] == "get_tender_details"
    assert trace["steps"][0]["status"] == "error"
    assert trace["steps"][0]["error_message"] is not None
