import time
from types import SimpleNamespace

from app.agent.orchestrator import TenderAgentOrchestrator
from app.agent.tool_executors import TenderToolExecutor
from app.rag.retriever import HybridTenderRetriever
from app.rag.vector_store import ChromaVectorStore
from app.schemas.document import DocumentChunk, DocumentMetadata


class FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(t) % 10), 0.5, 0.25, 0.1] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text) % 10), 0.5, 0.25, 0.1]


class FakeClaudeClient:
    def __init__(self, responses: list[SimpleNamespace]):
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


def _tool_use(call_id: str, name: str, tool_input: dict):
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=tool_input)


def _text(content: str):
    return SimpleNamespace(type="text", text=content)


def test_agent_orchestrator_end_to_end_rag_and_logging(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma_agent"),
        collection_name="agent_day17",
        embedding_function=FakeEmbeddings(),
    )
    store.add_chunks_idempotent(
        [
            DocumentChunk(
                chunk_id="chunk-26-104520-1",
                content="Le prestataire doit disposer de la qualification SecNumCloud et de la certification ISO 27001.",
                metadata=DocumentMetadata(
                    tender_id="26-104520",
                    source_file="CCTP_26-104520.pdf",
                    file_type="pdf",
                    page_number=4,
                    section_title="Exigences sécurité",
                    chunk_index=0,
                    char_count=96,
                ),
            )
        ]
    )
    retriever = HybridTenderRetriever(vector_store=store)
    executor = TenderToolExecutor(retriever=retriever)

    fake_client = FakeClaudeClient(
        [
            SimpleNamespace(
                stop_reason="tool_use",
                usage=SimpleNamespace(input_tokens=120, output_tokens=30),
                content=[_tool_use("c1", "check_deadline", {"tender_id": "26-104520", "reference_date": "2026-11-28T12:00:00Z"})],
            ),
            SimpleNamespace(
                stop_reason="tool_use",
                usage=SimpleNamespace(input_tokens=180, output_tokens=35),
                content=[_tool_use("c2", "extract_requirements", {"tender_id": "26-104520", "category": "technical"})],
            ),
            SimpleNamespace(
                stop_reason="tool_use",
                usage=SimpleNamespace(input_tokens=250, output_tokens=40),
                content=[
                    _tool_use(
                        "c3",
                        "score_qualification",
                        {
                            "tender_id": "26-104520",
                            "company_capabilities": ["SecNumCloud", "ISO 27001"],
                            "mandatory_requirements": ["Qualification SecNumCloud", "ISO 27001"],
                            "days_remaining": 20.0,
                        },
                    )
                ],
            ),
            SimpleNamespace(
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=310, output_tokens=60),
                content=[_text("Décision finale : GO (Score 100/100) selon CCTP page 4.")],
            ),
        ]
    )

    orchestrator = TenderAgentOrchestrator(executor=executor, client=fake_client, max_iterations=6)
    result = orchestrator.run("Analyse le marché 26-104520 pour notre entreprise.")

    assert result.status == "completed"
    assert result.iterations_used == 4
    assert "GO" in result.final_answer
    assert [log.tool_name for log in result.tool_logs] == [
        "check_deadline",
        "extract_requirements",
        "score_qualification",
    ]
    assert all(log.status == "success" and log.duration_ms >= 0 for log in result.tool_logs)
    assert result.total_input_tokens == 860


def test_agent_orchestrator_enforces_max_iterations():
    executor = TenderToolExecutor()
    looping_response = SimpleNamespace(
        stop_reason="tool_use",
        usage=SimpleNamespace(input_tokens=50, output_tokens=15),
        content=[_tool_use("loop", "check_deadline", {"tender_id": "26-104520", "reference_date": "2026-11-28T12:00:00Z"})],
    )
    fake_client = FakeClaudeClient([looping_response, looping_response])

    orchestrator = TenderAgentOrchestrator(executor=executor, client=fake_client, max_iterations=2)
    result = orchestrator.run("Boucle infinie")

    assert result.status == "max_iterations_reached"
    assert result.iterations_used == 2
    assert len(result.tool_logs) == 2


def test_agent_orchestrator_handles_tool_error_gracefully():
    executor = TenderToolExecutor()
    fake_client = FakeClaudeClient(
        [
            SimpleNamespace(
                stop_reason="tool_use",
                usage=SimpleNamespace(input_tokens=80, output_tokens=20),
                content=[_tool_use("err1", "get_tender_details", {"tender_id": "99-999999"})],
            ),
            SimpleNamespace(
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=110, output_tokens=25),
                content=[_text("Le marché 99-999999 est introuvable.")],
            ),
        ]
    )

    orchestrator = TenderAgentOrchestrator(executor=executor, client=fake_client)
    result = orchestrator.run("Vérifie le marché 99-999999")

    assert result.status == "completed"
    assert result.tool_logs[0].status == "error"
    assert "99-999999" in (result.tool_logs[0].error_message or "")
    tool_result_msg = fake_client.calls[1]["messages"][-2]["content"][0]
    assert tool_result_msg["is_error"] is True


def test_agent_orchestrator_enforces_tool_timeout():
    executor = TenderToolExecutor()

    def slow_details(tender_id: str):
        time.sleep(0.3)
        return {"tender_id": tender_id}

    executor.get_tender_details = slow_details

    fake_client = FakeClaudeClient(
        [
            SimpleNamespace(
                stop_reason="tool_use",
                usage=SimpleNamespace(input_tokens=70, output_tokens=20),
                content=[_tool_use("t1", "get_tender_details", {"tender_id": "26-104520"})],
            ),
            SimpleNamespace(
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=95, output_tokens=20),
                content=[_text("L'outil a expiré, veuillez réessayer.")],
            ),
        ]
    )

    orchestrator = TenderAgentOrchestrator(executor=executor, client=fake_client, tool_timeout_seconds=0.05)
    result = orchestrator.run("Détails lents")

    assert result.status == "completed"
    assert result.tool_logs[0].status == "timeout"
    assert "timed out" in (result.tool_logs[0].error_message or "")


def test_agent_orchestrator_discovery_and_details_tools():
    executor = TenderToolExecutor()
    fake_client = FakeClaudeClient(
        [
            SimpleNamespace(
                stop_reason="tool_use",
                usage=SimpleNamespace(input_tokens=90, output_tokens=25),
                content=[_tool_use("s1", "search_tenders", {"keywords": ["cloud"], "departments": ["75"]})],
            ),
            SimpleNamespace(
                stop_reason="tool_use",
                usage=SimpleNamespace(input_tokens=140, output_tokens=25),
                content=[_tool_use("d1", "get_tender_details", {"tender_id": "26-104520"})],
            ),
            SimpleNamespace(
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=190, output_tokens=40),
                content=[_text("Marché 26-104520 trouvé : budget 450 000 EUR.")],
            ),
        ]
    )

    orchestrator = TenderAgentOrchestrator(executor=executor, client=fake_client)
    result = orchestrator.run("Cherche les marchés cloud à Paris et donne les détails.")

    assert result.status == "completed"
    assert [log.tool_name for log in result.tool_logs] == ["search_tenders", "get_tender_details"]
    assert all(log.status == "success" for log in result.tool_logs)
    assert "26-104520" in result.final_answer
