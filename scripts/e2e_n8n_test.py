"""
Test End-to-End (E2E) simulant le workflow n8n complet sur 5 appels d'offres BOAMP :
Trigger -> Normalisation -> HTTP Request (avec Retry) -> Décision Go/No-Go -> Payload Notion.
"""

import os
import sys
import time

import httpx

BACKEND_URL = os.getenv("BACKEND_API_URL", "http://127.0.0.1:8000")
WEBHOOK_SECRET = os.getenv("N8N_WEBHOOK_SECRET", "")

SAMPLE_5_TENDERS = [
    {
        "tender_id": "26-104520",
        "title": "Maintenance et hébergement souverain SecNumCloud d'une plateforme SI",
        "buyer": "Ministère de l'Intérieur - SGAMI",
        "department": "75",
        "cpv_codes": ["72267100", "72000000"],
        "deadline": "2026-12-18T12:00:00Z",
        "market_type": "SERVICES",
        "estimated_budget_eur": 450000,
        "summary_text": "Infogérance cloud souverain qualifié SecNumCloud, supervision 24/7, GTR 4h, certification ISO 27001.",
        "run_full_agent": False,
        "workflow_execution_id": "n8n-e2e-001",
    },
    {
        "tender_id": "26-104521",
        "title": "Audit de sécurité, pentest et mise en place d'un SOC managé 24/7",
        "buyer": "Région Île-de-France",
        "department": "93",
        "cpv_codes": ["72800000"],
        "deadline": "2026-12-22T17:00:00Z",
        "market_type": "SERVICES",
        "estimated_budget_eur": 320000,
        "summary_text": "Prestations d'audit cybersécurité PASSI, détection d'incidents SOC et remédiation sur infrastructure hybride.",
        "run_full_agent": False,
        "workflow_execution_id": "n8n-e2e-002",
    },
    {
        "tender_id": "26-104522",
        "title": "Développement d'une plateforme Data & IA générative pour la recherche documentaire",
        "buyer": "Ville de Lyon",
        "department": "69",
        "cpv_codes": ["72212000"],
        "deadline": "2026-12-28T12:00:00Z",
        "market_type": "SERVICES",
        "estimated_budget_eur": 280000,
        "summary_text": "Conception d'un moteur RAG souverain Python/FastAPI avec indexation vectorielle et recherche hybride.",
        "run_full_agent": False,
        "workflow_execution_id": "n8n-e2e-003",
    },
    {
        "tender_id": "26-104523",
        "title": "Refonte de l'architecture réseau SD-WAN et pare-feu nouvelle génération",
        "buyer": "Conseil Départemental des Hauts-de-Seine",
        "department": "92",
        "cpv_codes": ["72700000"],
        "deadline": "2026-12-20T16:00:00Z",
        "market_type": "SERVICES",
        "estimated_budget_eur": 510000,
        "summary_text": "Déploiement SD-WAN multi-sites, haute disponibilité et supervision réseau sécurisée.",
        "run_full_agent": False,
        "workflow_execution_id": "n8n-e2e-004",
    },
    {
        "tender_id": "26-999001",
        "title": "Fourniture de repas scolaires bio et restauration collective",
        "buyer": "Commune de Palaiseau",
        "department": "91",
        "cpv_codes": ["55523100"],
        "deadline": "2026-12-19T12:00:00Z",
        "market_type": "FOURNITURES",
        "estimated_budget_eur": 190000,
        "summary_text": "Préparation et livraison quotidienne de 1200 repas pour les écoles primaires et maternelles.",
        "run_full_agent": False,
        "workflow_execution_id": "n8n-e2e-005",
    },
]


def post_with_n8n_retry(client: httpx.Client, payload: dict, max_tries: int = 3) -> dict:
    headers = {"Content-Type": "application/json"}
    if WEBHOOK_SECRET:
        headers["X-Webhook-Secret"] = WEBHOOK_SECRET

    for attempt in range(1, max_tries + 1):
        try:
            resp = client.post(f"{BACKEND_URL}/webhooks/n8n/tender", json=payload, headers=headers)
            if resp.status_code in {429, 502, 503, 504} and attempt < max_tries:
                wait_s = attempt * 3
                print(f"  [Retry {attempt}/{max_tries}] HTTP {resp.status_code} -> nouvelle tentative dans {wait_s}s...")
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            return resp.json()
        except httpx.RequestError as exc:
            if attempt < max_tries:
                wait_s = attempt * 3
                print(f"  [Retry {attempt}/{max_tries}] Erreur réseau ({exc}) -> nouvelle tentative dans {wait_s}s...")
                time.sleep(wait_s)
                continue
            raise
    raise RuntimeError("Échec après toutes les tentatives.")


def main() -> None:
    print(f"=== Démarrage Test End-to-End n8n -> FastAPI ({BACKEND_URL}) ===\n")
    try:
        health = httpx.get(f"{BACKEND_URL}/health", timeout=5.0)
        health.raise_for_status()
    except Exception as exc:
        print(f"ERREUR : Le serveur FastAPI n'est pas joignable sur {BACKEND_URL} ({exc}).")
        print("Lancez d'abord `uvicorn app.main:app --reload` dans le Terminal 1.")
        sys.exit(1)

    results = []
    with httpx.Client(timeout=60.0) as client:
        for idx, tender in enumerate(SAMPLE_5_TENDERS, start=1):
            t0 = time.perf_counter()
            print(f"[{idx}/5] Envoi du marché {tender['tender_id']} : {tender['title'][:55]}...")
            res = post_with_n8n_retry(client, tender)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            notion_status = "Sync Notion OK" if res["notify_team"] else "Ignoré (NO-GO)"
            results.append(
                {
                    "id": res["tender_id"],
                    "score": f"{res['relevance_score']}/10",
                    "decision": res["decision"],
                    "notion": notion_status,
                    "ms": elapsed_ms,
                }
            )
            print(f"      -> Résultat : {res['decision']} ({res['relevance_score']}/10) | {notion_status} ({elapsed_ms} ms)\n")

    print("=== Récapitulatif Final E2E (5 Marchés) ===")
    print(f"{'ID Marché':<12} | {'Score':<7} | {'Décision':<8} | {'Action Notion':<16} | {'Latence':<10}")
    print("-" * 65)
    for r in results:
        print(f"{r['id']:<12} | {r['score']:<7} | {r['decision']:<8} | {r['notion']:<16} | {r['ms']} ms")


if __name__ == "__main__":
    main()
