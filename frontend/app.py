import os
import re
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("BACKEND_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="BOAMP Tender AI Agent",
    page_icon="🎯",
    layout="wide",
)


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "api_base_url": API_BASE_URL,
        "selected_tender_id": "26-104520",
        "sample_tenders": [],
        "batch_results": None,
        "agent_result": None,
        "chat_history": [],
        "ingested_files": [],
        "pending_preset_question": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def api_request(
    method: str,
    path: str,
    *,
    json_payload: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> tuple[bool, Any]:
    url = f"{st.session_state.api_base_url.rstrip('/')}{path}"
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.request(
                method=method,
                url=url,
                json=json_payload,
                files=files,
                data=data,
            )
        if response.status_code == 422:
            return False, "Données invalides envoyées au serveur (HTTP 422). Vérifiez le format des champs."
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except Exception:
                detail = response.text
            return False, f"Erreur serveur ({response.status_code}) : {detail}"
        return True, response.json()
    except httpx.ConnectError:
        return (
            False,
            f"Serveur FastAPI inaccessible sur `{url}`. "
            "Lancez `uvicorn app.main:app --reload` dans le Terminal 1 puis réessayez.",
        )
    except httpx.TimeoutException:
        return (
            False,
            "Délai d'attente dépassé lors de l'appel à Gemini. "
            "Le document est peut-être volumineux ; réessayez dans quelques secondes.",
        )
    except Exception as exc:
        return False, f"Erreur inattendue : {exc}"


def extract_score_and_decision(text: str, steps: list[dict[str, Any]]) -> tuple[str, str]:
    decision = "À ANALYSER"
    score = "N/A"

    for step in reversed(steps):
        if step.get("tool_name") == "score_qualification":
            summary = step.get("output_summary", "")
            s_match = re.search(r'"score"\s*:\s*(\d+(?:\.\d+)?)', summary) or re.search(
                r"\b(\d{1,3})\s*/\s*100\b", summary
            )
            if s_match:
                score = f"{int(round(float(s_match.group(1))))} / 100"
            d_match = re.search(r'"decision"\s*:\s*"(GO|NO-GO|REVIEW)"', summary, re.IGNORECASE)
            if d_match:
                decision = d_match.group(1).upper()
            break

    if score == "N/A":
        match = re.search(r"\b(\d{1,3})\s*/\s*100\b", text)
        if match:
            score = f"{match.group(1)} / 100"

    if decision == "À ANALYSER":
        cleaned = re.sub(r"GO\s*/\s*NO[\s-]?GO", "", text, flags=re.IGNORECASE)
        upper = cleaned.upper()
        if re.search(r"\bNO[\s-]?GO\b", upper):
            decision = "NO-GO"
        elif re.search(r"\bREVIEW\b", upper):
            decision = "REVIEW"
        elif re.search(r"\bGO\b", upper):
            decision = "GO"

    return score, decision


init_session_state()

# --- SIDEBAR ---
with st.sidebar:
    st.title("🎯 BOAMP Tender AI")
    st.caption("Qualification autonome & Analyse DCE (Gemini 2.5 Flash)")

    st.session_state.api_base_url = st.text_input(
        "URL Backend FastAPI",
        value=st.session_state.api_base_url,
    )

    if st.button("Vérifier connexion API", use_container_width=True):
        with st.spinner("Test de santé du backend..."):
            ok, health = api_request("GET", "/health", timeout=5.0)
        if ok:
            st.success(f"Connecté ({health.get('status')}) — v{health.get('version')}")
        else:
            st.error(health)

    st.divider()
    st.session_state.selected_tender_id = st.text_input(
        "Marché actif (Tender ID)",
        value=st.session_state.selected_tender_id,
        help="Identifiant BOAMP utilisé pour l'évaluation Agent et le filtrage RAG.",
    )

    st.caption("Exemples rapides (Démo 1-clic) :")
    preset_c1, preset_c2 = st.columns(2)
    with preset_c1:
        if st.button("☁️ 26-104520", use_container_width=True, help="Cloud Souverain SecNumCloud"):
            st.session_state.selected_tender_id = "26-104520"
            st.session_state.agent_result = None
            st.rerun()
    with preset_c2:
        if st.button("🛡️ 26-104521", use_container_width=True, help="Audit Cybersécurité SOC"):
            st.session_state.selected_tender_id = "26-104521"
            st.session_state.agent_result = None
            st.rerun()

    st.divider()
    if st.button("Réinitialiser l'historique chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

st.header("Plateforme Intelligente d'Appels d'Offres (BOAMP)")
st.markdown(
    "**Étape 1 :** Détection & qualification automatique `Go / Review / No-Go` par l'Agent IA.  \n"
    "**Étape 2 :** Upload des pièces du DCE (`CCTP`, `RC`) des marchés retenus et Q&A sourcé."
)

tab_radar, tab_deep_dive = st.tabs(
    ["1. Radar & Qualification Auto (Go/No-Go)", "2. Analyse DCE & Q&A Sourcé (Marchés GO)"]
)

# ==============================================================================
# TAB 1: DAILY RADAR & AGENT SCORECARD
# ==============================================================================
with tab_radar:
    col_left, col_right = st.columns([1.1, 1.3], gap="large")

    with col_left:
        st.subheader("Flux BOAMP & Filtrage Rapide")
        if st.button("Charger les appels d'offres du jour", use_container_width=True):
            with st.spinner("Récupération des marchés BOAMP..."):
                ok, data = api_request("GET", "/api/v1/tenders/samples", timeout=10.0)
            if ok:
                st.session_state.sample_tenders = data
            else:
                st.error(data)

        if st.session_state.sample_tenders:
            tenders = st.session_state.sample_tenders
            st.info(f"{len(tenders)} appels d'offres chargés depuis le flux BOAMP.")

            keywords_input = st.text_input(
                "Mots-clés de filtrage (séparés par virgule)",
                value="logiciel, cloud, data, cybersécurité, maintenance",
            )
            if st.button("Lancer le pré-filtrage automatique", use_container_width=True):
                keywords = [k.strip() for k in keywords_input.split(",") if k.strip()]
                if not keywords:
                    st.warning("Veuillez saisir au moins un mot-clé de filtrage.")
                else:
                    payload = {
                        "tenders": tenders,
                        "criteria": {"keywords": keywords},
                        "max_ai_calls": 3,
                    }
                    with st.spinner("Filtrage et scoring Gemini en cours..."):
                        ok, batch_res = api_request("POST", "/tenders/batch", json_payload=payload, timeout=90.0)
                    if ok:
                        st.session_state.batch_results = batch_res
                    else:
                        st.error(batch_res)

            for idx, item in enumerate(tenders):
                t_id = item.get("id_annonce") or item.get("idweb") or f"AO-{idx + 1}"
                title = item.get("objet") or item.get("title") or "Appel d'offres sans titre"
                deadline = item.get("date_limite_reponse") or item.get("datelimitereponse") or "Non précisée"
                with st.container(border=True):
                    st.markdown(f"**`{t_id}`** — {title[:110]}")
                    st.caption(f"Date limite : {deadline}")
                    if st.button(f"Sélectionner {t_id}", key=f"sel_{idx}"):
                        st.session_state.selected_tender_id = str(t_id)
                        st.session_state.agent_result = None
                        st.rerun()

        if st.session_state.batch_results:
            st.subheader("Résultats du pré-filtrage")
            st.json(st.session_state.batch_results, expanded=False)

    with col_right:
        st.subheader("Agent Autonome de Qualification (Gemini 2.5 Flash)")
        default_prompt = (
            f"Évalue complètement le marché public {st.session_state.selected_tender_id} "
            "(délais, exigences CCTP, risques et score Go/No-Go)."
        )
        agent_query = st.text_area("Instruction pour l'agent", value=default_prompt, height=90)

        if st.button("Exécuter l'évaluation autonome (Go/No-Go)", type="primary", use_container_width=True):
            if not st.session_state.selected_tender_id.strip():
                st.warning("Veuillez renseigner un identifiant de marché (Tender ID) dans la barre latérale.")
            elif len(agent_query.strip()) < 5:
                st.warning("Veuillez saisir une instruction plus détaillée pour l'agent.")
            else:
                with st.status("Exécution de l'agent autonome en cours...", expanded=True) as status_box:
                    st.write("1. Vérification des Guardrails de sécurité...")
                    st.write("2. Orchestration des outils (délais, métadonnées, exigences CCTP, scoring)...")
                    ok, res = api_request(
                        "POST",
                        "/agent/evaluate",
                        json_payload={
                            "query": agent_query,
                            "tender_id": st.session_state.selected_tender_id.strip(),
                        },
                        timeout=90.0,
                    )
                    if ok:
                        status_box.update(label="Évaluation terminée avec succès !", state="complete", expanded=False)
                        st.session_state.agent_result = res
                    else:
                        status_box.update(label="Échec de l'évaluation", state="error", expanded=True)
                        st.error(res)

        if st.session_state.agent_result:
            res = st.session_state.agent_result
            steps = res.get("steps", [])
            score_str, decision = extract_score_and_decision(res.get("final_answer", ""), steps)

            st.markdown("### Carte de Score & Décision")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Décision", decision)
            m2.metric("Score", score_str)
            m3.metric("Durée", f"{res.get('total_duration_ms', 0)} ms")
            m4.metric("Coût estimé", f"${res.get('estimated_cost_usd', 0):.4f}")

            if decision == "GO":
                st.success(
                    f"Marché **{st.session_state.selected_tender_id}** qualifié **GO** — "
                    "Passez à l'onglet **2. Analyse DCE & Q&A Sourcé** pour préparer la réponse."
                )
            elif decision == "REVIEW":
                st.warning(
                    f"Marché **{st.session_state.selected_tender_id}** classé **REVIEW** — "
                    "Adéquation technique solide, mais un point bloquant (ex: seuil financier) nécessite validation."
                )
            elif decision == "NO-GO":
                st.error(f"Marché **{st.session_state.selected_tender_id}** écarté (**NO-GO**).")

            if res.get("status") == "blocked":
                st.warning(f"Requête bloquée par Guardrails : {res.get('guardrail_reason')}")

            st.markdown("### Outils appelés par l'Agent (Execution Trace)")
            st.caption(f"Trace ID : `{res.get('trace_id')}` | Itérations : {res.get('iterations_used')}")
            if steps:
                for step in steps:
                    status_icon = "✅" if step.get("status") == "success" else "⚠️"
                    label = (
                        f"{status_icon} Étape {step.get('iteration')} — "
                        f"`{step.get('tool_name')}` ({step.get('duration_ms')} ms)"
                    )
                    with st.expander(label, expanded=False):
                        st.write(step.get("output_summary", ""))
                        if step.get("error_message"):
                            st.error(step["error_message"])
            else:
                st.info("Aucun outil externe n'a été invoqué pour cette requête.")

            st.markdown("### Synthèse détaillée de l'Agent")
            st.markdown(res.get("final_answer", ""))


# ==============================================================================
# TAB 2: DOCUMENT INGESTION & GROUNDED Q&A WITH CITATIONS
# ==============================================================================
with tab_deep_dive:
    st.subheader(f"Dossier Technique (DCE) — Marché `{st.session_state.selected_tender_id}`")

    up_col1, up_col2, up_col3 = st.columns([2, 1, 1])
    with up_col1:
        uploaded_file = st.file_uploader(
            "Importer une pièce du DCE (PDF ou DOCX)",
            type=["pdf", "docx"],
        )
    with up_col2:
        section_title = st.selectbox(
            "Type de pièce",
            options=["CCTP", "RC", "CCAP", "BPU", "Autre"],
            index=0,
        )
    with up_col3:
        budget_val = st.number_input("Budget estimé (€)", min_value=0.0, value=0.0, step=5000.0)

    if st.button("Indexer le document dans le RAG", use_container_width=True):
        if not uploaded_file:
            st.warning("Veuillez d'abord sélectionner un fichier PDF ou DOCX avant de lancer l'indexation.")
        else:
            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type or "application/octet-stream",
                )
            }
            form_data: dict[str, Any] = {
                "tender_id": st.session_state.selected_tender_id,
                "section_title": section_title,
            }
            if budget_val > 0:
                form_data["budget"] = str(budget_val)

            with st.status(f"Indexation de `{uploaded_file.name}` en cours...", expanded=True) as idx_status:
                st.write("Extraction du texte et découpage en segments sémantiques...")
                ok, ingest_res = api_request(
                    "POST",
                    "/documents/ingest",
                    files=files,
                    data=form_data,
                    timeout=90.0,
                )
                if ok:
                    idx_status.update(label="Document indexé dans ChromaDB !", state="complete", expanded=False)
                    st.success(
                        f"Fichier **{ingest_res['filename']}** indexé : "
                        f"{ingest_res['pages_extracted']} pages, "
                        f"{ingest_res['chunks_added']} nouveaux segments ajoutés."
                    )
                    st.session_state.ingested_files.append(ingest_res)
                else:
                    idx_status.update(label="Échec de l'indexation", state="error", expanded=True)
                    st.error(ingest_res)

    if st.session_state.ingested_files:
        with st.expander("Documents indexés durant cette session", expanded=False):
            for doc in st.session_state.ingested_files:
                st.write(
                    f"- **{doc['filename']}** (Marché `{doc['tender_id']}`) — "
                    f"{doc['total_chunks']} chunks"
                )

    st.divider()
    st.subheader("Questions / Réponses sur le DCE (avec Citations vérifiées)")

    st.caption("Questions types (Démo 1-clic) :")
    q_col1, q_col2, q_col3 = st.columns(3)
    with q_col1:
        if st.button("🔒 Certifications & Sécurité ?", use_container_width=True):
            st.session_state.pending_preset_question = (
                "Quelles sont les certifications de sécurité et exigences d'hébergement obligatoires ?"
            )
    with q_col2:
        if st.button("⏱️ Délais, SLA & Pénalités ?", use_container_width=True):
            st.session_state.pending_preset_question = (
                "Quels sont les niveaux de service (SLA), GTR/PRA et pénalités de retard prévus ?"
            )
    with q_col3:
        if st.button("💰 Critères & Capacité financière ?", use_container_width=True):
            st.session_state.pending_preset_question = (
                "Quels sont les critères d'élimination et exigences financières pour candidater ?"
            )

    filter_by_tender = st.checkbox(
        f"Restreindre la recherche au marché `{st.session_state.selected_tender_id}`",
        value=True,
    )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                with st.expander(f"📚 Sources & Citations ({len(msg['citations'])})", expanded=False):
                    for cit in msg["citations"]:
                        st.markdown(
                            f"**[Source {cit['source_index']}]** `{cit['source_file']}` — "
                            f"Page {cit['page_number']} "
                            f"({cit.get('section_title') or 'Section N/A'}) | "
                            f"Score : `{cit['relevance_score']:.2f}`"
                        )
                        st.caption(f"« {cit['excerpt']} »")

    chat_input_text = st.chat_input(
        "Posez une question précise (ex: Quelles sont les pénalités de retard ou certifications exigées ?)"
    )
    user_question = chat_input_text or st.session_state.pending_preset_question
    if st.session_state.pending_preset_question:
        st.session_state.pending_preset_question = None

    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        ask_payload: dict[str, Any] = {
            "question": user_question,
            "tender_id": st.session_state.selected_tender_id if filter_by_tender else None,
            "top_k": 5,
            "use_hybrid": True,
            "use_rerank": True,
        }

        with st.chat_message("assistant"):
            with st.spinner("Recherche hybride (BM25 + Vecteurs) et génération sourcée..."):
                ok, ask_res = api_request("POST", "/ask", json_payload=ask_payload, timeout=60.0)

            if ok:
                answer_text = ask_res.get("answer", "")
                citations = ask_res.get("citations", [])
                st.markdown(answer_text)

                if citations:
                    with st.expander(f"📚 Sources & Citations ({len(citations)})", expanded=True):
                        for cit in citations:
                            st.markdown(
                                f"**[Source {cit['source_index']}]** `{cit['source_file']}` — "
                                f"Page {cit['page_number']} "
                                f"({cit.get('section_title') or 'Section N/A'}) | "
                                f"Score : `{cit['relevance_score']:.2f}`"
                            )
                            st.caption(f"« {cit['excerpt']} »")

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "citations": citations,
                    }
                )
            else:
                st.error(ask_res)
