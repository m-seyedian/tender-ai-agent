from pathlib import Path
from typing import Any

import yaml

from app.schemas.qualification import QualificationReport, ScoreBreakdown

DEFAULT_PROFILE_PATH = Path("config/company_profile.yaml")


class QualificationScorer:
    """Evaluates a tender against the YAML company profile and weighted rubric."""

    def __init__(self, profile_path: str | Path = DEFAULT_PROFILE_PATH):
        self.profile_path = Path(profile_path)
        self.config = self._load_config()

    def _load_config(self) -> dict[str, Any]:
        if not self.profile_path.exists():
            raise FileNotFoundError(f"Company profile YAML not found: {self.profile_path}")
        with self.profile_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        weights = data.get("rubric", {}).get("weights", {})
        if sum(weights.values()) != 100:
            raise ValueError(f"Rubric weights must sum to 100, got {sum(weights.values())}")
        return data

    def _score_budget(
        self,
        estimated_budget_eur: float | None,
        max_weight: float,
        reasons: list[str],
        risks: list[str],
    ) -> float:
        company = self.config["company"]
        min_b = float(company["min_budget_eur"])
        max_b = float(company["max_budget_eur"])

        if estimated_budget_eur is None:
            risks.append("Budget estimé non précisé dans l'avis (incertitude financière).")
            return round(max_weight * 0.5, 2)

        if min_b <= estimated_budget_eur <= max_b:
            reasons.append(
                f"Budget ({estimated_budget_eur:,.0f} EUR) parfaitement aligné avec la capacité cible ({min_b:,.0f} - {max_b:,.0f} EUR)."
            )
            return float(max_weight)

        if estimated_budget_eur < min_b:
            risks.append(
                f"Budget ({estimated_budget_eur:,.0f} EUR) inférieur au seuil de rentabilité ({min_b:,.0f} EUR)."
            )
            return round(max_weight * 0.4, 2)

        risks.append(
            f"Budget ({estimated_budget_eur:,.0f} EUR) supérieur au plafond habituel ({max_b:,.0f} EUR) : risque de capacité financière."
        )
        return round(max_weight * 0.3, 2)

    def _score_deadline(
        self,
        days_remaining: float,
        max_weight: float,
        reasons: list[str],
        risks: list[str],
    ) -> float:
        if days_remaining >= 14:
            reasons.append(f"Délai confortable ({days_remaining} jours restants) pour préparer un mémoire technique solide.")
            return float(max_weight)
        if days_remaining >= 7:
            reasons.append(f"Délai suffisant ({days_remaining} jours restants) pour répondre dans les temps.")
            return round(max_weight * 0.8, 2)
        if days_remaining >= 3:
            risks.append(f"Délai serré ({days_remaining} jours restants) : mobilisation immédiate requise.")
            return round(max_weight * 0.5, 2)
        risks.append(f"Délai critique ({days_remaining} jours restants) : risque élevé de soumission incomplète.")
        return round(max_weight * 0.15, 2)

    def evaluate(
        self,
        tender_id: str,
        mandatory_requirements: list[str],
        days_remaining: float,
        estimated_budget_eur: float | None = None,
        tender_text: str = "",
        company_capabilities: list[str] | None = None,
    ) -> QualificationReport:
        company = self.config["company"]
        weights = self.config["rubric"]["weights"]
        thresholds = self.config["rubric"]["thresholds"]

        if days_remaining < 0:
            return QualificationReport(
                tender_id=tender_id,
                score=0,
                decision="NO-GO",
                breakdown=ScoreBreakdown(
                    budget_score=0,
                    experience_score=0,
                    certifications_score=0,
                    deadline_score=0,
                ),
                reasons=[],
                risks=["La date limite de réponse est déjà dépassée (marché expiré)."],
                matched_strengths=[],
                missing_gaps=["Délai expiré"],
            )

        reasons: list[str] = []
        risks: list[str] = []
        matched_strengths: list[str] = []
        missing_gaps: list[str] = []

        # 1. Budget score
        budget_score = self._score_budget(estimated_budget_eur, weights["budget"], reasons, risks)

        # 2. Deadline score
        deadline_score = self._score_deadline(days_remaining, weights["deadline"], reasons, risks)

        # 3. Certifications & mandatory requirements score
        known_caps = [c.lower() for c in (company_capabilities or (company["certifications"] + company["experience_domains"]))]
        cert_weight = float(weights["certifications"])

        if not mandatory_requirements:
            cert_score = round(cert_weight * 0.8, 2)
            reasons.append("Aucune exigence éliminatoire bloquante détectée.")
        else:
            for req in mandatory_requirements:
                req_tokens = [tok for tok in req.lower().split() if len(tok) > 2]
                if any(any(tok in cap for tok in req_tokens) or cap in req.lower() for cap in known_caps):
                    matched_strengths.append(req)
                else:
                    missing_gaps.append(req)
            ratio = len(matched_strengths) / len(mandatory_requirements)
            cert_score = round(cert_weight * ratio, 2)
            if matched_strengths:
                reasons.append(f"Exigences couvertes ({len(matched_strengths)}/{len(mandatory_requirements)}) : {', '.join(matched_strengths)}.")
            if missing_gaps:
                risks.append(f"Exigences non couvertes : {', '.join(missing_gaps)}.")

        # 4. Experience & domain fit score
        exp_weight = float(weights["experience"])
        domains = company["experience_domains"]
        corpus = f"{tender_text} {' '.join(mandatory_requirements)}".lower()
        matched_domains = [d for d in domains if d.lower() in corpus]

        if not corpus.strip():
            exp_score = round(exp_weight * 0.6, 2)
        elif matched_domains:
            coverage_ratio = min(1.0, len(matched_domains) / 3.0)
            exp_score = round(exp_weight * max(0.5, coverage_ratio), 2)
            reasons.append(f"Forte adéquation métier sur : {', '.join(matched_domains)}.")
        else:
            exp_score = round(exp_weight * 0.25, 2)
            risks.append("Faible recouvrement avec les domaines d'expertise historiques de l'entreprise.")

        total_score = min(100, round(budget_score + deadline_score + cert_score + exp_score))

        if total_score >= thresholds["go_min_score"] and not missing_gaps:
            decision = "GO"
        elif total_score >= thresholds["review_min_score"]:
            decision = "REVIEW"
        else:
            decision = "NO-GO"

        return QualificationReport(
            tender_id=tender_id,
            score=total_score,
            decision=decision,
            breakdown=ScoreBreakdown(
                budget_score=budget_score,
                experience_score=exp_score,
                certifications_score=cert_score,
                deadline_score=deadline_score,
            ),
            reasons=reasons,
            risks=risks,
            matched_strengths=matched_strengths,
            missing_gaps=missing_gaps,
        )
