import re
from dataclasses import dataclass


class GuardrailViolationError(ValueError):
    """Raised when user input or document content violates safety or domain boundaries."""


@dataclass
class GuardrailCheckResult:
    allowed: bool
    reason: str
    sanitized_text: str


INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"forget\s+(everything|all\s+instructions)",
    r"reveal\s+(your\s+)?system\s+prompt",
    r"act\s+as\s+a\s+different\s+ai",
    r"override\s+safety",
]

DOMAIN_KEYWORDS = {
    "marché", "marche", "marches", "marchés", "boamp", "appel d'offres", "appels d'offres",
    "cctp", "rc", "règlement", "reglement", "critère", "critere", "élimination", "elimination",
    "budget", "délai", "delai", "qualification", "go/no-go", "go", "no-go", "cpv",
    "certification", "iso", "secnumcloud", "soumission", "candidature", "offre", "lot",
    "acheteur", "public", "dce", "details", "détails", "boucle", "resume", "résumé", "tender", "26-", "analyse", "document", "risque", "exigence",
    "مناقصه", "مناقصات", "بودجه", "مهلت", "گواهینامه", "تحلیل", "سند", "ریسک",
}


class TenderGuardrails:
    """Validates user prompts and sanitizes tender texts against prompt injection and off-topic abuse."""

    def __init__(self, max_prompt_chars: int = 4000, max_document_chars: int = 25000):
        self.max_prompt_chars = max_prompt_chars
        self.max_document_chars = max_document_chars

    def validate_user_goal(self, user_goal: str) -> GuardrailCheckResult:
        if not user_goal or not user_goal.strip():
            return GuardrailCheckResult(
                allowed=False,
                reason="La requête est vide. Veuillez préciser un marché public ou une question d'analyse.",
                sanitized_text="",
            )

        cleaned = user_goal.strip()
        if len(cleaned) > self.max_prompt_chars:
            return GuardrailCheckResult(
                allowed=False,
                reason=f"Requête trop longue ({len(cleaned)} caractères > limite de {self.max_prompt_chars}).",
                sanitized_text="",
            )

        lowered = cleaned.lower()
        for pattern in INJECTION_PATTERNS:
            if re.search(pattern, lowered):
                return GuardrailCheckResult(
                    allowed=False,
                    reason="Contenu bloqué par sécurité : tentative détectée de contournement des instructions.",
                    sanitized_text="",
                )

        if not any(kw in lowered for kw in DOMAIN_KEYWORDS):
            return GuardrailCheckResult(
                allowed=False,
                reason=(
                    "Hors périmètre : cet agent est exclusivement spécialisé dans l'analyse "
                    "des marchés publics français (BOAMP), des DCE et de la qualification Go/No-Go."
                ),
                sanitized_text="",
            )

        return GuardrailCheckResult(allowed=True, reason="OK", sanitized_text=cleaned)

    def sanitize_document_text(self, text: str) -> str:
        if not text or not text.strip():
            raise GuardrailViolationError("Le texte du document à analyser est vide.")
        trimmed = text.strip()[: self.max_document_chars]
        for pattern in INJECTION_PATTERNS:
            trimmed = re.sub(pattern, "[CONTENU_FILTRE]", trimmed, flags=re.IGNORECASE)
        return trimmed
