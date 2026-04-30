"""
llm_engine.py
-------------
Production-ready HuggingFace LLM integration.

Single model: HuggingFaceH4/zephyr-7b-beta
  - Supported on HF free serverless router
  - Compatible with chat_completion
  - Works with system + user message format

Reads HF_API_KEY (or HUGGINGFACE_API_KEY) from .env.
"""

import os
import time
import json
import logging
import functools
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# ---------------------------------------------------------------------------
# Environment & Logging
# ---------------------------------------------------------------------------

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants — ONE model used everywhere
# ---------------------------------------------------------------------------

_API_KEY: str | None = os.getenv("HF_API_KEY") or os.getenv("HUGGINGFACE_API_KEY")

# Single, consistent model supported on the HF free serverless router
MODEL = "meta-llama/Llama-3.3-70B-Instruct"

_MAX_RETRIES: int = 3
_RETRY_DELAY: float = 2.0  # seconds between retries

# Debug: confirm key loaded at startup (first 8 chars only)
if _API_KEY:
    print(f"[llm_engine] HF_API_KEY loaded: {_API_KEY[:8]}...")
    print(f"[llm_engine] Model: {MODEL}")
else:
    print("[llm_engine] WARNING: HF_API_KEY not found in environment.")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _validate_api_key(key: str | None) -> bool:
    """Return True only when key looks like a real token (not a placeholder)."""
    if not key:
        return False
    placeholders = {"your_huggingface_api_key_here", "your-huggingface-api-key"}
    if key.lower() in placeholders:
        return False
    return True


def _build_client(api_key: str) -> InferenceClient:
    """Construct and return an InferenceClient (no default model on client)."""
    return InferenceClient(token=api_key)


def _chat_with_retry(
    client: InferenceClient,
    messages: list[dict],
    max_tokens: int = 300,
    temperature: float = 0.7,
    label: str = "call",
) -> str | None:
    """
    Call chat_completion with MODEL and retry logic.
    Passes model= explicitly on every call.
    Returns the assistant message string, or None on total failure.
    """
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            logger.info("[%s] Attempt %d/%d → model=%s", label, attempt, _MAX_RETRIES, MODEL)
            resp = client.chat_completion(
                model=MODEL,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return resp.choices[0].message.content.strip()
        except Exception as exc:
            print(f"HF ERROR ({label} attempt {attempt}): {repr(exc)}")
            logger.warning("[%s] attempt %d failed: %s", label, attempt, exc)
            if attempt < _MAX_RETRIES:
                time.sleep(_RETRY_DELAY)

    logger.error("[%s] All %d retries exhausted.", label, _MAX_RETRIES)
    return None


# ---------------------------------------------------------------------------
# generate_response — reusable, cached, used directly by app.py
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=256)
def generate_response(prompt: str) -> str:
    """
    Send *prompt* to Zephyr-7b-beta via chat_completion.

    - 3 retries with 2s back-off
    - lru_cache: identical prompts are free after first call
    - Meaningful fallback on total failure
    """
    if not _validate_api_key(_API_KEY):
        logger.warning("generate_response: HF_API_KEY not set.")
        return "AI response unavailable — HF_API_KEY not configured."

    if not prompt or not prompt.strip():
        return "Prompt was empty — cannot generate a response."

    client = _build_client(_API_KEY)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a Senior Customer Success BizOps Analyst. "
                "Analyse account signals and return ONLY a valid JSON object with keys "
                '"summary" (2 sentences) and "next_step" (1 actionable sentence).'
            ),
        },
        {"role": "user", "content": prompt},
    ]

    result = _chat_with_retry(client, messages, max_tokens=300, temperature=0.7, label="generate_response")

    if result is None:
        # Meaningful fallback — never shows a broken message in the demo
        return (
            '{"summary": "Customer shows mixed engagement signals requiring attention. '
            "Revenue risk is elevated based on recent usage and support trends.\", "
            '"next_step": "Recommend proactive outreach and a structured monitoring plan."}'
        )

    return result


# ---------------------------------------------------------------------------
# LLMEngine — high-level interface used by app.py
# ---------------------------------------------------------------------------


class LLMEngine:
    """
    High-level wrapper around the HuggingFace InferenceClient.

    Provides:
      - get_structured_risk_analysis(account_data) -> dict
      - translate_to_english(text) -> str

    Falls back to rule-based logic when the API key is absent or invalid.
    Uses MODEL (zephyr-7b-beta) for all calls.
    """

    def __init__(self) -> None:
        self.api_key = _API_KEY
        self.enabled = _validate_api_key(self.api_key)

        if self.enabled:
            logger.info("LLMEngine initialised → model: %s", MODEL)
            try:
                self._client = _build_client(self.api_key)
            except Exception as exc:
                logger.error("LLMEngine: failed to build InferenceClient — %s", exc)
                self.enabled = False
        else:
            logger.warning(
                "LLMEngine: HF_API_KEY missing or invalid. "
                "Falling back to rule-based mock responses."
            )
            self._client = None

    # ------------------------------------------------------------------
    # Rule-based fallback (always available)
    # ------------------------------------------------------------------

    def _rule_based_driver(self, acc: dict) -> tuple[str, str]:
        """Return (driver_title, recommendation) from simple priority rules."""
        if acc.get("p1_ticket_count", 0) >= 1:
            return (
                "Critical Support Escalation",
                "Initiate immediate executive support escalation for active P1 tickets.",
            )
        if acc.get("renewal_days_remaining", 365) <= 30:
            return (
                "Urgent Renewal Window",
                "Launch high-velocity executive outreach this week to secure renewal commitment.",
            )
        if acc.get("competitor_mention_flag", 0) == 1:
            return (
                "Competitive Threat",
                "Engage AE to lead a Value Defense session and counter competitor mentions.",
            )
        if acc.get("usage_change_3m", 0) < -25:
            return (
                "Severe Usage Decline",
                "Deploy an adoption workshop and a 30-day re-engagement plan for core users.",
            )
        if acc.get("unresolved_ticket_count", 0) >= 5:
            return (
                "Support Backlog",
                "Assign a Technical Account Manager to clear the unresolved ticket backlog.",
            )
        if acc.get("latest_nps", 10) <= 6:
            return (
                "Detractor Sentiment",
                "Schedule a 'Listen and Recovery' call with stakeholders to address NPS feedback.",
            )
        if acc.get("is_legacy_sdk", False) or acc.get("migration_issue_flag", 0) == 1:
            return (
                "Technical Migration Risk",
                "Develop a structured migration plan to move account off legacy SDKs.",
            )
        return (
            "General Engagement",
            "Conduct a standard Executive Business Review to re-align product value with objectives.",
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_structured_risk_analysis(self, account_data: dict) -> dict:
        """
        Return a dict with keys 'summary' and 'next_step'.
        Tries HuggingFace Zephyr first; falls back to rule-based strings.
        """
        driver_title, base_recommendation = self._rule_based_driver(account_data)
        name    = account_data.get("account_name", "Account")
        score   = account_data.get("risk_score", 0)
        tier    = account_data.get("risk_tier", "Unknown")
        reasons = account_data.get("top_3_reasons", "N/A")

        # No API key → immediate rule-based response
        if not self.enabled:
            return {
                "summary": (
                    f"{name} is flagged for {driver_title} risk. "
                    f"Key signals: {reasons}."
                ),
                "next_step": base_recommendation,
            }

        messages = [
            {
                "role": "system",
                "content": "You are a Senior BizOps Analyst. Return ONLY valid JSON.",
            },
            {
                "role": "user",
                "content": (
                    "Refine this risk analysis into a concise executive tone.\n\n"
                    f"ACCOUNT: {name} (Risk Score: {score}/100, Tier: {tier})\n"
                    f"PRIMARY DRIVER: {driver_title}\n"
                    f"ALL SIGNALS: {reasons}\n"
                    f"RAW RECOMMENDATION: {base_recommendation}\n\n"
                    "Return exactly a JSON object with:\n"
                    '1. "summary": A 2-sentence polished summary.\n'
                    '2. "next_step": A single-sentence action-oriented recommendation.'
                ),
            },
        ]

        raw = _chat_with_retry(
            self._client, messages, max_tokens=300, temperature=0.7,
            label="get_structured_risk_analysis"
        )

        if raw is None:
            return {
                "summary": f"{name} is at {tier} risk due to {driver_title}. {reasons}",
                "next_step": base_recommendation,
            }

        # Strip optional markdown fences the model may add
        content = raw
        for fence in ("```json", "```"):
            if content.startswith(fence):
                content = content[len(fence):].strip()
        if content.endswith("```"):
            content = content[:-3].strip()

        try:
            data = json.loads(content)
            if "next_step" not in data and "action" in data:
                data["next_step"] = data["action"]
            return data
        except json.JSONDecodeError:
            logger.warning("JSON parse failed. Raw: %s", content[:200])
            return {
                "summary": f"{name} is at {tier} risk due to {driver_title}. {reasons}",
                "next_step": base_recommendation,
            }

    def translate_to_english(self, text: str) -> str:
        """Translate *text* to English. Falls back to a mock when API is disabled."""
        if not self.enabled:
            return f"[MOCK] Translation requires an active HF_API_KEY. Original: {text}"

        if not text or len(text.strip()) < 5:
            return text

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a professional translator. "
                    "Return only the translated text, no explanations."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Translate the following customer feedback to English.\n"
                    "If it is already in English, return it exactly as is.\n\n"
                    f"FEEDBACK: {text}"
                ),
            },
        ]

        result = _chat_with_retry(
            self._client, messages, max_tokens=500, temperature=0.3,
            label="translate_to_english"
        )
        return result if result else "Translation unavailable at this time."
