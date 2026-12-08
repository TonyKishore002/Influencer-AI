from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ModelTokenPricing:
    input_per_1m_usd: float
    output_per_1m_usd: float
    tier_note: str


# Verified per-million-token pricing entries ONLY where explicitly known.
# Providers with tier-dependent billing (e.g., Gemini Free vs Pay-as-you-go, Groq Free vs Developer,
# Mistral Experiment vs Scale, Cloudflare Neuron-metered) are NOT guessed as fixed $0 or paid dollars.
VERIFIED_MODEL_PRICING: dict[str, ModelTokenPricing] = {
    # Local STAINCY Brain & Ollama inference (zero cloud API cost)
    "staincy_brain:*": ModelTokenPricing(0.0, 0.0, "Local STAINCY Brain inference (no API fee)"),
    "ollama:*": ModelTokenPricing(0.0, 0.0, "Local inference (no API fee)"),
}


def estimate_request_cost_usd(
    provider_id: str,
    model_id: str,
    input_tokens: int,
    output_tokens: int,
) -> Optional[float]:
    """Return estimated USD cost when verified pricing applies deterministically, else None."""
    if provider_id in ("staincy_brain", "ollama"):
        return 0.0
    spec = VERIFIED_MODEL_PRICING.get(f"{provider_id}:{model_id}")
    if spec is None:
        return None
    cost = ((max(0, input_tokens) / 1_000_000.0) * spec.input_per_1m_usd) + (
        (max(0, output_tokens) / 1_000_000.0) * spec.output_per_1m_usd
    )
    return round(cost, 8)
