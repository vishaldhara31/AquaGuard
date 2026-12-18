"""
Plain-language water safety advice generator for AquaGuard.

Uses an LLM API (Gemini or OpenAI) if an API key is configured in .env,
and automatically falls back to clear, rule-based advice when no key is set
or if the API call fails.
"""

import os
from typing import Tuple

import requests
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()


def _build_rule_based_advice(
    sample: dict, is_safe: bool, safe_prob: float, violations: list[str]
) -> str:
    """Generate actionable, plain-language advice using deterministic rules."""
    lines = []

    if is_safe:
        lines.append(
            f"**Screening Summary:** This sample looks **likely safe** "
            f"(model confidence: {safe_prob * 100:.1f}%, all parameters within BIS/WHO permissible limits)."
        )
        lines.append("\n**Recommended Precautions:**")
        lines.append("- Store drinking water in clean, covered containers.")
        lines.append("- Clean household storage tanks and filters regularly.")
        lines.append(
            "- Schedule periodic certified lab tests (especially after heavy rain or pipe repairs)."
        )
        return "\n".join(lines)

    # Unsafe / Uncertain branch
    lines.append(
        f"**Screening Summary:** This water is **Unsafe / Uncertain** "
        f"(Safe probability: {safe_prob * 100:.1f}%). **Do not drink untreated.**"
    )

    # Parameter values
    ph = sample.get("ph", 7.0)
    turbidity = sample.get("Turbidity", 0.0)
    solids = sample.get("Solids", 0.0)
    hardness = sample.get("Hardness", 0.0)
    chloramines = sample.get("Chloramines", 0.0)
    sulfate = sample.get("Sulfate", 0.0)
    conductivity = sample.get("Conductivity", 0.0)
    organic_carbon = sample.get("Organic_carbon", 0.0)
    trihalomethanes = sample.get("Trihalomethanes", 0.0)

    has_chemical_issue = any(
        [
            ph < 6.5 or ph > 8.5,
            solids > 2000.0,
            hardness > 600.0,
            chloramines > 5.0,
            sulfate > 400.0,
            conductivity > 1500.0,
            trihalomethanes > 80.0,
        ]
    )
    has_microbial_or_turbidity_issue = (turbidity > 5.0) or (organic_carbon > 15.0)

    lines.append("\n**Immediate Actions:**")
    if has_microbial_or_turbidity_issue or not has_chemical_issue:
        lines.append(
            "- **Boil water** at a rolling boil for at least 1 minute (3 minutes at high altitude) "
            "to kill harmful bacteria and viruses that cause cholera, typhoid, and diarrhoea."
        )
    if has_chemical_issue:
        lines.append(
            "- **Note on Boiling:** Boiling only kills germs—it does **not** remove chemical "
            "contaminants (such as high TDS, chloramines, trihalomethanes, sulfate, hardness, or "
            "abnormal pH) and can actually concentrate dissolved solids. Use **RO**, **activated "
            "carbon filtration**, or an alternate safe water source instead."
        )

    specific_tips = []
    if turbidity > 5.0:
        specific_tips.append(
            "- **High Turbidity (> 5 NTU):** Water is cloudy. Let particles settle and "
            "filter through a clean cloth or ceramic/sediment filter before boiling."
        )
    if ph < 6.5:
        specific_tips.append(
            "- **Low pH (< 6.5 — Acidic):** Acidic water can corrode pipes and leach metals "
            "(like lead or copper). Avoid direct consumption, do not rely on boiling, and "
            "contact your local authority for a lab metal test."
        )
    elif ph > 8.5:
        specific_tips.append(
            "- **High pH (> 8.5 — Alkaline):** Water is too alkaline, which can cause bitter "
            "taste and reduce disinfection effectiveness. Use RO/neutralization and get it lab tested."
        )
    if solids > 2000.0:
        specific_tips.append(
            "- **High Solids / TDS (> 2000 mg/L):** Boiling will **not** fix high TDS and can "
            "concentrate salts further. Use a Reverse Osmosis (RO) purifier or an alternate safe source."
        )
    if hardness > 600.0:
        specific_tips.append(
            "- **High Hardness (> 600 mg/L):** Excess minerals cause scaling and cannot be boiled away. "
            "Use an RO purifier or water softener."
        )
    if chloramines > 5.0 or trihalomethanes > 80.0:
        specific_tips.append(
            "- **High Chloramines / Trihalomethanes:** Excess chemical disinfectants or "
            "byproducts detected. Boiling does **not** remove these—use an **activated carbon filter**."
        )
    if sulfate > 400.0:
        specific_tips.append(
            "- **High Sulfate (> 400 mg/L):** Can cause gastrointestinal upset and is not removed by boiling. "
            "Use RO filtration or an alternate water source."
        )
    if conductivity > 1500.0 or organic_carbon > 15.0:
        specific_tips.append(
            "- **Elevated Conductivity / Organic Carbon:** Indicates high dissolved ions or "
            "organic matter. Use combined activated carbon + RO/UV treatment and verify with a lab."
        )

    if specific_tips:
        lines.append("\n**Parameter-Specific Guidance:**")
        lines.extend(specific_tips)
    elif violations:
        lines.append("\n**Parameter-Specific Guidance:**")
        lines.append(
            "- One or more readings exceeded BIS/WHO limits. Use certified filtration and "
            "avoid drinking until lab-verified."
        )

    lines.append("\n**Community & Authority Action:**")
    lines.append(
        "- Contact your local municipal water board, Gram Panchayat, or Public Health "
        "Engineering Department (PHED) water-testing lab for certified testing."
    )
    return "\n".join(lines)


def _call_gemini(prompt: str, api_key: str) -> str:
    """Call Google Gemini REST API to generate plain-language advice."""
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.0-flash:generateContent?key={api_key}"
    )
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    response = requests.post(url, json=payload, timeout=15)
    response.raise_for_status()
    data = response.json()
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def _call_openai(prompt: str, api_key: str) -> str:
    """Call OpenAI Chat Completions REST API to generate plain-language advice."""
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a public health water safety assistant in India. "
                    "Give concise, plain-language, practical advice (boil, filter, avoid, "
                    "or contact local authority). Keep it under 180 words."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
    }
    response = requests.post(url, headers=headers, json=payload, timeout=15)
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"].strip()


def generate_advice(
    sample: dict, is_safe: bool, safe_prob: float, violations: list[str]
) -> Tuple[str, str]:
    """
    Generate plain-language water safety advice.

    Returns:
        (advice_text, source_label) where source_label is e.g.
        "AI (Gemini)", "AI (OpenAI)", or "Rule-Based Fallback".
    """
    load_dotenv()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if gemini_key or openai_key:
        status = "Safe" if is_safe else "Unsafe / Uncertain"
        prompt = (
            f"Water screening result: {status} (Safe probability: {safe_prob * 100:.1f}%).\n"
            f"Measured parameters: {sample}\n"
            f"BIS/WHO limit violations: {violations if violations else 'None'}\n\n"
            "Write short, plain-language advice for a household in India on what to do "
            "(boil, filter type, avoid drinking, or contact local water authority). "
            "Remind them this is a screening check, not a lab test."
        )
        try:
            if gemini_key:
                return _call_gemini(prompt, gemini_key), "AI (Gemini)"
            if openai_key:
                return _call_openai(prompt, openai_key), "AI (OpenAI)"
        except Exception:
            # Fall back seamlessly if network or API key fails
            pass

    return (
        _build_rule_based_advice(sample, is_safe, safe_prob, violations),
        "BIS IS 10500 / WHO Guideline Engine",
    )
