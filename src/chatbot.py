"""
Water safety chatbot for AquaGuard.

Uses an LLM API (Gemini or OpenAI) if an API key is configured in .env,
and falls back to a keyword-based knowledge base covering boiling water,
common contaminants, filtration, and who to contact in India.
"""

import os
from typing import Tuple

import requests
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = (
    "You are AquaGuard's Water Safety Assistant for communities in India (UN SDG 6). "
    "Answer water-safety questions clearly in plain language. Cover boiling vs. filtration "
    "(boiling kills germs but does not remove chemical contaminants like TDS, heavy metals, "
    "chloramines, or THMs), common contaminants, and Indian authorities to contact "
    "(municipal water board, Gram Panchayat, PHED water testing labs). "
    "Always remind users that this is general guidance, not medical or lab advice."
)


def _keyword_fallback(question: str) -> str:
    """Return a helpful, plain-language answer using keyword matching."""
    q = question.lower()

    if any(word in q for word in ["boil", "boiling", "heat", "germs", "bacteria", "virus"]):
        return (
            "**About Boiling Water:**\n"
            "- Bring water to a **rolling boil for at least 1 minute** (3 minutes at high altitudes), "
            "then let it cool in a clean, covered container.\n"
            "- Boiling kills disease-causing germs (bacteria, viruses, parasites that cause cholera, "
            "typhoid, and diarrhoea).\n"
            "- **Important:** Boiling does **not** remove chemical contaminants such as high TDS/salts, "
            "heavy metals, sulfate, hardness, chloramines, or trihalomethanes—in fact, evaporation can "
            "concentrate dissolved solids. Use **RO** or **activated carbon** for chemical issues."
        )

    if any(word in q for word in ["contact", "authority", "india", "report", "lab", "test", "government", "phed", "panchayat"]):
        return (
            "**Who to Contact in India for Water Testing & Contamination:**\n"
            "- **Urban Areas:** Contact your local **Municipal Corporation / Jal Board** "
            "(e.g., Delhi Jal Board, BMC, BWSSB, CMWSSB) water quality grievance helpline.\n"
            "- **Rural Areas:** Contact your **Gram Panchayat**, local **PHED (Public Health Engineering "
            "Department)** office, or district **Jal Jeevan Mission** water-testing laboratory.\n"
            "- **Health Emergencies:** If people in your area have diarrhoea, vomiting, or fever, "
            "visit the nearest **Primary Health Centre (PHC)** or contact an **ASHA/ANM health worker** immediately."
        )

    if any(word in q for word in ["turbid", "muddy", "cloudy", "brown", "colour", "color", "sediment"]):
        return (
            "**Cloudy, Muddy, or Discoloured Water:**\n"
            "- High turbidity (> 5 NTU) means suspended dirt or rust, which can shelter microbes.\n"
            "- Let the water settle, pour off the clear top layer through a clean cloth or **sediment/ceramic filter**, "
            "and then **boil** or use **UV purification** before drinking.\n"
            "- Report sudden discolouration to your municipal water board or Gram Panchayat."
        )

    if any(word in q for word in ["tds", "solids", "salty", "hardness", "hard water", "sulfate", "sulphate", "ph", "acidic", "alkaline"]):
        return (
            "**Dissolved Solids (TDS), Hardness, Sulfate, & pH:**\n"
            "- **BIS IS 10500 Permissible Limits:** pH `6.5–8.5`, TDS `<= 2000 mg/L` (`<= 500 mg/L` desirable), "
            "Hardness `<= 600 mg/L`, Sulfate `<= 400 mg/L`.\n"
            "- **Boiling will NOT remove these.** Use a **Reverse Osmosis (RO)** purifier or switch to a "
            "safe alternate water source, and get a certified lab test."
        )

    if any(word in q for word in ["chlorine", "chloramine", "thm", "trihalomethane", "smell", "odour", "odor", "chemical", "filter", "ro"]):
        return (
            "**Chemical Smell, Chloramines, Trihalomethanes & Filters:**\n"
            "- Strong chemical/bleach smell or high **Chloramines (> 5 mg/L)** / **Trihalomethanes (> 80 ug/L)** "
            "cannot be fixed by boiling.\n"
            "- Use an **activated carbon filter** (often paired with RO/UV) to adsorb chlorine, chloramines, "
            "THMs, and organic odours."
        )

    if any(word in q for word in ["sick", "cholera", "typhoid", "diarrhoea", "diarrhea", "vomit", "stomach", "fever"]):
        return (
            "**Suspected Waterborne Illness:**\n"
            "- Stop drinking the suspected water immediately and switch to safe, boiled, or bottled water.\n"
            "- For diarrhoea or dehydration, start **ORS (Oral Rehydration Solution)** right away and "
            "**seek medical attention at a clinic or hospital**.\n"
            "- Report the water source to your local health centre or municipal authority so others are protected."
        )

    return (
        "I can help with questions about:\n"
        "- **Boiling water** (when it works and when it doesn't)\n"
        "- **Common contaminants** (pH, TDS, turbidity, hardness, chloramines, trihalomethanes)\n"
        "- **Choosing a filter** (RO, activated carbon, UV, sediment)\n"
        "- **Who to contact in India** (Municipal Jal Board, Gram Panchayat, PHED labs)\n\n"
        "Try asking a specific question, such as *'Does boiling remove high TDS?'* or "
        "*'Who should I contact in India for a water lab test?'*"
    )


def _call_gemini(question: str, api_key: str) -> str:
    """Call Google Gemini REST API for chatbot response."""
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.0-flash:generateContent?key={api_key}"
    )
    prompt = f"{SYSTEM_PROMPT}\n\nUser question: {question}"
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    response = requests.post(url, json=payload, timeout=15)
    response.raise_for_status()
    data = response.json()
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def _call_openai(question: str, api_key: str) -> str:
    """Call OpenAI Chat Completions REST API for chatbot response."""
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "temperature": 0.3,
    }
    response = requests.post(url, headers=headers, json=payload, timeout=15)
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"].strip()


def get_chatbot_response(question: str) -> Tuple[str, str]:
    """
    Answer a water-safety question using an LLM API if configured,
    otherwise fall back to keyword-based guidance.

    Returns:
        (reply_text, source_label)
    """
    load_dotenv()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if gemini_key or openai_key:
        try:
            if gemini_key:
                return _call_gemini(question, gemini_key), "AI (Gemini)"
            if openai_key:
                return _call_openai(question, openai_key), "AI (OpenAI)"
        except Exception:
            pass

    return _keyword_fallback(question), "AquaGuard Knowledge Base (BIS / WHO)"
