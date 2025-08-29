from __future__ import annotations
from typing import Tuple
from openai import OpenAI
from src.config import SETTINGS

_client = OpenAI(api_key=SETTINGS.openai_api_key)

def check_moderation(text: str) -> Tuple[bool, str]:
    """
    Returnează (ok, reason). ok=False dacă mesajul e problematic.
    """
    if not text.strip():
        return False, "Mesaj gol."
    try:
        resp = _client.moderations.create(
            model="omni-moderation-latest",
            input=text
        )
        result = resp.results[0]
        if getattr(result, "flagged", False):
            return False, "Conținut marcat ca nepotrivit de Moderation API."
        return True, ""
    except Exception as e:
        # în caz de eroare de rețea/quota, nu blocăm – doar avertizăm
        return True, f"Avertisment Moderation API: {e}"
