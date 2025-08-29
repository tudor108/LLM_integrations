from __future__ import annotations
from typing import Optional
from openai import OpenAI
from src.config import SETTINGS

_client = OpenAI(api_key=SETTINGS.openai_api_key)

def transcribe_audio(file_path: str, model: str = "whisper-1") -> Optional[str]:
    """
    Transcrie un fișier audio (mp3/wav/m4a). Returnează text sau None.
    """
    try:
        with open(file_path, "rb") as f:
            tr = _client.audio.transcriptions.create(
                model=model,
                file=f,
                response_format="text",
                temperature=0
            )
        # SDK poate returna fie .text fie direct string
        return getattr(tr, "text", tr)
    except Exception as e:
        print("STT error:", e)
        return None
