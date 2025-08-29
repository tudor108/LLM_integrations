from __future__ import annotations
import os
import time
from typing import Optional
from openai import OpenAI
from src.config import SETTINGS

_client = OpenAI(api_key=SETTINGS.openai_api_key)

def synthesize_tts(text: str, out_dir: str = "outputs/audio", voice: str = "alloy",
                   model: str = "gpt-4o-mini-tts") -> Optional[str]:
    """
    Generează un MP3 cu răspunsul TTS. Returnează path-ul fișierului sau None pe eroare.
    """
    try:
        os.makedirs(out_dir, exist_ok=True)
        ts = int(time.time())
        out_path = os.path.join(out_dir, f"reply_{ts}.mp3")

        # API TTS
        audio = _client.audio.speech.create(
            model=model,
            voice=voice,
            input=text
        )

        with open(out_path, "wb") as f:
            f.write(audio.read())  # SDK recent returnează stream/binary compatibil .read()

        return out_path
    except Exception as e:
        print("TTS error:", e)
        return None
