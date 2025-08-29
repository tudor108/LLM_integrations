from __future__ import annotations
import os, base64, time
from typing import Optional
from openai import OpenAI
from src.config import SETTINGS

_client = OpenAI(api_key=SETTINGS.openai_api_key)

def generate_cover(
    title: str,
    themes: str = "",
    style: str = "ilustrație modernă, luminoasă",
    out_dir: str = "outputs/images",
) -> Optional[str]:
    """
    Generează o copertă PNG inspirată de titlu+teme folosind gpt-image-1.
    Returnează path-ul fișierului sau None pe eroare.
    """
    title = (title or "").strip()
    if not title:
        return None

    prompt = (
        f"Design de copertă de carte pentru „{title}”. "
        f"Atmosferă/estetică: {style}. "
        f"Teme: {themes or '—'}. "
        "Fără text pe copertă, doar imagine sugestivă, clară, compoziție echilibrată."
    )

    try:
        os.makedirs(out_dir, exist_ok=True)
        ts = int(time.time())
        out_path = os.path.join(out_dir, f"cover_{ts}.png")

        img = _client.images.generate(
            model="gpt-image-1",
            prompt=prompt,
            size="1024x1024"
        )

        b64 = img.data[0].b64_json
        with open(out_path, "wb") as f:
            f.write(base64.b64decode(b64))

        return out_path
    except Exception as e:
        print("Image generation error:", e)
        return None
