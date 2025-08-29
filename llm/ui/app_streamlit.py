from __future__ import annotations
import os, sys
import streamlit as st

# ---- PATH FIX: ca să meargă indiferent de cwd ----
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import SETTINGS
from src.rag.retriever import HybridRetriever
from src.rag.index import load_jsonl
from src.llm_orchestration import recommend_and_summarize
from src.safety.moderation import check_moderation
from src.voice.tts import synthesize_tts
from src.voice.stt import transcribe_audio
from src.tools.image_tool import generate_cover

st.set_page_config(page_title="Smart Librarian (RAG + Tool + Voice + Image)", layout="wide")

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Config")
    persist = st.text_input("Chroma persist path", value=SETTINGS.persist_path)
    collection = st.text_input("Collection", value=SETTINGS.collection)
    dataset = st.text_input("Dataset (JSONL)", value="data/book_summaries.jsonl")

    if st.button("🔨 Ingest dataset"):
        try:
            docs = load_jsonl(dataset)
            retr = HybridRetriever(persist_path=persist, collection=collection)
            retr.index(docs)
            st.success(f"Ingested {len(docs)} items into {persist} / {collection}.")
        except Exception as e:
            st.error(f"Eroare la ingest: {e}")

    st.divider()
    st.caption("Voice & image ready • Moderation activat • Telemetry off")

st.title("📚 Smart Librarian — RAG + Tool + Voice + Image")
st.caption("OpenAI GPT + Chroma + Tool calling + Moderation + TTS/STT + Image")

# Păstrăm un retriever leneș (BM25 se reconstruiește automat în retriever)
retr = HybridRetriever(persist_path=persist, collection=collection)

# ---------- Layout principal ----------
tab_search, tab_voice, tab_image = st.tabs(["🔎 Caută & Recomandă", "🎙️ Voice (STT/TTS)", "🖼️ Copertă (Image)"])

with tab_search:
    query = st.text_input(
        "Ce carte cauți? (ex: 'prietenie și magie', 'povești de război', 'libertate și control social')",
        key="query_text",
    )

    colA, colB = st.columns([1,1])
    with colA:
        go = st.button("🎯 Recomandă", use_container_width=True)
    with colB:
        tts_on = st.toggle("🔊 Redă audio răspunsul", value=False)

    if go:
        ok, reason = check_moderation(query)
        if not ok:
            st.error(f"Mesaj blocat de Moderation API. {reason}")
        else:
            if reason:
                st.info(reason)  # avertisment non-blocant (de ex. rate limit)
            try:
                result = recommend_and_summarize(query, retriever=retr)
                st.subheader("Recomandare")

                answer = result.get("answer", "").strip()
                if answer:
                    st.markdown(answer)
                    if tts_on:
                        mp3 = synthesize_tts(answer)
                        if mp3:
                            st.audio(mp3, format="audio/mp3")
                        else:
                            st.warning("Nu am putut genera audio (verifică quota/modelul TTS).")
                else:
                    st.warning("Nu am primit un răspuns text de la model. Încearcă altă formulare.")

                with st.expander("📎 Documente regăsite (top 5)", expanded=False):
                    for i, d in enumerate(result.get("retrieved", []), start=1):
                        themes = d.get("themes", "")
                        st.markdown(f"**{i}. {d['title']}** — teme: {themes}")

            except Exception as e:
                st.error(f"Eroare în recomandare: {e}")

with tab_voice:
    st.markdown("### 🎤 Spune ce vrei (upload audio) → transcriere (STT) → recomandare")
    au = st.file_uploader("Încarcă un fișier audio (mp3/wav/m4a)", type=["mp3","wav","m4a"])
    run_voice = st.button("▶️ Transcrie & Recomandă")

    if run_voice and au is not None:
        tmp_dir = "uploads"
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_path = os.path.join(tmp_dir, au.name)
        with open(tmp_path, "wb") as f:
            f.write(au.read())

        text = transcribe_audio(tmp_path)
        if not text:
            st.error("Nu am reușit transcrierea audio.")
        else:
            st.info(f"Transcriere: {text}")
            ok, reason = check_moderation(text)
            if not ok:
                st.error("Mesajul transcris a fost blocat de Moderation API.")
            else:
                if reason:
                    st.info(reason)
                try:
                    result = recommend_and_summarize(text, retriever=retr)
                    st.subheader("Recomandare (din voce)")
                    answer = result.get("answer", "").strip()
                    if answer:
                        st.markdown(answer)
                        mp3 = synthesize_tts(answer)
                        if mp3:
                            st.audio(mp3, format="audio/mp3")
                    with st.expander("📎 Documente regăsite (top 5)", expanded=False):
                        for i, d in enumerate(result.get("retrieved", []), start=1):
                            themes = d.get("themes", "")
                            st.markdown(f"**{i}. {d['title']}** — teme: {themes}")
                except Exception as e:
                    st.error(f"Eroare în recomandare (voice): {e}")
    elif run_voice and au is None:
        st.warning("Te rog încarcă un fișier audio.")

with tab_image:
    st.markdown("### 🖼️ Generează copertă sugestivă pentru un titlu")
    title_for_cover = st.text_input("Titlul exact al cărții", key="cover_title")
    themes_hint = st.text_input("Teme (optional, ajută la compoziție)", key="cover_themes")
    style = st.selectbox(
        "Stil",
        ["ilustrație modernă, luminoasă", "acvarelă minimalistă", "retro vintage", "dark fantasy", "sci-fi neon"],
        index=0
    )
    gen = st.button("🎨 Generează copertă")

    if gen:
        if not title_for_cover.strip():
            st.warning("Completează titlul.")
        else:
            path = generate_cover(title_for_cover, themes_hint, style)
            if path and os.path.exists(path):
                st.image(path, caption=os.path.basename(path), use_column_width=True)
            else:
                st.error("Nu am putut genera imaginea (verifică quota / modelul).")
