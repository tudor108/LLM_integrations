from __future__ import annotations
from typing import Dict, Any, List
from openai import OpenAI
from src.config import SETTINGS
from src.rag.retriever import HybridRetriever
from src.tools.summary_tool import get_summary_by_title

client = OpenAI(api_key=SETTINGS.openai_api_key)

TOOL_SCHEMA = [
    {
        "name": "get_summary_by_title",
        "type": "function",
        "function": {
            "name": "get_summary_by_title",
            "description": "Returnează rezumatul complet pentru titlul exact al cărții (trebuie să fie din candidați).",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Titlul exact al cărții selectate."}
                },
                "required": ["title"],
            },
        },
    }
]

def _collect_text(resp) -> List[str]:
    out_texts: List[str] = []
    for out in getattr(resp, "output", []):
        if getattr(out, "type", "") == "message":
            for c in getattr(out, "content", []):
                if getattr(c, "type", "") in ("output_text", "summary_text"):
                    out_texts.append(getattr(c, "text", ""))
    return out_texts

def _collect_tool_calls(resp):
    calls = []
    for out in getattr(resp, "output", []):
        if getattr(out, "type", "") == "tool_call":
            name = getattr(out, "name", None) or getattr(out, "tool_name", None)
            args = getattr(out, "arguments", {}) or {}
            calls.append({"name": name, "arguments": args})
    return calls

def _format_answer(title: str, why: str, summary: str) -> str:
    parts = [
        f"**Recomandare:** {title}",
        f"**De ce:** {why.strip() or 'Potrivire bună cu preferințele tale.'}",
        f"**Rezumat:** {summary.strip() or 'Nu am găsit rezumatul.'}",
    ]
    return "\n\n".join(parts)

def recommend_and_summarize(user_query: str, retriever: HybridRetriever) -> Dict[str, Any]:
    # 1) RAG
    top = retriever.hybrid_search(user_query, k=5)
    candidates_text = "\n".join([f"- {c['title']} | teme: {c.get('themes','')}" for c in top]) or "(fără candidați)"

    # 2) Prompt
    system_prompt = (
        "Ești SmartLibrarian, un asistent care recomandă cărți în română.\n"
        "Primești candidați din RAG. Alege UN SINGUR titlu din listă și explică pe scurt DE CE.\n"
        "Apoi apelează tool-ul get_summary_by_title(title) pentru rezumatul complet.\n"
        "Formatează mental răspunsul final ca:\n"
        "• Recomandare: <titlu>\n"
        "• De ce: <2–3 motive>\n"
        "• Rezumat: <rezumat din tool>\n"
        "Nu inventa titluri care nu apar în listă."
    )
    messages = [
        {"role": "system", "content": [{"type": "input_text", "text": system_prompt}]},
        {"role": "user",   "content": [{"type": "input_text", "text": f"Preferință: {user_query}\nCandidați:\n{candidates_text}"}]},
    ]

    # 3) Primul apel
    resp = client.responses.create(
        model=SETTINGS.chat_model,
        input=messages,
        tools=TOOL_SCHEMA,
        tool_choice="auto",
    )

    final_texts = _collect_text(resp)
    calls = _collect_tool_calls(resp)

    # 3a) Dacă a chemat tool-ul -> trimite output-ul tool-ului înapoi
    if calls:
        for call in calls:
            if call["name"] == "get_summary_by_title":
                sel_title = call["arguments"].get("title", "")
                # fallback: dacă modelul a greșit titlul, ia top-1 din RAG
                if not sel_title and top:
                    sel_title = top[0]["title"]
                summary = get_summary_by_title(sel_title)

                follow = client.responses.create(
                    model=SETTINGS.chat_model,
                    input=messages + [
                        {
                            "role": "tool",
                            # toleranță pentru SDK-uri diferite:
                            "tool_name": "get_summary_by_title",
                            "name": "get_summary_by_title",
                            "content": [{"type": "output_text", "text": summary}],
                        }
                    ],
                )
                final_texts = _collect_text(follow)

                # dacă încă nu avem text final, formăm manual răspunsul
                if not final_texts:
                    why = f"Se potrivește cu preferința ta («{user_query}»)."
                    answer = _format_answer(sel_title, why, summary)
                    return {"retrieved": top, "answer": answer}

    # 3b) Dacă NU a chemat tool-ul sau nu a livrat text → fallback determinist
    if not final_texts:
        if top:
            sel = top[0]
            sel_title = sel["title"]
            summary = get_summary_by_title(sel_title)
            why = (
                "Se potrivește cel mai bine cu temele căutate."
                if not user_query.strip() else
                f"Se potrivește cu preferința ta («{user_query}»)."
            )
            answer = _format_answer(sel_title, why, summary)
            return {"retrieved": top, "answer": answer}
        else:
            return {"retrieved": [], "answer": "Nu am găsit cărți potrivite în colecție."}

    # 4) Cazul fericit: avem text final din model
    return {"retrieved": top, "answer": "\n".join([t for t in final_texts if t]).strip()}
