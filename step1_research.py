import json
import os
from datetime import datetime
from pathlib import Path
from google import genai
from google.genai import types

ROOT = Path(__file__).parent
LEDGER_PATH = ROOT / "episodes_ledger.json"
OUT_JSON = ROOT / "build" / "current_episode.json"


def main():
    api_key = os.environ["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8")) if LEDGER_PATH.exists() else {"episodes": []}
    done_topics = [f"- {e.get('date')}: {e.get('title')} ({e.get('slug')})" for e in ledger.get("episodes", [])]
    done_str = "\n".join(done_topics) if done_topics else "Nessuno ancora."

    today = datetime.now().strftime("%Y-%m-%d")

    # 1) Research trending tech products in Italy using Google Search Grounding
    research_prompt = f"""Oggi è {today}. Sei il redattore capo del canale YouTube italiano "Simone Tech News".
Cerca sul web quali sono i prodotti tecnologici PIÙ CERCATI e desiderati in Italia questa settimana tra:
smartphone, smartwatch/smart ring, auto elettriche/tech, occhiali smart/AR, cuffie/audio, o i gadget tech più venduti.

NON ripetere nessuno di questi argomenti già trattati:
{done_str}

Scegli UN tema caldo da trasformare in una classifica Top 3 (dal 3° al 1° posto) con dati tecnici reali, prezzi aggiornati in euro, autonomia, punti di forza (PRO) e difetti reali (CONTRO).
Restituisci un report dettagliato e accurato in italiano con tutti i dati verificati."""

    research_resp = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=research_prompt,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())]
        ),
    )
    research_notes = research_resp.text

    # 2) Convert research into structured JSON for the 1080p video renderer + YouTube metadata
    schema_prompt = f"""Trasforma questa ricerca tech in un episodio strutturato JSON per il canale YouTube "Simone Tech News".
Data: {today}

RICERCA:
{research_notes}

REGOLE RIGIDE:
- Restituisci SOLO JSON valido (nessun markdown, nessun testo fuori dal JSON).
- `title`: max 92 caratteri, accattivante stile classifica/confronto SEO.
- `slug`: kebab-case breve senza spazi.
- `subtitle`: sottotitolo per la schermata di benvenuto (max 65 caratteri).
- `thumbnail_headline_top`: 2 parole grandi per la copertina (es. "SMARTPHONE TOP").
- `thumbnail_headline_bottom`: 2-3 parole grandi per la copertina (es. "TOP 3 2026").
- `thumbnail_subject`: breve descrizione in inglese del prodotto tech da mettere in primo piano nella copertina.
- `tags`: array di 12-15 tag SEO in italiano.
- `slides`: esattamente 9 schede (Intro trend, #3 scheda, #3 focus, #2 scheda, #2 focus, #1 scheda, #1 focus, Tabella testa a testa, I 3 premi finali), ciascuna con:
  - `duration_sec`: intero tra 24 e 28
  - `pexels_query`: 2-4 parole in inglese per cercare video stock tech pertinenti su Pexels
  - `badge`: stringa breve maiuscola (es. "POSIZIONE #3 • MIGLIOR QUALITÀ/PREZZO")
  - `title`: titolo scheda (max 34 caratteri)
  - `price_or_score`: es. "PREZZO: da 499 €  |  VOTO SIMONE TECH: 9.1 / 10"
  - `specs`: array di ESATTAMENTE 3 righe brevi (max 68 caratteri l'una, iniziando con "• ")
  - `pro`: inizia con "PRO: " (max 62 caratteri)
  - `con`: inizia con "CONTRO: " (max 62 caratteri)
  - `verdict`: max 72 caratteri
  - `voice_hook`: stringa breve di 1 frase naturale (max 150 caratteri) SOLO sulle schede chiave (indici 1, 3, 5, 7); stringa vuota "" sulle altre.
- `intro_voice`: 1 frase di benvenuto naturale su Simone Tech News (max 140 caratteri).
- `cta_voice_60s`: "Iscriviti subito a Simone Tech News e attiva la campanella per non perdere tutte le prossime news tech!"
- `description`: descrizione YouTube completa con riassunto, capitoli con timestamp e hashtag finali (#SimoneTechNews #Tech ...)."""

    json_resp = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=schema_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        ),
    )

    episode = json.loads(json_resp.text)
    episode["date"] = today

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(episode, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Step 1 OK] Generato episodio: {episode['title']} -> {OUT_JSON}")


if __name__ == "__main__":
    main()
