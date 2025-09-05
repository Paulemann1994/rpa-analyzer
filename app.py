# app.py — RPA-Potenzial-Analyzer (stabil + Quality-of-Life-Features)
# -------------------------------------------------------------
# Zweck: In 5–10 Minuten pro Prozess grob bewerten, ob sich RPA lohnt
# Stack: Streamlit + (optional) OpenAI nur für Kurzbegründung
# Logo: wird aus ./assets/ oder ./asset/ geladen (z. B. assets/essen_logo_png)
# -------------------------------------------------------------

import os
import math
import base64
import datetime as dt
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
# --- Simple App Login (nur für Demo, kein Produktions-Auth) ---
# Nutzer aus Cloud-Secrets laden (oder leer, wenn keine gesetzt sind)
USERS = dict(st.secrets.get("USERS", {}))  # erwartet: { "user": "pass", ... }

# Optionaler Fallback: Einzel-User über Secrets/ENV (wenn du willst)
APP_USER = st.secrets.get("APP_USER", os.getenv("APP_USER"))
APP_PASS = st.secrets.get("APP_PASSWORD", os.getenv("APP_PASSWORD"))
if APP_USER and APP_PASS and APP_USER not in USERS:
    USERS[APP_USER] = str(APP_PASS)

def _login_gate():
    """Zeigt Login nur, wenn mindestens 1 User konfiguriert ist."""
    if not USERS:
        # Kein Login konfiguriert -> Demo ohne Schutz (z. B. lokal)
        return
    if "auth_ok" not in st.session_state:
        st.session_state.auth_ok = False

    if not st.session_state.auth_ok:
        st.title("🔒 Zugang")
        col1, col2 = st.columns([1,1])
        with col1:
            u = st.text_input("Benutzername")
        with col2:
            p = st.text_input("Passwort", type="password")
        if st.button("Anmelden", type="primary", use_container_width=True):
            if u in USERS and str(USERS[u]) == str(p):
                st.session_state.auth_ok = True
            else:
                st.error("Ungültige Anmeldedaten.")
        st.stop()  # verhindert, dass die App ohne Login rendert

_login_gate()
# --- ab hier läuft deine App normal weiter ---

# Optional: OpenAI für Kurzbegründung / Risikoableitung
try:
    from openai import OpenAI
    _openai_available = True
except Exception:
    _openai_available = False



# ----------------------- Utility & Domain Logic -----------------------
DIMENSIONS = [
    "Volumen",             # Anzahl Vorgänge / Monat
    "Regelbasiertheit",    # 0–100 (hoch = gut für RPA)
    "Medienbrüche",        # 0–5 (hoch = mehr Potenzial, aber auch Aufwand)
    "Systemanzahl",        # 1–10 (viel = Integrationsaufwand)
    "Ausnahmenquote",      # 0–100 % (niedrig = gut für RPA)
    "Datenqualität",       # 0–100 % (hoch = gut für RPA)
]

DEFAULT_WEIGHTS = {
    "Volumen": 0.20,
    "Regelbasiertheit": 0.25,
    "Medienbrüche": 0.15,
    "Systemanzahl": 0.10,
    "Ausnahmenquote": 0.15,
    "Datenqualität": 0.15,
}

# ---- Logo-Unterstützung (assets/ oder asset/) ----
ASSET_DIRS = ["assets", "asset", "."]
LOGO_CANDIDATES = [
    "essen_logo_png",  # dein Dateiname
    "essen_logo.png",
    "stadt_essen.png",
    "logo_essen.png",
    "logo.png",
]

def _find_logo_path() -> Optional[str]:
    for d in ASSET_DIRS:
        for name in LOGO_CANDIDATES:
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
        try:
            for fname in os.listdir(d):  # Fallback: erstes File mit Präfix
                if fname.lower().startswith("essen_logo"):
                    return os.path.join(d, fname)
        except Exception:
            pass
    return None


def _img_b64(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception:
        return None


def normalize_weights(ws: Dict[str, float]) -> Dict[str, float]:
    s = sum(max(w, 0.0) for w in ws.values()) or 1.0
    return {k: max(v, 0.0) / s for k, v in ws.items()}


@dataclass
class Inputs:
    beschreibung: str
    volume_pm: int
    regel: int
    medien: int
    systeme: int
    ausnahmen: int
    datenqual: int
    # ROI-Parameter
    zeitersparnis_min: float
    haeufigkeit_pm: int
    stundensatz: float
    einmalaufwand: float
    lauf_monat: float


def dimension_scores(i: Inputs) -> Dict[str, float]:
    # Alle Scores 0–100
    scores: Dict[str, float] = {}

    # Volumen: 0–100 linear (0 -> 0, 1000+ -> ~100)
    vol_score = min(i.volume_pm / 1000 * 100, 100)
    scores["Volumen"] = vol_score

    # Regelbasiertheit: direkt
    scores["Regelbasiertheit"] = float(i.regel)

    # Medienbrüche: 0–5 -> transformieren (mehr Brüche = mehr Hebel)
    scores["Medienbrüche"] = min(i.medien / 5 * 100, 100)

    # Systemanzahl: 1–10 -> sweet spot 2–5 (Glockenform, Maximum bei 4)
    x = max(1, min(i.systeme, 10))
    peak = 4
    width = 3
    sys_score = max(0, 100 * math.exp(-((x - peak) ** 2) / (2 * width ** 2)))
    scores["Systemanzahl"] = sys_score

    # Ausnahmenquote: niedriger ist besser
    scores["Ausnahmenquote"] = max(0, 100 - i.ausnahmen)

    # Datenqualität: direkt
    scores["Datenqualität"] = float(i.datenqual)

    return scores


def overall_score(scores: Dict[str, float], weights: Dict[str, float]) -> float:
    w = normalize_weights(weights)
    return sum(scores[k] * w.get(k, 0.0) for k in scores)


def roi_peilung(i: Inputs) -> Tuple[float, float, float, float]:
    """Return (monatlicher_BruttoNutzen, monatlicher_NettoNutzen, amort_monate, jahres_roi_prozent)."""
    brutto = (i.zeitersparnis_min / 60.0) * i.stundensatz * i.haeufigkeit_pm
    netto = brutto - i.lauf_monat
    amort = math.inf if netto <= 0 else i.einmalaufwand / netto
    jahres_roi = 0.0
    if i.einmalaufwand > 0:
        jahres_roi = ((netto * 12) - i.einmalaufwand) / i.einmalaufwand * 100
    return brutto, netto, amort, jahres_roi


def traffic_light(score: float, amort: float) -> str:
    if score >= 70 and amort <= 12:
        return "GRÜN — Pilotkandidat"
    if score >= 55 and amort <= 18:
        return "GELB — genauer prüfen"
    return "ROT — aktuell nicht sinnvoll"


def derive_risks_and_reqs(i: Inputs, scores: Dict[str, float]) -> Dict[str, list]:
    risks: list = []
    reqs: list = []
    if i.ausnahmen > 30:
        risks.append("Hohe Ausnahmenquote → Sonderfälle/Fehlerpfade klären")
        reqs.append("Ausnahme-Klassifikation & Behandlungskonzept")
    if i.datenqual < 70:
        risks.append("Datenqualität niedrig → Validierungen/Qualitätsregeln nötig")
        reqs.append("Datenprüfungen & Plausibilitäten im Bot")
    if i.medien >= 3:
        risks.append("Viele Medienbrüche → Eingangskanäle standardisieren (E-Mail/Formulare)")
        reqs.append("Standardformate & Schnittstellen abstimmen")
    if i.systeme >= 6:
        risks.append("Viele Systeme → Orchestrierung & Rechtekonzept komplex")
        reqs.append("Servicekonten, Rollen, technische User, Logging")
    if i.volume_pm < 50:
        risks.append("Niedriges Volumen → Nutzen ggf. begrenzt")
        reqs.append("Alternativen prüfen (Makro, Formularanpassung)")
    return {"risks": risks, "reqs": reqs}


def llm_short_justification(description: str, scores: Dict[str, float], overall: float) -> str:
    """Erzeuge 3–5 Sätze Begründung via LLM (optional)."""
    if not _openai_available:
        return "(OpenAI-Paket nicht installiert – Begründung übersprungen)"

    # API-Key: erst ENV, dann ggf. Streamlit-Secrets als Fallback
    api_key = os.getenv("OPENAI_API_KEY")
    try:
        if not api_key and hasattr(st, "secrets") and "OPENAI_API_KEY" in st.secrets:
            api_key = st.secrets["OPENAI_API_KEY"]
            os.environ.setdefault("OPENAI_API_KEY", str(api_key))
    except Exception:
        pass

    if not api_key:
        return "(Kein OPENAI_API_KEY gesetzt – Begründung übersprungen)"

    try:
        client = OpenAI()
        prompt_lines = [
            "Du bist KI-Koordinator in einer deutschen Verwaltung.",
            "Aufgabe: Formuliere eine knappe Begründung (3–5 Sätze), ob sich RPA lohnt.",
            "Gegeben sind:",
            f'- Prozessbeschreibung: "{description}"',
            f"- Dimensions-Scores (0–100): {scores}",
            f"- Gesamt-Score: {overall:.1f}",
            "Schreibe sachlich, bürgernah, ohne Buzzwords. Nenne konkrete Gründe (z. B. Volumen, Regelbasiertheit)",
            "und eine Empfehlung (Pilot ja/nein, was fehlt).",
        ]
        prompt = "\n".join(prompt_lines)
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=220,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"(LLM-Call fehlgeschlagen: {e})"


# ------------------------------ UI ------------------------------
_logo_path = _find_logo_path()
_page_icon = _logo_path if _logo_path else "🤖"

st.set_page_config(
    page_title="RPA-Potenzial-Analyzer (Demo)",
    page_icon=_page_icon,
    layout="wide",
)

# Kopfbereich mit Logo
_logo_b64 = _img_b64(_logo_path) if _logo_path else None
logo_html = (
    f"<img src='data:image/png;base64,{_logo_b64}' alt='Stadt Essen' "
    "style='height:26px; vertical-align:middle; margin-right:10px;'>"
    if _logo_b64 else ""
)

header_html = (
    "<div style='position:sticky; top:0; z-index:999; background:#0a61c1; color:white; padding:10px 14px; "
    "border-radius:8px; margin-bottom:8px; display:flex; align-items:center;'>"
    + logo_html +
    "<b>Demo · intern · Stadt Essen – KI-Labor</b> · Diese Anwendung ist ein Prototyp und ersetzt keine Rechts- oder Fachprüfung."
    "</div>"
)
st.markdown(header_html, unsafe_allow_html=True)

# Titel + Hilfe-Button
if "show_help" not in st.session_state:
    st.session_state.show_help = False

col_title, col_help = st.columns([0.78, 0.22])
with col_title:
    st.markdown(
        "### 🤖 RPA-Potenzial-Analyzer (Demo)\n"
        "*Prototyp für schnelle Erstbewertung (5–10 Minuten). Keine personenbezogenen Daten eingeben.*"
    )
with col_help:
    if st.button("❓ Hilfe / Anleitung", use_container_width=True):
        st.session_state.show_help = not st.session_state.show_help

# Sehr ausführlicher Hilfebereich (für fachfremde Nutzer)
def render_help() -> None:
    help_lines = [
        "#### Was bedeutet RPA?",
        "**RPA = Robotic Process Automation.** Gemeint sind **Software-Bots**, die **regelbasierte, wiederkehrende** Tätigkeiten in bestehenden Systemen ausführen (z. B. Daten übertragen, Formulare ausfüllen, Regeln prüfen). Keine physischen Roboter.",
        "",
        "—",
        "#### Wie benutze ich dieses Tool?",
        "1. Oben **kurz den Prozess** beschreiben (1–3 Sätze, ohne Personenbezug).",
        "2. Links die **Kennzahlen** einstellen (Volumen, Regelbasiertheit …).",
        "3. Rechts die **ROI-Parameter** angeben (Zeitersparnis, Stundensatz …).",
        "4. Ergebnis ansehen: **Heatmap**, **Gesamt-Score**, **Ampel**, **ROI**.",
        "5. Optional: **LLM-Kurzbegründung** aktivieren.",
        "6. **Nächste Schritte** besprechen / **Export** nutzen.",
        "",
        "—",
        "#### Alle Kennzahlen – einfach erklärt",
        "**Volumen/Monat** (Anzahl Fälle): Je mehr Fälle, desto größer der Nutzen. 0 → 0 Punkte, ab ~1000 → ~100 Punkte.",
        "**Regelbasiertheit (%)**: Wie gut lässt sich der Ablauf in klare Regeln fassen? 0–100 % direkt. Beispiel: Wenn Betreff = Antrag A ⇒ weiterleiten an Fachpostfach A.",
        "**Medienbrüche (0–5)**: Wechsel zwischen Medien/Formaten/Systemen (z. B. E-Mail → Excel → Fachverfahren). Mehr Brüche = mehr Automatisierungspotenzial, aber oft auch Mehraufwand.",
        "**Systemanzahl (1–10)**: Wie viele Systeme sind beteiligt? Optimal sind meist **2–5** (genug Hebel, noch beherrschbar). Sehr viele Systeme erhöhen Integrationsaufwand.",
        "**Ausnahmenquote (%)**: Anteil Sonder-/Fehlerfälle. **Niedriger ist besser** (Score = 100 − Ausnahmen%).",
        "**Datenqualität (%)**: Vollständigkeit/Korrektheit der Eingabedaten. **Höher ist besser** (0–100 % direkt).",
        "",
        "—",
        "#### Begriffserklärungen (Glossar)",
        "**regelbasiert**: Es reichen klare Wenn-Dann-Regeln; keine komplexe Sachbearbeitung nötig.",
        "**Medienbruch**: Manueller Wechsel des Mediums/Formats/Systems (z. B. PDF per E-Mail → Abtippen in Fachverfahren).",
        "**Amortisation**: Dauer, bis die einmaligen Kosten durch den monatlichen Netto-Nutzen ausgeglichen sind.",
        "**ROI**: Return on Investment; Verhältnis von Gewinn zu Investition (hier vereinfacht berechnet).",
        "",
        "—",
        "#### Gewichtungen",
        "Standard: Volumen 0,20 · Regelbasiertheit 0,25 · Medienbrüche 0,15 · Systemanzahl 0,10 · Ausnahmenquote 0,15 · Datenqualität 0,15.",
        "Du kannst die Gewichte im Expander anpassen; sie werden **automatisch normalisiert** (Summe = 1).",
        "Faustregel: Am Anfang eher **Regelbasiertheit + Volumen** höher gewichten.",
        "",
        "—",
        "#### ROI-Daumenpeilung (Einheiten prüfen!)",
        "- Brutto-Nutzen/Monat = (Zeitersparnis_min / 60) × Stundensatz × Häufigkeit/Monat",
        "- Netto-Nutzen/Monat = Brutto − laufende Kosten",
        "- Amortisation (Monate) = Einmalaufwand / Netto pro Monat",
        "- Jahres-ROI (%) ≈ ((Netto × 12) − Einmalaufwand) / Einmalaufwand × 100",
        "Beispiel: 2,5 Min × 45 €/h × 1.200/Monat ≈ 2.250 € Brutto; 350 € laufend ⇒ ~1.900 € Netto ⇒ 8.000 € amortisieren sich in ~4,2 Monaten.",
        "",
        "—",
        "#### Ampel (Interpretation)",
        "- Grün: Gesamt-Score ≥ 70 und Amortisation ≤ 12 Monate → Pilotkandidat.",
        "- Gelb: Gesamt-Score ≥ 55 und Amortisation ≤ 18 Monate → genauer prüfen.",
        "- Rot: sonst → aktuell kein guter Kandidat.",
        "",
        "—",
        "#### Typische Stolpersteine & Tipps",
        "- Ausnahmen unterschätzt → vorab Top-5 Sonderfälle sammeln.",
        "- Datenqualität überschätzt → Validierungsregeln im Bot einplanen.",
        "- Berechtigungen vergessen → Servicekonten/Rollen frühzeitig klären.",
        "- Medienbrüche reduzieren (Templates/Formulare abstimmen) steigert Erfolg.",
        "",
        "—",
        "#### Datenschutz (Kurz) — Bitte NICHT eingeben:",
        "- Personenbezogene Daten (Name, Adresse, E-Mail, Aktenzeichen, Kennzeichen …)",
        "- Besondere Kategorien (Gesundheit, Religion, Ethnie, politische Meinung, Gewerkschaft, Biometrie, Sexualleben)",
        "- Straf-/Ordnungswidrigkeitendaten; Verschlusssachen; Passwörter/Zugangsdaten",
        "Nutze stattdessen anonymisierte Beispiele (z. B. [Name], [Az.]).",
    ]
    st.expander("**Ausführliche Anleitung, Erklärungen & Glossar**", expanded=True).markdown("\n".join(help_lines))

if st.session_state.show_help:
    render_help()

# Presets für schnelles Testen
presets = {
    "E-Mail-Postfach triagieren": Inputs(
        beschreibung="Eingehende E-Mails mit Anliegenklassifikation und Weiterleitung an Fachpostfächer.",
        volume_pm=1200, regel=85, medien=3, systeme=3, ausnahmen=15, datenqual=80,
        zeitersparnis_min=2.5, haeufigkeit_pm=1200, stundensatz=45.0, einmalaufwand=8000.0, lauf_monat=350.0,
    ),
    "Excel-Listen in Fachverfahren übertragen": Inputs(
        beschreibung="Monatliche Übernahme von Excel-Tabellen in das Fachverfahren mit Validierungen.",
        volume_pm=180, regel=75, medien=4, systeme=5, ausnahmen=20, datenqual=70,
        zeitersparnis_min=6.0, haeufigkeit_pm=180, stundensatz=45.0, einmalaufwand=12000.0, lauf_monat=450.0,
    ),
    "Abfragen für Statistik erstellen": Inputs(
        beschreibung="Ad-hoc Erstellen von Auswertungen aus mehreren Systemen mit manueller Nachbearbeitung.",
        volume_pm=40, regel=40, medien=2, systeme=6, ausnahmen=35, datenqual=60,
        zeitersparnis_min=20.0, haeufigkeit_pm=40, stundensatz=45.0, einmalaufwand=15000.0, lauf_monat=500.0,
    ),
}

# ---------------- Sidebar: Tools & Komfort ----------------
with st.sidebar:
    st.markdown("#### Schnellstart")
    preset_name = st.selectbox("Beispiel laden", ["— leer —"] + list(presets.keys()))

    # LLM-Status + Toggle
    llm_toggle = st.checkbox("LLM-Begründung aktivieren (OpenAI)", help="Erzeugt 3–5 Sätze Kurzbegründung per LLM.")
    key_present = bool(os.getenv("OPENAI_API_KEY") or (hasattr(st, "secrets") and "OPENAI_API_KEY" in st.secrets))
    st.caption(f"LLM bereit: {'ja' if (key_present and _openai_available and llm_toggle) else 'nein'}")

    # Notizen (optional) → fließen in Export ein
    if st.checkbox("Notizen in Export aufnehmen"):
        st.session_state.setdefault("_notes", "")
        st.session_state["_notes"] = st.text_area("Eigene Notizen", value=st.session_state.get("_notes", ""), height=100)

    # Zurücksetzen-Button
    if st.button("↺ Zurücksetzen", help="Alle Eingaben & Gewichte zurücksetzen"):
        st.session_state.clear()
        st.rerun()

# Voreinstellungen
if preset_name and preset_name != "— leer —":
    p = presets[preset_name]
else:
    p = Inputs(
        beschreibung="",
        volume_pm=0, regel=50, medien=2, systeme=3, ausnahmen=20, datenqual=70,
        zeitersparnis_min=5.0, haeufigkeit_pm=100, stundensatz=45.0, einmalaufwand=8000.0, lauf_monat=300.0,
    )

colL, colR = st.columns([0.57, 0.43])

with colL:
    st.subheader("1) Prozess & Parameter")
    beschreibung = st.text_area(
        "Kurze Prozessbeschreibung",
        value=p.beschreibung,
        height=110,
        placeholder="z. B. Eingangspost digitalisieren, klassifizieren und in Fachverfahren überführen …",
        help="1–3 Sätze, ohne personenbezogene Daten."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        volume_pm = st.number_input(
            "Volumen / Monat",
            min_value=0, max_value=100000, value=p.volume_pm, step=10,
            help="Anzahl Fälle pro Monat (z. B. 1200)."
        )
    with c2:
        regel = st.slider("Regelbasiertheit (%)", 0, 100, p.regel, help="Wie gut sind Schritte in klaren Regeln abbildbar?")
    with c3:
        medien = st.slider("Medienbrüche (0–5)", 0, 5, p.medien, help="Anzahl Format-/Systemwechsel im Ablauf.")

    c4, c5, c6 = st.columns(3)
    with c4:
        systeme = st.slider("Systemanzahl (1–10)", 1, 10, p.systeme, help="Wie viele Systeme sind involviert?")
    with c5:
        ausnahmen = st.slider("Ausnahmenquote (%)", 0, 100, p.ausnahmen, help="Anteil Sonder-/Fehlerfälle.")
    with c6:
        datenqual = st.slider("Datenqualität (%)", 0, 100, p.datenqual, help="Verfügbarkeit/Vollständigkeit/Korrektheit.")

    with st.expander("Gewichtungen (optional anpassen)"):
        w: Dict[str, float] = {}
        cA, cB, cC, cD, cE, cF = st.columns(6)
        w["Volumen"] = cA.number_input("Volumen", min_value=0.0, value=DEFAULT_WEIGHTS["Volumen"], step=0.05, help="Gewicht für Volumen (0–1)")
        w["Regelbasiertheit"] = cB.number_input("Regel", min_value=0.0, value=DEFAULT_WEIGHTS["Regelbasiertheit"], step=0.05, help="Gewicht für Regelbasiertheit")
        w["Medienbrüche"] = cC.number_input("Medien", min_value=0.0, value=DEFAULT_WEIGHTS["Medienbrüche"], step=0.05, help="Gewicht für Medienbrüche")
        w["Systemanzahl"] = cD.number_input("Systeme", min_value=0.0, value=DEFAULT_WEIGHTS["Systemanzahl"], step=0.05, help="Gewicht für Systemanzahl")
        w["Ausnahmenquote"] = cE.number_input("Ausnahmen", min_value=0.0, value=DEFAULT_WEIGHTS["Ausnahmenquote"], step=0.05, help="Gewicht für Ausnahmenquote")
        w["Datenqualität"] = cF.number_input("Datenqual.", min_value=0.0, value=DEFAULT_WEIGHTS["Datenqualität"], step=0.05, help="Gewicht für Datenqualität")
        w = normalize_weights(w)
        st.caption(
            ", ".join([f"{k}: {v:.2f}" for k, v in w.items()])
        )

with colR:
    st.subheader("2) ROI-Daumenpeilung")
    c7, c8 = st.columns(2)
    with c7:
        zeitersparnis_min = st.number_input("Zeitersparnis (Min/Vorgang)", min_value=0.0, value=p.zeitersparnis_min, step=0.5, help="z. B. 2.5")
        stundensatz = st.number_input("Stundensatz (€/h)", min_value=0.0, value=p.stundensatz, step=5.0, help="z. B. 45 €/h")
        lauf_monat = st.number_input("Laufende Kosten (€/Monat)", min_value=0.0, value=p.lauf_monat, step=50.0, help="z. B. Lizenz/Hosting")
    with c8:
        haeufigkeit_pm = st.number_input("Häufigkeit (Vorgänge/Monat)", min_value=0, value=p.haeufigkeit_pm, step=10, help="z. B. 1200")
        einmalaufwand = st.number_input("Einmalaufwand (€, PoC→Betrieb)", min_value=0.0, value=p.einmalaufwand, step=500.0, help="Projektaufwand bis stabiler Betrieb")

# --- Compute ---
inp = Inputs(
    beschreibung=beschreibung,
    volume_pm=volume_pm,
    regel=regel,
    medien=medien,
    systeme=systeme,
    ausnahmen=ausnahmen,
    datenqual=datenqual,
    zeitersparnis_min=zeitersparnis_min,
    haeufigkeit_pm=haeufigkeit_pm,
    stundensatz=stundensatz,
    einmalaufwand=einmalaufwand,
    lauf_monat=lauf_monat,
)

scores = dimension_scores(inp)
weights_effective = (locals().get("w") or DEFAULT_WEIGHTS)
score_total = overall_score(scores, weights_effective)
brutto, netto, amort, jahres_roi = roi_peilung(inp)

# --- Visuals ---
df = pd.DataFrame({"Dimension": list(scores.keys()), "Score": list(scores.values())})
colA, colB = st.columns([0.6, 0.4])
with colA:
    st.subheader("3) Heatmap & Scores")
    fig = go.Figure(data=go.Heatmap(
        z=[df["Score"].values],
        x=df["Dimension"],
        y=[""],
        zmin=0, zmax=100,
        colorbar=dict(title="Score"),
        showscale=True,
    ))
    fig.update_layout(height=180, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(df.style.format({"Score": "{:.1f}"}), use_container_width=True)

with colB:
    st.subheader("4) Ergebnis")
    ampel_text = traffic_light(score_total, amort)
    st.metric(label="Gesamt-RPA-Score", value=f"{score_total:.1f} / 100")
    st.metric(label="Monatlicher Netto-Nutzen", value=f"{netto:,.0f} €".replace(",", "."))
    amort_str = "∞" if math.isinf(amort) else f"{amort:.1f} Monate"
    st.metric(label="Amortisationszeit", value=amort_str)
    st.markdown(f"**Ampel:** {ampel_text}")

# --- Risiken & Voraussetzungen ---
rv = derive_risks_and_reqs(inp, scores)
st.subheader("5) Risiken & Voraussetzungen")
cols = st.columns(2)
with cols[0]:
    st.markdown("**Risiken (abgeleitet):**")
    if rv["risks"]:
        for r in rv["risks"]:
            st.write("- ", r)
    else:
        st.caption("Keine besonderen Risiken identifiziert.")
with cols[1]:
    st.markdown("**Voraussetzungen (abgeleitet):**")
    if rv["reqs"]:
        for r in rv["reqs"]:
            st.write("- ", r)
    else:
        st.caption("Keine besonderen Voraussetzungen identifiziert.")

# --- LLM-Begründung (optional) ---
if llm_toggle:
    st.subheader("6) Kurzbegründung (LLM)")
    begruendung = llm_short_justification(beschreibung, scores, score_total)
    st.write(begruendung)
else:
    begruendung = None

# ---------------- Sidebar: JSON-Export ----------------
with st.sidebar:
    st.markdown("---")
    st.markdown("#### Export / Wiederverwendung")
    input_state = {
        "beschreibung": beschreibung,
        "volume_pm": int(volume_pm),
        "regel": int(regel),
        "medien": int(medien),
        "systeme": int(systeme),
        "ausnahmen": int(ausnahmen),
        "datenqual": int(datenqual),
        "zeitersparnis_min": float(zeitersparnis_min),
        "haeufigkeit_pm": int(haeufigkeit_pm),
        "stundensatz": float(stundensatz),
        "einmalaufwand": float(einmalaufwand),
        "lauf_monat": float(lauf_monat),
        "weights": weights_effective,
    }
    import json as _json
    st.download_button(
        "💾 Einstellungen als JSON speichern",
        data=_json.dumps(input_state, indent=2),
        file_name="rpa_inputs.json",
        help="Speichert alle aktuellen Eingaben und Gewichte"
    )

# --- Next Steps ---
st.subheader("7) Nächste Schritte (To-do)")
next_steps = [
    "Proof of Concept (2–4 Wochen): kleiner Prozessausschnitt automatisieren",
    "Datenprobe & Ausnahmeanalyse (Top-5 Sonderfälle)",
    "Berechtigungen & technische User klären (Servicekonten)",
    "Schnittstellen / Formularformate abstimmen",
    "Fachkonzept (Ablauf, Eingaben/Outputs, Fehlerszenarien)",
]
st.markdown("\n".join([f"- {s}" for s in next_steps]))

# --- Export (robust, ohne Triple-Quotes) ---
st.subheader("Export")

scores_str = ", ".join([f"{k}: {v:.1f}" for k, v in scores.items()])
brutto_str = f"{brutto:,.0f} €".replace(",", ".")
netto_str = f"{netto:,.0f} €".replace(",", ".")
amort_export = "∞" if math.isinf(amort) else f"{amort:.1f} Monate"

lines: list[str] = []
lines.append("# RPA-Potenzial-Analyzer – Ergebnis")
lines.append(f"Datum: {dt.date.today().isoformat()}")
lines.append("")
lines.append(f"**Prozess:** {beschreibung or '—'}")
lines.append("")
lines.append(f"**Scores** (0–100): {scores_str}")
lines.append(f"**Gesamt-Score:** {score_total:.1f}/100")
lines.append(f"**Ampel:** {ampel_text}")
lines.append("")
lines.append("**ROI-Peilung**")
lines.append(f"Brutto-Nutzen/Monat: {brutto_str}")
lines.append(f"Netto-Nutzen/Monat: {netto_str}")
lines.append(f"Amortisationszeit: {amort_export}")
lines.append(f"Jahres-ROI: {jahres_roi:.0f} %")
lines.append("")
lines.append("**Risiken**")
lines.append("\n".join(['- ' + r for r in rv['risks']]) or "—")
lines.append("")
lines.append("**Voraussetzungen**")
lines.append("\n".join(['- ' + r for r in rv['reqs']]) or "—")
lines.append("")
lines.append("**Nächste Schritte**")
lines.append("\n".join(['- ' + s for s in next_steps]))

if begruendung:
    lines.append("")
    lines.append("**LLM-Kurzbegründung**")
    lines.append(begruendung)

notes = (st.session_state.get("_notes") or "").strip()
if notes:
    lines.append("")
    lines.append("**Eigene Notizen**")
    lines.append(notes)

summary_md = "\n".join(lines)

st.download_button(
    "📄 Ergebnis als Markdown laden",
    data=summary_md,
    file_name="rpa_potenzial_analyzer_ergebnis.md"
)

st.caption("Prototyp – keine Rechts-/Fachprüfung. Keine personenbezogenen Daten eingeben.")