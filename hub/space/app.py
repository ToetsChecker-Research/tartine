"""Boterham op Hugging Face Spaces: twee vaste taken, geen vrije chat.

Waarom geen chatvenster
-----------------------
Boterham is een model van 0,5 miljard parameters dat getraind is om met een
tekst in de prompt te werken. Een open chatvenster laat vooral zien wat het
niet kan (wereldkennis, gesprek, code), en dat is niet wat het model is. Deze
Space biedt daarom alleen de twee taken waar het voor gemaakt is, met precies
de opdracht waarop het getraind en gemeten is:

- een vraag over een tekst die je zelf plakt;
- een samenvatting van die tekst.

De gebruiker schrijft alleen de tekst en de vraag. De opdracht eromheen ligt
vast, zodat het model nooit een vorm ziet die het niet kent.

Controle achteraf
-----------------
Dezelfde regel als in de dataset: wat niet te controleren valt, gaat er niet
uit. Een antwoord op een leesvraag moet letterlijk in de tekst staan; staat
het er niet in, dan toont de Space "Ik weet dit niet." in plaats van iets dat
het model erbij verzonnen heeft. Een samenvatting moet uit woorden van de
tekst bestaan. Gemeten op 13-11-2026: zonder deze controle kwam op vrije
invoer onder meer "10.000 vierkante kilometer" als antwoord op de vraag hoe
diep de Waddenzee is.
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("BOTERHAM_MODEL", "ToetsChecker-Research/boterham")
REVISIE = os.environ.get("BOTERHAM_REVISIE") or None
CONTEXT = 2048

# De opdrachten waarop het model getraind en gemeten is (data/vormen in de
# projectrepo). De leesvraag is de canonieke vorm uit qa-sjabloon.txt, de
# samenvatting de vorm van WikiLingua-nl in EuroEval, ook met de tekst op
# één regel, zoals de documenten van WikiLingua.
LEESVRAAG = ("Beantwoord de vraag uitsluitend op basis van de tekst. Staat het "
             "antwoord er niet in, antwoord dan precies: Ik weet dit niet.\n\n"
             "Tekst: {tekst}\n\nVraag: {vraag}")
SAMENVATTING = ("Document: {tekst}\n\n"
                "Schrijf een samenvatting van het bovenstaande document.")
WEET_NIET = "Ik weet dit niet."

MAX_TEKENS = 6000
MAX_TEKENS_TEKST = f"{MAX_TEKENS:,}".replace(",", ".")
MIN_TEKENS_SAMENVATTING = 300
MAX_TEKENS_VRAAG = 300
NIEUW_LEESVRAAG = 64
NIEUW_SAMENVATTING = 200

# Veelvoorkomende Nederlandse woorden. In Nederlandse lopende tekst is
# ongeveer een kwart van de woorden er een van; in Engelse tekst een paar
# procent. Het model is op Nederlands getraind, dus andere talen gaan terug.
NL_WOORDEN = frozenset(
    "de het een en van in is dat op te zijn met voor niet aan er om ook als "
    "bij of door maar naar dan wordt worden u je jij we wij ze zij hij die dit "
    "deze wat wie heeft hebben kan kunnen moet mag uit over nog geen al meer "
    "tot hun haar zich na was waren werd".split())

torch.set_num_threads(max(1, os.cpu_count() or 1))
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISIE)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, revision=REVISIE, dtype=torch.float32).eval()
EINDE = tokenizer.convert_tokens_to_ids("<|einde|>")
SLOT = threading.Lock()


# --------------------------------------------------------------------------
# Hulpjes
# --------------------------------------------------------------------------

def plat(tekst: str) -> str:
    """Alles op één regel. Met witregels erin neemt het model bij een
    leesvraag vaak een hele alinea over in plaats van het antwoord."""
    return " ".join(tekst.replace(" ", " ").split())


def woorden(tekst: str) -> list[str]:
    return re.findall(r"[a-zà-ÿ]+", tekst.lower())


def is_nederlands(tekst: str) -> bool:
    w = woorden(tekst)
    if len(w) < 20:
        return True
    return sum(x in NL_WOORDEN for x in w) / len(w) >= 0.12


def genereer(opdracht: str, nieuw: int) -> str:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": opdracht}],
        tokenize=False, add_generation_prompt=True)
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    if ids.shape[1] + nieuw > CONTEXT:
        raise gr.Error("Deze tekst is te lang voor Boterham. Maak hem korter.")
    with SLOT, torch.inference_mode():
        uit = model.generate(ids, max_new_tokens=nieuw, do_sample=False,
                             eos_token_id=EINDE, pad_token_id=tokenizer.pad_token_id,
                             repetition_penalty=1.0)
    ruw = tokenizer.decode(uit[0, ids.shape[1]:], skip_special_tokens=False)
    return ruw.split("<|einde_denken|>")[-1].split("<|einde|>")[0].strip()


def vind(antwoord: str, tekst: str) -> re.Match | None:
    """Waar het antwoord letterlijk in de tekst staat, ongeacht hoofdletters,
    witruimte en een punt aan het eind."""
    kern = antwoord.strip().rstrip(".!?,;:").strip()
    if not kern:
        return None
    patroon = r"\s+".join(re.escape(d) for d in kern.split())
    return re.search(patroon, tekst, flags=re.IGNORECASE)


def controleer_invoer(tekst: str, minimum: int = 1) -> str:
    tekst = (tekst or "").strip()
    if len(tekst) < minimum:
        raise gr.Error(f"Plak een tekst van minstens {minimum} tekens.")
    if len(tekst) > MAX_TEKENS:
        raise gr.Error(f"Boterham kan maximaal {MAX_TEKENS_TEKST} tekens aan.")
    if not is_nederlands(tekst):
        raise gr.Error("Boterham werkt met Nederlandse tekst.")
    return tekst


# --------------------------------------------------------------------------
# De twee taken
# --------------------------------------------------------------------------

def leesvraag(tekst: str, vraag: str):
    tekst = plat(controleer_invoer(tekst))
    vraag = plat(vraag or "")
    if not vraag:
        raise gr.Error("Stel een vraag over de tekst.")
    if len(vraag) > MAX_TEKENS_VRAAG:
        raise gr.Error("Houd de vraag korter.")

    antwoord = genereer(LEESVRAAG.format(tekst=tekst, vraag=vraag), NIEUW_LEESVRAAG)
    treffer = None if antwoord == WEET_NIET else vind(antwoord, tekst)
    if treffer is None:
        return WEET_NIET, gr.update(value=None, visible=False)

    # Het stuk tekst rond het antwoord, met het antwoord gemarkeerd.
    punt = tekst.rfind(". ", 0, max(0, treffer.start() - 200))
    begin = 0 if punt == -1 else punt + 2
    eind = tekst.find(". ", treffer.end() + 200)
    eind = len(tekst) if eind == -1 else eind + 1
    stukken = [
        ("…" if begin > 0 else "") + tekst[begin:treffer.start()],
        treffer.group(0),
        tekst[treffer.end():eind] + ("…" if eind < len(tekst) else ""),
    ]
    markering = [(stukken[0], None), (stukken[1], "antwoord"), (stukken[2], None)]
    return treffer.group(0), gr.update(value=markering, visible=True)


def samenvatting(tekst: str) -> str:
    tekst = controleer_invoer(tekst, MIN_TEKENS_SAMENVATTING)
    uit = genereer(SAMENVATTING.format(tekst=plat(tekst)),
                   NIEUW_SAMENVATTING)
    bron = set(woorden(tekst))
    eigen = [w for w in woorden(uit) if len(w) >= 4]
    if (not uit or len(uit) >= len(tekst)
            or (eigen and sum(w in bron for w in eigen) / len(eigen) < 0.85)):
        return "Deze tekst kan Boterham niet goed samenvatten."
    return uit


# --------------------------------------------------------------------------
# Scherm
# --------------------------------------------------------------------------

VOORBEELDEN = json.loads(
    (Path(__file__).with_name("voorbeelden.json")).read_text(encoding="utf-8"))
RIJLES = VOORBEELDEN["rijles"]["text"]
SNELWEG = VOORBEELDEN["snelweg"]["text"]

CSS = """
:root, .dark {
  --boterham-pagina: #f4f2ec;
  --boterham-kaart: #ffffff;
  --boterham-inkt: #0b0b0b;
  --boterham-grijs: #52514e;
  --boterham-vaal: #898781;
  --boterham-merk: #1a5aa8;
  --boterham-merk-zacht: #cde2fb;
}
.gradio-container { background: var(--boterham-pagina) !important; max-width: 1040px !important; }
.kop h1 { font-size: 2rem; font-weight: 700; color: var(--boterham-inkt); margin: 0; }
.kop p { color: var(--boterham-grijs); margin: .25rem 0 0; }
.voet { color: var(--boterham-vaal); font-size: .85rem; }
.voet a { color: var(--boterham-grijs); }
"""

THEMA = gr.themes.Base(
    primary_hue=gr.themes.Color(
        c50="#eef5fd", c100="#cde2fb", c200="#a8cbf3", c300="#6fa6ea",
        c400="#5598e7", c500="#2a78d6", c600="#1a5aa8", c700="#154b8c",
        c800="#0d3a73", c900="#0a2d5a", c950="#071f3f"),
    neutral_hue="stone",
    radius_size=gr.themes.Size(xxs="4px", xs="6px", sm="10px", md="15px",
                               lg="15px", xl="20px", xxl="24px"),
    font=[gr.themes.Font("Segoe UI"), gr.themes.Font("system-ui"), gr.themes.Font("sans-serif")],
).set(
    body_background_fill="var(--boterham-pagina)",
    block_background_fill="var(--boterham-kaart)",
    block_border_width="0px",
    input_background_fill="var(--boterham-pagina)",
    button_primary_background_fill="var(--boterham-merk)",
    button_primary_background_fill_hover="#154b8c",
    button_primary_text_color="#ffffff",
)

with gr.Blocks(title="Boterham") as demo:
    gr.HTML(
        '<div class="kop"><h1>Boterham</h1>'
        "<p>Een Nederlands taalmodel van 0,5 miljard parameters, getraind op "
        "open data. Plak een tekst en stel er een vraag over, of laat hem "
        "samenvatten.</p></div>")

    with gr.Tabs():
        with gr.Tab("Vraag over een tekst"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    lv_tekst = gr.Textbox(label="Tekst", lines=12, max_length=MAX_TEKENS,
                                          placeholder="Plak hier een Nederlandse tekst")
                    lv_vraag = gr.Textbox(label="Vraag", lines=1, max_length=MAX_TEKENS_VRAAG,
                                          placeholder="Bijvoorbeeld: Vanaf welke leeftijd mag je rijles nemen?")
                    lv_knop = gr.Button("Vraag het", variant="primary")
                with gr.Column(scale=2):
                    lv_antwoord = gr.Textbox(label="Antwoord", lines=2, interactive=False)
                    lv_plek = gr.HighlightedText(label="Waar het staat", visible=False,
                                                 show_legend=False,
                                                 color_map={"antwoord": "#cde2fb"})
            gr.Examples(
                [[RIJLES, "Vanaf welke leeftijd mag je rijles nemen?"],
                 [RIJLES, "Hoeveel kost een rijbewijs?"],
                 [SNELWEG, "Hoe hard mag je overdag op de snelweg?"]],
                inputs=[lv_tekst, lv_vraag], label="Voorbeelden (Rijksoverheid.nl, CC0)")
            lv_knop.click(leesvraag, [lv_tekst, lv_vraag], [lv_antwoord, lv_plek])
            lv_vraag.submit(leesvraag, [lv_tekst, lv_vraag], [lv_antwoord, lv_plek])

        with gr.Tab("Samenvatten"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    sv_tekst = gr.Textbox(label="Tekst", lines=14, max_length=MAX_TEKENS,
                                          placeholder="Plak hier een Nederlandse tekst")
                    sv_knop = gr.Button("Vat samen", variant="primary")
                with gr.Column(scale=2):
                    sv_uit = gr.Textbox(label="Samenvatting", lines=6, interactive=False)
            gr.Examples([[SNELWEG], [RIJLES]], inputs=[sv_tekst],
                        label="Voorbeelden (Rijksoverheid.nl, CC0)")
            sv_knop.click(samenvatting, [sv_tekst], [sv_uit])

    gr.HTML(
        '<p class="voet">Boterham antwoordt alleen met wat in jouw tekst staat. '
        "Staat het er niet in, dan zegt hij dat. Maximaal "
        f"{MAX_TEKENS_TEKST} tekens. "
        '<a href="https://huggingface.co/ToetsChecker-Research/boterham">Model en scores</a> · '
        '<a href="https://huggingface.co/datasets/ToetsChecker-Research/beleg">Dataset</a></p>')

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1, max_size=20).launch(theme=THEMA, css=CSS)
