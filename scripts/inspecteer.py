"""Een kleine webserver om de dataset mee te bekijken.

Waarom dit geen notebook of print-statement is
----------------------------------------------
De dataset is 1,4 miljoen documenten over tien bronnen, en de enige manier om
te weten of hij deugt is er zelf doorheen bladeren. Dat gaat niet met `head` op
een gzip van 1,9 GB, en het gaat ook niet met een steekproef die je één keer
print en dan kwijt bent.

Wat dit wel doet: één keer een index bouwen, en dan een pagina waar je per bron
en per categorie kunt kijken. Categorieen zijn wat er in de meta staat: vak,
niveau, woordsoort, taak, foutsoort, licentie.

Waarom een steekproef en niet alles
-----------------------------------
Gzip is niet doorzoekbaar: je kunt er niet naar byte 900.000.000 springen, je
moet er tot dat punt doorheen lezen. Bladeren door document 500.000 van
rechtspraak zou dus elke keer minuten kosten.

De index leest elk bestand één keer, telt alles, en bewaart per categorie een
willekeurige greep van `--per-categorie` documenten. Daarmee is de telling
volledig en de weergave een steekproef. Dat staat ook zo op het scherm, want een
steekproef die zich voordoet als het geheel is erger dan geen steekproef.

Gebruik
-------
    python scripts/inspecteer.py --bouw-index     eenmalig, of na nieuwe data
    python scripts/inspecteer.py                  start de server op :8000
"""

from __future__ import annotations

import gzip
import html
import json
import random
import sys
import urllib.parse
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.blokstore import BlokLezer, BlokSchrijver  # noqa: E402

CORPUS = ROOT / "data" / "corpus"
INSTRUCTIE = ROOT / "data" / "instructie"
INDEX = ROOT / "data" / "state" / "inspectie.json.gz"
# De volledige tekst van elk gegrepen document, apart van de index. Tot
# 05-09-2026 stond alleen `tekst[:4000]` in de index, en dus was elk lang
# artikel op het scherm afgekapt: precies bij de documenten waar je wilt kijken
# of het einde nog deugt (de staart met de voetnoten, de bijlagen, het dictum).
# Alles in de index zetten kan niet, die wordt in zijn geheel in het geheugen
# geladen. Een blokstore ernaast wel: opvragen kost één seek.
TEKSTEN = ROOT / "data" / "state" / "inspectie-tekst"

# Waar we op groeperen. Niet elk veld bestaat in elke bron; wat er niet is wordt
# overgeslagen. Volgorde bepaalt de volgorde op het scherm.
FACETTEN = ["taak", "soort", "niveau", "vak", "jaar", "license", "source",
            "woordsoorten", "correct", "uitgever", "licentie_conflict",
            "juiste_letter", "bron"]

TEKENS_PER_TOKEN = 4.766      # gemeten met onze eigen tokenizer op het corpus


# --------------------------------------------------------------------------
# Index bouwen
# --------------------------------------------------------------------------

def _facetten_van(doc: dict) -> dict[str, str]:
    """De categorieën van één document, plat."""
    uit: dict[str, str] = {}
    meta = doc.get("meta") or {}
    for veld in FACETTEN:
        waarde = doc.get(veld, meta.get(veld))
        if waarde is None or waarde == "":
            continue
        if isinstance(waarde, list):
            # woordsoorten is een lijst; we pakken de eerste, want een document
            # met drie woordsoorten hoort niet drie keer in de telling.
            if not waarde:
                continue
            waarde = waarde[0]
        if isinstance(waarde, bool):
            waarde = "ja" if waarde else "nee"
        waarde = str(waarde)
        if len(waarde) > 60:
            continue
        uit[veld] = waarde
    return uit


def _tekst_van(doc: dict) -> str:
    """De leesbare inhoud, of het nou een corpusdocument of een prompt is."""
    if "text" in doc:
        return doc["text"]
    if "prompt" in doc:
        return doc["prompt"] + "\n" + doc.get("antwoord", "")
    return json.dumps(doc, ensure_ascii=False)[:2000]


def bouw_index(per_categorie: int = 40, seed: int = 20260817) -> None:
    rng = random.Random(seed)
    bestanden = sorted(CORPUS.glob("*.jsonl.gz")) + sorted(INSTRUCTIE.glob("*.jsonl.gz"))
    index: dict = {"bronnen": {}, "per_categorie": per_categorie}
    # Alleen de documenten die na het samplen nog in een greep zitten gaan hier
    # in hun geheel in, en dat gebeurt pas als een bestand uit is. De eerste
    # versie schreef bij elk document meteen weg, "want een reservoir vervangt
    # toch onderweg". Dat kostte 21,8 GB voor een steekproef van vijftienduizend
    # documenten: er werd niet meer geschreven dan nodig, er werd álles
    # geschreven. De volle tekst blijft nu even in de emmer staan en gaat daarna
    # één keer naar schijf.
    schrijver = BlokSchrijver(TEKSTEN, niveau=4)

    for pad in bestanden:
        naam = pad.name.replace(".jsonl.gz", "")
        soort = "corpus" if pad.parent == CORPUS else "instructie"
        print(f"  {naam} ...", end="", flush=True)

        n = 0
        tekens = 0
        tellers: dict[str, Counter] = defaultdict(Counter)
        # Reservoir per (facet, waarde), zodat elke categorie zichtbaar wordt en
        # niet alleen de grootste.
        monsters: dict[str, list] = defaultdict(list)
        gezien: dict[str, int] = defaultdict(int)

        try:
            with gzip.open(pad, "rt", encoding="utf-8") as fh:
                for regel in fh:
                    try:
                        doc = json.loads(regel)
                    except Exception:
                        break
                    n += 1
                    tekst = _tekst_van(doc)
                    tekens += len(tekst)
                    facetten = _facetten_van(doc)
                    for veld, waarde in facetten.items():
                        tellers[veld][waarde] += 1

                    kort = {
                        "vol": tekst,
                        "tekens": len(tekst),
                        "facetten": facetten,
                        "url": doc.get("url", ""),
                        "id": doc.get("id", ""),
                        "antwoord": doc.get("antwoord", ""),
                    }
                    for veld, waarde in list(facetten.items()) + [("alles", "alles")]:
                        sleutel = f"{veld}={waarde}"
                        gezien[sleutel] += 1
                        emmer = monsters[sleutel]
                        if len(emmer) < per_categorie:
                            emmer.append(kort)
                        else:
                            j = rng.randrange(gezien[sleutel])
                            if j < per_categorie:
                                emmer[j] = kort
        except Exception as fout:
            print(f" overgeslagen ({fout})")
            continue

        # Nu pas naar schijf. Eén document kan in meer dan één emmer zitten (elk
        # facet heeft zijn eigen greep) en het is steeds hetzelfde woordenboek,
        # dus op `id()` ontdubbelen scheelt zowel schijf als een tweede nummer
        # voor dezelfde tekst.
        geschreven: set[int] = set()
        for emmer in monsters.values():
            for kort in emmer:
                if id(kort) in geschreven:
                    continue
                geschreven.add(id(kort))
                vol = kort.pop("vol", "")
                kort["nr"] = schrijver.schrijf({"t": vol})
                kort["tekst"] = vol[:2000]
                kort["afgekapt"] = len(vol) > 2000

        index["bronnen"][naam] = {
            "soort": soort,
            "bestand": str(pad.relative_to(ROOT)),
            "documenten": n,
            "tekens": tekens,
            "facetten": {v: dict(c.most_common(200)) for v, c in tellers.items()},
            "monsters": dict(monsters),
        }
        print(f" {n:,} documenten, {tekens:,} tekens")

    # Sluiten schrijft de tabel met beginposities weg. Zonder die tabel is het
    # .bin-bestand niet te lezen, hoe volledig het ook is.
    schrijver.sluit()
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(INDEX, "wt", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False)
    tekst_mb = TEKSTEN.with_suffix(".bin").stat().st_size / 1e6
    print(f"\nIndex geschreven: {INDEX} ({INDEX.stat().st_size / 1e6:.1f} MB)")
    print(f"Volledige teksten: {schrijver.n:,} documenten, {tekst_mb:.1f} MB")


# --------------------------------------------------------------------------
# De pagina's
# --------------------------------------------------------------------------

CSS = """
:root{--bg:#fbfaf7;--vlak:#fff;--rand:#e5e1d8;--tekst:#22201c;--zacht:#6b665c;
      --accent:#8a5a2b;--accentzacht:#f3ece2}
@media (prefers-color-scheme:dark){
 :root{--bg:#16150f;--vlak:#1e1d16;--rand:#332f24;--tekst:#eae6dc;--zacht:#9a9384;
       --accent:#d9a05b;--accentzacht:#2a2418}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tekst);
     font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
header{border-bottom:1px solid var(--rand);padding:14px 24px;position:sticky;top:0;
       background:var(--bg);z-index:2}
header b{font-size:16px}
header .pad{color:var(--zacht);font-size:13px;margin-left:10px}
main{max-width:1180px;margin:0 auto;padding:24px}
h1{font-size:22px;margin:0 0 4px}
h2{font-size:15px;margin:26px 0 10px;color:var(--zacht);font-weight:600;
   text-transform:uppercase;letter-spacing:.06em}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--rand)}
th{color:var(--zacht);font-weight:600;font-size:12px;text-transform:uppercase;
   letter-spacing:.05em}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.kaart{background:var(--vlak);border:1px solid var(--rand);border-radius:10px;
       padding:16px 18px;margin-bottom:12px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 2px}
.chip{background:var(--accentzacht);border:1px solid var(--rand);border-radius:999px;
      padding:2px 10px;font-size:12px;color:var(--tekst);white-space:nowrap}
.chip b{font-weight:600}
pre{white-space:pre-wrap;word-wrap:break-word;margin:8px 0 0;font-size:13.5px;
    line-height:1.55;font-family:ui-monospace,"SF Mono",Menlo,Consolas,monospace}
.zacht{color:var(--zacht);font-size:13px}
.balk{height:6px;background:var(--accentzacht);border-radius:3px;overflow:hidden}
.balk i{display:block;height:100%;background:var(--accent)}
.wolk a{display:inline-block;margin:0 8px 8px 0;font-size:13px}
form{margin:14px 0}
input[type=text]{width:min(420px,100%);padding:8px 12px;border:1px solid var(--rand);
  border-radius:8px;background:var(--vlak);color:var(--tekst);font-size:14px}
button{padding:8px 14px;border:1px solid var(--rand);border-radius:8px;
  background:var(--accentzacht);color:var(--tekst);font-size:14px;cursor:pointer}
mark{background:var(--accent);color:var(--bg);border-radius:2px;padding:0 2px}
"""


def pagina(titel: str, kruimel: str, body: str) -> bytes:
    return f"""<!doctype html><html lang="nl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(titel)} · boterham</title><style>{CSS}</style></head><body>
<header><b><a href="/">boterham</a></b><span class="pad">{kruimel}</span></header>
<main>{body}</main></body></html>""".encode("utf-8")


def getal(n) -> str:
    return f"{n:,}".replace(",", ".")


def overzicht(idx: dict) -> bytes:
    rijen = []
    for soort in ("corpus", "instructie"):
        bronnen = {k: v for k, v in idx["bronnen"].items() if v["soort"] == soort}
        if not bronnen:
            continue
        totaal_d = sum(b["documenten"] for b in bronnen.values())
        totaal_t = sum(b["tekens"] for b in bronnen.values())
        grootste = max((b["tekens"] for b in bronnen.values()), default=1)
        rijen.append(f"<h2>{soort}</h2><table><tr><th>bron</th><th class=n>documenten"
                     f"</th><th class=n>tekens</th><th class=n>~tokens</th>"
                     f"<th style='width:130px'>aandeel</th></tr>")
        for naam, b in sorted(bronnen.items(), key=lambda x: -x[1]["tekens"]):
            deel = 100 * b["tekens"] / grootste
            rijen.append(
                f"<tr><td><a href='/bron/{urllib.parse.quote(naam)}'>{html.escape(naam)}</a></td>"
                f"<td class=n>{getal(b['documenten'])}</td>"
                f"<td class=n>{getal(b['tekens'])}</td>"
                f"<td class=n>{b['tekens'] / TEKENS_PER_TOKEN / 1e6:.1f}M</td>"
                f"<td><div class=balk><i style='width:{deel:.1f}%'></i></div></td></tr>")
        rijen.append(f"<tr><td><b>totaal</b></td><td class=n><b>{getal(totaal_d)}</b></td>"
                     f"<td class=n><b>{getal(totaal_t)}</b></td>"
                     f"<td class=n><b>{totaal_t / TEKENS_PER_TOKEN / 1e9:.2f}B</b></td>"
                     f"<td></td></tr></table>")

    body = (f"<h1>Dataset</h1><p class=zacht>Tellingen zijn volledig. De documenten "
            f"die je te zien krijgt zijn een willekeurige greep van "
            f"{idx['per_categorie']} per categorie, want gzip laat geen springen "
            f"toe.</p>" + "".join(rijen))
    return pagina("Dataset", "", body)


def bronpagina(idx: dict, naam: str, veld: str | None, waarde: str | None,
               q: str | None) -> bytes:
    b = idx["bronnen"][naam]
    sleutel = f"{veld}={waarde}" if veld and waarde else "alles=alles"
    monsters = b["monsters"].get(sleutel, [])

    if q:
        laag = q.lower()
        monsters = [m for m in monsters if laag in m["tekst"].lower()]

    delen = [f"<h1>{html.escape(naam)}</h1>",
             f"<p class=zacht>{getal(b['documenten'])} documenten · "
             f"{getal(b['tekens'])} tekens · "
             f"{b['tekens'] / TEKENS_PER_TOKEN / 1e6:.1f}M tokens · "
             f"<code>{html.escape(b['bestand'])}</code></p>"]

    for facet, tellingen in b["facetten"].items():
        if len(tellingen) < 2:
            continue
        links = [f"<a href='/bron/{urllib.parse.quote(naam)}'>alles</a>"] if facet == veld else []
        for w, aantal in list(tellingen.items())[:60]:
            actief = " style='font-weight:700'" if (facet == veld and w == waarde) else ""
            links.append(
                f"<a{actief} href='/bron/{urllib.parse.quote(naam)}?facet="
                f"{urllib.parse.quote(facet)}&waarde={urllib.parse.quote(w)}'>"
                f"{html.escape(w)} <span class=zacht>{getal(aantal)}</span></a>")
        delen.append(f"<h2>{html.escape(facet)}</h2><div class=wolk>{' '.join(links)}</div>")

    delen.append(
        f"<form method=get action='/bron/{urllib.parse.quote(naam)}'>"
        f"<input type=hidden name=facet value='{html.escape(veld or '')}'>"
        f"<input type=hidden name=waarde value='{html.escape(waarde or '')}'>"
        f"<input type=text name=q placeholder='zoek in de getoonde greep' "
        f"value='{html.escape(q or '')}'> <button>zoek</button></form>")

    kop = (f"greep uit <b>{html.escape(veld)} = {html.escape(waarde)}</b>"
           if veld and waarde else "greep uit alles")
    delen.append(f"<h2>{kop} · {len(monsters)} getoond</h2>")

    for m in monsters:
        chips = " ".join(f"<span class=chip><b>{html.escape(k)}</b> {html.escape(v)}</span>"
                         for k, v in m["facetten"].items())
        tekst = html.escape(m["tekst"])
        if q:
            tekst = tekst.replace(html.escape(q), f"<mark>{html.escape(q)}</mark>")
        staart = ""
        if m["afgekapt"]:
            staart = (f" <a href='/tekst/{m['nr']}'>[volledig lezen, "
                      f"{getal(m['tekens'])} tekens]</a>"
                      if "nr" in m else
                      " <span class=zacht>[afgekapt; index is van vóór 05-09, "
                      "opnieuw bouwen met --bouw-index]</span>")
        link = (f" · <a href='{html.escape(m['url'])}' target=_blank>bron</a>"
                if m.get("url") else "")
        delen.append(f"<div class=kaart><div class=chips>{chips}</div>"
                     f"<div class=zacht>{getal(m['tekens'])} tekens{link}</div>"
                     f"<pre>{tekst}{staart}</pre></div>")

    if not monsters:
        delen.append("<p class=zacht>Niets in deze greep.</p>")

    kruimel = f"<a href='/'>dataset</a> / {html.escape(naam)}"
    return pagina(naam, kruimel, "".join(delen))


def tekstpagina(nr: int) -> bytes:
    """Eén document in zijn geheel.

    Leest uit de blokstore naast de index. Bestaat die niet, dan is de index van
    vóór 05-09-2026 en staat de volledige tekst nergens; dat wordt gezegd in
    plaats van een lege pagina te tonen.
    """
    if not (TEKSTEN.with_suffix(".bin").exists()
            and TEKSTEN.with_suffix(".off.npy").exists()):
        return pagina("volledige tekst", "<a href='/'>dataset</a>",
                      "<p>De volledige teksten staan er niet. Bouw de index "
                      "opnieuw:</p><pre>python scripts/inspecteer.py "
                      "--bouw-index</pre>")
    lezer = BlokLezer(TEKSTEN)
    try:
        tekst = lezer.haal(nr).get("t", "")
    finally:
        lezer.sluit()
    kruimel = "<a href='/'>dataset</a> / volledige tekst"
    return pagina("volledige tekst", kruimel,
                  f"<div class=zacht>{getal(len(tekst))} tekens</div>"
                  f"<div class=kaart><pre>{html.escape(tekst)}</pre></div>")


# --------------------------------------------------------------------------
# Server
# --------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    index: dict = {}

    def log_message(self, *args):        # geen logregel per plaatje
        pass

    def do_GET(self):
        gesplitst = urllib.parse.urlsplit(self.path)
        vraag = urllib.parse.parse_qs(gesplitst.query)
        pad = urllib.parse.unquote(gesplitst.path)
        try:
            if pad == "/":
                inhoud = overzicht(self.index)
            elif pad.startswith("/tekst/"):
                inhoud = tekstpagina(int(pad[len("/tekst/"):]))
            elif pad.startswith("/bron/"):
                naam = pad[len("/bron/"):]
                if naam not in self.index["bronnen"]:
                    self.send_error(404, "onbekende bron")
                    return
                inhoud = bronpagina(
                    self.index, naam,
                    (vraag.get("facet") or [None])[0] or None,
                    (vraag.get("waarde") or [None])[0] or None,
                    (vraag.get("q") or [None])[0] or None)
            else:
                self.send_error(404)
                return
        except Exception as fout:
            self.send_error(500, str(fout))
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(inhoud)))
        self.end_headers()
        self.wfile.write(inhoud)


def serveer(poort: int = 8000) -> None:
    if not INDEX.exists():
        raise SystemExit("Geen index. Draai eerst:\n"
                         "  python scripts/inspecteer.py --bouw-index")
    with gzip.open(INDEX, "rt", encoding="utf-8") as fh:
        Handler.index = json.load(fh)
    n = sum(b["documenten"] for b in Handler.index["bronnen"].values())
    print(f"Index geladen: {len(Handler.index['bronnen'])} bronnen, "
          f"{getal(n)} documenten")
    print(f"Open http://localhost:{poort}/   (ctrl-c om te stoppen)")
    ThreadingHTTPServer(("127.0.0.1", poort), Handler).serve_forever()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Webserver om de dataset te bekijken")
    p.add_argument("--bouw-index", action="store_true")
    p.add_argument("--per-categorie", type=int, default=40,
                   help="hoeveel documenten per categorie bewaard worden")
    p.add_argument("--poort", type=int, default=8000)
    a = p.parse_args()
    if a.bouw_index:
        bouw_index(per_categorie=a.per_categorie)
    else:
        serveer(poort=a.poort)
