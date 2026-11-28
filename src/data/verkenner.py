"""Verkenner: het hele corpus in de browser, doorbladerbaar en doorzoekbaar.

Waarom dit bestaat
------------------
Het corpus is 1,2 miljoen documenten in 24 gzip-bestanden. Daar kun je niet in
kijken: `zcat | head` geeft je het begin van shard 0 en verder niets, en dat is
precies de reden dat de kopregels in 69,5% van de Wikipedia-documenten er een
week in hebben gestaan. Een dataset die je niet kunt bekijken vertrouw je op
tellers, en tellers vinden alleen wat je ze hebt geleerd te zoeken.

Deze verkenner zet het corpus achter een lokale webserver: het overzicht per
bron met de trechter erbij (ingelezen, weg op kwaliteit, weg op benchmark, weg
als duplicaat), bladeren per bron, een document in zijn geheel, en zoeken door
de tekst. Daarnaast dezelfde behandeling voor de instructiedata, want daar zitten
de fouten die het model echt iets verkeerds leren.

Waarom er een bouwstap voor nodig is
------------------------------------
Gzip is een stroom en heeft geen adressen: om document 800.000 te lezen moet je
alles ervoor decomprimeren. Daarom gaat het corpus eenmalig door een blokstore
(zie `src/rag/blokstore.py`): blokjes van 128 documenten, apart gecomprimeerd,
met een tabel van beginposities ernaast. Een document opvragen kost dan één seek
en één decompressie van een paar tientallen kB.

De metagegevens (bron, id, url, licentie, lengte) gaan naar een parquetbestand.
Dat laadt in een seconde en past in het geheugen, dus filteren en tellen per
bron kan zonder de tekst aan te raken.

Gebruik
-------
    python -m src.data.verkenner --bouw               # eenmalig, ~10 minuten
    python -m src.data.verkenner --bouw --map data/schoon-vorig-25-08
    python -m src.data.verkenner                      # http://127.0.0.1:8400

De bouwstap is hervatbaar in de zin dat hij goedkoop over is: hij leest het
corpus één keer sequentieel en schrijft naar `data/verkenner/`. Draai hem
opnieuw na elke corpusbouw, want daarna wijzen de nummers naar documenten die er
niet meer zijn.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import sys
import threading
import time
import zlib
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.common import LICENSES, read_jsonl  # noqa: E402
from src.rag.blokstore import BlokLezer, BlokSchrijver  # noqa: E402

SCHOON_DIR = ROOT / "data" / "schoon"
INSTRUCTIE = ROOT / "data" / "instructie" / "alles.jsonl.gz"
VERKENNER = ROOT / "data" / "verkenner"
RAPPORT = ROOT / "data" / "state" / "corpus_rapport.json"

PER_PAGINA = 50
# Bij zoeken zonder BM25-index wordt de tekst zelf doorlopen. Dat is ongeveer
# 40 seconden voor het hele corpus, en dat is te lang voor een webverzoek. Er
# geldt daarom een tijdbudget, en de pagina meldt hoe ver hij gekomen is. Een
# eerlijk deelantwoord is beter dan een pagina die twee minuten hangt.
ZOEK_SECONDEN = 12.0
ZOEK_TREFFERS = 60

# Compressieniveau van de blokstore. Gemeten op deze bouw: niveau 6 haalt
# ongeveer 39 MB/min en zou over het hele corpus een uur doen, en het is
# compressie en niet lezen die dat kost. Niveau 4 is ruim twee keer zo snel en
# levert een paar procent grotere bestanden op. Uitpakken is even snel, en dat
# is de kant die telt: die gebeurt bij elk verzoek.
NIVEAU = 4


def _nieuwste_corpus() -> Path:
    """data/schoon, of anders de nieuwste opzij gezette bouw.

    Zonder deze terugval is de verkenner precies onbruikbaar op het moment dat
    je hem het hardst nodig hebt: tijdens een corpusbouw is `data/schoon` leeg.
    """
    if list(SCHOON_DIR.glob("*.jsonl.gz")):
        return SCHOON_DIR
    kandidaten = sorted((ROOT / "data").glob("schoon-vorig-*"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    for k in kandidaten:
        if list(k.glob("*.jsonl.gz")):
            return k
    return SCHOON_DIR


# --------------------------------------------------------------------------
# Bouwen
# --------------------------------------------------------------------------

def bouw(bron_map: Path | None, welke: str) -> None:
    VERKENNER.mkdir(parents=True, exist_ok=True)
    begin = time.time()

    if welke == "corpus":
        bron_map = bron_map or _nieuwste_corpus()
        bestanden = sorted(bron_map.glob("*.jsonl.gz"))
        if not bestanden:
            raise SystemExit(f"Geen shards in {bron_map}.")
        print(f"Bouwt uit {bron_map} ({len(bestanden)} shards)")
        velden = {"bron": [], "id": [], "url": [], "licentie": [], "tekens": []}
        with BlokSchrijver(VERKENNER / "corpus", niveau=NIVEAU) as schrijver:
            for pad in bestanden:
                print(f"  {pad.name}", flush=True)
                for doc in read_jsonl(pad):
                    tekst = doc.get("text") or ""
                    schrijver.schrijf({"t": tekst})
                    velden["bron"].append((doc.get("source") or "?").split(":")[0])
                    velden["id"].append(doc.get("id") or "")
                    velden["url"].append(doc.get("url") or "")
                    velden["licentie"].append(doc.get("license") or "")
                    velden["tekens"].append(len(tekst))
        tabel = pa.table({
            "bron": pa.array(velden["bron"], pa.string()),
            "id": pa.array(velden["id"], pa.string()),
            "url": pa.array(velden["url"], pa.string()),
            "licentie": pa.array(velden["licentie"], pa.string()),
            "tekens": pa.array(velden["tekens"], pa.int64()),
        })
        pq.write_table(tabel, VERKENNER / "corpus.parquet", compression="zstd")
        bron_naam = str(bron_map)
    else:
        if not INSTRUCTIE.exists():
            raise SystemExit(f"{INSTRUCTIE} bestaat niet.")
        print(f"Bouwt uit {INSTRUCTIE}")
        velden = {"bron": [], "id": [], "url": [], "licentie": [], "tekens": []}
        with BlokSchrijver(VERKENNER / "instructie", niveau=NIVEAU) as schrijver:
            for v in read_jsonl(INSTRUCTIE):
                prompt = v.get("prompt") or ""
                antwoord = v.get("antwoord") or ""
                schrijver.schrijf({"t": prompt, "a": antwoord})
                # Dezelfde kolomnamen als bij het corpus, zodat de server maar
                # één weg hoeft te kennen: "bron" is hier de taak, en de
                # herkomst van het voorbeeld staat in "licentie".
                velden["bron"].append(v.get("taak") or "?")
                velden["id"].append(v.get("groep") or "")
                velden["url"].append("")
                velden["licentie"].append(v.get("bron") or "")
                velden["tekens"].append(len(prompt) + len(antwoord))
        tabel = pa.table({
            "bron": pa.array(velden["bron"], pa.string()),
            "id": pa.array(velden["id"], pa.string()),
            "url": pa.array(velden["url"], pa.string()),
            "licentie": pa.array(velden["licentie"], pa.string()),
            "tekens": pa.array(velden["tekens"], pa.int64()),
        })
        pq.write_table(tabel, VERKENNER / "instructie.parquet", compression="zstd")
        bron_naam = str(INSTRUCTIE)

    verdeling = Counter(velden["bron"])
    (VERKENNER / f"{welke}-info.json").write_text(json.dumps({
        "gebouwd": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "uit": bron_naam,
        "documenten": len(velden["bron"]),
        "tekens": sum(velden["tekens"]),
        "bronnen": dict(verdeling),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{len(velden['bron']):,} documenten, {sum(velden['tekens']):,} tekens, "
          f"{time.time() - begin:.0f}s".replace(",", "."))
    for bron, n in verdeling.most_common():
        print(f"  {bron:24s} {n:>9,}".replace(",", "."))


# --------------------------------------------------------------------------
# Wat er klaarstaat, voor het overzicht
# --------------------------------------------------------------------------

def infra() -> list[tuple[str, str, str]]:
    """Regels voor de statustabel: wat er ligt en wat het waard is.

    Dit staat op de voorpagina omdat de vraag "kan ik nu trainen" nu alleen te
    beantwoorden is door in vier mappen te kijken.
    """
    def maat(paden) -> int:
        return sum(p.stat().st_size for p in paden if p.is_file())

    schoon = sorted(SCHOON_DIR.glob("*.jsonl.gz"))
    bins = sorted((ROOT / "data" / "bin").glob("*.bin"))
    rag = sorted((ROOT / "data" / "rag").glob("*"))
    runs = sorted((ROOT / "runs").glob("*/beste.pt"))
    tok = ROOT / "tokenizer" / "tokenizer.json"
    regels = [
        ("corpus (data/schoon)", f"{len(schoon)} shards, {maat(schoon) / 1e9:.1f} GB",
         "leeg" if not schoon else "klaar"),
        ("tokenstromen (data/bin)", f"{len(bins)} bestanden, {maat(bins) / 1e9:.1f} GB",
         "leeg" if not bins else "klaar"),
        ("tokenizer", "aanwezig" if tok.exists() else "ontbreekt",
         "klaar" if tok.exists() else "leeg"),
        ("zoekindex (data/rag)", f"{len(rag)} bestanden, {maat(rag) / 1e9:.1f} GB",
         "leeg" if not rag else "klaar"),
        ("checkpoints", ", ".join(p.parent.name for p in runs) or "geen",
         "klaar" if runs else "leeg"),
    ]
    return regels


# --------------------------------------------------------------------------
# De server
# --------------------------------------------------------------------------

STIJL = """
:root { --achter:#131313; --paneel:#1b1b1a; --rand:#2d2e2d; --tekst:#fefefd;
        --stil:#a0a19e; --accent:#e3e24e; --tweede:#d6bce2; --rood:#e2564e; }
* { box-sizing:border-box; }
body { margin:0; background:var(--achter); color:var(--tekst);
       font:15px/1.6 ui-sans-serif, system-ui, "Segoe UI", sans-serif; }
a { color:var(--accent); text-decoration:none; }
a:hover { text-decoration:underline; }
header { position:sticky; top:0; z-index:5; background:var(--achter);
         border-bottom:1px solid var(--rand); padding:10px 22px; display:flex;
         gap:18px; align-items:center; flex-wrap:wrap; }
header b { font-size:13px; letter-spacing:.08em; text-transform:uppercase; }
header nav { display:flex; gap:14px; }
header nav a { color:var(--stil); font-size:13px; }
header nav a.aan { color:var(--accent); }
form.zoek { margin-left:auto; display:flex; gap:6px; }
input, select { font:inherit; background:var(--paneel); color:var(--tekst);
                border:1px solid var(--rand); border-radius:8px; padding:5px 10px; }
input[type=search] { width:280px; }
button { font:inherit; cursor:pointer; background:var(--paneel); color:var(--tekst);
         border:1px solid var(--rand); border-radius:8px; padding:5px 12px; }
button:hover { border-color:var(--accent); color:var(--accent); }
main { max-width:1120px; margin:0 auto; padding:26px 22px 90px; }
h1 { font-size:22px; margin:0 0 4px; }
h2 { font-size:13px; letter-spacing:.08em; text-transform:uppercase;
     color:var(--stil); margin:34px 0 10px; font-weight:600; }
p.stil, span.stil, div.stil { color:var(--stil); font-size:13px; }
table { border-collapse:collapse; width:100%; font-size:14px; }
th { text-align:left; color:var(--stil); font-weight:600; font-size:12px;
     letter-spacing:.05em; text-transform:uppercase; padding:6px 10px;
     border-bottom:1px solid var(--rand); white-space:nowrap; }
td { padding:6px 10px; border-bottom:1px solid var(--rand); vertical-align:top; }
tr:hover td { background:var(--paneel); }
td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; }
.kaarten { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
           gap:12px; }
.kaart { background:var(--paneel); border:1px solid var(--rand); border-radius:10px;
         padding:14px 16px; }
.kaart .groot { font-size:24px; font-variant-numeric:tabular-nums; }
.kaart .label { color:var(--stil); font-size:12px; letter-spacing:.05em;
                text-transform:uppercase; }
.merk { display:inline-block; background:var(--paneel); border:1px solid var(--rand);
        border-radius:999px; padding:1px 9px; font-size:12px; color:var(--stil); }
.merk.aan { background:var(--accent); color:#131313; border-color:var(--accent); }
.merk.uit { color:var(--rood); border-color:var(--rood); }
pre.tekst { white-space:pre-wrap; word-wrap:break-word; background:var(--paneel);
       border:1px solid var(--rand); border-radius:10px; padding:18px 20px;
       font:14px/1.7 ui-monospace,"Cascadia Mono",Consolas,monospace; margin:0 0 16px; }
mark { background:var(--accent); color:#131313; }
.balkje { height:6px; background:var(--rand); border-radius:3px; overflow:hidden; }
.balkje div { height:100%; background:var(--accent); }
.blader { display:flex; gap:10px; align-items:center; margin:16px 0; }
.snip { color:var(--stil); font-size:13px; }
"""


def bladzijde(titel: str, inhoud: str, hier: str = "", set_: str = "corpus") -> bytes:
    def tab(naam, weg):
        aan = " class='aan'" if hier == naam else ""
        return f"<a href='{weg}'{aan}>{naam}</a>"

    return f"""<!doctype html><html lang="nl"><head><meta charset="utf-8">
<title>{html.escape(titel)} &middot; Boterham</title><style>{STIJL}</style></head><body>
<header><b>Boterham</b>
<nav>{tab('overzicht', '/')}{tab('corpus', '/bron')}{tab('instructie', '/instructie')}
{tab('willekeurig', '/willekeurig?set=' + set_)}</nav>
<form class="zoek" action="/zoek"><input type="hidden" name="set" value="{set_}">
<input type="search" name="q" placeholder="zoek in de tekst" autofocus>
<button>zoek</button></form>
</header><main>{inhoud}</main></body></html>""".encode("utf-8")


def getal(n) -> str:
    return f"{int(n):,}".replace(",", ".")


class Set:
    """Eén doorzoekbare verzameling: de blokstore plus zijn metatabel."""

    def __init__(self, naam: str):
        self.naam = naam
        self.pad = VERKENNER / naam
        self.klaar = (VERKENNER / f"{naam}.parquet").exists()
        if not self.klaar:
            return
        self.tabel = pq.read_table(VERKENNER / f"{naam}.parquet")
        self.info = json.loads(
            (VERKENNER / f"{naam}-info.json").read_text(encoding="utf-8"))
        self.bronnen = self.tabel.column("bron").to_pylist()
        self.tekens = self.tabel.column("tekens").to_pylist()
        self.ids = self.tabel.column("id").to_pylist()
        self.urls = self.tabel.column("url").to_pylist()
        self.licenties = self.tabel.column("licentie").to_pylist()
        self.per_bron: dict[str, list[int]] = {}
        for i, b in enumerate(self.bronnen):
            self.per_bron.setdefault(b, []).append(i)
        self.lezer = BlokLezer(self.pad)
        # ThreadingHTTPServer bedient verzoeken parallel, en BlokLezer heeft
        # één bestandshandle met één blok in de hand. Twee gelijktijdige seeks
        # leveren het ene verzoek de tekst van het andere.
        self._slot = threading.Lock()
        self.laatste_scan = (0, 0.0)

    def haal(self, i: int) -> dict:
        with self._slot:
            return self.lezer.haal(i)

    def scan(self, term: str, budget: float, maximaal: int,
             alleen_bron: str | None = None):
        """Zoekt letterlijk door de tekst, per blok in plaats van per document.

        Waarom niet gewoon `haal()` in een lus: dat was gemeten 1.800 documenten
        per seconde, en daarmee haalde een zoekopdracht 2% van het corpus binnen
        het tijdbudget. De kosten zaten in het JSON-ontleden van elk document.

        Een blok van 128 documenten wordt hier één keer uitgepakt en dan als
        ruwe bytes doorzocht. Alleen als het woord in dat blok voorkomt worden
        de regels ontleed. Dat scheelt een orde van grootte, en de vergelijking
        op bytes is alleen een voorselectie: de treffer wordt daarna nog op de
        echte tekst gecontroleerd.

        Eigen bestandshandle, dus dit houdt geen andere verzoeken op.
        """
        # Een regex met IGNORECASE op de ruwe bytes, en niet `naald in
        # blok.lower()`: dat laatste maakt van elk blok een kopie in kleine
        # letters, en dat kostte meer tijd dan het uitpakken zelf.
        naald = re.compile(re.escape(term.encode("utf-8")), re.IGNORECASE)
        offsets = self.lezer._offsets
        blokgrootte = self.lezer.blokgrootte
        begin = time.time()
        bekeken = treffers = 0
        with open(self.pad.with_suffix(".bin"), "rb") as f:
            for nr in range(len(offsets) - 1):
                if time.time() - begin > budget or treffers >= maximaal:
                    break
                a, b = int(offsets[nr]), int(offsets[nr + 1])
                f.seek(a)
                blok = zlib.decompress(f.read(b - a))
                bekeken += blokgrootte
                if not naald.search(blok):
                    continue
                for j, regel in enumerate(blok.split(b"\n")):
                    i = nr * blokgrootte + j
                    if i >= len(self.bronnen):
                        break
                    if alleen_bron and self.bronnen[i] != alleen_bron:
                        continue
                    if not naald.search(regel):
                        continue
                    doc = json.loads(regel)
                    tekst = doc.get("t", "")
                    if "a" in doc:
                        tekst += "\n" + doc["a"]
                    if term.lower() in tekst.lower():
                        yield i, tekst
                        treffers += 1
                        if treffers >= maximaal:
                            break
        self.laatste_scan = (min(bekeken, len(self.bronnen)), time.time() - begin)

    def samenvatting(self) -> list[dict]:
        uit = []
        for bron, rijen in self.per_bron.items():
            tekens = sum(self.tekens[i] for i in rijen)
            lic = Counter(self.licenties[i] for i in rijen).most_common(1)[0][0]
            uit.append({"bron": bron, "documenten": len(rijen), "tekens": tekens,
                        "licentie": lic,
                        "gemiddeld": tekens // max(1, len(rijen))})
        return sorted(uit, key=lambda r: -r["tekens"])


def _knip(tekst: str, term: str, rondom: int = 160) -> str:
    """Een stukje tekst rond de eerste treffer, met de treffer gemarkeerd."""
    i = tekst.lower().find(term.lower())
    if i < 0:
        return html.escape(tekst[:rondom]) + "..."
    a = max(0, i - rondom // 2)
    b = min(len(tekst), i + len(term) + rondom // 2)
    voor, raak, na = tekst[a:i], tekst[i:i + len(term)], tekst[i + len(term):b]
    return (("..." if a else "") + html.escape(voor) + "<mark>" + html.escape(raak)
            + "</mark>" + html.escape(na) + ("..." if b < len(tekst) else ""))


def serveer(poort: int) -> None:
    sets = {"corpus": Set("corpus"), "instructie": Set("instructie")}
    rapport = json.loads(RAPPORT.read_text(encoding="utf-8")) if RAPPORT.exists() else {}

    def kies(vragen) -> Set:
        naam = (vragen.get("set") or ["corpus"])[0]
        return sets.get(naam, sets["corpus"])

    def overzicht() -> bytes:
        s = sets["corpus"]
        if not s.klaar:
            return bladzijde("Overzicht", """<h1>Nog niets gebouwd</h1>
<p class="stil">Draai eerst de bouwstap, dan staat het corpus hier:</p>
<pre class="tekst">python -m src.data.verkenner --bouw</pre>""")
        rijen = s.samenvatting()
        docs = sum(r["documenten"] for r in rijen)
        tekens = sum(r["tekens"] for r in rijen)
        grootste = max(r["tekens"] for r in rijen)

        kaarten = f"""<div class="kaarten">
<div class="kaart"><div class="label">documenten</div><div class="groot">{getal(docs)}</div></div>
<div class="kaart"><div class="label">tekens</div><div class="groot">{getal(tekens)}</div></div>
<div class="kaart"><div class="label">tokens (schatting)</div><div class="groot">{getal(tekens / 3.6)}</div></div>
<div class="kaart"><div class="label">bronnen</div><div class="groot">{len(rijen)}</div></div>
</div>"""

        tab = ["<table><tr><th>bron</th><th class='n'>documenten</th>"
               "<th class='n'>tekens</th><th class='n'>gemiddeld</th>"
               "<th>aandeel</th><th>licentie</th></tr>"]
        for r in rijen:
            breedte = 100 * r["tekens"] / grootste
            tab.append(
                f"<tr><td><a href='/bron?set=corpus&bron={quote(r['bron'])}'>"
                f"{html.escape(r['bron'])}</a></td>"
                f"<td class='n'>{getal(r['documenten'])}</td>"
                f"<td class='n'>{getal(r['tekens'])}</td>"
                f"<td class='n'>{getal(r['gemiddeld'])}</td>"
                f"<td><div class='balkje'><div style='width:{breedte:.1f}%'></div></div></td>"
                f"<td class='stil'>{html.escape(LICENSES.get(r['licentie'], r['licentie']))}</td></tr>")
        tab.append("</table>")

        trechter = ""
        if rapport.get("bronnen"):
            rj = ["<table><tr><th>bron</th><th class='n'>ingelezen</th>"
                  "<th class='n'>weg: kwaliteit</th><th class='n'>weg: benchmark</th>"
                  "<th class='n'>weg: dubbel</th><th class='n'>over</th>"
                  "<th class='n'>doorgelaten</th></tr>"]
            for bron, r in sorted(rapport["bronnen"].items(),
                                  key=lambda kv: -kv[1].get("definitief", 0)):
                inge = r.get("ingelezen", 0) or 1
                dubbel = r.get("weg_exact_dubbel", 0) + r.get("weg_bijna_dubbel", 0)
                rj.append(
                    f"<tr><td>{html.escape(bron)}</td>"
                    f"<td class='n'>{getal(inge)}</td>"
                    f"<td class='n'>{getal(r.get('weg_kwaliteit', 0))}</td>"
                    f"<td class='n'>{getal(r.get('weg_benchmark', 0))}</td>"
                    f"<td class='n'>{getal(dubbel)}</td>"
                    f"<td class='n'>{getal(r.get('definitief', 0))}</td>"
                    f"<td class='n'>{100 * r.get('definitief', 0) / inge:.1f}%</td></tr>")
            rj.append("</table>")
            trechter = ("<h2>Wat de filters weghielden</h2>"
                        "<p class='stil'>Uit het rapport van de laatste corpusbouw. "
                        "Een bron die hier veel verliest is niet per se slecht: "
                        "sjablonen en korte bekendmakingen horen weg te vallen.</p>"
                        + "".join(rj))

        st = ["<table><tr><th>onderdeel</th><th>stand</th><th></th></tr>"]
        for naam, wat, stand in infra():
            merk = ("<span class='merk aan'>klaar</span>" if stand == "klaar"
                    else "<span class='merk uit'>leeg</span>")
            st.append(f"<tr><td>{html.escape(naam)}</td>"
                      f"<td class='stil'>{html.escape(wat)}</td><td>{merk}</td></tr>")
        st.append("</table>")

        i = s.info
        kop = (f"<h1>Corpus</h1><p class='stil'>Gebouwd {i['gebouwd'][:16].replace('T', ' ')} "
               f"uit <code>{html.escape(i['uit'])}</code></p>")
        return bladzijde("Overzicht", kop + kaarten + "<h2>Per bron</h2>" + "".join(tab)
                         + trechter + "<h2>Wat er klaarstaat</h2>" + "".join(st),
                         "overzicht")

    def bronlijst(vragen) -> bytes:
        s = kies(vragen)
        if not s.klaar:
            return bladzijde("Corpus", "<h1>Deze set is nog niet gebouwd</h1>"
                             "<pre class='tekst'>python -m src.data.verkenner --bouw"
                             f" --set {s.naam}</pre>", set_=s.naam)
        bron = (vragen.get("bron") or [None])[0]
        if not bron:
            rijen = s.samenvatting()
            tab = ["<h1>", "Instructiedata" if s.naam == "instructie" else "Corpus",
                   "</h1><table><tr><th>",
                   "taak" if s.naam == "instructie" else "bron",
                   "</th><th class='n'>documenten</th><th class='n'>tekens</th>"
                   "<th class='n'>gemiddeld</th></tr>"]
            for r in rijen:
                tab.append(f"<tr><td><a href='/bron?set={s.naam}&bron={quote(r['bron'])}'>"
                           f"{html.escape(r['bron'])}</a></td>"
                           f"<td class='n'>{getal(r['documenten'])}</td>"
                           f"<td class='n'>{getal(r['tekens'])}</td>"
                           f"<td class='n'>{getal(r['gemiddeld'])}</td></tr>")
            tab.append("</table>")
            return bladzijde("Corpus", "".join(tab), s.naam, s.naam)

        rijen = s.per_bron.get(bron, [])
        p = int((vragen.get("p") or ["0"])[0])
        deel = rijen[p * PER_PAGINA:(p + 1) * PER_PAGINA]
        uit = [f"<h1>{html.escape(bron)}</h1><p class='stil'>{getal(len(rijen))} "
               f"documenten, bladzijde {p + 1} van "
               f"{max(1, (len(rijen) + PER_PAGINA - 1) // PER_PAGINA)}</p>",
               "<table><tr><th>id</th><th class='n'>tekens</th><th>begin</th></tr>"]
        for i in deel:
            doc = s.haal(i)
            begin = (doc.get("t") or "").replace("\n", " ")[:150]
            uit.append(f"<tr><td><a href='/doc?set={s.naam}&n={i}'>"
                       f"{html.escape(s.ids[i][:70] or str(i))}</a></td>"
                       f"<td class='n'>{getal(s.tekens[i])}</td>"
                       f"<td class='snip'>{html.escape(begin)}</td></tr>")
        uit.append("</table><div class='blader'>")
        if p > 0:
            uit.append(f"<a href='/bron?set={s.naam}&bron={quote(bron)}&p={p - 1}'>vorige</a>")
        if (p + 1) * PER_PAGINA < len(rijen):
            uit.append(f"<a href='/bron?set={s.naam}&bron={quote(bron)}&p={p + 1}'>volgende</a>")
        uit.append("</div>")
        return bladzijde(bron, "".join(uit), s.naam, s.naam)

    def document(vragen) -> bytes:
        s = kies(vragen)
        n = int((vragen.get("n") or ["0"])[0])
        if not s.klaar or not (0 <= n < len(s.bronnen)):
            return bladzijde("Niet gevonden", "<h1>Dat document bestaat niet</h1>")
        doc = s.haal(n)
        merken = [f"<a class='merk aan' href='/bron?set={s.naam}&bron="
                  f"{quote(s.bronnen[n])}'>{html.escape(s.bronnen[n])}</a>",
                  f"<span class='merk'>{getal(s.tekens[n])} tekens</span>"]
        if s.licenties[n]:
            merken.append(f"<span class='merk'>"
                          f"{html.escape(LICENSES.get(s.licenties[n], s.licenties[n]))}</span>")
        if s.urls[n]:
            merken.append(f"<a class='merk' target='_blank' href='"
                          f"{html.escape(s.urls[n])}'>bron</a>")
        kop = (f"<h1>{html.escape(s.ids[n] or str(n))}</h1><p>{' '.join(merken)}</p>")
        if s.naam == "instructie":
            lijf = (f"<h2>Prompt</h2><pre class='tekst'>{html.escape(doc.get('t', ''))}</pre>"
                    f"<h2>Antwoord</h2><pre class='tekst'>{html.escape(doc.get('a', ''))}</pre>")
        else:
            lijf = f"<pre class='tekst'>{html.escape(doc.get('t', ''))}</pre>"
        buren = (f"<div class='blader'><a href='/doc?set={s.naam}&n={max(0, n - 1)}'>vorige</a>"
                 f"<a href='/doc?set={s.naam}&n={n + 1}'>volgende</a>"
                 f"<a href='/willekeurig?set={s.naam}'>willekeurig</a></div>")
        return bladzijde(s.ids[n] or str(n), kop + lijf + buren, "", s.naam)

    def zoek(vragen) -> bytes:
        s = kies(vragen)
        term = (vragen.get("q") or [""])[0].strip()
        bron = (vragen.get("bron") or [""])[0]
        if not s.klaar or not term:
            return bladzijde("Zoeken", "<h1>Zoeken</h1><p class='stil'>Typ iets in het "
                             "veld hierboven. Er wordt letterlijk gezocht, "
                             "hoofdletterongevoelig.</p>", set_=s.naam)

        treffers = [(i, _knip(tekst, term)) for i, tekst in
                    s.scan(term, ZOEK_SECONDEN, ZOEK_TREFFERS, bron or None)]
        bekeken, duur = s.laatste_scan
        deel = 100 * bekeken / max(1, len(s.bronnen))
        uit = [f"<h1>{html.escape(term)}</h1>",
               f"<p class='stil'>{len(treffers)} treffers in de eerste "
               f"{getal(bekeken)} documenten ({deel:.0f}% van de set), "
               f"{duur:.1f}s. "
               f"Zoeken gaat letterlijk door de tekst; voor rangschikking op "
               f"relevantie over het hele corpus hoort de BM25-index van "
               f"<code>src/rag</code> eronder.</p>",
               "<table><tr><th>bron</th><th>id</th><th>fragment</th></tr>"]
        for i, knip in treffers:
            uit.append(f"<tr><td class='stil'>{html.escape(s.bronnen[i])}</td>"
                       f"<td><a href='/doc?set={s.naam}&n={i}'>"
                       f"{html.escape(s.ids[i][:50] or str(i))}</a></td>"
                       f"<td class='snip'>{knip}</td></tr>")
        uit.append("</table>")
        return bladzijde(term, "".join(uit), "", s.naam)

    class Handler(BaseHTTPRequestHandler):
        def _stuur(self, inhoud: bytes, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(inhoud)))
            self.end_headers()
            self.wfile.write(inhoud)

        def do_GET(self):
            ontleed = urlparse(self.path)
            vragen = parse_qs(ontleed.query)
            weg = ontleed.path
            try:
                if weg == "/":
                    self._stuur(overzicht())
                elif weg == "/bron":
                    self._stuur(bronlijst(vragen))
                elif weg == "/instructie":
                    self._stuur(bronlijst({"set": ["instructie"]}))
                elif weg == "/doc":
                    self._stuur(document(vragen))
                elif weg == "/zoek":
                    self._stuur(zoek(vragen))
                elif weg == "/willekeurig":
                    s = kies(vragen)
                    if not s.klaar:
                        self._stuur(bladzijde("Leeg", "<h1>Deze set is niet gebouwd</h1>"))
                        return
                    n = random.randrange(len(s.bronnen))
                    self.send_response(302)
                    self.send_header("Location", f"/doc?set={s.naam}&n={n}")
                    self.end_headers()
                else:
                    self._stuur(bladzijde("Niet gevonden", "<h1>404</h1>"), 404)
            except BrokenPipeError:
                pass

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", poort), Handler)
    for naam, s in sets.items():
        stand = (f"{getal(len(s.bronnen))} documenten" if s.klaar
                 else "niet gebouwd (--bouw --set " + naam + ")")
        print(f"  {naam:11s} {stand}")
    print(f"\nOpen http://127.0.0.1:{poort}   (stoppen met Ctrl-C)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nGestopt.")


def main() -> None:
    p = argparse.ArgumentParser(description="Het corpus in de browser")
    p.add_argument("--bouw", action="store_true", help="bouw de leesbare index")
    p.add_argument("--set", dest="welke", default="beide",
                   choices=["corpus", "instructie", "beide"])
    p.add_argument("--map", type=Path, default=None,
                   help="map met schone shards (standaard data/schoon)")
    p.add_argument("--poort", type=int, default=8400)
    a = p.parse_args()

    if a.bouw:
        for welke in (["corpus", "instructie"] if a.welke == "beide" else [a.welke]):
            bouw(a.map, welke)
        return
    serveer(a.poort)


if __name__ == "__main__":
    main()
