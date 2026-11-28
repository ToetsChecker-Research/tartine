"""Keuring: een webpagina om met de hand door de data te lopen en te oordelen.

Waarom dit bestaat
------------------
Elke kwaliteitsuitspraak over dit corpus komt tot nu toe uit een filter dat
zichzelf beoordeelt. Het filter zegt dat 4,3% van de documenten sneuvelt op
"te veel leestekens", maar niemand heeft gezien wat er dóór is gekomen. Zo
bleef 69,5% van de Wikipedia-documenten met een kopregel staan zonder dat een
teller daarover klaagde: het filter keek niet naar kopregels.

De enige manier om dat te vinden is kijken. Deze pagina maakt dat goedkoop:
een document per scherm, drie toetsen voor een oordeel, en een reden erbij. Wat
het oplevert is een getal met een steekproefomvang eronder, per bron:

    pretraining/nl/wikipedia     6,7% afgekeurd (n=150), meest genoemd: kopregel
    pretraining/nl/rechtspraak   1,3% afgekeurd (n=150)

Wat er te zien is
-----------------
Vier vakken, om de beurt:

    pretraining  nl   documenten zoals het model ze in de pretraining leest
    pretraining  en   idem, de Engelse bronnen uit `mix.ENGELSE_VERDELING`
    finetuning   nl   vraag en antwoord uit `data/instructie/alles.jsonl.gz`
    finetuning   en   idem, de Engelse taken (gsm8k, dolly, oasst, vertalen)

`--set corpus` of `--set instructie` houdt het bij de helft daarvan.

De steekproef houdt niet op. Tot 14-09-2026 was het een vaste pool van 250
documenten en 720 voorbeelden, afgekapt op 15.000 tekens en zonder een woord
Engels, en dat is een steekproef die een groep van vijf mensen in een middag
opmaakt. Nu leest er per bron een draad door het bestand die met willekeurige
tussenruimte een document pakt, en de pool groeit aan zolang er iemand keurt.
Is een bestand uit, dan begint de draad vooraan met nieuwe willekeurige
sprongen. Waar hij was blijft bewaard, zodat een herstart niet opnieuw het
begin van elk bestand laat zien.

Pretrainingdocumenten komen uit `data/corpus` en gaan door dezelfde
schoonmaak als in `werker_shard.py` (`schoon_tekst`) plus de PII-scrubber. Wat
daar sneuvelt komt hier niet langs, want het model ziet het ook niet.
Decontaminatie en dedup lopen hier niet mee; die vragen de hele index.

De tekst staat er volledig. Afkappen maakte precies de fouten onzichtbaar die
aan het eind van een document zitten: voetteksten, bijlagen, een ondertekening.

Gebruik
-------
    python -m src.data.keuring                         # alle vier, poort 8300
    python -m src.data.keuring --set instructie --poort 8301
    python -m src.data.keuring --rapport               # wat het opleverde

De oordelen gaan naar `data/state/keuring-<set>.jsonl`, één regel per oordeel en
alleen toevoegen. Terugnemen schrijft een nieuwe regel met `ongedaan`; het
laatste oordeel per document telt. Zo blijft de geschiedenis staan, en dat is
niet netjesheid: als een oordeel halverwege van betekenis verandert, is dat aan
de tijdstempels te zien.

Met meer mensen keuren
----------------------
Elke beoordelaar vult bij het openen een naam in, en elk oordeel draagt die
naam. Iedereen loopt de pool in dezelfde volgorde door, dus wat twee mensen
allebei gezien hebben is vanzelf een overlap. Het rapport telt per document het
meest gegeven oordeel (bij gelijke stand het strengste) en meet daarnaast hoe
vaak beoordelaars het eens zijn, met Cohens kappa per paar.

    # delen buiten de eigen laptop: een code voorkomt dat een vreemde met de
    # link oordelen toevoegt
    python -m src.data.keuring --code boterbrood
    tailscale funnel 8300          # geeft een https-adres dat overal werkt

Wie het adres zonder code opent krijgt een veld om de code in te vullen. De
uitleg voor nieuwe beoordelaars staat op `/uitleg` en vraagt geen code.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import re
import sys
import threading
import time
import zlib
from collections import Counter, defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.common import CORPUS_DIR, read_jsonl  # noqa: E402

INSTRUCTIE = ROOT / "data" / "instructie" / "alles.jsonl.gz"
STATE = ROOT / "data" / "state"
UITLEG = Path(__file__).with_name("keuring_uitleg.html")

# Hoeveel items een draad per keer door een bestand heen verspreid pakt. De
# sprong tussen twee items is gemiddeld bestandsgrootte / PER_RONDE. Kleiner
# maakt de eerste honderd items van een bron dichter bij het begin van het
# bestand; groter kost meer uitpakken per item.
PER_RONDE = 400

# Zoveel items staat de pool vooruit op de snelste beoordelaar.
VOORRAAD = 30

VAKKEN = {
    "alles": [("pretraining", "nl"), ("finetuning", "nl"),
              ("pretraining", "en"), ("finetuning", "en")],
    "corpus": [("pretraining", "nl"), ("pretraining", "en")],
    "instructie": [("finetuning", "nl"), ("finetuning", "en")],
}

REDENEN = {
    "corpus": [
        ("q", "kopregel", "kop- of voettekst van de bron staat er nog in"),
        ("w", "navigatie", "menu, kruimelpad, cookiemelding of knoptekst"),
        ("e", "sjabloon", "invulformulier waarvan alleen de getallen verschillen"),
        ("r", "ocr", "letterherkenning verhaspeld, losse letters, rare spaties"),
        ("t", "opmaak", "tabel of lijst plat geslagen tot onleesbare tekst"),
        ("y", "taal", "niet de taal die erboven staat, of half vertaald"),
        ("a", "pii", "naam, adres of nummer dat weggehaald had moeten worden"),
        ("s", "dubbel", "vrijwel gelijk aan iets dat ik net gezien heb"),
        ("d", "leeg", "te kort of zonder inhoud"),
        ("f", "spelling", "spelling van voor 1947, of anderszins verouderd"),
    ],
    "instructie": [
        ("q", "niet-in-tekst", "antwoord staat niet in de meegegeven tekst"),
        ("w", "antwoord-fout", "antwoord is inhoudelijk onjuist"),
        ("e", "vraag-onzin", "de vraag slaat nergens op of is onbeantwoordbaar"),
        ("r", "te-makkelijk", "antwoord is uit de vraag zelf af te lezen"),
        ("t", "vorm", "antwoord volgt de gevraagde vorm niet"),
        ("y", "denkstap", "het denkblok klopt niet of hoort er niet"),
        ("a", "onthouding", "zegt onterecht dat het iets niet weet"),
        ("s", "moest-zwijgen", "geeft een antwoord terwijl het niet kon weten"),
        ("d", "rommel", "brontekst is onleesbaar, dus de taak deugt ook niet"),
        ("f", "dubbel", "vrijwel gelijk aan iets dat ik net gezien heb"),
    ],
}


def pool_pad(welke: str) -> Path:
    return STATE / f"keuring-pool-{welke}.jsonl.gz"


def oordelen_pad(welke: str) -> Path:
    return STATE / f"keuring-{welke}.jsonl"


POSITIES = STATE / "keuring-posities.json"


def soort_van(item: dict) -> str:
    """'corpus' of 'instructie'. Items uit de oude vaste pools hebben geen
    veld `soort`, maar wel `tekst` of `prompt`."""
    if item.get("soort"):
        return "corpus" if item["soort"] == "pretraining" else "instructie"
    return "corpus" if "tekst" in item else "instructie"


# --------------------------------------------------------------------------
# De stromen: per bron een draad die willekeurig verspreid items klaarzet
# --------------------------------------------------------------------------

class Posities:
    """Waar elke draad in zijn bestand was, zodat een herstart verder leest."""

    def __init__(self) -> None:
        self.slot = threading.Lock()
        try:
            self.data = json.loads(POSITIES.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}
        self.laatst = 0.0

    def get(self, sleutel: str) -> int:
        return int(self.data.get(sleutel, 0))

    def zet(self, sleutel: str, regel: int) -> None:
        with self.slot:
            self.data[sleutel] = regel
            if time.time() - self.laatst > 5:
                self.laatst = time.time()
                STATE.mkdir(parents=True, exist_ok=True)
                POSITIES.write_text(json.dumps(self.data), encoding="utf-8")


def _regels(pad: Path, begin: int):
    """(regelnummer, ruwe positie, bytes) over een gzip met losse leden. Een
    afgekapt laatste lid is het einde van het bestand en geen fout."""
    with open(pad, "rb") as ruw:
        gz = gzip.GzipFile(fileobj=ruw)
        nr = 0
        try:
            for regel in gz:
                nr += 1
                if nr > begin:
                    yield nr, ruw.tell(), regel
        except (EOFError, OSError, zlib.error):
            return


class CorpusStroom(threading.Thread):
    """Eén pretrainingbron. Zet steeds een paar geschoonde documenten klaar."""

    def __init__(self, pad: Path, taal: str, posities: Posities):
        super().__init__(daemon=True)
        self.pad, self.taal, self.posities = pad, taal, posities
        self.bron = pad.name.replace(".jsonl.gz", "")
        self.klaar: deque = deque()
        self.wacht = threading.Event()
        self.rng = random.Random()

    def pak(self) -> dict | None:
        try:
            item = self.klaar.popleft()
        except IndexError:
            return None
        self.wacht.set()
        return item

    def _maak(self, doc: dict, filters: dict, scrubbers: dict) -> dict | None:
        from src.data.pii import behoud_uit, scrubber_voor
        from src.data.werker_shard import herlabel, schoon_tekst
        from src.data.mix import met_engels
        bron = (herlabel(doc).get("source") or self.bron).split(":")[0]
        # Een bestand kan documenten van een andere bron dragen (wetten.jsonl.gz
        # is grotendeels gemeenteblad, zie werker_shard.herlabel). Het label
        # volgt het document, en wat zonder gewicht is traint het model niet,
        # dus dat komt hier ook niet langs.
        if met_engels().get(bron, 0) <= 0:
            return None
        tekst, reden = schoon_tekst(bron, doc.get("text") or "", filters)
        if reden or not tekst.strip():
            return None
        if bron not in scrubbers:
            scrubbers[bron] = scrubber_voor(bron)
        tekst = scrubbers[bron].scrub(tekst, behoud_uit(doc))
        return {
            "soort": "pretraining", "taal": self.taal,
            "groep": f"pretraining/{self.taal}/{bron}",
            "bron": bron, "id": doc.get("id") or "",
            "licentie": doc.get("license") or "", "url": doc.get("url") or "",
            "tekens": len(tekst), "tekst": tekst,
        }

    def run(self) -> None:
        grootte = max(self.pad.stat().st_size, 1)
        sprong = 2 * grootte / PER_RONDE
        filters: dict = {}
        scrubbers: dict = {}
        begin = self.posities.get(self.bron)
        while True:
            doel = self.rng.uniform(0, sprong)
            gezien = False
            for nr, pos, regel in _regels(self.pad, begin):
                gezien = True
                if pos < doel:
                    continue
                try:
                    item = self._maak(json.loads(regel), filters, scrubbers)
                except (ValueError, TypeError):
                    item = None
                if item is None:
                    continue     # afgekeurd door de schoonmaak: volgende regel
                doel = pos + self.rng.uniform(0, sprong)
                while len(self.klaar) >= 2:
                    self.wacht.clear()
                    self.wacht.wait(5)
                self.klaar.append(item)
                self.posities.zet(self.bron, nr)
            if not gezien and begin == 0:
                return           # leeg of onleesbaar bestand
            begin = 0            # rond: vooraan beginnen, nieuwe sprongen


def taal_van_voorbeeld(v: dict) -> str:
    if v.get("taal") in ("nl", "en"):
        return v["taal"]
    if v.get("collectie") == "engels" or (v.get("bron") or "") == "gsm8k":
        return "en"
    return "nl"


class InstructieStroom(threading.Thread):
    """Eén bestand met alle taken door elkaar. Per (taal, taak) een eigen
    bakje, en per bakje een eigen sprong, zodat een kleine taak niet alleen
    uit het begin van het bestand komt."""

    def __init__(self, pad: Path, posities: Posities):
        super().__init__(daemon=True)
        self.pad, self.posities = pad, posities
        self.bakjes: dict[tuple[str, str], deque] = defaultdict(deque)
        self.tellingen: dict[str, int] = self._lees_tellingen()
        self.opgewarmd = False
        self.wacht = threading.Event()
        self.rng = random.Random()

    def _tellingen_pad(self) -> Path:
        return STATE / "keuring-instructie-tellingen.json"

    def _lees_tellingen(self) -> dict[str, int]:
        try:
            d = json.loads(self._tellingen_pad().read_text(encoding="utf-8"))
            if d.get("grootte") == self.pad.stat().st_size:
                return d["tellingen"]
        except (OSError, ValueError, KeyError):
            pass
        return {}

    def taken(self, taal: str) -> list[str]:
        # Pas leveren als elke taak iets klaar heeft. Gemeten bij een verse
        # start: in de eerste halve minuut staat de lezer nog in het gsm8k-deel
        # van het bestand, en toen was elk Engels finetuningitem een som.
        if not self.opgewarmd:
            return []
        # list() eerst: de leesdraad voegt bakjes toe terwijl de vuller kijkt
        return [t for (ta, t), b in list(self.bakjes.items()) if ta == taal and b]

    def pak(self, taal: str, taak: str) -> dict | None:
        try:
            item = self.bakjes[(taal, taak)].popleft()
        except IndexError:
            return None
        self.wacht.set()
        return item

    def _tel(self) -> None:
        """Eén keer tellen hoeveel voorbeelden elke taak heeft (40 seconden,
        daarna uit de cache). Zonder die tellingen is de sprong per taak niet
        te bepalen, en weet de draad niet op welke taken hij moet wachten: de
        Engelse taken staan achteraan in het bestand."""
        geteld: Counter = Counter()
        for _, _, regel in _regels(self.pad, 0):
            try:
                v = json.loads(regel)
            except ValueError:
                continue
            geteld[f"{taal_van_voorbeeld(v)}/{v.get('taak') or '?'}"] += 1
        self.tellingen = dict(geteld)
        STATE.mkdir(parents=True, exist_ok=True)
        self._tellingen_pad().write_text(json.dumps(
            {"grootte": self.pad.stat().st_size, "tellingen": self.tellingen}),
            encoding="utf-8")

    def run(self) -> None:
        if not self.tellingen:
            self._tel()
        if not self.tellingen:
            return
        alle = [tuple(s.split("/", 1)) for s in self.tellingen]
        begin = self.posities.get("instructie")
        tegoed = {s: self.rng.uniform(0, 2 * n / PER_RONDE)
                  for s, n in self.tellingen.items()}
        while True:
            for nr, _, regel in _regels(self.pad, begin):
                try:
                    v = json.loads(regel)
                except ValueError:
                    continue
                taal, taak = taal_van_voorbeeld(v), v.get("taak") or "?"
                sleutel = f"{taal}/{taak}"
                bak = self.bakjes[(taal, taak)]
                tegoed[sleutel] = tegoed.get(sleutel, 0) - 1
                if tegoed[sleutel] > 0 or len(bak) >= 2:
                    continue
                prompt, antwoord = v.get("prompt") or "", v.get("antwoord") or ""
                bak.append({
                    "soort": "finetuning", "taal": taal,
                    "groep": f"finetuning/{taal}/{taak}",
                    "taak": taak, "bron": v.get("bron") or "",
                    "id": v.get("groep") or "",
                    "tekens": len(prompt) + len(antwoord),
                    "prompt": prompt, "antwoord": antwoord,
                })
                n = self.tellingen.get(sleutel, 0)
                tegoed[sleutel] = self.rng.uniform(0, 2 * n / PER_RONDE) if n else 0
                self.posities.zet("instructie", nr)
                if not self.opgewarmd:
                    self.opgewarmd = all(self.bakjes[k] for k in alle)
                while all(len(self.bakjes[k]) >= 2 for k in alle):
                    self.wacht.clear()
                    self.wacht.wait(5)
            begin = 0


def corpus_bronnen() -> list[tuple[Path, str]]:
    """De bronnen die in de pretraining een gewicht hebben en op schijf staan.
    Wat in `mix.UITGESLOTEN` staat komt niet langs: dat leest het model niet."""
    from src.data.mix import ENGELSE_VERDELING, met_engels
    uit = []
    for bron, gewicht in sorted(met_engels().items()):
        pad = CORPUS_DIR / f"{bron}.jsonl.gz"
        if gewicht > 0 and pad.exists():
            uit.append((pad, "en" if bron in ENGELSE_VERDELING else "nl"))
    return uit


# --------------------------------------------------------------------------
# Oordelen lezen en schrijven
# --------------------------------------------------------------------------

def laad_pool(welke: str) -> list[dict]:
    pool = list(read_jsonl(pool_pad(welke)))
    for i, item in enumerate(pool):
        item["n"] = i          # een afgekapt laatste lid mag de nummering niet breken
    return pool


def laad_oordelen(welke: str) -> dict[str, dict[str, dict]]:
    """Het laatste oordeel per beoordelaar per item. Alleen-toevoegen bestand,
    laatste wint. Regels van voor er namen waren horen bij beoordelaar ""."""
    pad = oordelen_pad(welke)
    uit: dict[str, dict[str, dict]] = defaultdict(dict)
    if not pad.exists():
        return uit
    with open(pad, encoding="utf-8") as f:
        for regel in f:
            regel = regel.strip()
            if not regel:
                continue
            o = json.loads(regel)
            van = uit[o.get("wie", "")]
            if o.get("ongedaan"):
                van.pop(o["sleutel"], None)
            else:
                van[o["sleutel"]] = o
    return uit


def schoon_naam(naam: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (naam or "").lower())[:30]


def schrijf_oordeel(welke: str, o: dict) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    with open(oordelen_pad(welke), "a", encoding="utf-8") as f:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")


def _wilson(k: int, n: int) -> tuple[float, float]:
    """95%-interval om een verhouding. Zonder dit is 1 op 10 hetzelfde als 100
    op 1.000, en dat is het niet."""
    if n == 0:
        return (0.0, 1.0)
    z = 1.96
    p = k / n
    noemer = 1 + z * z / n
    midden = (p + z * z / (2 * n)) / noemer
    marge = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / noemer
    return (max(0.0, midden - marge), min(1.0, midden + marge))


STRENG = {"goed": 0, "twijfel": 1, "weg": 2}


def _kappa(paren: list[tuple[str, str]]) -> float | None:
    """Cohens kappa: overeenstemming gecorrigeerd voor wat je bij toeval al
    zou halen. Negentig procent eens klinkt goed, maar niet als bijna alles
    "goed" is en twee mensen dat ook zonder te lezen zouden zeggen."""
    n = len(paren)
    if n == 0:
        return None
    eens = sum(a == b for a, b in paren) / n
    ta = Counter(a for a, _ in paren)
    tb = Counter(b for _, b in paren)
    toeval = sum(ta[c] * tb[c] for c in STRENG) / (n * n)
    if toeval >= 1:
        return None
    return (eens - toeval) / (1 - toeval)


def rapport(welke: str) -> None:
    pool = laad_pool(welke)
    oordelen = laad_oordelen(welke)
    per_groep: dict[str, Counter] = defaultdict(Counter)
    redenen: dict[str, Counter] = defaultdict(Counter)
    for item in pool:
        sleutel = f"{item['groep']}|{item['n']}"
        gegeven = [van[sleutel] for van in oordelen.values() if sleutel in van]
        if not gegeven:
            continue
        telling = Counter(o["oordeel"] for o in gegeven)
        # meest gegeven oordeel; bij gelijke stand het strengste, want een
        # twijfel van de een weegt zwaarder dan een goed van de ander
        oordeel = max(telling, key=lambda c: (telling[c], STRENG[c]))
        per_groep[item["groep"]][oordeel] += 1
        for o in gegeven:
            for r in o.get("redenen") or []:
                redenen[item["groep"]][r] += 1

    if not per_groep:
        print(f"Nog niets geoordeeld in {oordelen_pad(welke).name}.")
        return

    namen = sorted(w for w, van in oordelen.items() if van)
    print("beoordelaars: " + ", ".join(
        f"{w or '(zonder naam)'} {len(oordelen[w])}" for w in namen))
    for i, a in enumerate(namen):
        for b in namen[i + 1:]:
            samen = oordelen[a].keys() & oordelen[b].keys()
            paren = [(oordelen[a][s]["oordeel"], oordelen[b][s]["oordeel"])
                     for s in samen]
            k = _kappa(paren)
            if paren:
                eens = sum(x == y for x, y in paren) / len(paren)
                print(f"  {a or '(zonder naam)'} en {b or '(zonder naam)'}: "
                      f"{len(paren)} samen, {eens:.0%} eens, kappa "
                      f"{'n.v.t.' if k is None else f'{k:.2f}'}")
    print()

    def regel(naam: str, telling: Counter, top: str = "") -> str:
        n = sum(telling.values())
        weg = telling["weg"]
        lo, hi = _wilson(weg, n)
        return (f"{naam:34s} {n:>5d} {telling['goed']:>6d} {telling['twijfel']:>8d} "
                f"{weg:>5d} {weg / n:>7.1%}  {lo:>6.1%} - {hi:<6.1%}  {top}")

    print(f"{'groep':34s} {'n':>5s} {'goed':>6s} {'twijfel':>8s} {'weg':>5s} "
          f"{'afkeur':>8s}  {'95%-interval':>14s}  meest genoemd")
    per_vak: dict[str, Counter] = defaultdict(Counter)
    for groep, telling in sorted(per_groep.items(),
                                 key=lambda kv: -(kv[1]["weg"] + kv[1]["twijfel"])):
        top = ", ".join(f"{r} {c}" for r, c in redenen[groep].most_common(3))
        print(regel(groep, telling, top))
        vak = "/".join(groep.split("/")[:2]) if groep.count("/") >= 2 else "(oude pool)"
        per_vak[vak] += telling
    print()
    for vak, telling in sorted(per_vak.items()):
        print(regel(vak, telling))
    print(regel("alles", sum(per_vak.values(), Counter())))


# --------------------------------------------------------------------------
# De server
# --------------------------------------------------------------------------

CODEPAGINA = r"""<!doctype html>
<html lang="nl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Keuring</title>
<style>
  body { margin: 0; min-height: 100vh; display: grid; place-items: center;
         background: #131313; color: #fefefd; padding: 0 20px;
         font: 16px/1.6 ui-sans-serif, system-ui, "Segoe UI", sans-serif; }
  form { display: grid; gap: 12px; width: min(360px, 100%); }
  h1 { margin: 0; font-size: 22px; }
  p { margin: 0; color: #a0a19e; font-size: 14px; }
  input { font: inherit; padding: 10px 12px; border-radius: 8px;
          border: 1px solid #2d2e2d; background: #1b1b1a; color: #fefefd; }
  button { font: inherit; font-weight: 600; padding: 10px; border-radius: 8px;
           border: 0; background: #e3e24e; color: #131313; cursor: pointer; }
  a { color: #a0a19e; font-size: 14px; }
</style></head><body>
<form method="get" action="/">
  <h1>Keuring</h1>
  <p>__MELDING__</p>
  <input id="code" name="code" autocomplete="off" autofocus placeholder="code">
  <button type="submit">Verder</button>
  <a href="/uitleg">Eerst lezen hoe het werkt</a>
</form></body></html>
"""

PAGINA = r"""<!doctype html>
<html lang="nl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Keuring &middot; __SET__</title>
<style>
  :root {
    --achter: #131313; --paneel: #1b1b1a; --rand: #2d2e2d;
    --tekst: #fefefd; --stil: #a0a19e;
    --goed: #e3e24e; --twijfel: #d6bce2; --weg: #e2564e;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--achter); color: var(--tekst);
         font: 15px/1.6 ui-sans-serif, system-ui, "Segoe UI", sans-serif; }
  header { position: sticky; top: 0; z-index: 5; background: var(--achter);
           border-bottom: 1px solid var(--rand); padding: 10px 20px;
           display: flex; gap: 18px; align-items: baseline; flex-wrap: wrap; }
  header b { font-size: 13px; letter-spacing: .08em; text-transform: uppercase; }
  .stil { color: var(--stil); font-size: 13px; }
  main { max-width: 900px; margin: 0 auto; padding: 24px 20px 200px; }
  .kop { display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap;
         margin-bottom: 14px; }
  .merk { background: var(--paneel); border: 1px solid var(--rand);
          border-radius: 999px; padding: 2px 10px; font-size: 12px; color: var(--stil); }
  .merk.bron { color: var(--achter); background: var(--goed); border-color: var(--goed);
               font-weight: 600; }
  .merk.vak { color: var(--achter); background: var(--twijfel);
              border-color: var(--twijfel); font-weight: 600; }
  a { color: var(--stil); }
  pre.tekst { white-space: pre-wrap; word-wrap: break-word; background: var(--paneel);
        border: 1px solid var(--rand); border-radius: 10px; padding: 18px 20px;
        font: 15px/1.7 ui-monospace, "Cascadia Mono", Consolas, monospace;
        margin: 0 0 16px; }
  .vak h3 { margin: 0 0 6px; font-size: 12px; letter-spacing: .08em;
            text-transform: uppercase; color: var(--stil); font-weight: 600; }
  .einde { text-align: center; color: var(--stil); font-size: 13px; margin: 4px 0 0; }
  footer { position: fixed; bottom: 0; left: 0; right: 0; background: var(--achter);
           border-top: 1px solid var(--rand); padding: 12px 20px; }
  .inhoud { max-width: 900px; margin: 0 auto; display: flex; gap: 20px;
            align-items: flex-start; flex-wrap: wrap; }
  .redenen { display: flex; gap: 6px; flex-wrap: wrap; flex: 1 1 460px; }
  button { font: inherit; cursor: pointer; border-radius: 8px;
           border: 1px solid var(--rand); background: var(--paneel);
           color: var(--tekst); padding: 6px 10px; }
  button:focus-visible { outline: 2px solid var(--goed); outline-offset: 2px; }
  button kbd { font: 11px ui-monospace, monospace; color: var(--stil);
               border: 1px solid var(--rand); border-radius: 4px; padding: 0 4px;
               margin-right: 6px; }
  button.aan { background: var(--twijfel); color: #131313; border-color: var(--twijfel); }
  button.aan kbd { color: #131313; border-color: #131313; }
  .oordeel { display: flex; gap: 8px; }
  .oordeel button { padding: 10px 16px; font-weight: 600; }
  .oordeel .g { border-color: var(--goed); color: var(--goed); }
  .oordeel .t { border-color: var(--twijfel); color: var(--twijfel); }
  .oordeel .w { border-color: var(--weg); color: var(--weg); }
  .oordeel .g:hover { background: var(--goed); color: #131313; }
  .oordeel .t:hover { background: var(--twijfel); color: #131313; }
  .oordeel .w:hover { background: var(--weg); color: #131313; }
  #klaar { text-align: center; padding: 80px 0; color: var(--stil); }
  #melding { flex: 1 1 100%; color: var(--twijfel); font-size: 14px; }
  @media (max-width: 600px) { .toetsen { display: none; } }
</style></head><body>
<header>
  <b>Keuring</b>
  <span class="stil" id="voortgang"></span>
  <span class="stil" id="stand"></span>
  <span class="stil toetsen" style="margin-left:auto">1 goed &middot; 2 twijfel &middot; 3 weg
    &middot; u terug &middot; letters voor een reden</span>
  <a class="stil" id="uitleg" href="/uitleg" target="_blank">uitleg</a>
</header>
<main id="main"></main>
<footer><div class="inhoud">
  <div id="melding" hidden></div>
  <div class="redenen" id="redenen"></div>
  <div class="oordeel">
    <button class="g" onclick="oordeel('goed')">1 goed</button>
    <button class="t" onclick="oordeel('twijfel')">2 twijfel</button>
    <button class="w" onclick="oordeel('weg')">3 weg</button>
  </div>
</div></footer>
<script>
let item = null, gekozen = new Set(), redenen = [], alleRedenen = {};
const TAAL = {nl: "Nederlands", en: "Engels"};

// Naam en code reizen mee in elke aanvraag. De naam wordt één keer gevraagd
// en in deze browser onthouden.
const params = new URLSearchParams(location.search);
let WIE = params.get("wie");
try { WIE = WIE || localStorage.getItem("keuring-wie"); } catch (e) {}
while (!WIE || !WIE.replace(/[^a-z0-9]/gi, "")) {
  WIE = prompt("Wat is je voornaam? Die komt bij je oordelen te staan.") || "";
}
WIE = WIE.toLowerCase().replace(/[^a-z0-9]/g, "").slice(0, 30);
try { localStorage.setItem("keuring-wie", WIE); } catch (e) {}
const ACHTER = "?wie=" + encodeURIComponent(WIE) +
  (params.get("code") ? "&code=" + encodeURIComponent(params.get("code")) : "");
if (params.get("code")) document.getElementById("uitleg").href =
  "/uitleg?code=" + encodeURIComponent(params.get("code"));

function esc(s) {
  return (s || "").replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}
function soort(i) {
  if (i.soort) return i.soort === "pretraining" ? "corpus" : "instructie";
  return "tekst" in i ? "corpus" : "instructie";
}
function merk(t, klasse) { return '<span class="merk ' + (klasse || '') + '">' + esc(t) + '</span>'; }

async function volgende() {
  const r = await fetch("/api/volgende" + ACHTER);
  if (!r.ok) { document.getElementById("main").innerHTML =
    '<div id="klaar">' + esc(await r.text()) + '</div>'; return; }
  const d = await r.json();
  alleRedenen = d.redenen;
  document.getElementById("voortgang").textContent =
    WIE + ": " + d.klaar + " geoordeeld";
  document.getElementById("stand").textContent =
    d.stand.goed + " goed / " + d.stand.twijfel + " twijfel / " + d.stand.weg + " weg";
  gekozen = new Set();
  zonderReden = null; meld("");
  item = d.item;
  const m = document.getElementById("main");
  if (!item) {
    redenen = []; tekenRedenen();
    m.innerHTML = '<div id="klaar">Nieuwe tekst wordt opgehaald&hellip;</div>';
    setTimeout(volgende, 1500);
    return;
  }
  redenen = alleRedenen[soort(item)];
  tekenRedenen();
  const tekens = (item.tekens || 0).toLocaleString("nl-NL") + " tekens";
  if (soort(item) === "corpus") {
    m.innerHTML =
      '<div class="kop">' + merk("pretraining", "vak") +
      (item.taal ? merk(TAAL[item.taal] || item.taal) : '') +
      merk(item.bron || item.groep, "bron") + merk(item.licentie) + merk(tekens) +
      (item.url ? '<a class="stil" target="_blank" rel="noopener" href="' + esc(item.url) + '">bron</a>' : '') +
      '</div><div class="stil" style="margin-bottom:10px">' + esc(item.id) + '</div>' +
      '<pre class="tekst">' + esc(item.tekst) +
      (item.afgekapt ? '\n\n[hier afgekapt; dit item komt uit de oude pool]' : '') + '</pre>' +
      '<p class="einde">einde van het document</p>';
  } else {
    m.innerHTML =
      '<div class="kop">' + merk("finetuning", "vak") +
      (item.taal ? merk(TAAL[item.taal] || item.taal) : '') +
      merk(item.taak || item.groep, "bron") + merk(item.bron) + merk(tekens) + '</div>' +
      '<div class="vak"><h3>Wat het model te lezen krijgt</h3><pre class="tekst">' + esc(item.prompt) + '</pre></div>' +
      '<div class="vak"><h3>Wat het model leert antwoorden</h3><pre class="tekst">' + esc(item.antwoord) + '</pre></div>';
  }
  window.scrollTo(0, 0);
}

function tekenRedenen() {
  document.getElementById("redenen").innerHTML = redenen.map(r =>
    '<button title="' + esc(r[2]) + '" class="' + (gekozen.has(r[1]) ? 'aan' : '') +
    '" onclick="wissel(\'' + r[1] + '\')"><kbd>' + r[0] + '</kbd>' + r[1] + '</button>'
  ).join("");
}

function wissel(naam) {
  if (gekozen.has(naam)) gekozen.delete(naam); else gekozen.add(naam);
  tekenRedenen();
}

// Twijfel of weg zonder reden zegt het rapport niet waaróm. In de eerste
// ronde (14-09-2026) had een op de drie afkeuringen geen reden. Eén keer
// vragen, en een tweede druk gaat alsnog zonder reden door.
let zonderReden = null;
function meld(tekst) {
  const m = document.getElementById("melding");
  m.textContent = tekst; m.hidden = !tekst;
}

async function oordeel(welk) {
  if (!item) return;
  if (welk !== "goed" && gekozen.size === 0 && zonderReden !== welk) {
    zonderReden = welk;
    meld("Kies eerst een reden hieronder. Druk nog een keer op " + welk +
         " om zonder reden door te gaan.");
    return;
  }
  zonderReden = null; meld("");
  const n = item.n;
  item = null;
  await fetch("/api/oordeel" + ACHTER, {method: "POST", body: JSON.stringify({
    n: n, oordeel: welk, redenen: [...gekozen]})});
  volgende();
}

async function terug() {
  await fetch("/api/terug" + ACHTER, {method: "POST"});
  volgende();
}

document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "1") oordeel("goed");
  else if (e.key === "2") oordeel("twijfel");
  else if (e.key === "3") oordeel("weg");
  else if (e.key === "u") terug();
  else {
    const r = redenen.find(x => x[0] === e.key);
    if (r) wissel(r[1]);
  }
});
volgende();
</script></body></html>
"""


class Keurder:
    """Houdt de pool en de oordelen bij, en vult de pool aan uit de stromen.
    Eén slot om alles heen, want de server bedient meerdere browsers tegelijk
    en schrijft naar één bestand."""

    def __init__(self, welke: str):
        self.welke = welke
        self.pool = laad_pool(welke)
        self.oordelen = laad_oordelen(welke)
        self.laatste: dict[str, str] = {}
        self.slot = threading.Lock()
        self.vakken = VAKKEN[welke]
        self.rng = random.Random()

        posities = Posities()
        self.corpus: dict[str, list[CorpusStroom]] = defaultdict(list)
        if any(s == "pretraining" for s, _ in self.vakken):
            for pad, taal in corpus_bronnen():
                self.corpus[taal].append(CorpusStroom(pad, taal, posities))
        self.instructie = None
        if any(s == "finetuning" for s, _ in self.vakken) and INSTRUCTIE.exists():
            self.instructie = InstructieStroom(INSTRUCTIE, posities)
        for stromen in self.corpus.values():
            for s in stromen:
                s.start()
        if self.instructie:
            self.instructie.start()
        threading.Thread(target=self._vul, daemon=True).start()

    def sleutel(self, item: dict) -> str:
        return f"{item['groep']}|{item['n']}"

    def _trek(self, soort: str, taal: str) -> dict | None:
        """Een item uit dit vak, van een willekeurige bron of taak die er een
        klaar heeft. Gelijk per bron en niet naar gewicht: een afkeur-
        percentage per bron vraagt om genoeg items per bron, ook bij de kleine."""
        if soort == "pretraining":
            kandidaten = [s for s in self.corpus.get(taal, []) if s.klaar]
            return self.rng.choice(kandidaten).pak() if kandidaten else None
        if not self.instructie:
            return None
        taken = self.instructie.taken(taal)
        return self.instructie.pak(taal, self.rng.choice(taken)) if taken else None

    def _levend(self, soort: str, taal: str) -> bool:
        if soort == "pretraining":
            return any(s.is_alive() for s in self.corpus.get(taal, []))
        return bool(self.instructie and self.instructie.is_alive()
                    and (not self.instructie.tellingen or any(
                        k.startswith(taal + "/") for k in self.instructie.tellingen)))

    def _vul(self) -> None:
        beurt = len(self.pool)
        while True:
            with self.slot:
                verst = max((len(v) for v in self.oordelen.values()), default=0)
                nodig = verst + VOORRAAD - len(self.pool)
            if nodig <= 0:
                time.sleep(0.5)
                continue
            # Strikt om de beurt. Een vak waarvan de draden nog opwarmen (de
            # eerste telling van de instructiedata duurt 40 seconden) wordt
            # afgewacht en niet overgeslagen; anders bestaat het begin van de
            # pool alleen uit het vak dat het snelst klaar was.
            vak = self.vakken[beurt % len(self.vakken)]
            item = self._trek(*vak)
            if not item:
                if self._levend(*vak):
                    time.sleep(0.3)
                else:
                    beurt += 1   # geen bron voor dit vak: overslaan
                continue
            beurt += 1
            with self.slot:
                item["n"] = len(self.pool)
                self.pool.append(item)
                STATE.mkdir(parents=True, exist_ok=True)
                with gzip.open(pool_pad(self.welke), "at", encoding="utf-8") as f:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")

    def volgende(self, wie: str) -> dict:
        with self.slot:
            van = self.oordelen[wie]
            item = next((i for i in self.pool if self.sleutel(i) not in van), None)
            t = Counter({"goed": 0, "twijfel": 0, "weg": 0})
            for o in van.values():
                t[o["oordeel"]] += 1
            return {"item": item, "klaar": len(van), "stand": t,
                    "redenen": REDENEN}

    def oordeel(self, wie: str, data: dict) -> None:
        if data.get("oordeel") not in STRENG:
            return
        with self.slot:
            try:
                item = self.pool[int(data["n"])]
            except (KeyError, ValueError, IndexError):
                return
            sleutel = self.sleutel(item)
            redenen = REDENEN[soort_van(item)]
            o = {
                "sleutel": sleutel,
                "set": self.welke,
                "wie": wie,
                "groep": item["groep"],
                "id": item.get("id", ""),
                "oordeel": data["oordeel"],
                "redenen": [r for r in data.get("redenen") or []
                            if any(r == x[1] for x in redenen)],
                "wanneer": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            self.oordelen[wie][sleutel] = o
            self.laatste[wie] = sleutel
            schrijf_oordeel(self.welke, o)
        # Live in de console, zodat wie de server draait ziet dat het binnenkomt.
        print(f"{o['wanneer'][11:16]}  {wie:<12} {o['oordeel']:<8} {o['groep']}"
              f"{'  [' + ', '.join(o['redenen']) + ']' if o['redenen'] else ''}",
              flush=True)

    def terug(self, wie: str) -> None:
        with self.slot:
            sleutel = self.laatste.pop(wie, None)
            if not sleutel:
                return
            self.oordelen[wie].pop(sleutel, None)
            schrijf_oordeel(self.welke, {"sleutel": sleutel, "wie": wie, "ongedaan": True,
                                         "wanneer": time.strftime("%Y-%m-%dT%H:%M:%S")})
        print(f"{time.strftime('%H:%M')}  {wie:<12} terug    {sleutel}", flush=True)


def _tailscale_naam() -> str:
    """De publieke naam van deze machine in Tailscale, of "" zonder Tailscale."""
    import subprocess
    try:
        uit = subprocess.run(["tailscale", "status", "--json"], capture_output=True,
                             timeout=5, check=True).stdout
        return json.loads(uit)["Self"]["DNSName"].rstrip(".")
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        return ""


def serveer(welke: str, poort: int, host: str = "127.0.0.1", code: str = "") -> None:
    keurder = Keurder(welke)
    pagina = PAGINA.replace("__SET__", welke).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def _stuur(self, status: int, inhoud: bytes, type_: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", type_)
            self.send_header("Content-Length", str(len(inhoud)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(inhoud)

        def _json(self, data) -> None:
            self._stuur(200, json.dumps(data, ensure_ascii=False).encode("utf-8"),
                        "application/json; charset=utf-8")

        def _toegang(self) -> tuple[str, str] | None:
            """(pad, beoordelaar), of None als de code niet klopt. Zonder
            naam geen oordeel, want dan is de overeenstemming niet te meten."""
            url = urlparse(self.path)
            q = parse_qs(url.query)
            gegeven = (q.get("code") or [""])[0]
            if code and gegeven != code:
                if url.path == "/":
                    # Een kale link is geen fout van de bezoeker: vraag de code.
                    melding = ("Die code klopt niet." if gegeven else
                               "Vul de code in die je bij de link hebt gekregen.")
                    self._stuur(200, CODEPAGINA.replace("__MELDING__", melding)
                                .encode("utf-8"), "text/html; charset=utf-8")
                else:
                    self._stuur(403, "Deze link mist de juiste code.".encode("utf-8"),
                                "text/plain; charset=utf-8")
                return None
            return url.path, schoon_naam((q.get("wie") or [""])[0])

        def do_GET(self):
            if urlparse(self.path).path == "/uitleg":
                inhoud = UITLEG.read_bytes() if UITLEG.exists() else b"geen uitleg"
                self._stuur(200, inhoud, "text/html; charset=utf-8")
                return
            toegang = self._toegang()
            if not toegang:
                return
            weg, wie = toegang
            if weg == "/":
                self._stuur(200, pagina, "text/html; charset=utf-8")
            elif weg == "/api/volgende" and wie:
                self._json(keurder.volgende(wie))
            else:
                self._stuur(404, b"niet gevonden", "text/plain; charset=utf-8")

        def do_POST(self):
            toegang = self._toegang()
            if not toegang:
                return
            weg, wie = toegang
            lengte = min(int(self.headers.get("Content-Length") or 0), 100_000)
            ruw = self.rfile.read(lengte) if lengte else b"{}"
            if not wie:
                self._stuur(400, b"naam ontbreekt", "text/plain; charset=utf-8")
            elif weg == "/api/oordeel":
                try:
                    keurder.oordeel(wie, json.loads(ruw))
                except ValueError:
                    pass
                self._json({"ok": True})
            elif weg == "/api/terug":
                keurder.terug(wie)
                self._json({"ok": True})
            else:
                self._stuur(404, b"niet gevonden", "text/plain; charset=utf-8")

        def log_message(self, *a):   # stil, anders loopt de console vol
            pass

    server = ThreadingHTTPServer((host, poort), Handler)
    bronnen = {t: len(s) for t, s in keurder.corpus.items()}
    print(f"Keuring '{welke}': {len(keurder.pool)} items in de pool, "
          f"pretrainingbronnen {bronnen or 'geen'}, finetuning "
          f"{'ja' if keurder.instructie else 'nee'}.")
    for wie, van in sorted(keurder.oordelen.items()):
        print(f"  {wie or '(zonder naam)'}: {len(van)} geoordeeld")
    achter = f"/?code={code}" if code else ""
    print(f"Zelf openen: http://127.0.0.1:{poort}{achter}   (stoppen met Ctrl-C)")
    if not code:
        print("Geen --code gezet: deel dit adres niet buiten de eigen laptop.")
    else:
        # Het 127.0.0.1-adres hierboven werkt alleen op deze laptop. Dat werd
        # gedeeld en gaf bij de ontvangers "deze site is niet bereikbaar".
        naam = _tailscale_naam()
        if naam:
            print(f"Delen:       https://{naam}{achter}")
            print(f"Uitleg:      https://{naam}/uitleg{achter[1:]}")
            print(f"             (werkt zodra 'tailscale funnel {poort}' draait)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nGestopt. Uitkomst met: python -m src.data.keuring "
              f"--set {welke} --rapport")


def main() -> None:
    p = argparse.ArgumentParser(description="Data met de hand keuren")
    p.add_argument("--set", dest="welke", default="alles",
                   choices=sorted(VAKKEN))
    p.add_argument("--poort", type=int, default=8300)
    p.add_argument("--rapport", action="store_true")
    p.add_argument("--host", default="127.0.0.1",
                   help="0.0.0.0 om op het lokale netwerk bereikbaar te zijn")
    p.add_argument("--code", default="",
                   help="geheime code die in de gedeelde link moet staan")
    a = p.parse_args()
    if a.host != "127.0.0.1" and not a.code:
        p.error("--host buiten de eigen laptop vraagt om een --code")

    if a.rapport:
        rapport(a.welke)
        return
    serveer(a.welke, a.poort, a.host, a.code)


if __name__ == "__main__":
    main()
