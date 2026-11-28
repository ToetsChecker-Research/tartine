"""Gedeelde bouwstenen voor de Boterham-datapijplijn.

Elk document dat door de pijplijn gaat is een JSON-object met een vaste vorm:

    {"id": ..., "text": ..., "source": ..., "license": ..., "url": ..., "date": ...}

Corpora worden gzip-gecomprimeerd weggeschreven als JSONL. Alles is streaming en
resumable, want een run over honderdduizenden documenten gaat een keer stuk.
"""

from __future__ import annotations

import gzip
import zlib
import io
import json
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = ROOT / "data" / "corpus"
RAW_DIR = ROOT / "data" / "raw"
STATE_DIR = ROOT / "data" / "state"
for d in (CORPUS_DIR, RAW_DIR, STATE_DIR):
    d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Licenties. Elke bron moet er een hebben, anders komt hij het corpus niet in.
# --------------------------------------------------------------------------

LICENSES = {
    # Auteurswet art. 11: geen auteursrecht op wetten, besluiten, verordeningen
    # en rechterlijke uitspraken van de openbare macht.
    "pd-art11-aw": "Publiek domein (Auteurswet art. 11)",
    # Auteurswet art. 15b: werk dat door of vanwege de openbare macht openbaar is
    # gemaakt mag verder worden verveelvoudigd, tenzij het auteursrecht
    # uitdrukkelijk is voorbehouden. Dit is de grondslag voor parlementaire
    # stukken. Een debatverslag is geen wet, geen besluit, geen verordening en
    # geen rechterlijke uitspraak, dus art. 11 gaat er niet over. Het verschil is
    # niet academisch: 15b kent een voorbehoud-uitzondering die 11 niet heeft, en
    # geldt alleen waar de openbare macht zelf maker of rechtverkrijgende is.
    "pd-art15b-aw": "Vrij herbruikbaar (Auteurswet art. 15b)",
    "pd": "Publiek domein (auteursrecht verlopen)",
    "cc-by-sa-4.0": "Creative Commons BY-SA 4.0",
    "cc-by-4.0": "Creative Commons BY 4.0",
    "cc-by-2.5": "Creative Commons BY 2.5",
    "cc-by-sa-3.0": "Creative Commons BY-SA 3.0",
    "cc-by-sa-2.5": "Creative Commons BY-SA 2.5",
    "cc-by-3.0": "Creative Commons BY 3.0",
    "cc-by-2.0": "Creative Commons BY 2.0",
    "cc0-1.0": "Creative Commons Zero 1.0",
    "apache-2.0": "Apache License 2.0",
    "mit": "MIT-licentie",
    # Examenblad: hergebruik mag, maar alleen ongewijzigd. Wij schonen de tekst,
    # dus deze bron gaat niet mee in een publicatie.
    "cvte-bronvermelding-ongewijzigd": "CvTE: bronvermelding, alleen ongewijzigd",
    # EU-besluit 2011/833/EU: hergebruik van Commissiedocumenten toegestaan.
    "eu-reuse": "EU-hergebruikbesluit 2011/833/EU",
    # De Belgische tegenhanger van artikel 11 Auteurswet: officiële akten van
    # de overheid zijn uitgesloten van auteursrechtelijke bescherming. Staat in
    # het Wetboek van economisch recht en niet in een auteurswet, want België
    # heeft zijn auteursrecht daarin ondergebracht.
    "pd-be-xi172": "Publiek domein (WER art. XI.172 §2, België)",
}

# Schrijfwijzen die in records staan, naar de code uit LICENSES. De eerste
# acht zijn de Edurep-codes die de wikiwijs-fetcher overneemt.
LICENTIE_SPELLING = {
    "cc-by-40": "cc-by-4.0",
    "cc-by-sa-40": "cc-by-sa-4.0",
    "cc-by-30": "cc-by-3.0",
    "cc-by-sa-30": "cc-by-sa-3.0",
    "cc-by-25": "cc-by-2.5",
    "cc-by-sa-25": "cc-by-sa-2.5",
    "cc0-10": "cc0-1.0",
    "publicdomain": "pd",
    "cc0": "cc0-1.0",
}


def licentiecode(code: str) -> str:
    return LICENTIE_SPELLING.get(code, code)

# Licenties waaronder een document in de gepubliceerde dataset mag. Wat hier
# niet in staat gaat er niet in, ook niet als het in het trainingscorpus zit.
OPEN_LICENTIES = frozenset(LICENSES) - {"cvte-bronvermelding-ongewijzigd"}

# De grondslag hoort bij de bron, niet bij het losse document. Een fetcher die
# vandaag draait schrijft de juiste code in elk nieuw record, maar wat gisteren
# is opgehaald houdt de code van toen. Zonder deze tabel zou een correctie pas
# gelden voor wat je hierna ophaalt, en bleef DATASHEET.md het oude beeld tonen
# zolang er een oud document vooraan in een bestand staat.
BRON_LICENTIE = {
    # Art. 11: dit zijn letterlijk de categorieen die het artikel opsomt.
    "rechtspraak":      "pd-art11-aw",
    "wetten":           "pd-art11-aw",   # het Basiswettenbestand
    "staatsblad":       "pd-art11-aw",   # wetten en koninklijke besluiten
    # Art. 15b: overheidspublicaties die geen wet en geen uitspraak zijn.
    "handelingen":      "pd-art15b-aw",
    "kamerdebatten":    "pd-art15b-aw",  # VLOS-verslagen via opendata.tweedekamer.nl
    "kamerstukken":     "pd-art15b-aw",
    "kamervragen":      "pd-art15b-aw",
    "kamervragen_open": "pd-art15b-aw",
    "staatscourant":    "pd-art15b-aw",  # mengsel van besluiten en mededelingen
    "tractatenblad":    "pd-art15b-aw",
    # De decentrale bladen. Op 15b en niet op 11, terwijl een gemeentelijke
    # verordening onder art. 11 zou vallen: deze bladen bevatten naast
    # verordeningen en besluiten ook bekendmakingen en kennisgevingen, en dat
    # zijn geen van de vier categorieën die art. 11 opsomt. De ruimere grondslag
    # dekt allebei, dus die staat hier. Wie per document de sterkere claim wil,
    # moet eerst op documenttype splitsen.
    "gemeenteblad":     "pd-art15b-aw",
    "provinciaalblad":  "pd-art15b-aw",
    "waterschapsblad":  "pd-art15b-aw",
    "bladgr":           "pd-art15b-aw",
    "wikipedia":        "cc-by-sa-4.0",
    "wikisource":       "cc-by-sa-4.0",
    # Wikinews staat op CC BY 2.5 en niet op BY-SA: dat is de licentie die dat
    # project bij zijn start koos en nooit heeft omgezet. Het verschil telt bij
    # publicatie van de dataset, dus het staat hier apart.
    "wikinews":         "cc-by-2.5",
    "wikibooks":        "cc-by-sa-4.0",
    "wikiquote":        "cc-by-sa-4.0",
    "species":          "cc-by-sa-4.0",
    # Europees Parlement: besluit 2011/833/EU over hergebruik van documenten
    # van de instellingen. Let op de kanttekening in fetch_europarl.py: een
    # deel van deze tekst is vertaald Nederlands.
    "europarl":         "eu-reuse",
    # Wiktionary: de artikelen zijn CC BY-SA. De citaten uit uitgegeven boeken
    # die erin staan zijn dat niet, en die gaan daarom standaard alleen in de
    # meta mee, niet in de tekst. Zie fetch_wiktionary.py.
    "wiktionary":       "cc-by-sa-4.0",
    # Wikiwijs staat hier bewust niet: de licentie verschilt per arrangement
    # (CC BY 3.0, BY-SA 4.0, CC0, ...) en wordt per document uit de export
    # gelezen. Tot 16-09-2026 stond hier cc-by-sa-4.0, en dat overschreef in de
    # datasheet elk arrangement met een andere licentie.
    #
    # Dezelfde bronnen in een andere taal of een andere kolom. Geteld in de
    # corpusrapporten van 15-09: elk document van deze bronnen draagt deze code.
    "eurlex":           "eu-reuse",
    "eurlex_en":        "eu-reuse",
    "europarl_en":      "eu-reuse",
    "belgischstaatsblad": "pd-be-xi172",
    "gutenberg":        "pd",
    "gutenberg_en":     "pd",
    "wikipedia_en":     "cc-by-sa-4.0",
    "wikibooks_en":     "cc-by-sa-4.0",
    "wikisource_en":    "cc-by-sa-4.0",
    "wikinews_en":      "cc-by-2.5",
    # Rijksoverheid.nl verklaart zijn tekst CC0; beeld valt er expliciet buiten
    # en halen we dus niet op.
    "rijksoverheid":    "cc0-1.0",
    # Examenblad: auteursrecht bij de Staat der Nederlanden, hergebruik
    # toegestaan mits met bronvermelding en zonder wijziging van het werk.
    "examens":          "cvte-bronvermelding-ongewijzigd",
}


# --------------------------------------------------------------------------
# Collecties: waar een bron in de gepubliceerde dataset thuishoort.
# --------------------------------------------------------------------------
#
# Drie bakken, en de reden dat ze bestaan is dat ze los van elkaar bruikbaar
# moeten zijn. Wie een Nederlands model traint wil `nederlands` en niets anders;
# wie de mix wil onderzoeken zet er `engels` bij; wie een score publiceert moet
# kunnen laten zien dat `bench` er wél of juist níet in zat. Zonder dit veld is
# dat achteraf alleen te reconstrueren uit een lijst bronnamen in iemands hoofd.
#
# Let op het verschil met `source`: een bron is waar de tekst vandaan komt
# (rechtspraak, wikipedia), een collectie is waar hij in de dataset staat. De
# KOOP-fetcher gebruikt het woord "collectie" intern voor iets anders, namelijk
# de indeling van officielebekendmakingen.nl; die komt hier terug als `source`.
COLLECTIES = {
    "nederlands": "Nederlandstalig bronmateriaal",
    "engels":     "Engelstalig bronmateriaal",
    # Bestaande evaluatiesets waarvan we de train-split gebruiken. Apart, omdat
    # deze data één eigenschap heeft die de rest niet heeft: er hangt een
    # testset aan die we ook meten. Wie de collectie eruit filtert weet zeker
    # dat er geen enkele benchmark aan het model is voorgekomen.
    "bench":      "Train-split van een bestaande benchmark",
}

BRON_COLLECTIE = {
    # Nederlands: alles wat er op 19-08-2026 in het corpus zat.
    "rechtspraak":      "nederlands",
    "wetten":           "nederlands",
    "staatsblad":       "nederlands",
    "staatscourant":    "nederlands",
    "tractatenblad":    "nederlands",
    "handelingen":      "nederlands",
    "kamerdebatten":    "nederlands",
    "kamerstukken":     "nederlands",
    "kamervragen":      "nederlands",
    "kamervragen_open": "nederlands",
    "gemeenteblad":     "nederlands",
    "provinciaalblad":  "nederlands",
    "waterschapsblad":  "nederlands",
    "bladgr":           "nederlands",
    "eurlex":           "nederlands",
    "eurlex_en":        "engels",
    "vlaamse_codex":    "nederlands",
    "belgischstaatsblad": "nederlands",
    "vlaamsparlement":  "nederlands",
    "wikipedia":        "nederlands",
    "wikisource":       "nederlands",
    "wikinews":         "nederlands",
    "wikibooks":        "nederlands",
    "wikiquote":        "nederlands",
    "wiktionary":       "nederlands",
    "species":          "nederlands",
    "wikiwijs":         "nederlands",
    "rijksoverheid":    "nederlands",
    "examens":          "nederlands",
    "onderzoek":        "nederlands",
    # Europarl is de Nederlandse kolom van een tweetalig bestand. De Engelse
    # kolom staat in hetzelfde archief en komt als `europarl_en` binnen; dat is
    # dezelfde bron en een andere collectie, en precies daarom staat de taal
    # niet in `source` maar hier.
    "europarl":         "nederlands",
    "europarl_en":      "engels",
    "gutenberg":        "nederlands",
    "gutenberg_en":     "engels",
    "dbnl":             "nederlands",
    "wikipedia_en":     "engels",
    # Uit de Common Pile. De licentie staat per document in het bestand en
    # wordt daar overgenomen, niet hier aangenomen: Stack Exchange is CC BY-SA
    # maar per bijdrage kan de versie verschillen.
    "stackexchange":    "engels",
    "ubuntu_irc":       "engels",
    "wikimedia_en":     "engels",
    "pubmed_en":        "engels",
    # Deze zes stonden hier tot 16-09-2026 niet in, terwijl ze wel in `DELEN`
    # van `fetch_commonpile.py` staan en dus binnenkwamen. Gevolg: de bouw zet
    # met `standaard="nederlands"` Engelstalige boeken en lesmateriaal in de
    # Nederlandse collectie, en de datasheet zette er een `?` bij. Een bron die
    # opgehaald kan worden hoort hier te staan; `scripts/herkomst.py` meldt wat
    # er ontbreekt.
    "doab_en":          "engels",
    "pressbooks_en":    "engels",
    "libretexts_en":    "engels",
    "news_en":          "engels",
    "oercommons_en":    "engels",
    "pdreview_en":      "engels",
    "wikibooks_en":     "engels",
    "wikinews_en":      "engels",
    "wikisource_en":    "engels",
    # Instructiedata van mensen. `oasst` en `dolly` zijn volledig Engels;
    # `aya` staat er met opzet NIET in, want dat is per rij Nederlands of
    # Engels en `bouw_vaardigheden.py` zet de collectie daar zelf op de taal.
    # Zou hij hier staan, dan kreeg de helft stilzwijgend het verkeerde label.
    "oasst":            "engels",
    "dolly":            "engels",
    "squad_nl":         "bench",
    "gsm8k":            "bench",
    "tldr":             "bench",
}


def collectie_van(bron: str, standaard: str | None = None) -> str:
    """De collectie van een bron, of `standaard` als hij niet geregistreerd is.

    Zonder `standaard` is een onbekende bron een fout. Dat is de strenge kant en
    die hoort bij gereedschap dat rapporteert: een datasheet die een bron in de
    verkeerde bak zet is erger dan een datasheet die stukloopt.

    Met `standaard` is het de milde kant, en die hoort bij het wegschrijven. Een
    fetcher die tien uur draait mag niet omvallen op een naam die iemand vergat
    toe te voegen. `scripts/herkomst.py` meldt wat er ontbreekt, dus het blijft
    niet onopgemerkt.

    Een bron met een dubbele punt erin ("kamervragen:ah-tk-...") telt als zijn
    deel vóór de dubbele punt: dat is de bron, de rest is het document.
    """
    kaal = bron.split(":", 1)[0] if bron else ""
    if kaal in BRON_COLLECTIE:
        return BRON_COLLECTIE[kaal]
    if standaard is not None:
        return standaard
    raise ValueError(
        f"Bron {bron!r} staat niet in BRON_COLLECTIE (src/data/common.py). "
        f"Zet hem daar neer met de collectie waar hij hoort: "
        f"{', '.join(COLLECTIES)}.")


@dataclass
class Document:
    id: str
    text: str
    source: str
    license: str
    url: str = ""
    date: str = ""
    meta: dict = field(default_factory=dict)
    # Leeg laten is het normale geval: dan volgt de collectie uit de bron. Een
    # fetcher die het beter weet (dezelfde bron, andere taal) zet hem zelf.
    collection: str = ""

    def __post_init__(self) -> None:
        if not self.collection:
            self.collection = collectie_van(self.source, standaard="nederlands")

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


# --------------------------------------------------------------------------
# JSONL lezen en schrijven
# --------------------------------------------------------------------------

def _open(path: Path, mode: str):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", encoding="utf-8", newline="\n")
    return open(path, mode, encoding="utf-8", newline="\n")


def write_jsonl(path: str | Path, docs: Iterable[Document | dict], append: bool = False) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with _open(path, "a" if append else "w") as f:
        for d in docs:
            f.write((d.to_json() if isinstance(d, Document) else json.dumps(d, ensure_ascii=False)) + "\n")
            n += 1
    return n


def schrijf_en_boek(pad: str | Path, buffer: list, ledger) -> None:
    """Schrijft de buffer weg en boekt de id's daarna pas in de ledger.

    De volgorde is het hele punt. Ging de ledger eerst, dan gold een document
    als binnen zodra het gedownload was, terwijl het pas bij de volgende flush
    op schijf kwam. Een crash daartussen (21-08-2026) maakte die documenten
    onbereikbaar: ze staan nergens en worden nooit meer opgehaald, want de
    ledger slaat ze over.
    """
    if not buffer:
        return
    write_jsonl(pad, buffer, append=True)
    for doc in buffer:
        ledger.add(doc.id if hasattr(doc, "id") else doc["id"])
    ledger.flush()
    buffer.clear()


def read_jsonl(path: str | Path) -> Iterator[dict]:
    """Leest een JSONL-bestand en slaat kapotte regels over.

    Wij schrijven gzip in append-modus, dus een bestand is een reeks losse
    gzip-leden. Als er nog een fetcher in schrijft kan het laatste lid halverwege
    ophouden. Dat mag de hele leesbeurt niet laten klappen: we nemen wat er staat
    en de rest komt bij de volgende run mee.
    """
    path = Path(path)
    if not path.exists():
        return
    for line in _regels(path):
        line = line.strip()
        if line:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def read_jsonl_deel(path: str | Path, deel: int, aantal: int) -> Iterator[dict]:
    """Als read_jsonl, maar levert alleen elke `aantal`-ste regel vanaf `deel`.

    Bestaansreden: de werkers verdelen het corpus met `i % aantal == deel`. Deden
    ze dat met read_jsonl, dan draait `json.loads` op élke regel van élk bestand
    en gooit elke werker vijftien van de zestien resultaten meteen weg. Gemeten
    op 17-08-2026 over 20.000 regels: uitpakken kost 4,38s, uitpakken plus alles
    parseren 6,16s, uitpakken plus alleen het eigen deel parseren 4,32s. Dat is
    30% van het leeswerk, en met zestien werkers over 1,16 miljoen documenten
    telt dat op.

    Het uitpakken zelf blijft zestien keer gebeuren. Dat kost minder dan het
    lijkt (gzip is snel) en het houdt de werkers volledig onafhankelijk: geen
    wachtrij, geen leesproces dat gigabytes tekst door pipes duwt, en een
    perfecte verdeling ook als één bron veel groter is dan de rest. Wil je dat
    ook weg, dan moet je de bronbestanden eenmalig voorsplitsen.
    """
    path = Path(path)
    if not path.exists():
        return
    i = -1
    for line in _regels(path):
        if not line.strip():
            continue
        i += 1
        if i % aantal != deel:
            continue        # niet van ons: niet parseren
        try:
            yield json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue


_GZIP_KOP = b"\x1f\x8b\x08"


def _volgend_gzip_lid(ruw, vanaf: int) -> int | None:
    """Byte-positie van het eerstvolgende gzip-lid dat echt uit te pakken is."""
    ruw.seek(vanaf)
    blok_start = vanaf
    while True:
        blok = ruw.read(1 << 20)
        if not blok:
            return None
        zoek = 0
        while True:
            j = blok.find(_GZIP_KOP, zoek)
            if j < 0:
                break
            kandidaat = blok_start + j
            ruw.seek(kandidaat)
            try:
                zlib.decompressobj(31).decompress(ruw.read(65536))
                return kandidaat
            except zlib.error:
                zoek = j + 1      # toevallig dezelfde drie bytes in gecomprimeerde data
            ruw.seek(blok_start + len(blok))
        blok_start += len(blok) - 2
        ruw.seek(blok_start)


def _regels(path: Path) -> Iterator[str]:
    """Regels uit een .jsonl of .jsonl.gz, en een beschadigd gzip-lid is geen einde.

    Op 15-09-2026 viel een corpusbouw van 21 uur om doordat een lid midden in
    een bronbestand kapot was ("invalid block type"). `zlib.error` is geen
    `OSError`, dus de lezer ving hem niet, en alle acht werkers stopten op
    dezelfde plek. Nu wordt het kapotte lid overgeslagen: verder bij het
    volgende lid dat wel uit te pakken is, met een melding op stderr. Wat verloren
    gaat is dat ene lid, een schrijfblok van 200 tot 2.000 documenten.
    """
    if path.suffix != ".gz":
        with _open(path, "r") as f:
            yield from f
        return
    # Lid voor lid met zlib zelf, en niet via GzipFile: alleen zo is bekend waar
    # het lid begon dat stuk ging. Een eerste versie zocht vanaf de leespositie
    # min een megabyte terug en las zo hele leden dubbel.
    with open(path, "rb") as ruw:
        d = zlib.decompressobj(31)
        lid_start = 0
        rest = b""
        while True:
            data_off = ruw.tell()
            data = ruw.read(1 << 20)
            if not data:
                break
            while data:
                try:
                    uit = d.decompress(data)
                except zlib.error as e:
                    volgend = _volgend_gzip_lid(ruw, lid_start + 1)
                    if volgend is None:
                        return
                    print(f"  !! {path.name}: beschadigd gzip-lid bij byte {lid_start:,} "
                          f"({e}); verder bij {volgend:,}", file=sys.stderr, flush=True)
                    ruw.seek(volgend)
                    lid_start, rest, d = volgend, b"", zlib.decompressobj(31)
                    data = b""
                    break
                if uit:
                    *heel, rest = (rest + uit).split(b"\n")
                    for regel in heel:
                        yield regel.decode("utf-8", errors="replace") + "\n"
                if d.eof:
                    over = d.unused_data
                    data_off += len(data) - len(over)
                    lid_start, d, data = data_off, zlib.decompressobj(31), over
                else:
                    data = b""
        # Een laatste lid dat niet af is (een fetcher die nog schreef) levert
        # geen halve regel op.
        if rest and d.eof:
            yield rest.decode("utf-8", errors="replace")


def read_many(paths: Iterable[str | Path]) -> Iterator[dict]:
    for p in paths:
        yield from read_jsonl(p)


def corpus_files(pattern: str = "*.jsonl.gz") -> list[Path]:
    return sorted(CORPUS_DIR.glob(pattern))


# --------------------------------------------------------------------------
# Hervatbare voortgang: welke id's hebben we al binnen?
# --------------------------------------------------------------------------

class Ledger:
    """Houdt bij welke document-id's al opgehaald zijn, zodat een afgebroken
    download naadloos verder kan in plaats van opnieuw te beginnen."""

    def __init__(self, name: str):
        self.path = STATE_DIR / f"{name}.ids"
        self.seen: set[str] = set()
        if self.path.exists():
            self.seen = {l.strip() for l in self.path.open(encoding="utf-8") if l.strip()}
        self._fh = self.path.open("a", encoding="utf-8")

    def __contains__(self, key: str) -> bool:
        return key in self.seen

    def add(self, key: str) -> None:
        if key not in self.seen:
            self.seen.add(key)
            self._fh.write(key + "\n")

    def flush(self) -> None:
        self._fh.flush()

    def close(self) -> None:
        self._fh.flush()
        self._fh.close()

    def __len__(self) -> int:
        return len(self.seen)


# --------------------------------------------------------------------------
# Voortgang op de console
# --------------------------------------------------------------------------

class Progress:
    # Wanneer er voor het laatst ergens in dit proces een document langskwam.
    # Klassevariabele en geen veld op de instantie: een waakhond wil weten of er
    # nog íets beweegt, en niet welke bron toevallig aan de beurt is. Elke
    # fetcher telt via Progress, dus dit is het enige punt waar het hoeft.
    _hartslag: float = time.time()

    def __init__(self, label: str, total: int | None = None, every: float = 2.0):
        self.label, self.total, self.every = label, total, every
        self.n = 0
        self.bytes = 0
        self.t0 = time.time()
        self._last = 0.0
        Progress._hartslag = time.time()

    @classmethod
    def stil_sinds(cls) -> float:
        """Seconden sinds het laatste document, waar dan ook in dit proces."""
        return time.time() - cls._hartslag

    def update(self, n: int = 1, nbytes: int = 0) -> None:
        self.n += n
        self.bytes += nbytes
        now = time.time()
        Progress._hartslag = now
        if now - self._last >= self.every:
            self._last = now
            self.render()

    def render(self) -> None:
        dt = max(time.time() - self.t0, 1e-6)
        frac = f"/{self.total:,}" if self.total else ""
        mb = self.bytes / 1e6
        sys.stderr.write(
            f"\r  {self.label}: {self.n:,}{frac} docs | {mb:,.0f} MB | "
            f"{self.n/dt:,.0f} docs/s | {int(dt)}s     ")
        sys.stderr.flush()

    def done(self) -> None:
        self.render()
        sys.stderr.write("\n")
        sys.stderr.flush()


# --------------------------------------------------------------------------
# Beleefd downloaden
# --------------------------------------------------------------------------

TEMPO_PAD = STATE_DIR / "tempo.json"


def tempo_laden(bron: str) -> float | None:
    """Het tempo dat we de vorige keer bij deze bron gevonden hadden."""
    try:
        d = json.loads(TEMPO_PAD.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    item = d.get(bron) or {}
    try:
        return float(item["rps"])
    except (KeyError, TypeError, ValueError):
        return None


def tempo_bewaren(bron: str, rps: float, n_ok: int, n_429: int) -> None:
    """Schrijft atomair, zodat een half weggeschreven bestand niet blijft staan."""
    try:
        d = json.loads(TEMPO_PAD.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        d = {}
    if not isinstance(d, dict):
        d = {}
    d[bron] = {"rps": round(rps, 2), "gelukt": n_ok, "geweigerd": n_429,
               "bijgewerkt": time.strftime("%Y-%m-%d %H:%M")}
    tijdelijk = TEMPO_PAD.with_suffix(".tmp")
    try:
        TEMPO_PAD.parent.mkdir(parents=True, exist_ok=True)
        tijdelijk.write_text(json.dumps(d, indent=2, ensure_ascii=False),
                             encoding="utf-8")
        tijdelijk.replace(TEMPO_PAD)
    except OSError:
        pass          # het tempo onthouden is een gemak, geen voorwaarde


class Throttle:
    """Zelfregelende snelheidsbegrenzer, gedeeld over alle threads.

    Aanleiding: repository.overheid.nl beantwoordde met 16 workers vrijwel elke
    request met HTTP 429. Onze fetcher ving dat af met `except: return None` en
    gooide dus 98% van de antwoorden stilzwijgend weg. De voortgangsbalk liep
    door, de pagina's schoven op, en er kwam bijna niets binnen. Twee lessen:

      1. Een geweigerde request moet opnieuw, niet in de prullenbak. Anders
         verlies je de data en merk je het niet.
      2. Fouten die je wegslikt bestaan nog steeds. Ze worden hier geteld en
         getoond.

    Het algoritme is AIMD, hetzelfde principe als TCP-congestiecontrole: bij
    succes mag de snelheid rustig omhoog, bij een 429 gaat hij direct door de
    helft. Zo vind je de limiet van een server die hem nergens publiceert,
    zonder hem plat te leggen.
    """

    def __init__(self, start_rps: float = 4.0, min_rps: float = 0.5,
                 max_rps: float = 25.0, bron: str | None = None):
        self.rps = start_rps
        self.min_rps, self.max_rps = min_rps, max_rps
        self._slot = time.time()
        self._lock = threading.Lock()
        self.n_ok = 0
        self.n_429 = 0
        self.n_fout = 0
        self.n_op = 0

        # Wat we vorige keer bij deze bron vonden, onthouden we. Anders begint
        # elke herstart weer op de startwaarde en klimt de AIMD honderden
        # verzoeken lang naar dezelfde uitkomst. Bij een proces dat halverwege
        # wordt afgebroken (en dat gebeurt) is die kennis anders volledig weg.
        self.bron = bron
        self._sinds_opslag = 0
        if bron:
            onthouden = tempo_laden(bron)
            # `is not None` en niet `if onthouden`: een opgeslagen 0.0 is geldig
            # maar onwaar, en die zou stilzwijgend op de startwaarde terugvallen
            # in plaats van op de ondergrens.
            if onthouden is not None:
                self.rps = min(max_rps, max(min_rps, onthouden))

    def wacht(self) -> None:
        """Neemt een plek in de rij. Blokkeert tot dit verzoek mag."""
        with self._lock:
            nu = time.time()
            interval = 1.0 / self.rps
            self._slot = max(self._slot + interval, nu)
            slaap = self._slot - nu
        if slaap > 0:
            time.sleep(slaap)

    def gelukt(self) -> None:
        with self._lock:
            self.n_ok += 1
            # Deels additief, deels proportioneel. Puur additief (+0.01) duurde
            # in de praktijk te lang: na een paar halveringen zat de fetcher op
            # 0,4 verzoeken per seconde en had 25.000 documenten zeventien uur
            # gekost. Met een proportionele component klimt hij geometrisch
            # terug omhoog en blijft hij toch achteruit springen zodra de server
            # weer 429 geeft.
            self.rps = min(self.max_rps, self.rps + 0.03 + 0.01 * self.rps)
            self._sinds_opslag += 1
            opslaan = self.bron and self._sinds_opslag >= 200
            if opslaan:
                self._sinds_opslag = 0
                stand = (self.rps, self.n_ok, self.n_429)
        if opslaan:
            # Buiten het slot: schrijven naar schijf mag de andere threads niet
            # ophouden. Eens per 200 gelukte verzoeken is vaak genoeg om een
            # afgebroken run niet zijn kennis te laten verliezen.
            tempo_bewaren(self.bron, *stand)

    def geweigerd(self) -> float:
        """Meld een 429. Geeft terug hoe lang er geslapen moet worden."""
        with self._lock:
            self.n_429 += 1
            self.rps = max(self.min_rps, self.rps / 2)
            self._slot = time.time() + 2.0
            stand = (self.rps, self.n_ok, self.n_429)
        # Een weigering is precies de informatie die je wilt bewaren, dus die
        # schrijven we meteen weg en niet pas over 200 verzoeken.
        if self.bron:
            tempo_bewaren(self.bron, *stand)
        return 2.0

    def mislukt(self) -> None:
        with self._lock:
            self.n_fout += 1

    def opgegeven(self) -> None:
        """Een document dat na alle pogingen nog steeds 429 kreeg.

        Dit werd tot 18-08-2026 nergens geteld. `haal_met_geduld` gaf `None`
        terug en `mislukt()` werd bij een 429 niet aangeroepen, dus het
        eindrapport meldde "overig mislukt 0" terwijl er documenten weg waren.
        Bij handelingen ging het om ongeveer 26.000 van de 60.000
        indexposities: 43% van de bron, stil verdwenen achter een tellertje dat
        de verkeerde kant op keek.
        """
        with self._lock:
            self.n_op += 1

    def report(self) -> str:
        totaal = self.n_ok + self.n_429 + self.n_fout
        if not totaal:
            return "  (geen verzoeken)"
        staart = ""
        if self.n_op:
            staart = (f"\n  !! {self.n_op:,} documenten opgegeven na alle pogingen "
                      f"(alleen 429). Ze staan niet in de ledger,\n"
                      f"     dus een volgende run probeert ze opnieuw.")
        return (f"  verzoeken: {totaal:,} | gelukt {self.n_ok:,} "
                f"({100*self.n_ok/totaal:.1f}%) | 429 {self.n_429:,} | "
                f"overig mislukt {self.n_fout:,} | opgegeven {self.n_op:,} | "
                f"eindsnelheid {self.rps:.1f}/s{staart}")


def haal_met_geduld(sess, url: str, throttle: Throttle, pogingen: int = 9,
                    timeout: int = 90):
    """GET met snelheidsbegrenzing en backoff. Geeft de response of None.

    None betekent hier echt "dit document bestaat niet of is stuk", niet
    "de server had het even druk". Dat onderscheid is het hele punt.
    """
    for poging in range(pogingen):
        throttle.wacht()
        try:
            r = sess.get(url, timeout=timeout)
        except Exception:
            throttle.mislukt()
            time.sleep(1.5 * (poging + 1))
            continue
        if r.status_code == 200:
            throttle.gelukt()
            return r
        if r.status_code in (429, 503):
            wacht = r.headers.get("Retry-After")
            slaap = throttle.geweigerd()
            try:
                slaap = max(slaap, float(wacht))
            except (TypeError, ValueError):
                pass
            # Exponentieel wachten in plaats van lineair. Lineair (1x, 2x, 3x)
            # loopt bij een server die het echt te druk heeft in vijf stappen
            # naar 15 seconden en geeft dan op; exponentieel staat na negen
            # stappen op ruim vier minuten en dat is precies de tijd die een
            # drukke server nodig heeft. Wachten kost hier niets: er staan
            # andere werkers klaar en de doorvoer hangt aan de throttle, niet
            # aan deze lus.
            time.sleep(min(slaap * (2 ** poging), 240))
            continue
        throttle.mislukt()
        return None
    # Hier komen we alleen als élke poging 429 of een netwerkfout gaf. Dat is
    # iets anders dan "dit document bestaat niet", en het hoort geteld te
    # worden. Zie Throttle.opgegeven.
    throttle.opgegeven()
    return None


def start_waakhond(minuten: float = 25.0, code: int = 3) -> threading.Thread:
    """Stopt het proces als er `minuten` lang geen document meer binnenkwam.

    Aanleiding: op 25-08-2026 stond `haal_alles_op` 39 uur lang op 84% van een
    kern, zonder één open TCP-verbinding, zonder één geschreven document en
    zonder één regel log. Een nacht die niets oplevert kost meer dan wat de
    bron in die tijd had kunnen geven, en het is van buitenaf niet te zien:
    een proces dat druk lijkt en een proces dat vastloopt zien er hetzelfde uit.

    Waarom stoppen en niet herstellen: elke fetcher is hervatbaar via zijn
    ledger, dus opnieuw starten kost hooguit het blok dat nog niet gecommit was.
    Een waakhond die probeert te repareren wat hij niet begrijpt is gevaarlijker
    dan een waakhond die de stekker eruit trekt en het opschrijft.

    De grens staat bewust ruim. Een bron die terugduwt zakt via AIMD naar 0,5
    verzoeken per seconde, en dat is nog altijd honderden documenten per
    kwartier. Vijfentwintig minuten zonder één document is geen traagheid meer.
    """
    def kijk() -> None:
        while True:
            time.sleep(30)
            stil = Progress.stil_sinds()
            if stil > minuten * 60:
                print(f"\n\n!! WAAKHOND: {stil / 60:.0f} minuten geen enkel document. "
                      f"Het proces wordt gestopt.\n"
                      f"   Alles is hervatbaar via de ledgers in data/state/, dus "
                      f"opnieuw starten pakt de draad op.\n", flush=True)
                sys.stderr.flush()
                os._exit(code)

    t = threading.Thread(target=kijk, daemon=True, name="waakhond")
    t.start()
    return t


def human(n: float) -> str:
    for unit in ("", "K", "M", "G", "T"):
        if abs(n) < 1000:
            return f"{n:,.1f}{unit}"
        n /= 1000
    return f"{n:,.1f}P"
