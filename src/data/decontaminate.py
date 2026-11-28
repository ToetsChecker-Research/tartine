"""Haalt benchmarkdata uit het trainingscorpus.

Dit is geen nette-bedoelingenstap maar een harde poort. Een score op EuroEval
betekent alleen iets als bewijsbaar vaststaat dat de testvragen nooit in de
training zaten.

Het risico is hier concreet, niet theoretisch:

  SQuAD-nl   is gebouwd op Nederlandse Wikipedia-alineas.
  ScaLA-nl   komt uit de UD-treebanks Alpino en LassySmall (nieuws + Wikipedia).
  WikiLingua verwerkt WikiHow-artikelen.
  MMLU-nl    is een vertaling van MMLU.

Wij trainen op Wikipedia. Zonder deze stap staan de SQuAD-alinea's dus
letterlijk in het corpus en is de score waardeloos.

Werkwijze (zoals GPT-3 en Llama): bouw een index van 13-gram-hashes over alle
testitems, en gooi elk trainingsdocument weg dat er ook maar een deelt.
13 woorden is lang genoeg dat toeval uitgesloten is en kort genoeg dat
geparafraseerde overlap alsnog wordt gepakt.

De EuroEval-repositories op Hugging Face zijn afgeschermd (HTTP 401) om precies
deze contaminatie tegen te gaan, ook voor een gewoon leestoken. Er zijn drie
routes, in deze volgorde:

  1. **De EuroEval-bibliotheek zelf.** `euroeval.data_loading.load_raw_data`
     haalt de sets op met de sleutel die in het pakket zit. Dat is geen omweg
     langs het slot: het is de functie waarmee EuroEval zijn eigen benchmark
     draait, en decontaminatie is precies waarvoor die sets zijn afgeschermd.
     Wat wij eruit bewaren zijn 64-bits hashes van 13-grammen, niet de tekst.
     Deze route geeft alle 28 Nederlandse sets, inclusief de vier waarop we
     rapporteren. Vereist de aparte omgeving; zie scripts/euroeval-setup.md.
  2. **Een HF-token**, voor het geval EuroEval de sets ooit opengooit.
  3. **De publieke bronsets** waar EuroEval van is afgeleid (SQuAD-nl van
     GroNLP, WikiLingua, MMLU, de UD-treebanks). Die dekken het leeuwendeel van
     dezelfde tekst, maar niet de vertaling en niet de selectie.

Route 3 alleen is niet genoeg om een score mee te verdedigen: de Nederlandse
vertaling van MMLU staat er niet in, en welke 2048 items EuroEval koos ook niet.
"""

from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import STATE_DIR, Progress  # noqa: E402

NGRAM = 13
INDEX_PATH = STATE_DIR / "contaminatie_index.npy"
MANIFEST_PATH = STATE_DIR / "contaminatie_index.json"
# De ruwe testsets landen hier en nergens anders. Bewust binnen data/state/,
# want dat staat in .gitignore en geen enkele fetcher of corpusbouwer kijkt er.
EUROEVAL_CACHE = STATE_DIR / "euroeval-cache"

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")


# --------------------------------------------------------------------------
# Welke benchmarks beschermen we
# --------------------------------------------------------------------------

@dataclass
class Benchmark:
    naam: str
    repo: str
    velden: list[str]           # kolommen met tekst die we moeten beschermen
    config: str | None = None
    splits: tuple[str, ...] = ("test", "validation", "train")
    gated: bool = False
    opmerking: str = ""


# De vier taken waarop we rapporteren, plus de rest van de Nederlandse EuroEval-
# suite. Alles wordt beschermd, niet alleen die vier: anders
# optimaliseer je jezelf per ongeluk vast op een deelverzameling.
# De namen hieronder komen rechtstreeks uit de broncode van EuroEval zelf
# (src/euroeval/dataset_configs/dutch.py op github.com/EuroEval/EuroEval), niet
# uit een gok. Dat scheelt: geraden namen als "EuroEval/squad-nl" bestaan niet,
# en Hugging Face antwoordt op een niet-bestaande repo met dezelfde 401 als op
# een afgeschermde. Zonder token lijkt "bestaat niet" dus precies op "mag niet",
# en dan denk je dat je een toegangsprobleem hebt terwijl je een typefout hebt.
#
# Alle Nederlandse sets worden beschermd, niet alleen de vier waarop we
# rapporteren: anders optimaliseer je jezelf ongemerkt vast op een deelverzameling
# en is elke andere score alsnog besmet.
_VELDEN = ["text", "question", "context", "instruction", "target_text",
           "answer", "answers", "choices", "options", "tokens", "label",
           "summary", "premise", "hypothesis", "sentence"]

EUROEVAL_NL = [
    # De vier taken waarop we rapporteren.
    Benchmark("squad-nl",       "EuroEval/squad-nl-v2-mini",    _VELDEN, gated=True),
    Benchmark("wiki-lingua-nl", "EuroEval/wiki-lingua-nl-mini", _VELDEN, gated=True),
    Benchmark("mmlu-nl",        "EuroEval/mmlu-nl-mini",        _VELDEN, gated=True),
    Benchmark("scala-nl",       "EuroEval/scala-nl",            _VELDEN, gated=True),
    # De rest van de Nederlandse suite.
    Benchmark("dbrd",           "EuroEval/dbrd-mini",           _VELDEN, gated=True),
    Benchmark("dutch-cola",     "EuroEval/dutch-cola",          _VELDEN, gated=True),
    Benchmark("dutch-cola-full","EuroEval/dutch-cola-full",     _VELDEN, gated=True),
    Benchmark("conll-nl",       "EuroEval/conll-nl-mini",       _VELDEN, gated=True),
    Benchmark("arc-nl",         "EuroEval/arc-nl-mini",         _VELDEN, gated=True),
    Benchmark("hellaswag-nl",   "EuroEval/hellaswag-nl-mini",   _VELDEN, gated=True),
    Benchmark("goldenswag-nl",  "EuroEval/goldenswag-nl-mini",  _VELDEN, gated=True),
    Benchmark("belebele-nl",    "EuroEval/belebele-nl-mini",    _VELDEN, gated=True),
    Benchmark("multi-wiki-qa",  "EuroEval/multi-wiki-qa-nl-mini", _VELDEN, gated=True),
    Benchmark("eu-mmlu-nl",     "EuroEval/eu-mmlu-nl",          _VELDEN, gated=True),
    Benchmark("include-nl",     "EuroEval/include-nl-mini",     _VELDEN, gated=True),
    Benchmark("multiloko-nl",   "EuroEval/multiloko-nl-mini",   _VELDEN, gated=True),
    Benchmark("sick-nl",        "EuroEval/sick-nl",             _VELDEN, gated=True),
    Benchmark("copa-nl",        "EuroEval/copa-nl",             _VELDEN, gated=True),
    Benchmark("winogrande-nl",  "EuroEval/winogrande-nl",       _VELDEN, gated=True),
    Benchmark("dutch-proverbs", "EuroEval/dutch-proverbs",      _VELDEN, gated=True),
    Benchmark("duidelijke-taal","EuroEval/duidelijke-taal",     _VELDEN, gated=True),
    Benchmark("mbbq-nl",        "EuroEval/mbbq-nl",             _VELDEN, gated=True),
    Benchmark("multi-ifeval-nl","EuroEval/multi-ifeval-nl",     _VELDEN, gated=True),
    Benchmark("gerlangmod-nl",  "EuroEval/gerlangmod-nl",       _VELDEN, gated=True),
    Benchmark("european-values","EuroEval/european-values-nl",  _VELDEN, gated=True),
    Benchmark("zebra-easy-nl",  "EuroEval/zebra-puzzles-easy-nl", _VELDEN, gated=True),
    Benchmark("zebra-hard-nl",  "EuroEval/zebra-puzzles-hard-nl", _VELDEN, gated=True),
    Benchmark("ragtruth-nl",    "EuroEval/ragtruth-translated-hallucinations-nl-mini",
              _VELDEN, gated=True),
]

# Publieke bronnen waar de EuroEval-sets van zijn afgeleid. Zonder HF-token
# dekken deze het grootste deel van dezelfde tekst.
PUBLIEKE_BRONNEN = [
    # Let op de splits: **dev en test, niet train**. Dat is geen slordigheid en
    # het scheelt de helft van een instructieset.
    #
    # Deze index hoort de tekst te bevatten waarop EuroEval *meet*, en niets
    # meer. Op 19-08-2026 per id nagerekend waar de 2.048 testitems van
    # `EuroEval/squad-nl-v2-mini` vandaan komen:
    #
    #     uit GroNLP dev   1.689
    #     uit GroNLP test    359
    #     uit GroNLP train       0
    #
    # De train-split van GroNLP komt dus in geen enkel gemeten item voor. Stond
    # hij toch in de index, dan blokkeert hij materiaal dat niets met de meting
    # te maken heeft, en dat is precies wat er gebeurde: van de 60.000
    # SQuAD-trainvoorbeelden van `bouw_squadnl.py` werden er 60.000 weggegooid,
    # 100%, omdat ze letterlijk in de index stonden die ze had moeten
    # beschermen. Een poort die alles tegenhoudt beschermt niets, hij verbergt
    # alleen dat er niets doorheen komt.
    #
    # Waarom het weglaten veilig is: SQuAD splitst per Wikipedia-artikel. De 442
    # titels in train en de 35 in dev zijn disjunct, en geen van de 886
    # contextalinea's uit de EuroEval-test komt in train voor. Wat we hier laten
    # passeren kan de testscore dus niet raken.
    Benchmark("squad-nl-upstream", "GroNLP/squad-nl-v2.0", ["context", "question"],
              splits=("validation", "dev", "test"),
              opmerking="bron van EuroEval/squad-nl; alleen dev en test, want "
                        "EuroEval meet nul items uit de train-split"),
    Benchmark("squad-nl-nfi", "NetherlandsForensicInstitute/squad-nl-v2.0", ["context", "question"],
              splits=("validation", "dev", "test"),
              opmerking="tweede vertaling van dezelfde SQuAD-alinea's, idem"),
    # GEM/wiki_lingua draait op een oud laadscript dat datasets>=3 niet meer
    # accepteert; esdurmus/ is dezelfde data in parquet. Het veld `article` is
    # een dict met document- en samenvattinglijsten, die worden platgeslagen.
    Benchmark("wikilingua-upstream", "esdurmus/wiki_lingua", ["article", "url"],
              config="dutch", splits=("train",),
              opmerking="bron van EuroEval/wiki-lingua-nl (WikiHow)"),
    Benchmark("mmlu-upstream", "cais/mmlu", ["question", "choices"], config="all",
              splits=("test", "validation", "dev"),
              opmerking="Engelse bron van MMLU-nl; vangt letterlijk overgenomen items"),
]


# --------------------------------------------------------------------------
# Hashing
# --------------------------------------------------------------------------

_WORD_CACHE: dict[str, int] = {}
_MASK = np.uint64(0xFFFFFFFFFFFFFFFF)
_BASE = np.uint64(1099511628211)      # FNV-priem, werkt prima als polynoombasis


def normaliseer(text: str) -> list[str]:
    """Zelfde normalisatie voor test- en trainingstekst, anders mist de match.

    Accenten weg, kleine letters, leestekens weg: zo overleeft de match ook een
    andere spelling van hetzelfde citaat.
    """
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip().split()


def _woordhash(w: str) -> int:
    h = _WORD_CACHE.get(w)
    if h is None:
        # FNV-1a, deterministisch tussen processen (hash() is dat niet).
        x = 0xCBF29CE484222325
        for b in w.encode("utf-8"):
            x = ((x ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        _WORD_CACHE[w] = h = x
    return h


def ngram_hashes(words: list[str], n: int = NGRAM) -> np.ndarray:
    """Rollende polynoomhash over alle n-grammen. Leeg als de tekst korter is."""
    if len(words) < n:
        return np.empty(0, dtype=np.uint64)
    wh = np.fromiter((_woordhash(w) for w in words), dtype=np.uint64, count=len(words))
    machten = (_BASE ** np.arange(n, dtype=np.uint64)).astype(np.uint64)
    with np.errstate(over="ignore"):
        vensters = np.lib.stride_tricks.sliding_window_view(wh, n)
        return (vensters * machten).sum(axis=1, dtype=np.uint64)


def kort_item_hash(words: list[str]) -> np.ndarray:
    """Voor testitems korter dan 13 woorden: hash het hele item als een geheel.

    Zonder dit glippen korte ScaLA-zinnen en MMLU-vragen door de mazen.
    """
    if not (4 <= len(words) < NGRAM):
        return np.empty(0, dtype=np.uint64)
    return ngram_hashes(words + ["\x00"] * (NGRAM - len(words)), NGRAM)[:1]


# --------------------------------------------------------------------------
# Index bouwen
# --------------------------------------------------------------------------

def _plat(waarde, uit: list[str]) -> None:
    """Trekt elke string uit willekeurig geneste lijsten en dicts.

    Nodig omdat benchmarkvelden sterk verschillen van vorm: `choices` is een
    lijst, WikiLingua's `article` is een dict van lijsten, en SQuAD's `answers`
    is een dict met een lijst erin. Alles moet de index in.
    """
    if isinstance(waarde, str):
        uit.append(waarde)
    elif isinstance(waarde, dict):
        for v in waarde.values():
            _plat(v, uit)
    elif isinstance(waarde, (list, tuple)):
        for v in waarde:
            _plat(v, uit)


def _velden_uit_record(rec: dict, velden: list[str]) -> list[str]:
    out: list[str] = []
    for v in velden:
        if v in rec:
            _plat(rec[v], out)
    # Als we de kolomnamen mis hebben, alle stringkolommen meenemen. Liever te
    # veel beschermen dan te weinig.
    if not out:
        out = [v for v in rec.values() if isinstance(v, str) and len(v) > 20]
    return out


# ScaLA-nl bestaat uit zinnen uit de Universal-Dependencies-treebanks Alpino en
# LassySmall, met opzettelijk bedorven varianten ernaast. Die zinnen komen uit
# Nederlandse kranten en Wikipedia, dus ze kunnen zo in ons corpus zitten. Er is
# geen bruikbare HF-spiegel meer, maar de .conllu-bestanden staan publiek op
# GitHub; de `# text =`-regels geven de originele zin.
UD_TREEBANKS = [
    ("UD_Dutch-Alpino", "nl_alpino"),
    ("UD_Dutch-LassySmall", "nl_lassysmall"),
]
UD_SPLITS = ("train", "dev", "test")


def _ud_zinnen() -> list[str]:
    import requests
    zinnen: list[str] = []
    for repo, slug in UD_TREEBANKS:
        for split in UD_SPLITS:
            url = (f"https://raw.githubusercontent.com/UniversalDependencies/"
                   f"{repo}/master/{slug}-ud-{split}.conllu")
            try:
                r = requests.get(url, timeout=90)
                if r.status_code != 200:
                    continue
                r.encoding = "utf-8"
                zinnen += [l.split("=", 1)[1].strip()
                           for l in r.text.splitlines()
                           if l.startswith("# text =")]
            except Exception:
                continue
    return zinnen


def euroeval_beschikbaar() -> bool:
    """Draaien we in de omgeving waar EuroEval geïnstalleerd is?"""
    try:
        import euroeval  # noqa: F401
        return True
    except Exception:
        return False


def _nederlandse_configs() -> list:
    """Alle Nederlandse datasetconfiguraties uit EuroEval, officieel of niet.

    Ook de niet-officiële, want `mmlu-nl` en `scala-nl` staan in EuroEval 18 als
    unofficial gemarkeerd terwijl wij er wel op rapporteren. En omdat het hier om
    beschermen gaat is te veel meenemen gratis en te weinig fataal.
    """
    from euroeval.data_models import DatasetConfig
    from euroeval.dataset_configs import dutch as nl
    configs = [v for v in vars(nl).values() if isinstance(v, DatasetConfig)]
    return sorted(configs, key=lambda c: c.name)


def _via_euroeval(alle: list[np.ndarray], manifest: dict) -> int:
    """Hasht de echte EuroEval-testsets, via de loader van EuroEval zelf.

    Elk veld van elk record gaat erin, niet alleen de velden die wij verwachten:
    de vorm verschilt per taak (`choices` is een lijst, `answers` een dict) en
    een veld dat we over het hoofd zien is een gat in de bescherming.
    """
    from euroeval.data_loading import load_raw_data

    EUROEVAL_CACHE.mkdir(parents=True, exist_ok=True)
    n_sets = 0
    for cfg in _nederlandse_configs():
        try:
            ds = load_raw_data(cfg, cache_dir=str(EUROEVAL_CACHE), api_key=None)
        except Exception as e:
            manifest["mislukt"].append(
                {"naam": cfg.name, "reden": f"{type(e).__name__}: {str(e)[:90]}"})
            print(f"  MISLUKT    {cfg.name:22s} {type(e).__name__}")
            continue

        items = 0
        for split in ds:
            for rec in ds[split]:
                teksten: list[str] = []
                _plat(rec, teksten)
                for tekst in teksten:
                    woorden = normaliseer(tekst)
                    h = ngram_hashes(woorden)
                    if h.size:
                        alle.append(h)
                    else:
                        k = kort_item_hash(woorden)
                        if k.size:
                            alle.append(k)
                items += 1

        n_sets += 1
        splits = ", ".join(f"{k}={len(v):,}" for k, v in ds.items())
        print(f"  geladen    {cfg.name:22s} {items:>8,} items  ({splits})")
        manifest["bronnen"].append({
            "naam": cfg.name, "repo": cfg.source, "items": items,
            "via": "euroeval-bibliotheek",
            "opmerking": f"echte EuroEval-set, splits: {splits}"})
    return n_sets


def bouw_index(benchmarks: list[Benchmark] | None = None,
               token: str | None = None,
               via_euroeval: bool | None = None) -> tuple[np.ndarray, dict]:
    from datasets import load_dataset

    token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if via_euroeval is None:
        via_euroeval = euroeval_beschikbaar()

    alle: list[np.ndarray] = []
    manifest = {"ngram": NGRAM, "bronnen": [], "mislukt": [], "route": []}

    # De echte sets eerst. Lukt dat, dan hoeft de HF-route niet meer langs
    # dezelfde repositories, want dat zijn precies dezelfde bestanden.
    n_echt = 0
    if via_euroeval:
        print("Route 1: de echte EuroEval-sets via de EuroEval-bibliotheek.")
        n_echt = _via_euroeval(alle, manifest)
        manifest["route"].append(f"euroeval-bibliotheek ({n_echt} sets)")
    else:
        print("EuroEval niet importeerbaar in deze omgeving; alleen de publieke\n"
              "bronsets. Zie scripts/euroeval-setup.md voor de juiste omgeving.")

    if benchmarks is None:
        # Zonder de echte sets is de HF-route de enige kans op de vertaalde
        # items, ook al is die kans klein zolang de repositories dicht zitten.
        benchmarks = PUBLIEKE_BRONNEN if n_echt else (EUROEVAL_NL + PUBLIEKE_BRONNEN)
    manifest["route"].append(f"publieke bronsets ({len(benchmarks)})")

    for bm in benchmarks:
        if bm.gated and not token:
            manifest["mislukt"].append({"naam": bm.naam, "reden": "afgeschermd, geen HF_TOKEN"})
            print(f"  overslaan  {bm.naam:22s} (afgeschermd, zet HF_TOKEN)")
            continue
        gevonden = 0
        for split in bm.splits:
            try:
                ds = load_dataset(bm.repo, bm.config, split=split, token=token)
            except Exception as e:
                if split == bm.splits[0]:
                    laatste = f"{type(e).__name__}: {str(e)[:90]}"
                continue
            for rec in ds:
                for tekst in _velden_uit_record(rec, bm.velden):
                    woorden = normaliseer(tekst)
                    h = ngram_hashes(woorden)
                    if h.size:
                        alle.append(h)
                    else:
                        k = kort_item_hash(woorden)
                        if k.size:
                            alle.append(k)
                gevonden += 1
        if gevonden:
            print(f"  geladen    {bm.naam:22s} {gevonden:>8,} items")
            manifest["bronnen"].append({"naam": bm.naam, "repo": bm.repo,
                                        "items": gevonden, "opmerking": bm.opmerking})
        else:
            manifest["mislukt"].append({"naam": bm.naam, "reden": locals().get("laatste", "geen splits")})
            print(f"  MISLUKT    {bm.naam:22s} {locals().get('laatste','onbereikbaar')}")

    # UD-treebanks: de bron van ScaLA-nl.
    zinnen = _ud_zinnen()
    if zinnen:
        for z in zinnen:
            w = normaliseer(z)
            h = ngram_hashes(w)
            alle.append(h if h.size else kort_item_hash(w))
        print(f"  geladen    {'scala-nl-upstream':22s} {len(zinnen):>8,} zinnen")
        manifest["bronnen"].append({
            "naam": "scala-nl-upstream", "repo": "UniversalDependencies/UD_Dutch-*",
            "items": len(zinnen),
            "opmerking": "Alpino + LassySmall, de treebanks waar ScaLA-nl uit is opgebouwd"})
    else:
        manifest["mislukt"].append({"naam": "scala-nl-upstream", "reden": "UD-repos onbereikbaar"})

    alle = [a for a in alle if a.size]
    if not alle:
        raise RuntimeError(
            "Geen enkele benchmark geladen. Zonder index kan er niet "
            "gedecontamineerd worden en mag er niet getraind worden.")

    index = np.unique(np.concatenate(alle))
    manifest["ngrammen"] = int(index.size)
    return index, manifest


def opslaan(index: np.ndarray, manifest: dict, toch_zwakker: bool = False) -> None:
    """Schrijft de index weg, maar niet als hij zwakker is dan wat er ligt.

    Waarom deze controle er is. `bouw_index` kiest zijn route met
    `import euroeval`: lukt dat, dan leest hij de échte, afgeschermde
    testsets uit `data/state/euroeval-cache` (32 sets); lukt dat niet, dan
    valt hij terug op vijf publieke bronsets. Dat verschil is groot en de
    uitvoer ziet er in beide gevallen tevreden uit.

    Op 19-08-2026 ging dat mis: de index werd opnieuw gebouwd met de gewone
    Python in plaats van `.venv-euroeval`, en ging van 19,4 miljoen
    13-grammen uit 32 sets naar 14,2 miljoen uit 5. Er stond geen fout op het
    scherm, want er wás geen fout: de terugval is een ingebouwde
    mogelijkheid. Het gevolg is alleen wel dat er daarna gedecontamineerd
    wordt tegen een index met gaten, en dat is precies het soort stilte waar
    een score op sneuvelt.

    Vandaar: wordt de nieuwe index over minder bronnen gebouwd dan de
    bestaande, dan stopt dit. Met `--toch-zwakker` kan het alsnog, en dan
    staat het er expliciet.
    """
    if MANIFEST_PATH.exists() and not toch_zwakker:
        try:
            oud = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            oud = {}
        oude_bronnen = len(oud.get("bronnen", []))
        nieuwe_bronnen = len(manifest.get("bronnen", []))
        if oude_bronnen > nieuwe_bronnen:
            raise SystemExit(
                f"\n!! De nieuwe index dekt MINDER dan de bestaande:\n"
                f"   bestaand: {oude_bronnen} bronnen, {oud.get('ngrammen', 0):,} 13-grammen\n"
                f"   nieuw   : {nieuwe_bronnen} bronnen, {manifest.get('ngrammen', 0):,} 13-grammen\n"
                f"   Er is niets weggeschreven.\n\n"
                f"   Meestal betekent dit dat EuroEval niet importeerbaar is in\n"
                f"   deze omgeving en de bouw is teruggevallen op de publieke\n"
                f"   bronsets. Bouw hem met de juiste omgeving:\n\n"
                f"     .venv-euroeval/Scripts/python.exe -m src.data.decontaminate --bouw\n\n"
                f"   Is de kleinere index wél de bedoeling, dan:\n"
                f"     ... --bouw --toch-zwakker")
    np.save(INDEX_PATH, index)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def laden() -> tuple[np.ndarray, dict]:
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Geen contaminatie-index op {INDEX_PATH}.\n"
            "Draai eerst:  python -m src.data.decontaminate --bouw")
    return np.load(INDEX_PATH), json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Controleren
# --------------------------------------------------------------------------

@dataclass
class Decontaminator:
    index: np.ndarray
    manifest: dict = field(default_factory=dict)
    gecontroleerd: int = 0
    verwijderd: int = 0
    treffers: int = 0

    @classmethod
    def uit_schijf(cls) -> "Decontaminator":
        idx, man = laden()
        return cls(index=idx, manifest=man)

    def overlap(self, text: str) -> int:
        """Aantal 13-grammen dat dit document deelt met de benchmarks."""
        h = ngram_hashes(normaliseer(text))
        if h.size == 0:
            return 0
        pos = np.searchsorted(self.index, h)
        pos[pos >= self.index.size] = 0
        return int((self.index[pos] == h).sum())

    def schoon(self, text: str) -> bool:
        """True als het document veilig getraind mag worden."""
        self.gecontroleerd += 1
        n = self.overlap(text)
        if n:
            self.verwijderd += 1
            self.treffers += n
            return False
        return True

    def report(self) -> str:
        if not self.gecontroleerd:
            return "  (niets gecontroleerd)"
        pct = 100 * self.verwijderd / self.gecontroleerd
        return (f"  gecontroleerd : {self.gecontroleerd:,} documenten\n"
                f"  besmet        : {self.verwijderd:,} ({pct:.3f}%) verwijderd\n"
                f"  n-gram-hits   : {self.treffers:,}\n"
                f"  index         : {self.index.size:,} unieke {NGRAM}-grammen uit "
                f"{len(self.manifest.get('bronnen', []))} benchmarks")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def test_token(token: str | None = None) -> bool:
    """Controleert of je HF-token toegang geeft tot de EuroEval-testsets.

    Nodig omdat Hugging Face voor zowel privé- als niet-bestaande repositories
    hetzelfde `401 Invalid username or password` teruggeeft, om niet te lekken
    welke van de twee het is. Zonder token kun je dus niet zien of je met een
    token wél binnenkomt. Deze functie probeert het gewoon.
    """
    import requests
    token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        print("Geen HF_TOKEN gevonden in je omgeving.\n"
              "Maak er een op https://huggingface.co/settings/tokens (rol: Read)\n"
              "en zet hem als omgevingsvariabele HF_TOKEN.")
        return False

    kop = {"Authorization": f"Bearer {token}"}
    wie = requests.get("https://huggingface.co/api/whoami-v2", headers=kop, timeout=30)
    if wie.status_code != 200:
        print(f"Token wordt niet geaccepteerd (HTTP {wie.status_code}). "
              f"Klopt hij, en heeft hij minstens de Read-rol?")
        return False
    print(f"Ingelogd als: {wie.json().get('name', '?')}")

    goed = 0
    for bm in EUROEVAL_NL:
        r = requests.get(f"https://huggingface.co/api/datasets/{bm.repo}",
                         headers=kop, timeout=30)
        ok = r.status_code == 200
        goed += ok
        merk = "TOEGANG" if ok else f"GEEN ({r.status_code})"
        print(f"  {merk:<12} {bm.repo}")

    if goed:
        print(f"\n{goed} van {len(EUROEVAL_NL)} testsets bereikbaar. "
              f"Draai nu:\n  python -m src.data.decontaminate --bouw")
    else:
        print("\nGeen enkele testset bereikbaar met dit token. De EuroEval-sets\n"
              "zijn dan afgeschermd voor de organisatie zelf, niet alleen voor\n"
              "anonieme bezoekers. De decontaminatie valt terug op de publieke\n"
              "bronsets; vermeld dat als je scores publiceert.")
    return goed > 0


def _zelftest() -> None:
    """Bewijst dat de index werkt, zonder netwerk."""
    testzin = ("De Nachtwacht is een schilderij van Rembrandt van Rijn dat in "
               "het Rijksmuseum te Amsterdam wordt tentoongesteld sinds 1808")
    idx = np.unique(ngram_hashes(normaliseer(testzin)))
    d = Decontaminator(index=idx, manifest={"bronnen": [{"naam": "zelftest"}]})

    besmet = ("Vandaag bezocht ik het museum. De Nachtwacht is een schilderij van "
              "Rembrandt van Rijn dat in het Rijksmuseum te Amsterdam wordt "
              "tentoongesteld sinds 1808. Het was druk.")
    anders = ("Rembrandt schilderde de Nachtwacht in opdracht van de "
              "schutterij. Het doek hangt tegenwoordig in Amsterdam.")
    spelling = ("de nachtwacht is een schilderij van rembrandt van rijn, dat in "
                "het rijksmuseum te amsterdam wordt tentoongesteld sinds 1808!")

    print(f"  letterlijk overgenomen  -> overlap {d.overlap(besmet):>3}  "
          f"{'VERWIJDERD' if not d.schoon(besmet) else 'DOORGELATEN (FOUT!)'}")
    print(f"  andere formulering      -> overlap {d.overlap(anders):>3}  "
          f"{'doorgelaten (goed)' if d.schoon(anders) else 'verwijderd (te streng)'}")
    print(f"  andere leestekens/caps  -> overlap {d.overlap(spelling):>3}  "
          f"{'VERWIJDERD (goed)' if not d.schoon(spelling) else 'DOORGELATEN (FOUT!)'}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Benchmarkdecontaminatie voor Boterham")
    p.add_argument("--bouw", action="store_true", help="bouw de contaminatie-index")
    p.add_argument("--zelftest", action="store_true", help="controleer de logica zonder netwerk")
    p.add_argument("--test-token", action="store_true",
                   help="werkt mijn HF_TOKEN op de afgeschermde EuroEval-testsets?")
    p.add_argument("--toon", action="store_true", help="toon de opgeslagen index")
    p.add_argument("--check", metavar="BESTAND", help="controleer een tekstbestand op overlap")
    p.add_argument("--toch-zwakker", action="store_true",
                   help="schrijf de index ook weg als hij minder dekt dan de bestaande")
    a = p.parse_args()

    if a.test_token:
        test_token()
    elif a.zelftest:
        _zelftest()
    elif a.bouw:
        print("Contaminatie-index bouwen uit benchmarksets...")
        index, manifest = bouw_index()
        opslaan(index, manifest, toch_zwakker=a.toch_zwakker)
        print(f"\n{index.size:,} unieke {NGRAM}-grammen opgeslagen in {INDEX_PATH}")
        if manifest["mislukt"]:
            print("\nNiet meegenomen:")
            for m in manifest["mislukt"]:
                print(f"  - {m['naam']}: {m['reden']}")
    elif a.toon:
        idx, man = laden()
        print(json.dumps(man, indent=2, ensure_ascii=False))
    elif a.check:
        d = Decontaminator.uit_schijf()
        tekst = Path(a.check).read_text(encoding="utf-8", errors="replace")
        print(f"overlap: {d.overlap(tekst)} {NGRAM}-grammen")
    else:
        p.print_help()
