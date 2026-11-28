"""Bouwt het definitieve trainingscorpus uit de opgehaalde bronnen.

De volgorde van de stappen is niet willekeurig:

  1. normaliseren      encoding, unicode, witruimte
  2. boilerplate weg   navigatie, cookiemeldingen, footers
  3. kwaliteitsfilter  is dit bruikbaar Nederlands proza?
  4. PII wissen        per bron een eigen beleid
  5. decontaminatie    deelt dit document tekst met een benchmark?
  6. deduplicatie      exact en bij benadering

PII gaat voor decontaminatie, want anders vergelijk je geredigeerde tekst met
ongeredigeerde benchmarktekst en mis je matches. Decontaminatie gaat voor
dedup, omdat het zinloos is om eerst duizenden bijna-duplicaten te vergelijken
die daarna toch sneuvelen.

Het draait in twee passes over de bronbestanden. Alles wat een pass overleeft
gaat naar een tussenbestand; de tweede pass gooit de duplicaten eruit en
schrijft de shards. Zo hoeft het corpus nooit in het geheugen te passen.

Aan het eind komt er een DATASHEET.md uit met per bron de licentie, het aantal
documenten en wat er in elke stap is weggegooid. Dat document is het bewijs
achter de claim dat Boterham op rechtmatig verkregen data is getraind.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.clean import QualityFilter, config_voor, normalize, strip_boilerplate  # noqa: E402
from src.data import werker  # noqa: E402
from src.data.common import (BRON_LICENTIE, COLLECTIES, CORPUS_DIR,  # noqa: E402
                             LICENSES, Document, Progress, collectie_van,
                             licentiecode, read_jsonl, write_jsonl)
from src.data.decontaminate import Decontaminator  # noqa: E402
from src.data.dedup import Deduplicator  # noqa: E402
from src.data.pii import scrubber_voor  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
UIT_DIR = ROOT / "data" / "schoon"
TUSSEN = ROOT / "data" / "state" / "stage1.jsonl.gz"
DATASHEET = ROOT / "DATASHEET.md"
SHARD_DOCS = 50_000


def _taken(bronnen):
    """Levert (tekst, bron, licentie, id, url, meta) per document.

    De meta gaat mee omdat de PII-stap hem nodig heeft: bij kamerdebatten staan
    daar de geverifieerde sprekers in, en die mogen als enige namen blijven.
    """
    for pad in bronnen:
        bron_naam = pad.name.replace(".jsonl.gz", "")
        for doc in read_jsonl(pad):
            yield (doc.get("text", ""), doc.get("source", bron_naam),
                   doc.get("license", "onbekend"), doc.get("id", ""),
                   doc.get("url", ""), doc.get("meta") or {})


def bouw(bronnen: list[Path] | None = None, shard_docs: int = SHARD_DOCS,
         sla_decontaminatie_over: bool = False, processen: int | None = None) -> dict:
    bronnen = bronnen or sorted(CORPUS_DIR.glob("*.jsonl.gz"))
    if not bronnen:
        raise SystemExit(f"Geen bronbestanden in {CORPUS_DIR}. Haal eerst data op.")

    UIT_DIR.mkdir(parents=True, exist_ok=True)
    for oud in UIT_DIR.glob("*.jsonl.gz"):
        oud.unlink()
    if TUSSEN.exists():
        TUSSEN.unlink()

    # Een filter per bron, elk met de drempels die bij dat tekstsoort horen.
    filters: dict[str, QualityFilter] = {}
    dedup = Deduplicator()
    scrubbers: dict[str, object] = {}

    if sla_decontaminatie_over:
        decon = None
        print("\n!! DECONTAMINATIE OVERGESLAGEN. Scores op EuroEval zijn hiermee\n"
              "   niet vergelijkbaar met andere modellen. Gebruik dit alleen om\n"
              "   de pijplijn te testen, nooit voor een run die je publiceert.\n")
    else:
        decon = Decontaminator.uit_schijf()
        print(f"\nDecontaminatie actief: {decon.index.size:,} benchmark-13-grammen")

    stats: dict[str, Counter] = defaultdict(Counter)
    licenties: dict[str, str] = {}
    t0 = time.time()

    # ---- pass 1: schoonmaken, filteren, redigeren, decontamineren ----------
    #
    # Dit is per document volledig onafhankelijk en kost ongeveer 24 ms, dus het
    # gaat over alle kernen. Alleen het bijhouden van al geziene signaturen is
    # gedeelde toestand en blijft daarom hier in het hoofdproces.
    processen = processen or max(1, min(16, (os.cpu_count() or 4) - 2))
    print(f"\nPass 1 van 2: {len(bronnen)} bronbestanden over {processen} processen")
    prog = Progress("schoonmaken")
    index = 0
    buffer: list[dict] = []
    pii_totaal: dict[str, Counter] = defaultdict(Counter)
    kwaliteit_redenen: dict[str, Counter] = defaultdict(Counter)
    n_benchmark = [0]

    with mp.Pool(processen, initializer=werker.init,
                 initargs=(decon is not None,)) as pool:
        for status, bron, payload in pool.imap_unordered(
                werker.verwerk, _taken(bronnen), chunksize=32):
            s_ = stats[bron]
            s_["ingelezen"] += 1
            if status == "kwaliteit":
                s_["weg_kwaliteit"] += 1
                kwaliteit_redenen[bron][payload] += 1
                continue
            if status == "benchmark":
                s_["weg_benchmark"] += 1
                n_benchmark[0] += 1
                continue
            licenties.setdefault(bron, payload["license"])
            for k, v in payload["pii"].items():
                pii_totaal[bron][k] += v

            banden = (None if payload["banden"] is None
                      else np.frombuffer(payload["banden"], dtype=np.uint64))
            if not dedup.voeg_toe_signatuur(index, payload["exact"], banden):
                s_["weg_exact_dubbel"] += 1
                continue

            buffer.append({"i": index, "text": payload["text"], "source": bron,
                           "license": payload["license"], "id": payload["id"],
                           "url": payload["url"]})
            index += 1
            s_["na_pass1"] += 1
            prog.update(1, len(payload["text"]))

            if len(buffer) >= 5000:
                write_jsonl(TUSSEN, buffer, append=True)
                buffer.clear()

    if buffer:
        write_jsonl(TUSSEN, buffer, append=True)
    prog.done()

    # ---- duplicaten bepalen ------------------------------------------------
    print("\nBijna-duplicaten bepalen (MinHash + LSH)...")
    weg = dedup.dubbele_indices()
    print(f"  {len(weg):,} bijna-duplicaten gevonden")

    # ---- pass 2: shards wegschrijven --------------------------------------
    print("\nPass 2 van 2: definitieve shards schrijven")
    prog2 = Progress("schrijven")
    shard, in_shard, uit_buffer = 0, 0, []
    totaal_docs = totaal_tekens = 0

    for rec in read_jsonl(TUSSEN):
        if rec["i"] in weg:
            stats[rec["source"]]["weg_bijna_dubbel"] += 1
            continue
        uit_buffer.append({k: v for k, v in rec.items() if k != "i"})
        stats[rec["source"]]["definitief"] += 1
        stats[rec["source"]]["tekens"] += len(rec["text"])
        totaal_docs += 1
        totaal_tekens += len(rec["text"])
        in_shard += 1
        prog2.update(1, len(rec["text"]))

        if in_shard >= shard_docs:
            write_jsonl(UIT_DIR / f"boterham-{shard:04d}.jsonl.gz", uit_buffer)
            uit_buffer.clear()
            shard += 1
            in_shard = 0

    if uit_buffer:
        write_jsonl(UIT_DIR / f"boterham-{shard:04d}.jsonl.gz", uit_buffer)
        shard += 1
    prog2.done()
    TUSSEN.unlink(missing_ok=True)

    duur = time.time() - t0
    samenvatting = {
        "documenten": totaal_docs,
        "tekens": totaal_tekens,
        "geschatte_tokens": int(totaal_tekens / 3.6),   # NL: ~3.6 tekens/token
        "shards": shard,
        "duur_seconden": round(duur, 1),
        "bronnen": {k: dict(v) for k, v in stats.items()},
        "licenties": licenties,
        "kwaliteit": {b: dict(c) for b, c in kwaliteit_redenen.items()},
        "decontaminatie": {
            "actief": decon is not None,
            "gecontroleerd": sum(c.get("ingelezen", 0) - c.get("weg_kwaliteit", 0)
                                 for c in stats.values()),
            "verwijderd": n_benchmark[0],
            "index_ngrammen": int(decon.index.size) if decon else 0,
            "benchmarks": [b["naam"] for b in decon.manifest.get("bronnen", [])] if decon else [],
        },
        "pii": {bron: dict(c) for bron, c in pii_totaal.items()},
    }
    # Een bouw over een deel van de bronnen beschrijft het corpus niet, en die
    # mag het rapport en de datasheet dus niet overschrijven. Dat is precies
    # wat `scripts/test_pijplijn.py` doet: die zet CORPUS_DIR op een testmap.
    # Op 06-09-2026 stond DATASHEET.md daarna op 415.259 documenten.
    alles = sorted(CORPUS_DIR.glob("*.jsonl.gz"))
    volledig = {p.name for p in bronnen} == {p.name for p in alles} and bool(alles)
    stempel = time.strftime("%Y%m%d-%H%M")
    naam = "corpus_rapport.json" if volledig else f"corpus_rapport_deelbouw-{stempel}.json"
    (ROOT / "data" / "state" / naam).write_text(
        json.dumps(samenvatting, indent=2, ensure_ascii=False), encoding="utf-8")

    _print_rapport(samenvatting, kwaliteit_redenen, dedup, decon, weg, pii_totaal)
    if volledig:
        _schrijf_datasheet(samenvatting)
    else:
        print(f"\nDeelbouw over {len(bronnen)} van de {len(alles)} bronnen. "
              f"Rapport in {naam}, DATASHEET.md blijft staan.")
    return samenvatting


def _print_rapport(s, kwaliteit_redenen, dedup, decon, weg, pii_totaal):
    print("\n" + "=" * 74)
    print("CORPUSRAPPORT")
    print("=" * 74)
    print(f"\n{s['documenten']:,} documenten | {s['tekens']/1e9:.2f} miljard tekens | "
          f"~{s['geschatte_tokens']/1e9:.2f} miljard tokens | {s['shards']} shards "
          f"| {s['duur_seconden']/60:.1f} min")

    print(f"\n{'bron':<16}{'in':>11}{'kwaliteit':>11}{'benchmark':>11}"
          f"{'dubbel':>11}{'over':>11}{'tokens':>11}")
    print("-" * 74)
    for bron, c in sorted(s["bronnen"].items(), key=lambda x: -x[1].get("definitief", 0)):
        dub = c.get("weg_exact_dubbel", 0) + c.get("weg_bijna_dubbel", 0)
        print(f"{bron:<16}{c.get('ingelezen',0):>11,}{c.get('weg_kwaliteit',0):>11,}"
              f"{c.get('weg_benchmark',0):>11,}{dub:>11,}{c.get('definitief',0):>11,}"
              f"{int(c.get('tekens',0)/3.6/1e6):>10,}M")

    print("\nKwaliteitsfilter (drempels per bron, zie clean.PROFIELEN):")
    for bron, redenen in sorted(kwaliteit_redenen.items(),
                                key=lambda x: -sum(x[1].values())):
        print(f"    {bron}: {sum(redenen.values()):,} afgekeurd")
        for reden, n in redenen.most_common(6):
            print(f"      {reden:<28} {n:>10,}")

    print("\nDeduplicatie:")
    print(dedup.report(len(weg)))

    d = s["decontaminatie"]
    print("\nDecontaminatie:")
    if d["actief"]:
        print(f"  gecontroleerd : {d['gecontroleerd']:,} documenten")
        print(f"  besmet        : {d['verwijderd']:,} "
              f"({100*d['verwijderd']/max(d['gecontroleerd'],1):.3f}%) verwijderd")
        print(f"  index         : {d['index_ngrammen']:,} 13-grammen uit "
              f"{len(d['benchmarks'])} benchmarks: {', '.join(d['benchmarks'])}")
    else:
        print("  OVERGESLAGEN")

    print("\nPersoonsgegevens geredigeerd:")
    for bron, tellingen in sorted(pii_totaal.items(),
                                  key=lambda x: -sum(x[1].values())):
        if sum(tellingen.values()):
            print(f"    {bron}:")
            for soort, n in tellingen.most_common():
                print(f"      {soort:<24} {n:>12,}")
    print("=" * 74)


STATE = ROOT / "data" / "state"


def rapporten_op_schijf() -> list[Path]:
    """De corpusrapporten die samen het huidige corpus beschrijven.

    Een volle bouw schrijft `corpus_rapport.json`, elke aanvulbouw een eigen
    `corpus_rapport_aanvulling-<datum>.json`. Ze staan in leesvolgorde: eerst
    de volle bouw, dan de aanvullingen op datum.
    """
    vol = STATE / "corpus_rapport.json"
    aanvullingen = sorted(STATE.glob("corpus_rapport_aanvulling*.json"))
    return ([vol] if vol.exists() else []) + aanvullingen


def voeg_rapporten_samen(paden: list[Path]) -> dict:
    """Telt de rapporten van een volle bouw en zijn aanvullingen bij elkaar op.

    Dit is nodig omdat `--aanvullen` de bestaande shards laat staan en alleen
    het nieuwe deel telt. De datasheet hoort over het hele corpus te gaan, dus
    over alle rapporten samen; hem alleen na een volle bouw schrijven laat hem
    achter op het corpus zodra er iets bijkomt.

    Wat er per veld gebeurt, en waarom:

      documenten, tekens, duur    optellen, de delen zijn disjunct
      shards                      het hoogste getal, want een aanvulbouw
                                  nummert door na de bestaande shards
      bronnen, kwaliteit, pii     per bron en per reden optellen
      licenties                   de eerste wint; een bron houdt zijn licentie
      decontaminatie              gecontroleerd en verwijderd optellen, de
                                  index is in elke ronde dezelfde of groter

    Eén telling is met opzet niet zuiver: `ingelezen` per bron. Een aanvulbouw
    leest de bron opnieuw en beoordeelt ook de documenten die de vorige ronde
    al had afgekeurd, dus daar zit overlap in. `definitief` en `tekens` slaan
    wél op wat er in de shards staat, en dat zijn de getallen die de datasheet
    naar buiten brengt.
    """
    if not paden:
        raise SystemExit("Geen corpusrapport in data/state. Draai eerst de bouw.")

    totaal: dict = {"documenten": 0, "tekens": 0, "shards": 0, "duur_seconden": 0.0}
    bronnen: dict[str, Counter] = defaultdict(Counter)
    kwaliteit: dict[str, Counter] = defaultdict(Counter)
    pii: dict[str, Counter] = defaultdict(Counter)
    licenties: dict[str, str] = {}
    decon = {"actief": True, "gecontroleerd": 0, "verwijderd": 0,
             "index_ngrammen": 0, "benchmarks": []}
    extra_decon: dict = {}
    runs = []

    for pad in paden:
        s = json.loads(pad.read_text(encoding="utf-8"))
        totaal["documenten"] += s["documenten"]
        totaal["tekens"] += s["tekens"]
        totaal["shards"] = max(totaal["shards"], s.get("shards", 0))
        totaal["duur_seconden"] += s.get("duur_seconden", 0.0)
        for bron, c in s["bronnen"].items():
            bronnen[bron].update(c)
        for bron, c in s.get("kwaliteit", {}).items():
            kwaliteit[bron].update(c)
        for bron, c in s.get("pii", {}).items():
            pii[bron].update(c)
        for bron, lic in s.get("licenties", {}).items():
            licenties.setdefault(bron, lic)
        d = s.get("decontaminatie", {})
        decon["actief"] = decon["actief"] and bool(d.get("actief"))
        decon["gecontroleerd"] += d.get("gecontroleerd", 0)
        decon["verwijderd"] += d.get("verwijderd", 0)
        decon["index_ngrammen"] = max(decon["index_ngrammen"],
                                      d.get("index_ngrammen", 0))
        for naam in d.get("benchmarks", []):
            if naam not in decon["benchmarks"]:
                decon["benchmarks"].append(naam)
        # Wat `hercontroleer.py` en de verificatiepas erbij schrijven hangt aan
        # het corpus als geheel en niet aan één ronde, dus het laatste rapport
        # dat het heeft wint.
        for sleutel in ("eerste_ronde_index_ngrammen", "eerste_ronde_benchmarks",
                        "tweede_ronde", "geverifieerd"):
            if sleutel in d:
                extra_decon[sleutel] = d[sleutel]
        runs.append({
            "rapport": pad.name,
            "documenten": s["documenten"],
            "tekens": s["tekens"],
            "datum": time.strftime("%d-%m-%Y %H:%M",
                                   time.localtime(pad.stat().st_mtime)),
        })

    return {
        **totaal,
        "geschatte_tokens": int(totaal["tekens"] / 3.6),
        "bronnen": {k: dict(v) for k, v in bronnen.items()},
        "licenties": licenties,
        "kwaliteit": {k: dict(v) for k, v in kwaliteit.items()},
        "decontaminatie": decon | extra_decon,
        "pii": {k: dict(v) for k, v in pii.items()},
        "runs": runs,
    }


def controleer_tegen_shards(s: dict) -> list[str]:
    """Leest `data/schoon` en meldt waar de rapporten van de shards afwijken.

    Duur (het hele corpus door de gzip), dus het staat achter een vlag. Het is
    de enige manier om te zien of de datasheet over hetzelfde gaat als wat er
    op schijf ligt: de rapporten zijn boekhouding van de bouw, de shards zijn
    het product.
    """
    gevonden: dict[str, int] = defaultdict(int)
    tekens: dict[str, int] = defaultdict(int)
    shards = sorted(UIT_DIR.glob("*.jsonl.gz"))
    prog = Progress("nalopen")
    for pad in shards:
        for doc in read_jsonl(pad):
            bron = doc.get("source", "?").split(":", 1)[0]
            gevonden[bron] += 1
            tekens[bron] += len(doc["text"])
            prog.update(1, len(doc["text"]))
    prog.done()

    klachten = []
    if len(shards) != s["shards"]:
        klachten.append(f"{len(shards)} shards op schijf, {s['shards']} in de rapporten")
    if sum(gevonden.values()) != s["documenten"]:
        klachten.append(f"{sum(gevonden.values()):,} documenten op schijf, "
                        f"{s['documenten']:,} in de rapporten")
    for bron in sorted(set(gevonden) | set(s["bronnen"])):
        op_schijf = gevonden.get(bron, 0)
        in_rapport = s["bronnen"].get(bron, {}).get("definitief", 0)
        if op_schijf != in_rapport:
            klachten.append(f"{bron}: {op_schijf:,} op schijf, {in_rapport:,} in de rapporten")
    return klachten


def steekproef_collecties(per_shard: int = 3000) -> dict[str, set[str]]:
    """Welk label `collection` de documenten in de shards per bron dragen.

    De collectie wordt bij het schrijven afgeleid uit de bron, dus per bron is
    het één waarde en volstaat een steekproef om te zien welke. Waarom het
    nagelopen wordt: staat een bron niet in `BRON_COLLECTIE`, dan valt de bouw
    terug op `standaard="nederlands"` en dragen die documenten stilzwijgend het
    verkeerde label. Dat is op 16-09-2026 gebeurd met zes Engelstalige bronnen
    uit de Common Pile.

    Alleen het begin van elke shard, dus een bron die nergens vooraan staat
    komt er niet in voor. Dat is de prijs voor een controle die seconden duurt
    in plaats van minuten; wie het zeker wil weten draait
    `scripts/schrijf_datasheet.py --controleer`.
    """
    gezien: dict[str, set[str]] = defaultdict(set)
    for pad in sorted(UIT_DIR.glob("*.jsonl.gz")):
        for i, doc in enumerate(read_jsonl(pad)):
            if i >= per_shard:
                break
            bron = doc.get("source", "?").split(":", 1)[0]
            gezien[bron].add(doc.get("collection", "?"))
    return dict(gezien)


def afwijkende_collecties(per_shard: int = 3000) -> dict[str, tuple[str, set[str]]]:
    """Bronnen waar het label in de shards niet is wat de tabel nu zegt."""
    uit = {}
    for bron, labels in steekproef_collecties(per_shard).items():
        hoort = collectie_van(bron, standaard="?")
        if hoort != "?" and labels != {hoort}:
            uit[bron] = (hoort, labels)
    return uit


def _schrijf_datasheet(s: dict) -> None:
    r = ["# Datasheet Boterham-corpus", "",
         "Automatisch gegenereerd door `scripts/schrijf_datasheet.py`. Dit bestand is",
         "het bewijsstuk achter de claim dat Boterham uitsluitend op rechtmatig",
         "verkregen en privacyvrije data is getraind.", "",
         f"- documenten: **{s['documenten']:,}**",
         f"- tekens: **{s['tekens']:,}**",
         f"- geschatte tokens: **~{s['geschatte_tokens']:,}**",
         f"- shards: **{s['shards']}** in `data/schoon`", ""]

    runs = s.get("runs") or []
    if len(runs) > 1:
        r += ["Het corpus is in meer dan een ronde gebouwd: een volle bouw en daarna",
              "aanvullingen, die de bestaande shards laten staan en er nieuwe achter",
              "zetten. De tabellen hieronder zijn de rondes bij elkaar opgeteld.", "",
              "| ronde | documenten | tekens |", "|---|---:|---:|"]
        for run in runs:
            r.append(f"| {run['datum']} (`{run['rapport']}`) "
                     f"| {run['documenten']:,} | {run['tekens']:,} |")
        r += ["",
              "Een aanvulbouw leest zijn bronnen opnieuw en beoordeelt daarbij ook de",
              "documenten die een eerdere ronde al had afgekeurd. De kolom `ingelezen`",
              "in het kwaliteitsoverzicht telt die dus dubbel. De aantallen documenten",
              "en tekens hieronder slaan op wat er in de shards staat en zijn wel",
              "zuiver.", ""]

    r += ["## Bronnen en licenties", "",
         "| bron | collectie | licentie | documenten | tokens (schatting) |",
         "|---|---|---|---:|---:|"]
    for bron, c in sorted(s["bronnen"].items(), key=lambda x: -x[1].get("definitief", 0)):
        # De centrale tabel gaat voor op wat er in de records staat: documenten
        # die eerder zijn opgehaald dragen nog de code van toen. Dat geldt voor
        # de licentie en om dezelfde reden voor de collectie.
        if bron in BRON_LICENTIE:
            lic = BRON_LICENTIE[bron]
            tekst = LICENSES.get(lic, lic)
        else:
            # Het rapport kent per bron één code, maar deze bronnen hebben er
            # per document een eigen.
            lic = licentiecode(s["licenties"].get(bron, "onbekend"))
            tekst = f"per document, o.a. {LICENSES.get(lic, lic)}"
        r.append(f"| {bron} | {collectie_van(bron, standaard='?')} "
                 f"| {tekst} | {c.get('definitief',0):,} "
                 f"| {int(c.get('tekens',0)/3.6):,} |")

    r += ["",
          "## Collecties", "",
          "Elk document draagt een veld `collection`. Daarmee is de dataset te",
          "splitsen zonder de bronnamen te hoeven kennen:", "",
          "| collectie | wat erin zit |",
          "|---|---|"]
    for naam, uitleg in COLLECTIES.items():
        r.append(f"| `{naam}` | {uitleg} |")
    afwijkend = s.get("collectie_afwijkingen") or {}
    if afwijkend:
        r += ["",
              "**Let op: voor de bronnen hieronder klopt het veld `collection` in de",
              "shards niet.** Ze stonden bij het bouwen niet in de brontabel, en dan",
              "valt de bouw terug op `nederlands`. De tabel hierboven geeft de",
              "collectie waar ze horen; wie op het veld filtert krijgt ze verkeerd.",
              "Dit wordt rechtgezet zodra de shards opnieuw geschreven worden.", "",
              "| bron | hoort in | staat in de shards als |", "|---|---|---|"]
        for bron, (hoort, labels) in sorted(afwijkend.items()):
            r.append(f"| {bron} | `{hoort}` | {', '.join(f'`{x}`' for x in sorted(labels))} |")

    r += ["",
          "`bench` staat apart omdat die data één eigenschap heeft die de rest niet",
          "heeft: er hangt een testset aan die ook gemeten wordt. Van SQuAD-nl gaat",
          "alleen de train-split mee, en de ids die EuroEval als test-, validatie- of",
          "few-shot-voorbeeld gebruikt zijn er vooraf uitgehaald. Wie een score wil",
          "narekenen zonder die data kan de collectie eruit filteren."]

    r += ["",
          "Twee grondslagen, geen een. **Artikel 11** Auteurswet zegt dat er geen",
          "auteursrecht bestaat op wetten, besluiten, verordeningen en rechterlijke",
          "uitspraken van de openbare macht. Dat dekt rechtspraak, het Staatsblad en",
          "het Basiswettenbestand.",
          "",
          "Een debatverslag of een memorie van toelichting is geen van die vier en valt",
          "onder **artikel 15b**: werk dat door of vanwege de openbare macht openbaar is",
          "gemaakt mag verder worden verveelvoudigd, tenzij het auteursrecht",
          "uitdrukkelijk is voorbehouden.",
          "",
          "Aandachtspunt bij Kamerstukken: bijlagen zijn niet altijd van de overheid.",
          "Externe onderzoeksrapporten en ingezonden stukken kunnen auteursrecht van",
          "derden dragen, en artikel 15b geldt alleen waar de openbare macht zelf maker",
          "of rechtverkrijgende is."]

    d = s["decontaminatie"]
    r += ["", "## Benchmarkdecontaminatie", ""]
    if d["actief"]:
        pct = 100 * d["verwijderd"] / max(d["gecontroleerd"], 1)
        eerste = d.get("eerste_ronde_index_ngrammen") or d["index_ngrammen"]
        r += [f"Elk document is vergeleken met een index van **{d['index_ngrammen']:,} "
              f"unieke 13-grammen** uit de testsets van: {', '.join(d['benchmarks'])}.", "",
              f"Documenten die ook maar een enkel 13-gram met een benchmark deelden zijn",
              f"volledig verwijderd: **{d['verwijderd']:,} van {d['gecontroleerd']:,}** "
              f"({pct:.3f}%) tijdens de bouw, met de index van toen "
              f"({eerste:,} 13-grammen uit "
              f"{len(d.get('eerste_ronde_benchmarks') or d['benchmarks'])} bronsets).", "",
              "Dit is nodig omdat SQuAD-nl op Nederlandse Wikipedia-alinea's is gebouwd",
              "en ScaLA-nl op de UD-treebanks Alpino en LassySmall. Zonder deze stap zou",
              "een deel van de testvragen letterlijk in de trainingsdata staan en zou een",
              "hoge score niets betekenen."]
        # Is de index ná het bouwen uitgebreid, dan is er een tweede ronde over
        # het corpus gegaan. Beide rondes horen hier te staan: het totaal van de
        # eerste ronde alleen geeft een schoner beeld dan er was.
        tr = d.get("tweede_ronde")
        if tr:
            pct2 = 100 * tr["verwijderd"] / max(tr["gecontroleerd"], 1)
            r += ["",
                  f"Tweede ronde ({tr['reden']}): **{tr['verwijderd']:,} van "
                  f"{tr['gecontroleerd']:,}** ({pct2:.3f}%) alsnog verwijderd, met "
                  f"`src/data/hercontroleer.py`."]
        ver = d.get("geverifieerd")
        if ver:
            r += [f"Een controlepas over alle {ver['gecontroleerd']:,} overgebleven "
                  f"documenten daarna: {ver['uitkomst']}."]
    else:
        r += ["**NIET UITGEVOERD.** Dit corpus mag niet gebruikt worden voor",
              "gepubliceerde benchmarkscores."]

    r += ["", "## Persoonsgegevens", "",
          "Per bron geldt een eigen beleid, zie `src/data/pii.py`. Rechtspraak.nl",
          "pseudonimiseert alleen procespartijen; advocaten, rechters en griffiers staan",
          "er voluit in en worden door ons alsnog vervangen. Bij Handelingen blijven",
          "namen van Kamerleden staan: dat zijn ambtsdragers in een verslag dat juist",
          "gepubliceerd wordt om controleerbaar te zijn, en het wissen ervan sloopt de",
          "sprekerstructuur.", "",
          "| bron | soort | aantal |", "|---|---|---:|"]
    for bron, tellingen in s["pii"].items():
        for soort, n in sorted(tellingen.items(), key=lambda x: -x[1]):
            if n:
                r.append(f"| {bron} | {soort} | {n:,} |")

    r += ["", "## Kwaliteitsfilter", "",
          "Drempels verschillen per bron: wetgeving is per definitie een opsomming,",
          "debatverslagen herhalen sprekerlabels. Zie `PROFIELEN` in `src/data/clean.py`.",
          "", "| bron | reden van afkeuring | documenten |", "|---|---|---:|"]
    for bron, redenen in s["kwaliteit"].items():
        for reden, n in sorted(redenen.items(), key=lambda x: -x[1]):
            r.append(f"| {bron} | {reden} | {n:,} |")

    DATASHEET.write_text("\n".join(r) + "\n", encoding="utf-8")
    print(f"\nDatasheet geschreven naar {DATASHEET}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Bouw het schone Boterham-corpus")
    p.add_argument("--shard-docs", type=int, default=SHARD_DOCS)
    p.add_argument("--processen", type=int, default=None)
    p.add_argument("--zonder-decontaminatie", action="store_true",
                   help="ALLEEN om de pijplijn te testen")
    a = p.parse_args()
    bouw(shard_docs=a.shard_docs, sla_decontaminatie_over=a.zonder_decontaminatie,
         processen=a.processen)
