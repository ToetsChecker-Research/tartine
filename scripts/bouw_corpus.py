"""Bouwt het definitieve corpus: start de werkers en voegt hun werk samen.

Volgorde per document (in de werkers):
  normaliseren -> boilerplate weg -> kwaliteitsfilter -> PII wissen ->
  benchmarkcontrole -> MinHash-signatuur

En daarna hier, over alles heen:
  deduplicatie -> shards -> DATASHEET.md

PII gaat voor decontaminatie, want anders vergelijk je geredigeerde tekst met
ongeredigeerde benchmarktekst en mis je matches. Decontaminatie gaat voor dedup,
omdat het zinloos is om duplicaten te zoeken tussen documenten die daarna toch
sneuvelen.

De werkers zijn losse subprocessen in plaats van een multiprocessing.Pool. Zie
de uitleg boven src/data/werker_shard.py: Pool klapt op Windows zodra het
hoofdproces losgekoppeld draait, en dat is precies hoe je een run van twee uur
wegzet.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.build_corpus import (_schrijf_datasheet,  # noqa: E402
                                   afwijkende_collecties,
                                   rapporten_op_schijf,
                                   voeg_rapporten_samen)
from src.data.clean import PROFIELEN  # noqa: E402
from src.data.common import (CORPUS_DIR, LICENSES, Progress,  # noqa: E402
                             collectie_van, read_jsonl, write_jsonl)
from src.data.mix import ENGELSE_VERDELING, GEWICHTEN, UITGESLOTEN  # noqa: E402
from src.data.dedup import Deduplicator  # noqa: E402
from src.data.decontaminate import laden as laad_index  # noqa: E402
from src.data.werker_shard import DEEL_DIR  # noqa: E402

UIT_DIR = ROOT / "data" / "schoon"
SHARD_DOCS = 50_000


# Waar de uitvoer van de werkers heen gaat. Niet naar een pipe: die leest de
# orkestrator pas als de werker klaar is, dus een werker die meer dan de
# buffergrootte aan meldingen produceert blijft staan wachten op zijn eigen
# schrijf. En belangrijker: op 25-08-2026 vielen zeven van de veertien werkers
# om, en achteraf was niet te zien waaraan, want de pipes gingen mee toen de
# run stopte. Op schijf blijft het staan.
WERKER_LOGS = ROOT / "logs" / "werkers"


def start_werkers(bronnen, aantal, zonder_decon, hervat=False, sla_over=None):
    WERKER_LOGS.mkdir(parents=True, exist_ok=True)
    procs = []
    for deel in range(aantal):
        cmd = [sys.executable, "-m", "src.data.werker_shard",
               "--deel", str(deel), "--aantal", str(aantal),
               "--bronnen", *[str(b) for b in bronnen]]
        if zonder_decon:
            cmd.append("--zonder-decontaminatie")
        if hervat:
            cmd.append("--hervat")
        if sla_over:
            cmd += ["--sla-over", str(sla_over)]
        log = open(WERKER_LOGS / f"deel-{deel:03d}.log", "a", encoding="utf-8")
        log.write(f"\n=== gestart {time.strftime('%d-%m-%Y %H:%M:%S')}"
                  f"{' (hervat)' if hervat else ''} ===\n")
        log.flush()
        procs.append(subprocess.Popen(cmd, cwd=str(ROOT), stdout=log,
                                      stderr=subprocess.STDOUT))
        log.close()   # het kindproces heeft zijn eigen handle
    return procs


def _documenten_op_schijf() -> int:
    totaal = 0
    for f in DEEL_DIR.glob("deel-*.json"):
        try:
            totaal += json.loads(f.read_text(encoding="utf-8")).get("uit", 0)
        except (json.JSONDecodeError, OSError):
            pass              # werker was net aan het schrijven
    return totaal


def wacht_op_werkers(procs, al_gedaan: int = 0) -> None:
    prog = Progress("schoonmaken")
    laatste = al_gedaan
    while any(p.poll() is None for p in procs):
        time.sleep(5)
        totaal = _documenten_op_schijf()
        prog.update(max(0, totaal - laatste))
        laatste = totaal
    prog.done()

    for i, p in enumerate(procs):
        if p.returncode not in (0, None):
            log = WERKER_LOGS / f"deel-{i:03d}.log"
            staart = log.read_text(encoding="utf-8", errors="replace")[-400:]
            print(f"  !! werker {i} eindigde met code {p.returncode}, "
                  f"zie {log}\n{staart}")
    # Stoppen en niet doorgaan naar pass 2. Op 15-09-2026 vielen alle acht
    # werkers om 13:30 om, halverwege rechtspraak, en deze functie meldde dat en
    # ging daarna gewoon verder: shards, tokenstromen en zoekindex werden
    # gebouwd op een corpus zonder Wikipedia, Engelse Wikipedia en wetten, en
    # de exitcode was 0. De deelbestanden blijven staan, dus --hervat kan verder.
    mislukt = [i for i, p in enumerate(procs) if p.returncode not in (0, None)]
    if mislukt:
        raise SystemExit(f"\n!! {len(mislukt)} werker(s) mislukt ({mislukt}). Gestopt "
                         f"vóór pass 2; herstel en draai opnieuw met --hervat.")


def _controleer_bronnen(bronnen) -> None:
    """Meldt bronnen zonder filterprofiel en bronnen zonder plek in de mix.

    Beide fouten zijn stil en allebei zijn ze duur. Zonder profiel krijgt een
    bron het standaardprofiel, en dat meet Nederlands proza: op 25-08-2026 gooide
    dat alle zestien Engelse bronnen voor 100% weg na uren rekenen. Zonder plek
    in `mix.GEWICHTEN` of `mix.UITGESLOTEN` wordt een bron wél geschoond,
    geredigeerd, gedecontamineerd en geshard, en daarna nooit gelezen.

    Dit is met opzet een waarschuwing en geen afbreking: een nieuwe bron hoort
    één keer te kunnen draaien voordat je weet welk profiel hij nodig heeft.
    """
    namen = [p.name.replace(".jsonl.gz", "") for p in bronnen]
    geen_profiel = [n for n in namen if n not in PROFIELEN]
    bekend = set(GEWICHTEN) | set(UITGESLOTEN) | set(ENGELSE_VERDELING)
    geen_plek = [n for n in namen if n not in bekend]
    if geen_profiel:
        print(f"\n!! Geen profiel in clean.PROFIELEN, dus de standaard (streng, "
              f"Nederlands): {', '.join(sorted(geen_profiel))}")
    if geen_plek:
        print(f"\n!! Geen gewicht in mix.GEWICHTEN en geen reden in "
              f"mix.UITGESLOTEN, dus deze worden geschoond en daarna niet "
              f"gebruikt: {', '.join(sorted(geen_plek))}")


def _kies_bronnen(zonder: set[str], alleen_collectie: str | None) -> list:
    """De bronbestanden die deze bouw meeneemt, met een reden voor de rest.

    Waarom dit er is: op 25-08-2026 was 2,0 van de 2,4 miljoen gelezen
    documenten afkomstig uit `code`, en `stackexchange` (5,6 GB) was nog niet
    eens begonnen. Allebei staan ze in `mix.UITGESLOTEN` en krijgen ze dus geen
    enkel token in de training. De bouw besteedde daarmee het grootste deel van
    zijn uren aan materiaal dat het model nooit ziet, terwijl de tokenstromen
    erop wachtten.

    Ze horen wél in de gepubliceerde dataset, dus weggooien is het antwoord
    niet. Ze later bouwen wel: dit is een knop en geen besluit.
    """
    alles = sorted(CORPUS_DIR.glob("*.jsonl.gz"))
    if not alles:
        raise SystemExit(f"Geen bronbestanden in {CORPUS_DIR}")
    gekozen, weg = [], []
    for pad in alles:
        naam = pad.name.replace(".jsonl.gz", "")
        if naam in zonder:
            weg.append((naam, "--zonder"))
        elif alleen_collectie and collectie_van(naam, "onbekend") != alleen_collectie:
            weg.append((naam, f"collectie {collectie_van(naam, 'onbekend')}"))
        else:
            gekozen.append(pad)
    if weg:
        maat = sum((CORPUS_DIR / f"{n}.jsonl.gz").stat().st_size for n, _ in weg)
        print(f"\nOvergeslagen ({maat / 1e9:.1f} GB): "
              + ", ".join(f"{n} ({r})" for n, r in weg))
        print("Die staan nog in data/corpus/ en kunnen later in een eigen bouw.")
    if not gekozen:
        raise SystemExit("Na het filteren bleef er geen enkele bron over.")
    return gekozen


def bouw(processen: int | None = None, zonder_decon: bool = False,
         shard_docs: int = SHARD_DOCS, hervat: bool = False,
         zonder: set[str] | None = None,
         alleen_collectie: str | None = None, aanvullen: bool = False) -> dict:
    bronnen = _kies_bronnen(zonder or set(), alleen_collectie)
    _controleer_bronnen(bronnen)

    processen = processen or max(1, min(16, (os.cpu_count() or 4) - 2))
    UIT_DIR.mkdir(parents=True, exist_ok=True)
    bestaande = sorted(UIT_DIR.glob("*.jsonl.gz"))
    sla_over = None
    if aanvullen:
        # Aanvullen op een bestaand corpus in plaats van het te vervangen. De
        # id's die er al in staan gaan naar een bestand dat de werkers
        # overslaan, zodat een half verwerkte bron niet dubbel komt. Wat dit
        # níet doet: bijna-dubbelen zoeken tussen het oude en het nieuwe deel.
        # Binnen het nieuwe deel wel.
        sla_over = ROOT / "data" / "state" / "al_in_schoon.ids"
        n_ids = 0
        # Alleen de id's van bronnen die deze bouw leest: elke werker laadt het
        # bestand als set, en 1,3 miljoen id's per werker kost acht keer geheugen.
        namen = {p.name.replace(".jsonl.gz", "") for p in bronnen}
        with open(sla_over, "w", encoding="utf-8") as f:
            for pad in bestaande:
                for rec in read_jsonl(pad):
                    if rec.get("id") and rec.get("source", "").split(":")[0] in namen:
                        f.write(rec["id"] + "\n")
                        n_ids += 1
        print(f"\nAanvullen: {len(bestaande)} bestaande shards, {n_ids:,} id's worden overgeslagen")
    else:
        for oud in bestaande:
            oud.unlink()
    DEEL_DIR.mkdir(parents=True, exist_ok=True)

    al_gedaan = 0
    if hervat:
        niet_na = [f.name for f in sorted(DEEL_DIR.glob("deel-*.json"))
                   if not json.loads(f.read_text(encoding="utf-8")).get("gecontroleerd")]
        if niet_na:
            raise SystemExit(
                "Hervatten kan pas als de deelbestanden zijn nagelopen. Draai "
                "voor elk deel scripts/herstel_delen.py --deel N. Nog niet "
                f"gedaan: {', '.join(niet_na)}")
        al_gedaan = _documenten_op_schijf()
        print(f"\nHervatten: {al_gedaan:,} documenten staan al in "
              f"{len(list(DEEL_DIR.glob('deel-*.jsonl.gz')))} deelbestanden")
    else:
        # Deze regel gooide op 25-08-2026 bijna negen uur werk weg: een run die
        # was vastgelopen, opnieuw starten wist de deelbestanden voordat er ook
        # maar iets van het scherm af was. Nu moet dat met zoveel woorden.
        bestaand = sorted(DEEL_DIR.glob("deel-*"))
        if bestaand:
            raise SystemExit(
                f"Er staan al {len(bestaand)} deelbestanden in {DEEL_DIR}. "
                f"Gebruik --hervat om verder te gaan waar de vorige run bleef, "
                f"of --opnieuw om ze weg te gooien.")

    if zonder_decon:
        print("\n!! DECONTAMINATIE OVERGESLAGEN. Scores hiermee zijn niet\n"
              "   vergelijkbaar met andere modellen.\n")
        manifest = {"bronnen": []}
        index_grootte = 0
    else:
        index, manifest = laad_index()
        index_grootte = int(index.size)
        del index
        print(f"\nDecontaminatie actief: {index_grootte:,} benchmark-13-grammen "
              f"uit {len(manifest.get('bronnen', []))} bronnen")

    t0 = time.time()
    print(f"\nPass 1 van 2: {len(bronnen)} bronbestanden over {processen} processen")
    wacht_op_werkers(start_werkers(bronnen, processen, zonder_decon, hervat, sla_over),
                     al_gedaan)

    # ---- statistiek van de werkers samenvoegen -----------------------------
    stats: dict[str, Counter] = defaultdict(Counter)
    kwaliteit: dict[str, Counter] = defaultdict(Counter)
    pii: dict[str, Counter] = defaultdict(Counter)
    for f in sorted(DEEL_DIR.glob("deel-*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for bron, c in d["stats"].items():
            stats[bron].update(c)
        for bron, c in d["kwaliteit"].items():
            kwaliteit[bron].update(c)
        for bron, c in d["pii"].items():
            pii[bron].update(c)

    # ---- deduplicatie over alle delen heen ---------------------------------
    print("\nDuplicaten bepalen (exact + MinHash/LSH over alle delen)...")
    dedup = Deduplicator()
    licenties: dict[str, str] = {}
    index_nr = 0
    houden: dict[int, bool] = {}
    delen = sorted(DEEL_DIR.glob("deel-*.jsonl.gz"))
    for pad in delen:
        for rec in read_jsonl(pad):
            licenties.setdefault(rec["source"], rec.get("license", "onbekend"))
            banden = (np.asarray(rec["banden"], dtype=np.uint64)
                      if rec.get("banden") else None)
            ok = dedup.voeg_toe_signatuur(index_nr, int(rec["exact"]), banden)
            if not ok:
                stats[rec["source"]]["weg_exact_dubbel"] += 1
            houden[index_nr] = ok
            index_nr += 1
    weg = dedup.dubbele_indices()
    print(f"  {dedup.n_exact:,} exact dubbel, {len(weg):,} bijna dubbel")

    # ---- pass 2: shards schrijven ------------------------------------------
    print("\nPass 2 van 2: definitieve shards schrijven")
    prog = Progress("schrijven")
    shard = in_shard = totaal_docs = totaal_tekens = 0
    if aanvullen:
        shard = len(bestaande)   # doornummeren na de bestaande shards
    buffer: list[dict] = []
    index_nr = 0
    for pad in delen:
        for rec in read_jsonl(pad):
            i, index_nr = index_nr, index_nr + 1
            if not houden[i]:
                continue
            if i in weg:
                stats[rec["source"]]["weg_bijna_dubbel"] += 1
                continue
            # De collectie hangt aan de bron en niet aan het document, dus hij
            # wordt hier afgeleid en niet overgenomen. Zo krijgt materiaal dat
            # is opgehaald vóórdat het veld bestond hem er alsnog bij, en zo
            # gaat een correctie in de tabel meteen door de hele shard heen.
            buffer.append({k: rec[k] for k in
                           ("text", "source", "license", "id", "url")
                           if k in rec}
                          | {"collection": collectie_van(rec["source"],
                                                         standaard="nederlands")}
                          | ({"meta": rec["meta"]} if rec.get("meta") else {}))
            stats[rec["source"]]["definitief"] += 1
            stats[rec["source"]]["tekens"] += len(rec["text"])
            totaal_docs += 1
            totaal_tekens += len(rec["text"])
            in_shard += 1
            prog.update(1, len(rec["text"]))
            if in_shard >= shard_docs:
                write_jsonl(UIT_DIR / f"boterham-{shard:04d}.jsonl.gz", buffer)
                buffer.clear(); shard += 1; in_shard = 0
    if buffer:
        write_jsonl(UIT_DIR / f"boterham-{shard:04d}.jsonl.gz", buffer)
        shard += 1
    prog.done()

    gecontroleerd = sum(c.get("ingelezen", 0) - c.get("weg_kwaliteit", 0)
                        for c in stats.values())
    samenvatting = {
        "documenten": totaal_docs, "tekens": totaal_tekens,
        "geschatte_tokens": int(totaal_tekens / 3.6), "shards": shard,
        "duur_seconden": round(time.time() - t0, 1),
        "bronnen": {k: dict(v) for k, v in stats.items()},
        "licenties": licenties,
        "kwaliteit": {k: dict(v) for k, v in kwaliteit.items()},
        "decontaminatie": {
            "actief": not zonder_decon, "gecontroleerd": gecontroleerd,
            "verwijderd": sum(c.get("weg_benchmark", 0) for c in stats.values()),
            "index_ngrammen": index_grootte,
            "benchmarks": [b["naam"] for b in manifest.get("bronnen", [])],
        },
        "pii": {k: dict(v) for k, v in pii.items()},
    }
    # Waar het rapport heen gaat, hangt af van wat voor bouw dit was.
    #
    #   volle bouw     `corpus_rapport.json`, en de aanvullingen van het vorige
    #                  corpus gaan naar `data/state/oud/`: hun shards zijn net
    #                  vervangen, dus optellen zou dubbel tellen.
    #   aanvulbouw     een eigen bestand met de datum erin. Er kunnen er meer
    #                  achter elkaar komen, en een vaste naam liet de vorige
    #                  verdwijnen terwijl zijn shards bleven staan.
    #   deelbouw       een eigen bestand dat nergens in meegeteld wordt. Een
    #                  proefbouw over twee bronnen beschrijft het corpus niet,
    #                  en op 06-09-2026 overschreef zo'n bouw de datasheet met
    #                  415.259 documenten.
    state = ROOT / "data" / "state"
    stempel = time.strftime("%Y%m%d-%H%M")
    gedeeltelijk = bool(zonder) or alleen_collectie is not None
    if aanvullen:
        rapport_naam = f"corpus_rapport_aanvulling-{stempel}.json"
    elif gedeeltelijk:
        rapport_naam = f"corpus_rapport_deelbouw-{stempel}.json"
    else:
        rapport_naam = "corpus_rapport.json"
        oud = state / "oud"
        for pad in state.glob("corpus_rapport_aanvulling*.json"):
            oud.mkdir(exist_ok=True)
            pad.replace(oud / pad.name)
            print(f"  {pad.name} naar data/state/oud/ (hoort bij het vorige corpus)")
    (state / rapport_naam).write_text(
        json.dumps(samenvatting, indent=2, ensure_ascii=False), encoding="utf-8")

    _rapport(samenvatting, kwaliteit, dedup, weg, pii)

    # De datasheet gaat over het hele corpus, dus over alle rapporten samen. Na
    # een deelbouw kan dat niet: die rapporteert over een handvol bronnen
    # terwijl er iets anders op schijf staat. Dan blijft de datasheet met rust.
    if gedeeltelijk:
        print("\nDeelbouw, dus DATASHEET.md blijft staan. Draai "
              "`python scripts/schrijf_datasheet.py` als dit toch het corpus is.")
    else:
        heel = voeg_rapporten_samen(rapporten_op_schijf())
        heel["collectie_afwijkingen"] = afwijkende_collecties()
        op_schijf = len(sorted(UIT_DIR.glob("*.jsonl.gz")))
        if op_schijf != heel["shards"]:
            print(f"\nLET OP: {op_schijf} shards op schijf, {heel['shards']} in de "
                  f"rapporten. DATASHEET.md is geschreven, maar loop het na met "
                  f"`python scripts/schrijf_datasheet.py --controleer`.")
        _schrijf_datasheet(heel)
    for f in DEEL_DIR.glob("deel-*"):
        f.unlink()
    return samenvatting


def _rapport(s, kwaliteit, dedup, weg, pii):
    print("\n" + "=" * 76)
    print("CORPUSRAPPORT")
    print("=" * 76)
    print(f"\n{s['documenten']:,} documenten | {s['tekens']/1e9:.2f} miljard tekens | "
          f"~{s['geschatte_tokens']/1e9:.2f} miljard tokens | {s['shards']} shards | "
          f"{s['duur_seconden']/60:.0f} min")
    print(f"\n{'bron':<16}{'in':>11}{'kwaliteit':>11}{'benchmark':>11}"
          f"{'dubbel':>11}{'over':>11}{'tokens':>11}")
    print("-" * 76)
    for bron, c in sorted(s["bronnen"].items(), key=lambda x: -x[1].get("definitief", 0)):
        dub = c.get("weg_exact_dubbel", 0) + c.get("weg_bijna_dubbel", 0)
        print(f"{bron:<16}{c.get('ingelezen',0):>11,}{c.get('weg_kwaliteit',0):>11,}"
              f"{c.get('weg_benchmark',0):>11,}{dub:>11,}{c.get('definitief',0):>11,}"
              f"{int(c.get('tekens',0)/3.6/1e6):>10,}M")

    print("\nKwaliteitsfilter (drempels per bron, zie clean.PROFIELEN):")
    for bron, redenen in sorted(kwaliteit.items(), key=lambda x: -sum(x[1].values())):
        print(f"    {bron}: {sum(redenen.values()):,} afgekeurd")
        for reden, n in redenen.most_common(5):
            print(f"      {reden:<28} {n:>10,}")

    # Een bron die vrijwel volledig sneuvelt is bijna nooit een slechte bron;
    # het is bijna altijd het verkeerde profiel. Op 25-08-2026 kwam van geen
    # enkele Engelse bron één document door het filter, want het standaard-
    # profiel meet Nederlands, en niets in dit rapport zei dat: de tabel telde
    # de afkeuringen netjes op en niemand las het percentage. Nu wel.
    alarm = []
    for bron, c in s["bronnen"].items():
        in_, weg_kw = c.get("ingelezen", 0), c.get("weg_kwaliteit", 0)
        if in_ >= 100 and weg_kw / in_ > 0.60:
            grootste = kwaliteit.get(bron, Counter()).most_common(1)
            reden = grootste[0][0] if grootste else "onbekend"
            alarm.append((weg_kw / in_, bron, in_, reden))
    if alarm:
        print("\n!! Bronnen die meer dan 60% op het kwaliteitsfilter verliezen.")
        print("   Controleer eerst het profiel in clean.PROFIELEN, dan pas de bron.")
        for frac, bron, in_, reden in sorted(alarm, reverse=True):
            print(f"      {bron:<22} {100*frac:>5.1f}% van {in_:>10,}  ({reden})")

    print("\nDeduplicatie:")
    print(dedup.report(len(weg)))

    d = s["decontaminatie"]
    print("\nDecontaminatie:")
    if d["actief"]:
        print(f"  gecontroleerd : {d['gecontroleerd']:,} documenten")
        print(f"  besmet        : {d['verwijderd']:,} "
              f"({100*d['verwijderd']/max(d['gecontroleerd'],1):.3f}%) verwijderd")
        print(f"  index         : {d['index_ngrammen']:,} 13-grammen uit "
              f"{', '.join(d['benchmarks'])}")
    else:
        print("  OVERGESLAGEN")

    print("\nPersoonsgegevens geredigeerd:")
    for bron, tellingen in sorted(pii.items(), key=lambda x: -sum(x[1].values())):
        print(f"    {bron}:")
        for soort, n in tellingen.most_common():
            print(f"      {soort:<24} {n:>12,}")
    print("=" * 76)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Bouw het schone Boterham-corpus")
    p.add_argument("--processen", type=int, default=None)
    p.add_argument("--shard-docs", type=int, default=SHARD_DOCS)
    p.add_argument("--zonder-decontaminatie", action="store_true",
                   help="ALLEEN om de pijplijn te testen")
    p.add_argument("--hervat", action="store_true",
                   help="verder waar de vorige run bleef")
    p.add_argument("--opnieuw", action="store_true",
                   help="bestaande deelbestanden weggooien en van voren af aan")
    p.add_argument("--zonder", default="",
                   help="bronnen die deze bouw overslaat, kommagescheiden")
    p.add_argument("--alleen-collectie", default=None,
                   help="alleen deze collectie bouwen, bijvoorbeeld 'nederlands'. "
                        "Bronnen die nergens geregistreerd staan vallen dan ook af, "
                        "en dat wordt genoemd")
    p.add_argument("--aanvullen", action="store_true",
                   help="bestaande shards laten staan, hun id's overslaan en "
                        "nieuwe shards erachter nummeren")
    a = p.parse_args()
    if a.hervat and a.opnieuw:
        raise SystemExit("--hervat en --opnieuw sluiten elkaar uit")
    if a.opnieuw:
        for oud in DEEL_DIR.glob("deel-*"):
            oud.unlink()
    bouw(processen=a.processen, zonder_decon=a.zonder_decontaminatie,
         shard_docs=a.shard_docs, hervat=a.hervat,
         zonder={n.strip() for n in a.zonder.split(",") if n.strip()},
         alleen_collectie=a.alleen_collectie, aanvullen=a.aanvullen)
