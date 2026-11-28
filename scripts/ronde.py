"""Draait een hele ronde achter elkaar: corpus, instructiedata, controle, finetunen.

Bestaansreden: de stappen hangen aan elkaar maar duren samen uren, en de
volgorde is niet vrij. `bouw_corpus.py` leegt `data/schoon/` en schrijft de
shards pas in pass 2, dus tussendoor `bouw_instructie` starten geeft "Geen
shards in data/schoon" terwijl er niets mis is. Dit script wacht op het juiste
moment en doet de rest.

De poort in het midden is het punt. Op 17-08 bleek 66,7% van de
onthoudingsvoorbeelden het model te leren zwijgen terwijl het antwoord in de
context stond. De fix zit in `bouw_instructie._BREED`, maar een fix die je niet
meet is een aanname. Zakt dat percentage niet, dan stopt dit script vóór de
finetuning in plaats van er drie uur GPU tegenaan te gooien.

    python scripts/ronde.py                     # wacht op een lopende corpusbouw
    python scripts/ronde.py --met-corpus        # bouwt het corpus ook zelf
    python scripts/ronde.py --tot samenvoegen   # stop vóór het finetunen
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.common import collectie_van  # noqa: E402
from src.wakker import blijf_wakker  # noqa: E402

# Zelfde afspraak als in de bouwers: BOTERHAM_SCHOON wijst de shardmap ergens
# anders heen, zodat er op een bewaarde set gebouwd kan worden.
SCHOON = Path(os.environ.get("BOTERHAM_SCHOON") or (ROOT / "data" / "schoon"))
DEEL_DIR = ROOT / "data" / "state" / "delen"
INSTR = ROOT / "data" / "instructie"
# Elk deel, met het commando dat het maakt en het aantal dat het moet maken.
#
# Dat commando staat hier en niet in een los draaiboek, omdat het op 18-08-2026
# precies daar misging: `ronde.py` bouwde alleen `instructie` opnieuw en nam de
# rest over zoals hij op schijf stond. `sommen.jsonl.gz` was van 17-08 19:25 en
# `meerkeuze.jsonl.gz` van 17-08 21:34, allebei van vóór de denktokens. De
# finetuning van drie uur draaide dus op data waarvan een deel twee dagen oud
# was, en niets in de uitvoer zei dat. Een deel dat niet in deze lijst staat
# gaat niet mee, en een deel dat erin staat wordt gebouwd.
#
# De aantallen zijn de mengverhouding van de finetuning en horen bij elkaar
# opgeteld te worden bekeken. De verdeling van 18-08 was 70% gegenereerde
# patroontaken (som, grammatica, meerkeuze) en dat is te zien in wat het model
# doet: op een prompt die het niet herkent kiest het de dichtstbijzijnde van
# die drie. Hier staat dat op 48%, en er staat een taak tegenover die het
# model leert dat "ik weet het niet" ook een antwoord is.
DELEN = [
    ("instructie", ["-m", "src.data.bouw_instructie",
                    "--qa", "60000", "--samenvatten", "40000"]),
    # geenkennis stond op 20.000 en de harde onthouding op 15.000. Samen met de
    # 40.000 openvragen uit dezelfde bron kwam kamervragen daarmee op 36,8%
    # weet-niet-antwoorden, en op SQuAD-nl zweeg het model op 76,0% van de
    # vragen die allemaal een antwoord hadden (19-08 15:45).
    #
    # 15.000 en 7.000 was nog niet genoeg: gemeten kwam kamervragen op 35,5% en
    # rijksoverheid op 35,9%, want de openvragen zijn over drie bronnen verdeeld
    # en de weet-niet-voorbeelden komen uit dezelfde stroom. Op 12.000 en 6.000
    # zit de zwaarste bron rond de 31%. `WEIGERGRENS` hieronder bewaakt het.
    #
    # Op 08-10 van 12.000 naar 4.000. Dit waren de enige voorbeelden zonder
    # tekst erbij, en ze hadden allemaal een weigering als antwoord. Gevolg op
    # de proef van 07-10: "schrijf een e-mail", "dank je wel" en een complete
    # redactiesom kregen alle drie een weet-niet. `bouw_ronde2.opdrachten`
    # zet er opdrachten zonder tekst mét antwoord tegenover.
    ("vragen",     ["-m", "src.data.bouw_vragen",
                    "--open", "40000", "--geenkennis", "4000",
                    "--onthouding", "6000"]),
    # Feitenkennis uit Wikipedia, mét het antwoord. Dit is de tegenhanger van
    # `geenkennis`: een vraag over een encyclopedisch onderwerp krijgt een
    # antwoord, een vraag over beleid zonder bron niet.
    #
    # Sinds 08-10 uit `bouw_ronde2.wikifeiten2`: alleen de langste artikelen,
    # met een antwoord van twee zinnen. De oude set nam de eerste 80.000 in
    # shardvolgorde, vooral obscure onderwerpen, en leerde het model op alles
    # een zelfverzekerde inleiding te verzinnen. Vereist `src.data.wiki_scan`.
    ("wikifeiten2", ["-m", "src.data.bouw_ronde2", "--deel", "wikifeiten2", "--aantal", "60000"]),
    ("sommen",     ["-m", "src.data.bouw_sommen", "--doel", "60000"]),
    ("meerkeuze",  ["-m", "src.data.bouw_meerkeuze", "--doel", "60000"]),
    ("grammatica", ["-m", "src.data.bouw_grammatica", "--doel", "50000"]),
    ("kennis",     ["-m", "src.data.bouw_kennis", "--herhaal", "12"]),
    # Leesvragen uit de train-split van SQuAD-nl. Dit is de enige bron in de
    # mix die niet uit het eigen corpus komt, en de enige met de collectie
    # `bench`. De reden staat in bouw_squadnl.py: door mensen geschreven vragen
    # bij een tekst, inclusief vragen die de tekst expres níet beantwoordt, en
    # dat is met een generator niet na te maken. De testset van EuroEval is
    # ervan gescheiden op artikelniveau; de 1.024 few-shot-ids gaan er ook uit.
    ("squadnl",    ["-m", "src.data.bouw_squadnl", "--doel", "60000"]),
    # Rekenopgaven van mensen in plaats van uit een sjabloon, met de uitwerking
    # in het denkblok en het eindgetal erbuiten. Engelstalig, en dat is hier
    # geen bezwaar: rekenen is de taak en de taal is de verpakking. Klein
    # (7.473) en daarom niet herhaald; zie bouw_gsm8k.py voor waarom het er
    # naast de 60.000 eigen sommen toch bij hoort.
    ("gsm8k",      ["-m", "src.data.bouw_gsm8k"]),
    # `tldr` stond hier en is er op 06-09-2026 uit gehaald, vóór de 0,5B-run.
    #
    # Het was de enige bron in dit project zonder deugdelijke licentie:
    # Reddit-posts, auteursrechtelijk van de schrijvers, zonder enige
    # licentievermelding op de HF-kaart. Hij ging mee omdat hij goed
    # Engelstalig samenvatmateriaal leverde en met collectie `bench` uit de
    # gepubliceerde dataset te filteren was.
    #
    # Waarom hij er nu uit gaat en niet blijft met een filter erop: het model
    # dat we op Scaleway trainen wordt gepubliceerd, en een model is niet te
    # filteren. Wat erin zit, zit erin. De claim van dit project is dat het
    # zonder geschraapt materiaal kan; één bron van 17.519 voorbeelden is die
    # claim niet waard.
    #
    # `src/data/bouw_tldr.py` blijft staan, met zijn meting van wat er in die
    # set zit (59% modeluitvoer, 3.338 samenvattingen die niet over de post
    # gaan). Dat werk is de volgende die erover nadenkt van dienst.
    #
    # Wat het kost: Engelstalig samenvatten steunt nu alleen nog op de 1.188
    # dolly-samenvattingen. Een tweede Engelse samenvatbron ontbreekt nog.
    # Instructies en gesprekken die mensen zelf hebben geschreven: Aya
    # (Apache 2.0, en de enige vrije Nederlandstalige instructiedata die
    # bestaat), OpenAssistant (Apache 2.0) en Dolly (CC BY-SA 3.0). Dit is de
    # enige taak in de mix die niet uit een generator komt en niet uit een
    # document is af te leiden: iemand die iets vraagt omdat hij het wil weten.
    ("vaardigheden", ["-m", "src.data.bouw_vaardigheden"]),
    # Vertalen NL-EN uit Tatoeba (CC BY 2.0, korte alledaagse zinnen) en
    # Europarl (EU-hergebruik, parlementair). De enige taak in de mix waarbij
    # het model niet met een oppervlaktepatroon wegkomt: er moet echt iets
    # worden overgezet, en de uitlijning maakt het controleerbaar. Op 12.000
    # paren per bron gehouden; zie bouw_vertalen.py waarom niet meer.
    ("vertalen",   ["-m", "src.data.bouw_vertalen", "--doel", "12000"]),
    # De gaten uit de proef van 07-10 en 08-10 (`scripts/proef_taken.py`). Waarom
    # elk deel er is staat bovenaan src/data/bouw_ronde2.py.
    ("rekenen2",     ["-m", "src.data.bouw_ronde2", "--deel", "rekenen"]),
    ("taal",         ["-m", "src.data.bouw_ronde2", "--deel", "taal"]),
    ("bijna",        ["-m", "src.data.bouw_ronde2", "--deel", "bijna"]),
    ("kennismc",     ["-m", "src.data.bouw_ronde2", "--deel", "kennismc"]),
    ("samenvatten2", ["-m", "src.data.bouw_ronde2", "--deel", "samenvatten"]),
    ("onbestaand",   ["-m", "src.data.bouw_ronde2", "--deel", "onbestaand"]),
    ("opdrachten",   ["-m", "src.data.bouw_ronde2", "--deel", "opdrachten"]),
    ("meerbeurt",    ["-m", "src.data.bouw_ronde2", "--deel", "meerbeurt"]),
]
ALLES = INSTR / "alles.jsonl.gz"

# Boven deze grens is de onthoudingsdata slechter dan geen onthoudingsdata: het
# model leert dan zwijgen op vragen die wél beantwoordbaar zijn, en dat is de
# duurste fout op SQuAD-nl.
DREMPEL = 0.02

# Hoogste aandeel weet-niet-antwoorden dat een bron mag hebben. Boven deze
# grens leert het model dat zwijgen de veilige keuze is, en dat is precies wat
# er op SQuAD-nl gebeurde: 76,0% onthouding op een set waarin élke vraag een
# antwoord heeft. De grens geldt per bron én over het geheel, want een set die
# gemiddeld goed zit kan één bron hebben die alleen maar zwijgt.
WEIGERGRENS = 0.33
# Onder dit aantal voorbeelden zegt een percentage te weinig om een ronde op te
# stoppen.
WEIGER_MINIMUM = 1_000


def kop(tekst: str) -> None:
    print(f"\n{'=' * 70}\n{tekst}\n{'=' * 70}", flush=True)


def draai(cmd: list[str], wat: str) -> None:
    """Draait een stap en zet zijn uitvoer in dezelfde stroom als die van ons.

    `stdout=sys.stdout` lijkt overbodig, want een kindproces erft de handles
    van zijn ouder. Dat gaat op Windows alleen niet op zodra dit script zelf
    losgekoppeld draait (DETACHED_PROCESS, zoals bij een start op de
    achtergrond): het kind krijgt dan een gloednieuwe console toegewezen en
    schrijft daarin, terwijl `ronde.log` bij de kop van de stap blijft steken.
    Op 18-08-2026 leverde dat een leeg ogende logregel op met daarnaast een
    consolevenster dat uit het niets verscheen, en geen van beide vertelde of
    de training vorderde.

    CREATE_NO_WINDOW erbij, want met de uitvoer in het logbestand heeft dat
    venster geen inhoud meer en is het alleen verwarrend.
    """
    kop(f"{wat}\n{' '.join(cmd)}")
    t0 = time.time()
    vlaggen = 0x08000000 if sys.platform.startswith("win") else 0   # CREATE_NO_WINDOW
    sys.stdout.flush()
    r = subprocess.run(cmd, cwd=ROOT, stdout=sys.stdout, stderr=subprocess.STDOUT,
                       creationflags=vlaggen)
    if r.returncode != 0:
        raise SystemExit(f"\n!! {wat} eindigde met code {r.returncode}. Gestopt.")
    print(f"\n  {wat}: klaar in {(time.time()-t0)/60:.1f} min", flush=True)


def wacht_op_corpus() -> None:
    """Wacht tot de corpusbouw klaar is.

    Doorslaggevend is of `bouw_corpus.py` nog draait; de deelstatussen zijn
    alleen voortgangsweergave. Dat is met opzet omgedraaid ten opzichte van de
    eerste versie, die op `all(klaar)` over `deel-*.json` wachtte. Die
    bestanden ruimt `bouw_corpus.py` aan het eind zelf op, dus precies op het
    moment dat de bouw slaagde werd de lijst leeg, gaf `all()` over niets False
    en bleef dit script eeuwig wachten met "schoonmaken: 0 documenten" op het
    scherm. Gemeten 18-08-2026: 24 shards klaar, bouwproces weg, en toch geen
    stap verder.

    Shards zijn ook alleen misleidend: die verschijnen tijdens pass 2 en niet
    aan het eind, dus "er staat een shard" is te vroeg.
    """
    kop("Wachten op de corpusbouw")
    weg = 0                      # opeenvolgende peilingen zonder bouwproces
    while True:
        statussen = list(DEEL_DIR.glob("deel-*.json"))
        klaar, n_uit = [], 0
        for f in statussen:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                klaar.append(False)
                continue
            klaar.append(d.get("klaar", False))
            n_uit += d.get("uit", 0)
        shards = list(SCHOON.glob("*.jsonl.gz"))

        # Twee peilingen, want `_draait` geeft bij een fout in de CIM-query ook
        # False terug ("bij twijfel doorgaan") en dat mag geen eenmalige hik
        # zijn die de bouw halverwege klaar verklaart.
        weg = weg + 1 if not _draait("bouw_corpus.py") else 0
        if shards and weg >= 2:
            print(f"\n  corpus klaar: {len(shards)} shards in data/schoon", flush=True)
            return

        if not statussen:
            fase = "shards schrijven" if shards else "opstarten"
            tel = f"{len(shards)} shards"
        else:
            fase = "shards schrijven" if all(klaar) else "schoonmaken"
            tel = f"{n_uit:,} documenten, {len(shards)} shards"
        print(f"\r  {fase}: {tel}          ", end="", flush=True)
        time.sleep(30)


def _draait(fragment: str) -> bool:
    """Draait er nog een proces met dit fragment in de opdrachtregel?"""
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" "
             "| Select-Object -ExpandProperty CommandLine"],
            capture_output=True, text=True, timeout=60)
        return fragment in (r.stdout or "")
    except (subprocess.SubprocessError, OSError):
        return False          # bij twijfel doorgaan, de volgende stap faalt luid


def controleer_onthouding() -> float:
    """Aandeel onthoudingsvoorbeelden waarvan het antwoord tóch in de tekst staat.

    Het getal komt uit `bouw_instructie`, dat het tijdens het genereren op de
    échte context meet en wegschrijft. Hier stond de meting zelf, en die kon
    niet kloppen: het geschreven bestand heeft de context niet meer, dus
    `_BREED` werd op de hele prompt losgelaten. Daar staat ook de vráág in, en
    die noemt zijn eigen soort ("Welke instantie...", "Om hoeveel euro gaat het?").
    Gemeten 19-08: deze poort gaf 22,1% bij instantie en 2,8% bij bedrag,
    terwijl de controle op de echte context er nul vond. De poort mat de
    vraagvorm.

    Alleen de onbeantwoordbare helft telt mee. Elke onthouding wordt samen met
    zijn antwoordbare tweeling gemaakt, en die tweeling heeft het antwoord per
    definitie in de context staan; zonder dat onderscheid meet de poort de
    pariteit in plaats van de fout.
    """
    from src.data.bouw_instructie import CONTROLE

    deel_pad = INSTR / "instructie.jsonl.gz"
    if not CONTROLE.exists():
        raise SystemExit(
            f"\n!! {CONTROLE.name} ontbreekt. Die wordt door bouw_instructie\n"
            "   geschreven; zonder dat getal is er geen controle op de\n"
            "   onthoudingsvoorbeelden en gaat deze ronde niet door.")
    if CONTROLE.stat().st_mtime < deel_pad.stat().st_mtime - 60:
        raise SystemExit(
            f"\n!! {CONTROLE.name} is ouder dan {deel_pad.name} en gaat dus over\n"
            "   een andere set. Bouw instructie opnieuw.")

    rapport = json.loads(CONTROLE.read_text(encoding="utf-8"))
    per_soort = rapport.get("per_soort", {})
    totaal = sum(d["onthoudingen"] for d in per_soort.values())
    slecht = sum(d["fout"] for d in per_soort.values())

    kop("Controle: onthoudingsvoorbeelden waarvan het antwoord er tóch staat")
    print(f"  gemeten tijdens het genereren, op de context zelf "
          f"({rapport.get('gemaakt', '?')})\n")
    print(f"{'soort':<12}{'fout':>9}{'totaal':>9}{'':>7}")
    for s, d in sorted(per_soort.items(), key=lambda x: -x[1]["onthoudingen"]):
        n = max(d["onthoudingen"], 1)
        print(f"{s:<12}{d['fout']:>9,}{d['onthoudingen']:>9,}{100*d['fout']/n:>6.1f}%")
    deel = slecht / max(totaal, 1)
    print(f"{'TOTAAL':<12}{slecht:>9,}{totaal:>9,}{100*deel:>6.1f}%")
    if rapport.get("inconsistent"):
        print(f"\n  {rapport['inconsistent']:,} voorbeelden inconsistent "
              "(antwoord niet in zijn eigen context, of geen weet-niet-antwoord)")
    print(f"\n  drempel: {100*DREMPEL:.0f}%   was op 17-08: 66,7%")
    return deel


def verouderd() -> None:
    """Stopt de ronde als een deelbestand ouder is dan de code die het maakt.

    De vangnetversie van de lijst hierboven. Bouwt iemand handmatig één deel,
    of faalt een generator zonder dat de exitcode dat zegt, dan blijft er een
    oud bestand liggen en gaat dat gewoon mee de finetuning in.

    Dit waarschuwde eerst alleen. Dat is niet genoeg gebleken: de waarschuwing
    staat halverwege een log van drie uur en niemand leest die terug, dus het
    verouderde deel ging gewoon mee. Een ronde die stopt kost een commando
    opnieuw; een ronde die doorgaat kost de GPU-tijd én de conclusie.
    """
    laat = []
    for naam, argv in DELEN:
        deel = INSTR / f"{naam}.jsonl.gz"
        module = ROOT / (argv[1].replace(".", "/") + ".py")
        if not deel.exists():
            laat.append(f"{naam}: ontbreekt")
        elif module.exists() and deel.stat().st_mtime < module.stat().st_mtime:
            laat.append(f"{naam}: bestand is ouder dan {module.name}")
    if laat:
        raise SystemExit(
            "\n!! VEROUDERDE DELEN\n"
            + "".join(f"   {regel}\n" for regel in laat)
            + "   Dit stopt de ronde. Bouw ze opnieuw met --alleen, of laat de\n"
              "   hele lijst draaien.")
    print("\n  alle delen zijn nieuwer dan hun generator.")


def samenvoegen() -> None:
    """Voegt de instructiesets samen en houdt besmette voorbeelden tegen.

    Waarom de decontaminatie hier nog een keer langskomt terwijl `bouw_corpus`
    hem al draait: niet elk instructievoorbeeld komt uit het corpus. Sommen en
    meerkeuze worden gegenereerd, meerkeuze put uit Wiktionary, en kennis is
    met de hand geschreven. Die drie hebben de poort van `bouw_corpus` dus nooit
    gezien.

    En erger, gemeten op 18-08-2026: `grammatica.jsonl.gz` was gebouwd op de
    shards van vóór de hercontrole van 17-08, dus op een corpus waar nog 7.823
    besmette documenten in zaten. Het was op herkomst redeneren ("het komt uit
    het corpus, dus het is schoon") terwijl die herkomst inmiddels niet meer
    klopte. Een poort die alles controleert wat er daadwerkelijk in gaat kan dat
    niet overkomen.

    Kost ongeveer 1,9 MB tekst per seconde, dus een paar minuten over de hele
    set. Dat is de goedkoopste verzekering in deze pijplijn: een score op een
    model dat een testvraag heeft gezien is geen score.
    """
    kop("Instructiesets samenvoegen en op benchmarktekst controleren")
    try:
        from src.data.decontaminate import Decontaminator
        decon = Decontaminator.uit_schijf()
        print(f"  index: {decon.index.size:,} 13-grammen uit "
              f"{len(decon.manifest.get('bronnen', []))} benchmarks\n")
    except (FileNotFoundError, OSError, ValueError) as e:
        decon = None
        print(f"\n  !! GEEN CONTAMINATIE-INDEX ({type(e).__name__}), er wordt NIET\n"
              "     gefilterd. Een score uit deze run is geen score.\n")

    print(f"  {'deel':<12}{'gehouden':>10}{'besmet':>9}")
    n_tot = weg_tot = 0
    with gzip.open(ALLES, "wt", encoding="utf-8") as uit:
        for naam, _ in DELEN:
            bron = INSTR / f"{naam}.jsonl.gz"
            if not bron.exists():
                print(f"  {naam:<12}{'ontbreekt':>10}")
                continue
            n = weg = 0
            with gzip.open(bron, "rt", encoding="utf-8") as f:
                for regel in f:
                    v = json.loads(regel)
                    if decon is not None:
                        tekst = f"{v.get('prompt', '')} {v.get('antwoord', '')}"
                        if not decon.schoon(tekst):
                            weg += 1
                            continue
                    # De collectie hoort bij elk voorbeeld en niet bij het
                    # bestand, want `alles.jsonl.gz` mengt ze door elkaar en
                    # daarna is er geen bestandsnaam meer om op terug te vallen.
                    # Een generator die het zelf weet (squadnl zet `bench`) gaat
                    # voor; de rest volgt uit de bron.
                    if not v.get("collectie"):
                        v["collectie"] = collectie_van(v.get("bron", ""),
                                                       standaard="nederlands")
                    uit.write(json.dumps(v, ensure_ascii=False) + "\n")
                    n += 1
            n_tot += n
            weg_tot += weg
            print(f"  {naam:<12}{n:>10,}{weg:>9,}")
    print(f"  {'totaal':<12}{n_tot:>10,}{weg_tot:>9,}   in {ALLES.name}")
    if weg_tot:
        deel = 100 * weg_tot / (n_tot + weg_tot)
        print(f"\n  {weg_tot:,} voorbeelden ({deel:.3f}%) deelden een 13-gram met een\n"
              "  EuroEval-testitem en zijn niet meegeschreven.")


def _kortebron(bron: str) -> str:
    """`kamervragen:kv-12345` en `handgeschreven:handmatig` worden hun bron.

    De generatoren hangen er een document- of herkomst-id achter zodat een
    voorbeeld in de gepubliceerde dataset terug te vinden is. Voor het tellen
    per bron is alleen het deel ervoor interessant.
    """
    return bron.split(":", 1)[0] or "?"


# De taken waar een keuze tussen antwoorden en zwijgen bestaat. Sommen,
# meerkeuze en grammatica horen er niet bij: die hebben geen context waar het
# antwoord wel of niet in staat, en ze zouden de noemer alleen maar opblazen.
LEESTAKEN = {"extractief", "onthouding", "openvraag", "geenkennis", "meerdelig",
             "wikifeit", "kennis", "onbegrepen"}


def controleer_weigeraandeel() -> float:
    """Aandeel weet-niet-antwoorden per bron, per taak en over de leesvragen.

    Waarom dit een poort is en geen tabel. Op 19-08 stond elke losse taak
    binnen zijn eigen grens (`qa_en_onthouding` op 33%) en was het geheel toch
    scheef, want `bouw_vragen` legde er 30.000 `geenkennis` en 15.000 harde
    onthoudingen bovenop uit diezelfde kamervragen. Het gevolg was op SQuAD-nl
    te zien: 985 van de 1.296 antwoorden waren "dat staat er niet in", op een
    set waarin élke vraag een antwoord heeft. Geen enkele meting op de eigen
    val-split zag dat, want die komt uit dezelfde generator.

    Meten per bron en niet alleen per taak, omdat het model geen taken ziet.
    Het ziet een vraag met een stuk tekst erbij, en het leert de verhouding die
    over al die voorbeelden heen geldt.
    """
    from src.prompt import is_onthouding

    per_bron: collections.Counter = collections.Counter()
    weg_bron: collections.Counter = collections.Counter()
    per_taak: collections.Counter = collections.Counter()
    weg_taak: collections.Counter = collections.Counter()
    with gzip.open(ALLES, "rt", encoding="utf-8") as f:
        for regel in f:
            v = json.loads(regel)
            bron = _kortebron(v.get("bron", "?"))
            taak = v.get("taak", "?")
            per_bron[bron] += 1
            per_taak[taak] += 1
            if is_onthouding(v.get("antwoord", "")):
                weg_bron[bron] += 1
                weg_taak[taak] += 1

    kop(f"Controle: aandeel weet-niet-antwoorden (grens {100*WEIGERGRENS:.0f}%)")
    te_hoog = []
    for titel, tel, weg in (("bron", per_bron, weg_bron), ("taak", per_taak, weg_taak)):
        print(f"\n  {titel:<20}{'weet niet':>11}{'totaal':>10}")
        for naam, n in tel.most_common():
            deel = weg[naam] / n
            boven = (titel == "bron" and deel > WEIGERGRENS and n >= WEIGER_MINIMUM)
            if boven:
                te_hoog.append((naam, deel, n))
            print(f"  {naam:<20}{weg[naam]:>11,}{n:>10,}{100*deel:>7.1f}%"
                  f"{'   <-- te hoog' if boven else ''}")

    n_tot, weg_tot = sum(per_bron.values()), sum(weg_bron.values())
    n_lees = sum(per_taak[t] for t in LEESTAKEN)
    weg_lees = sum(weg_taak[t] for t in LEESTAKEN)
    deel_lees = weg_lees / max(n_lees, 1)
    print(f"\n  {'HELE SET':<20}{weg_tot:>11,}{n_tot:>10,}"
          f"{100*weg_tot/max(n_tot,1):>7.1f}%")
    print(f"  {'LEESVRAGEN':<20}{weg_lees:>11,}{n_lees:>10,}{100*deel_lees:>7.1f}%")

    if te_hoog or deel_lees > WEIGERGRENS:
        regels = "".join(f"   {naam}: {100*d:.1f}% van {n:,}\n" for naam, d, n in te_hoog)
        raise SystemExit(
            f"\n!! Te veel weet-niet-antwoorden.\n{regels}"
            f"   Grens is {100*WEIGERGRENS:.0f}%. Verlaag --geenkennis of --onthouding\n"
            f"   in ronde.DELEN, of zet er meer antwoordende voorbeelden tegenover.")
    print("\n  onder de grens, door.")
    return deel_lees


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--met-corpus", action="store_true",
                   help="bouw het corpus zelf in plaats van op een lopende bouw te wachten")
    p.add_argument("--tot", default="finetune",
                   choices=["corpus", "instructie", "controle", "samenvoegen", "finetune"])
    # Het checkpoint mét de twee denktokens erin. `beste.pt` heeft 32.000
    # rijen en de tokenizer sinds 18-08 32.002, dus daarmee weigert
    # finetune.py te starten (en dat is de bedoeling: stil doortrainen op een
    # token dat het model niet kan voorspellen is erger).
    p.add_argument("--checkpoint",
                   default="runs/boterham-lite-v2/beste-denktokens.pt")
    p.add_argument("--naam", default="sft-v2-alles")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--alleen", default=None,
                   help="alleen deze delen (kommagescheiden) opnieuw bouwen")
    a = p.parse_args()
    # Een ronde duurt uren en de moderne stand-by van Windows zet hem stil
    # zonder iets te melden: op 16-09 deed het tokeniseren in elf nachtelijke
    # uren minder werk dan in de twintig minuten ervoor. Dit proces leeft zolang
    # de ronde loopt, dus de melding dekt ook de stappen die het start.
    if not blijf_wakker("boterham-ronde"):
        print("  let op: slaapstand niet tegengehouden")
    stappen = ["corpus", "instructie", "controle", "samenvoegen", "finetune"]
    tot = stappen.index(a.tot)
    t0 = time.time()

    if a.met_corpus:
        draai([sys.executable, "scripts/bouw_corpus.py"], "Corpus bouwen")
    else:
        wacht_op_corpus()
    if tot == 0:
        return

    for naam, argv in DELEN:
        if a.alleen and naam not in a.alleen.split(","):
            print(f"\n  ({naam} overgeslagen)")
            continue
        draai([sys.executable, *argv], f"Bouwen: {naam}")
    verouderd()
    if tot == 1:
        return

    deel = controleer_onthouding()
    if deel > DREMPEL:
        raise SystemExit(
            f"\n!! {100*deel:.1f}% van de onthoudingsvoorbeelden is fout, boven de "
            f"drempel van {100*DREMPEL:.0f}%.\n"
            f"   De fix in _BREED heeft niet gewerkt. Niet finetunen hierop.")
    print("  onder de drempel, door.")
    if tot == 2:
        return

    samenvoegen()
    controleer_weigeraandeel()
    if tot == 3:
        return

    # -u, want anders houdt Python de uitvoer van het kindproces in een buffer
    # van 8 kB vast zolang stdout naar een bestand gaat. Een trainer die elke
    # honderd stappen een regel schrijft is dan een half uur onzichtbaar, en
    # onzichtbaar is in dit project inmiddels drie keer verward met vastgelopen.
    draai([sys.executable, "-u", "finetune.py",
           "--checkpoint", a.checkpoint, "--naam", a.naam,
           "--data", str(ALLES), "--epochs", str(a.epochs)], "Finetunen")

    kop(f"Ronde klaar in {(time.time()-t0)/3600:.1f} uur")
    print(f"  Meten:  python -m src.evaluation.meet_taken runs/{a.naam}/beste.pt")
    print(f"  Export: python -m src.evaluation.export_hf runs/{a.naam}/beste.pt")


if __name__ == "__main__":
    main()
