"""Het promptformaat van Boterham, op een plek.

Dit stond eerst twee keer los: in src/data/bouw_instructie.py (waar de
trainingsdata mee gemaakt wordt) en in src/evaluation/evalueer.py (waar het
model mee bevraagd wordt). Die twee waren niet gelijk, en dat is niet
cosmetisch. Een model dat op precies één sjabloon is gefinetuned ziet bij een
afwijkende prompt iets wat het nog nooit heeft gezien, en valt terug op zijn
pretraining-gedrag: doorschrijven, of zwijgen.

Alles wat een prompt of een onthoudingsantwoord bouwt hoort hier langs te komen.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Eigen vormen bijschrijven zonder deze file aan te raken
# --------------------------------------------------------------------------
#
# De lijsten hieronder zijn met de hand geschreven, en dat is precies waarom ze
# uit te breiden moeten zijn zonder dat je Python hoeft open te slaan. Een
# formulering die natuurlijk aanvoelt ("Hallo, kort vraagje") is meer waard dan
# een bedachte variant, want alleen wie de taal spreekt weet hoe een gebruiker
# het echt zou typen.
#
# Zet ze in `data/vormen/<naam>.txt`, één per regel. Regels die met `#`
# beginnen zijn commentaar en lege regels tellen niet mee. Wil je dat een vorm
# vaker voorkomt, zet hem dan vaker in het bestand: de generator trekt
# uniform uit de lijst, dus herhaling is het gewicht.
#
#   aanhef.txt                  "Hallo, " · "Even een vraag: "
#   qa-opdracht.txt             de kernopdracht bij een leesvraag
#   qa-clausule.txt             wat te doen als het antwoord er niet in staat
#   qa-slot.txt                 "Antwoord kort."
#   tekstlabel.txt              "Tekst" · "Fragment" · lege regel = geen label
#   vraaglabel.txt              "Vraag" · "Mijn vraag"
#   samenvat-opdracht.txt       de opdracht bij een samenvatting
#   som-opdracht-uitgewerkt.txt vraagt om de berekening
#   som-opdracht-kort.txt       vraagt alleen om het antwoord
#
# Eén ding kan hier bewust níet: een clausule toevoegen die een letterlijke
# formulering eist ("antwoord dan precies: Ik weet dit niet."). Die staan in
# `_CLAUSULE` in deze file, want het tweede veld bepaalt of het
# onthoudingsantwoord exact moet zijn. Zet je zo'n zin in het tekstbestand, dan
# telt hij als vrije clausule en mag het antwoord variëren, en dan train je het
# model om een expliciete instructie te negeren. Dat is de duurste fout die
# deze file kan maken, dus die knop zit er niet op.

_VORMEN_DIR = Path(__file__).resolve().parents[1] / "data" / "vormen"


def _vormen(naam: str) -> list[str]:
    """De regels uit data/vormen/<naam>.txt.

    Luidruchtig als het bestand ontbreekt of leeg is. Dit zijn geen
    uitbreidingen meer maar de bron zelf, dus stil doorgaan met een lege lijst
    zou betekenen dat de generator zonder vraagvormen draait en dat pas
    zichtbaar wordt in de uitvoer.
    """
    pad = _VORMEN_DIR / f"{naam}.txt"
    if not pad.exists():
        raise SystemExit(
            f"{pad} ontbreekt. De vraagvormen staan sinds 18-08-2026 in "
            f"data/vormen/ en niet meer in src/prompt.py.")
    uit: list[str] = []
    for regel in pad.read_text(encoding="utf-8").splitlines():
        s = regel.strip()
        if not s or s.startswith("#"):
            continue
        uit.append("" if s == "(geen)" else s.replace("\\n", "\n"))
    if not uit:
        raise SystemExit(f"{pad} bevat geen enkele vorm.")
    if naam == "aanhef":
        # De aanhef wordt direct tegen de opdracht aan geplakt, dus er hoort een
        # spatie achter. Die hier zetten en niet in het tekstbestand: elke
        # editor die "trailing whitespace" opruimt zou hem anders weghalen, en
        # dan staat er "Hallo,Beantwoord de vraag" in de trainingsdata zonder
        # dat iemand het merkt.
        uit = [r + " " if r and not r.endswith(" ") else r for r in uit]
    return uit


def _vormen_met_vlag(naam: str) -> list[tuple[str, bool]]:
    """Zoals `_vormen`, maar met de `!`-markering als tweede veld.

    Bij de onthoudingsclausules betekent die vlag dat het antwoord letterlijk
    `WEET_NIET` moet zijn. Dat is de duurste vergissing die in deze bestanden te
    maken is: een clausule die "antwoord dan precies: Ik weet dit niet." zegt
    terwijl het antwoord mag variëren, traint het model om een expliciete
    instructie te negeren, en dat gaat door naar élke latere instructie.

    Daarom wordt het hier gecontroleerd in plaats van gedocumenteerd. Staat de
    canonieke zin in een regel zonder `!`, dan is dat een fout en geen
    voorkeur.
    """
    uit: list[tuple[str, bool]] = []
    for s in _vormen(naam):
        vlag = s.startswith("!")
        zin = s[1:] if vlag else s
        if naam.startswith("qa-") and not vlag and WEET_NIET in zin:
            raise SystemExit(
                f"data/vormen/{naam}.txt: de regel {zin[:60]!r} schrijft "
                f"letterlijk {WEET_NIET!r} voor maar mist de '!' aan het begin. "
                f"Zonder die markering mag het antwoord variëren, en dan leert "
                f"het model die instructie te negeren.")
        uit.append((zin, vlag))
    return uit

# Uit src/build_tokenizer.py. Deze tokens zitten al in het vocabulaire van
# 32.000; ze komen in het pretraining-corpus niet voor, dus hun embedding wordt
# tijdens de finetuning van de grond af geleerd.
SYSTEEM = "<|systeem|>"
GEBRUIKER = "<|gebruiker|>"
ASSISTENT = "<|boterham|>"
EINDE = "<|einde|>"

# Waar het model denkt. Alles tussen deze twee is redenering en geen antwoord.
#
# Waarom dit er is (besluit van 17-08-2026). De sommen zetten hun
# uitwerking gewoon in het antwoord:
#
#     Eerst: Stelling van Pythagoras: a² + b² = c².
#     Vervolgens: 80² + 150² = 6400 + 22500 = 28900
#     Antwoord: 170 mm
#
# Dat leert het model twee dingen tegelijk aan die niet samengaan. Vraagt de
# gebruiker om alleen het antwoord, dan mag die uitwerking er niet staan, en
# dus traint de generator in dat geval op een antwoord zónder redenering. Het
# model leert dan dat "170 mm" een geldig antwoord is op een som die het niet
# heeft uitgerekend, en dat is precies de vorm van hallucinatie die dit project
# wil uitroeien.
#
# Met een aparte plek voor de redenering hoeft die keuze niet meer gemaakt te
# worden: er wordt altijd geredeneerd, en de opdracht bepaalt alleen wat er
# ná </|einde_denken|> komt. Dat is ook de reden dat de redenering niet
# weggelaten wordt bij "geef alleen het antwoord": het gaat om wat de gebruiker
# ziet, niet om wat het model doet.
DENKEN = "<|denken|>"
EINDE_DENKEN = "<|einde_denken|>"


# --------------------------------------------------------------------------
# Wanneer het denkblok wég moet
# --------------------------------------------------------------------------
#
# Gemeten op 18-08-2026: ScaLA-nl gaf 0,20 MCC omdat het model in 1.320 van de
# 1.320 gevallen aan een denkblok begon. EuroEval geeft die taak tien tokens,
# en `<|denken|>` plus de eerste woorden van de redenering zijn er al meer. Het
# antwoord kwam er dus nooit uit. MMLU-nl heeft hetzelfde probleem, want daar
# wordt op de logprob van de losse letters gescoord.
#
# De regel is niet "bij deze taken denk je niet" maar "de opdracht bepaalt het".
# Staat er dat het antwoord kaal moet zijn, dan is het kaal; staat dat er niet,
# dan mag de redenering erbij. Dat is af te lezen uit de tekst, het geldt voor
# elke taak met een kort antwoord, en het is dezelfde afspraak die een mens zou
# maken. Het alternatief (denken helemaal weglaten bij classificatie) leert het
# model een oordeel vellen zonder er iets bij te denken, en dat is de gewoonte
# die dit project juist uit het model probeert te houden.
#
# Deze functie hoort hier en niet in een generator, omdat `bouw_grammatica` en
# `bouw_meerkeuze` hem allebei gebruiken en de twee anders uit elkaar lopen. De
# meting in `src/evaluation/` leest hem straks ook, en dan moeten de data, de
# training en de meting het over dezelfde regel hebben.
# "enkel" en "kort antwoord" stonden hier en zijn er weer uit. Het eerste is in
# het Nederlands vaker een lichaamsdeel of een telwoord dan een beperking, en
# het tweede staat net zo goed in een vraag over de inhoud. Een marker die op
# gewone tekst afgaat is erger dan een marker die er een mist: hij haalt het
# denkblok weg bij een opdracht die er wél om vraagt.
_KAAL_MARKERS = ("en verder niets", "en niets anders", "niets anders",
                 "alleen", "uitsluitend", "geen toelichting",
                 "met één woord", "met een woord", "zonder uitleg")


def eist_kaal_antwoord(opdracht: str) -> bool:
    """Vraagt deze opdracht om een antwoord zonder omhaal?

    Geef hier het *sjabloon* mee en niet de ingevulde prompt. Anders telt een
    zin als "Ik heb de minister alleen verzocht om ..." mee als instructie,
    want daar staat "alleen" in. Op 19-08-2026 gemeten op 3.000 voorbeelden:
    dat verschil raakt 1,0% van de gevallen, en het zijn precies de gevallen
    waarin het model een tegenstrijdig voorbeeld zou zien.
    """
    laag = opdracht.lower()
    return any(w in laag for w in _KAAL_MARKERS)


# --------------------------------------------------------------------------
# Onthouding
# --------------------------------------------------------------------------

# De canonieke formulering. Deze en geen andere wordt gebruikt zodra de
# instructie letterlijk zegt "antwoord dan precies: ...".
WEET_NIET = "Ik weet dit niet."

# Andere formuleringen, voor instructies die alleen vrágen om te melden dat het
# antwoord ontbreekt. Ze zeggen allemaal hetzelfde: het staat niet in de tekst.
#
# Waarom de canonieke vorm niet zomaar overal vervangen mag worden: als de
# instructie zegt "antwoord dan precies: Ik weet dit niet." en de trainingsdata
# antwoordt met iets anders, dan train je het model om een expliciete
# instructie te negeren. Dat is een duurdere fout dan eentonigheid, want het
# gaat door naar élke instructie die je later geeft.
WEET_NIET_VARIANTEN = _vormen("onthouding")

# Waaraan we herkennen dát het model zich onthoudt, bij het meten. Ruimer dan
# de lijst hierboven, want ook een model dat het net anders zegt onthoudt zich.
_ONTHOUDING_MARKERS = (
    "ik weet dit niet", "ik weet het niet", "weet ik niet", "dat weet ik niet",
    "staat niet in de tekst", "staat er niet in", "niet in deze tekst",
    "zegt daar niets over", "geen antwoord op", "vermeldt de tekst niet",
    "hierover staat niets", "niet uit deze tekst", "niet vermeld",
    "geen informatie", "niet op getraind", "niet in mijn trainingsdata",
    # Toegevoegd 18-08-2026: sft-v2-alles antwoordde "Dat kan ik uit deze tekst
    # niet opmaken." en dat werd hier niet als onthouding herkend. Een vorm die
    # we niet herkennen telt bij het meten als een fout antwoord in plaats van
    # als zwijgen, en dat verschuift precies het getal waar dit project op
    # stuurt.
    #
    # Twee kandidaten zijn er bewust niet bij gekomen: "blijkt niet uit" en
    # "valt niet op te maken" staan in gewone rechtspraaktaal ("daaruit valt
    # niet op te maken dat de werkgever..."). Die zouden een keurige
    # samenvatting van een uitspraak als onthouding tellen, en dan meet
    # meet_taken.py het omgekeerde van wat het denkt te meten. De vormen die
    # hier wel bij staan zijn eerste persoon over de eigen kennis, en die komen
    # in brontekst niet voor.
    "niet opmaken", "niet afleiden",
)


# Hoe het model zegt dat het iets niet weet als er géén tekst bij zit. Staat
# los van de lijst hierboven omdat die allemaal naar "de tekst" verwijzen, en
# dat is onzin bij een kale vraag. Zie data/vormen/geen-kennis.txt.
GEEN_KENNIS_VARIANTEN = _vormen("geen-kennis")

# Elke formulering die we zélf genereren, letterlijk. Dit is de reparatie van
# een meetfout die op 18-08-2026 boven water kwam: `is_onthouding` werkte
# alleen op een lijstje trefwoorden, en 14 van de 26 zinnen uit
# `data/vormen/onthouding.txt` stonden daar niet in. "Daar kom ik met deze
# tekst niet achter." werd dus niet als zwijgen herkend.
#
# Dat is geen cosmetisch probleem. `meet_taken.py` bepaalt met deze functie
# welke helft van een onthoudingspaar een voorbeeld is (`is_onthouding(goud)`),
# en telt er daarna "terecht gezwegen" en "onterecht gezwegen" mee. Met 54% van
# de gouden antwoorden in de verkeerde bak meten die twee getallen iets anders
# dan hun naam zegt. Elke onthoudingsscore van vóór deze datum is daarmee
# onbetrouwbaar, in beide richtingen.
#
# De les die algemener is dan deze bug: een detector die náást de generator
# staat loopt er vroeg of laat uit. Nu leest hij dezelfde bestanden, dus een
# nieuwe zin in `data/vormen/` is meteen bekend. `scripts/test_vormen.py`
# bewaakt dat.
_BEKENDE_ONTHOUDINGEN = frozenset(
    v.strip().lower().rstrip(".!") for v in
    ([WEET_NIET] + list(WEET_NIET_VARIANTEN) + list(GEEN_KENNIS_VARIANTEN))
    if v.strip())


def _kaal(tekst: str) -> str:
    """Het antwoord zonder de markeringen eromheen, klein geschreven.

    Een antwoord uit de trainingsdata ziet eruit als "Ik weet dit niet.<|einde|>"
    en een antwoord uit het model kan er een denkblok voor hebben staan. Zonder
    dit afpellen mislukt elke letterlijke vergelijking, en dan valt de controle
    stilletjes terug op de trefwoorden. Precies dat gebeurde op 18-08: de
    exacte lijst was toen al gerepareerd maar deed niets, omdat het
    eindetoken er nog aan vast zat. De poort in `ronde.py` telde daardoor
    11.193 van de 19.636 onthoudingen.
    """
    tekst = tekst.split(EINDE)[0]
    if EINDE_DENKEN in tekst:
        tekst = tekst.split(EINDE_DENKEN, 1)[1]
    return tekst.strip().lower()


def is_onthouding(tekst: str) -> bool:
    """True als dit antwoord een vorm van 'dat weet ik niet' is.

    Eerst letterlijk tegen alles wat wij zelf genereren, dan pas op
    trefwoorden. Die volgorde is het hele punt: de exacte lijst kan niet
    verouderen, want hij komt uit dezelfde bestanden als de generator.
    """
    t = _kaal(tekst)
    if t.rstrip(".!") in _BEKENDE_ONTHOUDINGEN:
        return True
    return any(m in t for m in _ONTHOUDING_MARKERS)


# --------------------------------------------------------------------------
# Instructies
# --------------------------------------------------------------------------

# Meerdere formuleringen van dezelfde opdracht, en dat is geen franje. Met één
# vaste zin leert het model die zin herkennen in plaats van de opdracht
# begrijpen, en dan valt het om zodra iemand het net anders vraagt. Gemeten op
# 2026-08-17 op boterham-lite-sft: correct antwoord op de sjabloonvraag, "Ik
# weet dit niet." op dezelfde vraag in andere woorden. EuroEval gebruikt zijn
# eigen formulering, dus deze variatie is het verschil tussen een score en een
# nul.
#
# Per variant staat erbij of de instructie een letterlijke formulering eist.
# Zo ja, dan is het onthoudingsantwoord exact WEET_NIET; zo nee, dan mag er uit
# WEET_NIET_VARIANTEN getrokken worden.
# Ook de labels wisselen, en een deel van de varianten heeft er helemaal geen.
# Zelfde reden als hierboven: staat er in elk voorbeeld "Tekst:", dan gaat het
# model op dat woord letten in plaats van op de opdracht, en werkt het alleen
# nog als de gebruiker toevallig onze opmaak nadoet. <|gebruiker|> scheidt de
# beurt al, dus labels zijn hulpmiddel en geen vereiste.
QA_VARIANTEN = _vormen_met_vlag("qa-sjabloon")

# De canonieke variant. evalueer.py en generate.py gebruiken deze, zodat een
# meting altijd op dezelfde formulering gebeurt.
QA_SJABLOON = QA_VARIANTEN[0][0]

# --------------------------------------------------------------------------
# Instructies, maar dan samengesteld
# --------------------------------------------------------------------------
#
# De lijsten hierboven zijn met de hand geschreven en dat is hun grens: tien
# vormen zijn tien vormen. Op 17-08 bleek al dat dertien vraagvormen te weinig
# waren, en dat is opgelost door ze samen te stellen uit kern, staart en
# aanhef; `bouw_instructie.PATRONEN` heeft er daardoor 978 in plaats van 13.
# Voor de instructie eromheen gold dat probleem nog steeds.
#
# Hieronder staat dezelfde ingreep voor de opdrachtzin zelf. Een instructie is
# opgebouwd uit zes onafhankelijke stukken, en elk stuk heeft zijn eigen lijst:
#
#   aanhef  ·  opdracht  ·  label voor de tekst  ·  label voor de vraag  ·
#   clausule over wat te doen als het antwoord ontbreekt  ·  slotinstructie
#
# Plus de volgorde: tekst eerst of vraag eerst. Het aantal combinaties staat
# onderaan in AANTAL_QA_VORMEN en wordt gerapporteerd, zodat het geen loze
# belofte is.
#
# Wat er níet mag verschuiven: zegt de clausule "antwoord dan precies: Ik weet
# dit niet.", dan is dat het enige goede antwoord. Elk stuk draagt daarom zelf
# of het een letterlijke formulering eist, en `qa_variant()` geeft dat door.

_AANHEF = _vormen("aanhef")

# De kernopdracht. Elk van deze zinnen zegt: gebruik alleen wat er staat.
_OPDRACHT = _vormen("qa-opdracht")

# Het label voor het tekstblok. Ook hier hoort een deel zonder label bij: staat
# er in elk voorbeeld "Tekst:", dan gaat het model op dat woord letten in
# plaats van op de opdracht.
_TEKSTLABEL = _vormen("tekstlabel")

_VRAAGLABEL = _vormen("vraaglabel")

# Wat te doen als het antwoord er niet in staat. Het tweede veld zegt of de
# formulering letterlijk voorgeschreven wordt.
_CLAUSULE = _vormen_met_vlag("qa-clausule")

_OPDRACHT_KORT = _vormen("qa-opdracht-kort")

_SLOT = _vormen("qa-slot")

# Slotzinnen die om een kort antwoord vragen. Apart, omdat ze alleen mogen
# boven een doel dat ook echt kort is.
_SLOT_KORT = _vormen("qa-slot-kort")

# Waaronder een antwoord "kort" heet. Eén zin Nederlands is ongeveer honderd
# tekens; hier zit ruimte in voor twee korte zinnen, want "Eén zin is genoeg"
# is een wens en geen maat. Boven deze grens is "antwoord kort" aantoonbaar in
# strijd met het doel dat eronder staat.
KORT_ANTWOORD_TEKENS = 180


AANTAL_QA_VORMEN = (len(_AANHEF) * len(_OPDRACHT) * len(_TEKSTLABEL) *
                    len(_VRAAGLABEL) * len(_CLAUSULE) * len(_SLOT) * 2)


def _blok(label: str, veld: str) -> str:
    return f"{label}: {{{veld}}}" if label else f"{{{veld}}}"


def _aanhef_plus(aanhef: str, opdracht: str) -> str:
    """Aanhef en opdracht aan elkaar, met de hoofdletter op de goede plek.

    "Hoi, " gevolgd door "Lees mee en beantwoord de vraag." gaf "Hoi, Lees mee",
    en dat schrijft niemand. Eindigt de aanhef op een komma of een dubbele punt,
    dan loopt de zin door en hoort de opdracht met een kleine letter te
    beginnen. Eindigt hij op een punt of een vraagteken, dan is het een nieuwe
    zin en blijft de hoofdletter staan.

    Dit stond al zo in bouw_instructie._vormen voor de vraagzinnen zelf; het
    ontbrak alleen om de instructie eromheen.
    """
    if not aanhef:
        return opdracht
    if aanhef.rstrip().endswith((",", ":")) and opdracht[:1].isupper():
        # Niet verlagen als het woord zelf een hoofdletter hoort te hebben.
        eerste = opdracht.split(" ", 1)[0].rstrip(".,:")
        if eerste.isupper() or eerste in ("Nederland", "Opdracht"):
            return f"{aanhef}{opdracht}"
        opdracht = opdracht[0].lower() + opdracht[1:]
    return f"{aanhef}{opdracht}"


# Hoe vaak de canonieke sjabloon (QA_VARIANTEN[0]) in plaats van een
# samengestelde vorm wordt getrokken.
#
# Waarom dit er is, gemeten 18-08-2026: de canonieke vorm kwam in 95 van de
# 80.000 extractieve prompts voor, 0,12%. Dat is toeval, want sinds de
# samengestelde vormen erbij kwamen wordt hij alleen nog per ongeluk
# samengesteld uit dezelfde onderdelen. En het is precies de vorm waarop
# `evalueer.py`, `meet_taken.py` en `generate.py` méten. We meten dus op een
# formulering die het model nauwelijks geoefend heeft, en dat drukt elke score
# zonder dat er iets mis is met het model.
#
# Eén op de tien is een afweging: hoog genoeg om hem te kennen, laag genoeg om
# de variatie niet weg te drukken die er in juli voor zorgde dat het model de
# opdracht ging begrijpen in plaats van de zin te herkennen.
CANONIEKE_KANS = 0.1


def qa_variant(rng, antwoord: str | None = None) -> tuple[str, bool]:
    """Een samengestelde QA-instructie: (sjabloon, eist letterlijke onthouding).

    Het sjabloon bevat `{context}` en `{vraag}` en verder geen accolades.

    Geef `antwoord` mee als het doel bekend is. Dan mag de slotzin ook om een
    kort antwoord vragen, mits het doel dat ook is. Zonder `antwoord` blijft de
    slotzin lengte-neutraal, want een eis die niet gecontroleerd kan worden
    hoort er niet te staan.
    """
    if rng.random() < CANONIEKE_KANS:
        return QA_VARIANTEN[0]

    mag_kort = antwoord is not None and len(antwoord) <= KORT_ANTWOORD_TEKENS
    aanhef = rng.choice(_AANHEF)
    # De lengte-eis kan in de opdracht zitten en in de slotzin. Allebei worden
    # ze onafhankelijk van het doel getrokken, dus allebei moeten ze hem kennen.
    opdracht = rng.choice(_OPDRACHT_KORT if mag_kort and rng.random() < 0.3
                          else _OPDRACHT)
    clausule, letterlijk = rng.choice(_CLAUSULE)
    slot = rng.choice(_SLOT_KORT if mag_kort and rng.random() < 0.5
                      else _SLOT)
    tekstblok = _blok(rng.choice(_TEKSTLABEL), "context")
    vraagblok = _blok(rng.choice(_VRAAGLABEL), "vraag")

    kop = _aanhef_plus(aanhef, opdracht)
    if clausule:
        kop = f"{kop} {clausule}"

    if rng.random() < 0.75:
        romp = f"{tekstblok}\n\n{vraagblok}"
    else:
        romp = f"{vraagblok}\n\n{tekstblok}"

    delen = [kop, romp]
    if slot:
        delen.append(slot)
    return "\n\n".join(delen), letterlijk


# Samenvatten, op dezelfde manier. De opdracht, de lengte-eis en het label
# eromheen zijn onafhankelijk van elkaar.
_SAMENVAT_OPDRACHT = _vormen("samenvat-opdracht")

_SAMENVAT_LENGTE = _vormen("samenvat-lengte")

_SAMENVAT_LABEL = _vormen("samenvat-label")


AANTAL_SAMENVAT_VORMEN = (len(_SAMENVAT_OPDRACHT) * len(_SAMENVAT_LENGTE) *
                          len(_SAMENVAT_LABEL) * len(_AANHEF))


def samenvat_variant(rng) -> str:
    """Een samengestelde samenvattingsinstructie met `{tekst}` erin."""
    kop = _aanhef_plus(rng.choice(_AANHEF), rng.choice(_SAMENVAT_OPDRACHT))
    lengte = rng.choice(_SAMENVAT_LENGTE)
    if lengte:
        kop = f"{kop} {lengte}"
    # Een op de vijf keer plakt de tekst direct achter de opdracht, na een
    # dubbele punt. Zo typt een mens het namelijk: "Kan je dit samenvatten:
    # <tekst>". Gemeten op 18-08 kreeg precies die vorm een grammaticacorrectie
    # terug in plaats van een samenvatting, terwijl de opdrachtzin er wél in
    # zat. Het verschil was alleen de witregel, en dat is een verschil dat een
    # gebruiker nooit zal maken en een model dus niet mag opvallen.
    if rng.random() < 0.2:
        return f"{kop.rstrip('.?! ')}: {{tekst}}"
    return f"{kop}\n\n{_blok(rng.choice(_SAMENVAT_LABEL), 'tekst')}"


# --------------------------------------------------------------------------
# Sommen
# --------------------------------------------------------------------------

# Zelfde redenering als bij QA_VARIANTEN: één vaste opdrachtzin leert het model
# die zin herkennen. Het tweede veld zegt of de opdracht om een uitwerking
# vraagt. Dat moet kloppen met het antwoord dat erbij hoort, anders traint het
# model dat "geef alleen het antwoord" en "laat je berekening zien" hetzelfde
# betekenen, en dan doet het bij beide maar wat.
SOM_VARIANTEN = _vormen_met_vlag("som-sjabloon")

# De canonieke vorm, die evalueer.py en meet_taken.py gebruiken zodat een
# meting altijd op dezelfde formulering gebeurt.
SOM_SJABLOON = SOM_VARIANTEN[0][0]

# Aparte opdrachten voor het paar oplosbaar / niet oplosbaar. Beide helften van
# dat paar krijgen dezelfde opdracht, precies zoals bij onthouding: dan is het
# enige verschil of het gegeven er staat, en leert het model kijken in plaats
# van gokken. Zonder deze waarschuwing in de opdracht train je een model dat
# willekeurig weigert te rekenen.
SOM_CONTROLE_VARIANTEN = _vormen_met_vlag("som-controle")

# Hoe het model zegt dat het niet uit te rekenen is. Dit is bewust niet
# WEET_NIET: "ik weet dit niet" is iets anders dan "dit staat er niet in om te
# weten". Bij een som ontbreekt een gegeven, en dat is een eigenschap van de
# opgave en niet van het model.
ONVOLDOENDE_GEGEVENS = "Dat kan ik met deze gegevens niet berekenen."

ONVOLDOENDE_VARIANTEN = _vormen("onvoldoende-gegevens")

_ONVOLDOENDE_MARKERS = (
    "niet berekenen", "niet uit te rekenen", "niet op te lossen", "onvolledig",
    "ontbreekt", "ontbrekende", "mis ik", "niet gegeven", "staat er niet bij",
    "onvoldoende gegevens", "te weinig gegevens", "kan ik niet berekenen",
)


# Zelfde reparatie als bij de onthouding: eerst letterlijk tegen wat we zelf
# genereren, dan pas op trefwoorden. `scripts/test_vormen.py` vond hier
# "Zonder dat gegeven valt dit niet te berekenen." dat door de trefwoordenlijst
# heen glipte, en dat is bij het meten van de somtaak precies het verschil
# tussen "het model weigert terecht" en "het model geeft een fout antwoord".
_BEKENDE_ONVOLDOENDE = frozenset(
    v.strip().lower().rstrip(".!") for v in
    ([ONVOLDOENDE_GEGEVENS] + list(ONVOLDOENDE_VARIANTEN)) if v.strip())


def is_onvoldoende(tekst: str) -> bool:
    """True als dit antwoord meldt dat de opgave een gegeven mist."""
    t = _kaal(tekst)
    if t.rstrip(".!") in _BEKENDE_ONVOLDOENDE:
        return True
    return any(m in t for m in _ONVOLDOENDE_MARKERS)


def som_prompt(vraag: str, variant: int = 0) -> str:
    """Een som. Variant 0 is de canonieke, die we meten."""
    return prompt(SOM_VARIANTEN[variant][0].format(vraag=vraag))


# Samengestelde somopdrachten, zelfde constructie als bij QA. Het tweede veld
# zegt of er om een uitwerking gevraagd wordt; dat moet kloppen met het
# antwoord dat erbij hoort, anders leert het model dat "geef alleen het
# antwoord" en "laat je berekening zien" hetzelfde betekenen.
_SOM_OPDRACHT_UITGEWERKT = _vormen("som-opdracht-uitgewerkt")

_SOM_OPDRACHT_KORT = _vormen("som-opdracht-kort")

_SOM_LABEL = _vormen("som-label")

# Alleen slotzinnen die bij élke som kloppen. "Let op de eenheid" onder een
# algebravraag is een instructie die het model moet negeren om goed te
# antwoorden, en een model dat leert instructies te negeren negeert ook de
# instructies die er wél toe doen. Zie de regel bij de onthouding.
_SOM_SLOT = _vormen("som-slot")


AANTAL_SOM_VORMEN = ((len(_SOM_OPDRACHT_UITGEWERKT) + len(_SOM_OPDRACHT_KORT))
                     * len(_SOM_LABEL) * len(_SOM_SLOT) * len(_AANHEF) * 2)


def som_variant(rng) -> tuple[str, bool]:
    """Een samengestelde somopdracht: (sjabloon met `{vraag}`, met uitwerking)."""
    met_uitwerking = rng.random() < 0.55
    lijst = _SOM_OPDRACHT_UITGEWERKT if met_uitwerking else _SOM_OPDRACHT_KORT
    kop = _aanhef_plus(rng.choice(_AANHEF), rng.choice(lijst))
    blok = _blok(rng.choice(_SOM_LABEL), "vraag")
    slot = rng.choice(_SOM_SLOT)

    if rng.random() < 0.8:
        delen = [kop, blok]
    else:
        delen = [blok, kop]           # opdracht ná de som, zoals in een boek
    if slot:
        delen.append(slot)
    return "\n\n".join(delen), met_uitwerking


SAMENVAT_VRAGEN = _vormen("samenvat-sjabloon")


# --------------------------------------------------------------------------
# Opbouw
# --------------------------------------------------------------------------

def prompt(vraag: str) -> str:
    """De gebruikersbeurt plus de opening van de modelbeurt.

    Het model schrijft verder vanaf de regel na <|boterham|>, en stopt met
    <|einde|>.
    """
    return f"{GEBRUIKER}\n{vraag}\n{ASSISTENT}\n"


def voorgeschiedenis(beurten: list[tuple[str, str]]) -> str:
    """De afgeronde beurten die vóór de huidige vraag staan.

    Waarom dit er sinds 05-09-2026 is. OASST is een verzameling gespreksbomen,
    en 54,3% van de bruikbare paren zit niet aan de wortel maar dieper in de
    boom. Die werden als losse vraag weggeschreven, en dan staat er in de
    trainingsdata:

        <|gebruiker|> Tell me more about the film.
        <|boterham|>  "Monty Python and the Holy Grail" is a 1975 comedy film ...

    Er is geen film genoemd. Het model kan dit alleen goed krijgen door er een
    te verzinnen, en dat is precies de gewoonte die dit project eruit wil
    hebben. Met de voorgeschiedenis erbij is het weer een gewone leesvraag: het
    antwoord volgt uit wat er staat.

    De voorgeschiedenis staat in de prompt en wordt dus gemaskeerd; de loss
    loopt alleen over de laatste beurt. Elk bestaand voorbeeld is hiervan het
    geval met nul eerdere beurten, dus het formaat verandert niet.
    """
    return "".join(f"{GEBRUIKER}\n{v}\n{ASSISTENT}\n{a}{EINDE}\n"
                   for v, a in beurten)


def dialoog(vraag: str, antwoord: str, denken: str | None = None,
            eerder: list[tuple[str, str]] | None = None) -> dict:
    """Een trainingsvoorbeeld: het deel dat gemaskeerd wordt en het deel waarop
    de loss loopt.

    Staat er een `denken`, dan komt dat vóór het antwoord tussen de
    denktokens. De loss loopt er wél over: het model moet het zelf leren
    schrijven, anders staat het er bij het genereren niet.
    """
    if denken:
        kop = f"{DENKEN}\n{denken.strip()}\n{EINDE_DENKEN}\n"
    else:
        kop = ""
    kop_gesprek = voorgeschiedenis(eerder) if eerder else ""
    return {"prompt": kop_gesprek + prompt(vraag),
            "antwoord": f"{kop}{antwoord}{EINDE}"}


def splits_denken(uitvoer: str) -> tuple[str, str]:
    """(redenering, antwoord) uit een modeluitvoer of een trainingsantwoord.

    Bij het meten hoort alleen het antwoord te tellen: een score op de
    redenering meet iets anders dan de taak. Bij het tónen hoort de redenering
    er juist wél bij te staan, want anders is niet te zien waaróm het model tot
    dat antwoord kwam, en dat is de enige manier om te merken dat het gokt.

    Wordt er niet gedacht, of is de gedachte niet afgesloten (het model kapte af
    op max_new_tokens), dan is de redenering leeg en is alles antwoord. Dat
    laatste is bewust: een half afgekapte gedachte als antwoord tonen is beter
    dan niets tonen.
    """
    # Het eindetoken hoort in geen van beide helften thuis. Het staat er soms
    # wel in: bij het meten wordt met skip_special_tokens=False gedecodeerd,
    # omdat de denktokens anders wegvallen, en dan komt <|einde|> mee.
    uitvoer = uitvoer.split(EINDE)[0]
    if DENKEN not in uitvoer:
        return "", uitvoer.strip()
    voor, _, rest = uitvoer.partition(DENKEN)
    if EINDE_DENKEN not in rest:
        return "", uitvoer.strip()
    denken, _, na = rest.partition(EINDE_DENKEN)
    return denken.strip(), (voor + na).strip()


def knip_herhaling(tekst: str, drempel: int = 3) -> str:
    """Kapt een uitvoer af zodra hij in herhaling valt.

    Waarom dit niet met een repetitiestraf gebeurt: `model.generate` vult zijn
    `gezien`-masker met álle tokens uit de reeks, en die reeks begint met de
    prompt. Een straf op herhaling is bij een extractieve taak dus een straf op
    het overnemen van de context, en dat is precies wat het model daar moet
    doen. Vandaar de temperatuur 0 en de straf op 1.0, en vandaar dat de lus er
    achteraf uit moet in plaats van tijdens.

    Gemeten geval (18-08, RAG op "Wie is Mozart"): het model gaf "1974/75"
    vijfentwintig keer achter elkaar. Eén keer is een antwoord, vijfentwintig
    keer is ruis die de gebruiker moet wegfilteren.
    """
    regels = [r for r in tekst.split("\n")]
    uit: list[str] = []
    herhaald = 0
    for regel in regels:
        if uit and regel.strip() and regel.strip() == uit[-1].strip():
            herhaald += 1
            if herhaald >= drempel - 1:
                break
            continue
        herhaald = 0
        uit.append(regel)
    schoon = "\n".join(uit).rstrip()

    # Dezelfde lus zonder regeleindes: "ja ja ja ja ja".
    woorden = schoon.split(" ")
    if len(woorden) > 8:
        for lengte in (1, 2, 3):
            staart = woorden[-lengte:]
            n = 0
            i = len(woorden) - lengte
            while i - lengte >= 0 and woorden[i - lengte:i] == staart:
                n += 1
                i -= lengte
            if n >= 4:
                return " ".join(woorden[:i + lengte]).rstrip()
    return schoon


def qa_prompt(context: str, vraag: str, variant: int = 0) -> str:
    """Een extractieve vraag. Variant 0 is de canonieke, die we meten."""
    return prompt(QA_VARIANTEN[variant][0].format(context=context, vraag=vraag))
