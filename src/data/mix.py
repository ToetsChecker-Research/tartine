"""De mengverhouding van het corpus.

Zonder dit bestand is de samenstelling van je trainingsdata een ongeluk: het
model ziet elke bron naar rato van hoeveel er toevallig van binnengehaald is.
Bij ons was dat 57% Wikipedia en 39% rechtspraak, met 4% gesproken Nederlands.
Zo'n model kent feiten en kan een vonnis nabootsen, maar klinkt in een gesprek
als een ambtenaar.

De mix hieronder is wel een keuze, en die keuze gaat over twee dingen die je
apart moet aanleren:

  kennis    wat waar is. Encyclopedisch en technisch proza.
  register  hoe iemand klinkt. Dialoog, vraag en antwoord.

Register is het schaarse goed. Ontspannen Nederlands (forums, blogs, chat) is
niet rechtmatig te verkrijgen, en dat is precies waarom modellen die zich tot
institutionele bronnen beperken stijf blijven. De beste legale benadering is
Kamervragen (een vraag, dan een antwoord, in gewoon Nederlands, over elk
denkbaar onderwerp) en Handelingen (woordelijk gesproken debat). Die worden
daarom flink opgewogen ten opzichte van hun natuurlijke aandeel.

Rechtspraak gaat juist omlaag. Het is uitstekend materiaal voor lange
redeneerketens en precieze formuleringen, maar bij 39% van het corpus wordt het
model vooral juridisch, en dat is niet het doel.
"""

from __future__ import annotations

# Aandeel van de tokens dat het model per bron te zien krijgt. Een bron met
# minder tokens dan zijn aandeel wordt herhaald; een bron met meer wordt
# steekproefsgewijs gebruikt. Herhalen is niet gratis: boven ongeveer vier keer
# gaat een model memoriseren in plaats van generaliseren, dus `rapport()`
# waarschuwt zodra dat dreigt.
#
# Herwogen op 18-08-2026, op grond van een meting. Bij de
# oude gewichten kwam de run op 16.000 stappen uit op wikipedia 24% bij 1,2
# epochs, terwijl de limiet 4,0 is. Er lag dus een factor drie aan
# encyclopedisch Nederlands ongebruikt, en dat kost geen enkele download.
#
# Waarom dat de goede kant op is: drie van de vier EuroEval-taken (MMLU-nl,
# SQuAD-nl, WikiLingua-nl) zijn encyclopedisch en geen van de vier is
# juridisch. Het model moet feiten kennen en gewone zinnen kunnen lezen, en dat
# staat in Wikipedia en niet in een vonnis.
#
# Rechtspraak en kamerstukken gaan navenant omlaag. Dat is een mixbeslissing en
# geen ophaalbeslissing: de 520.000 uitspraken die er nog liggen worden wél
# opgehaald, want de dataset is het tweede doel van dit project en publiek-domein
# rechtspraak is daar gewoon waardevol. Ze krijgen alleen minder gewicht in de
# training. Die twee dingen door elkaar halen is de fout die hier op de loer
# ligt.
GEWICHTEN: dict[str, float] = {
    "wikipedia":        0.45,   # feitenkennis, en drie van de vier benchmarks
    "kamerstukken":     0.15,   # technisch en analytisch proza
    "rechtspraak":      0.10,   # redeneerketens en precisie
    "handelingen":      0.15,   # gesproken dialoog (KOOP, gaat ver terug)
    # Dezelfde debatten, maar via het portaal van de Kamer zelf en vanaf 2013.
    # Apart gehouden omdat de herkomst en het formaat verschillen, en omdat het
    # zo een losse knop blijft. Samen met handelingen komt gesproken Nederlands
    # daarmee op ruim een kwart van de mix. Dat is bewust: zie de kop van dit
    # bestand over register als het schaarse goed.
    "kamerdebatten":    0.15,
    "kamervragen":      0.12,   # vraag -> antwoord
    "wetten":           0.04,   # formele structuur
    "staatsblad":       0.03,
    # EUR-Lex, Nederlandse kolom. Verordeningen en richtlijnen: formeel
    # Nederlands met een eigen woordenschat die in geen van de nationale
    # bronnen voorkomt. Deels vertaald uit het Frans en het Engels, en daarom
    # lager gewogen dan `wetten`, om dezelfde reden als bij `europarl`.
    "eurlex":           0.03,
    # Belgisch Staatsblad. Belgisch-Nederlands staat nergens anders in dit
    # corpus, en dat is precies het soort variatie dat een model op één land
    # laat vastlopen. Klein gewicht, want de spelling en de terminologie wijken
    # af en dat mag de Nederlandse norm niet verschuiven.
    "belgischstaatsblad": 0.02,
    "kamervragen_open": 0.02,   # natuurlijk geformuleerde vragen
    "wikisource":       0.01,
    "wikinews":         0.02,   # modern nieuwsproza, klein maar schaars register
    # Leerboeken en handleidingen. Uitleggend proza in de tweede persoon
    # ("neem een pan, voeg toe"), en dat register staat nergens anders in dit
    # corpus. Klein, dus het gewicht is klein, maar het is niet te vervangen.
    "wikibooks":        0.02,
    # Europees Parlement. Gesproken register, maar deels vertaald Nederlands
    # (zie fetch_europarl.py), en vertaald proza heeft een eigen ritme. Daarom
    # lager gewogen dan de Handelingen, die origineel Nederlands zijn.
    "europarl":         0.05,
    # De Engelse bronnen (`europarl_en`, `wikipedia_en` en wat er nog bij komt)
    # staan hier met opzet NIET in, en dat is geen vergetelheid. Ze worden wel
    # opgehaald, geschoond en getagd, zodat de dataset compleet is en er een
    # proef mee te doen valt, maar ze krijgen pas gewicht als gemeten is dat
    # een tweede taal dit model helpt in plaats van capaciteit af te snoepen.
    # Een bron zonder gewicht komt niet in de mix; zie `genormaliseerd`.
    # Open lesmateriaal. Uitleggend proza in de tweede persoon, geschreven om
    # begrepen te worden door iemand die het nog niet weet, en dat register
    # staat verder alleen in wikibooks (11M tekens tegen 90M hier). Toegevoegd
    # op 19-08-2026: hij stond in `data/schoon` met 89,8M tekens en had geen
    # gewicht, dus hij werd wel geschoond, geredigeerd, gedecontamineerd en
    # geshard, en daarna nooit gelezen.
    "wikiwijs":         0.03,
    # Vraag-en-antwoordpagina's en themateksten van de rijksoverheid, CC0.
    # Klein, maar het is uitleg in gewone taal over beleid, en dat is precies
    # het register waarin een gebruiker een vraag stelt.
    "rijksoverheid":    0.01,
}

# Bronnen die er wel zijn maar bewust geen aandeel krijgen, met de reden erbij.
UITGESLOTEN: dict[str, str] = {
    # Deze vier stonden tot 19-08-2026 in geen van beide lijsten, en dat is een
    # stillere fout dan hij lijkt: `genormaliseerd()` geeft een bron zonder
    # gewicht vanzelf nul, dus ze doorliepen de hele pijplijn en verdwenen
    # daarna zonder dat iets dat meldde. Nu staat de reden erbij.
    "wiktionary":    "lemma's en verbuigingstabellen, geen lopend proza. Wordt "
                     "wél gebruikt, maar door bouw_meerkeuze en "
                     "bouw_grammatica, rechtstreeks uit data/corpus",
    "examens":       "vraag-antwoordparen, geen doorlopende tekst. Hoort in de "
                     "finetuning thuis en niet in de pretraining (bouw_vragen)",
    "wikiquote":     "34 pagina's; te weinig om een gewicht zinvol te maken",
    "species":       "taxonomische stamkaarten, nauwelijks zinnen",
    "onderzoek":     "leeg: geen enkel record was zowel Nederlands als "
                     "CC-gelicentieerd (gemeten op 4.062 records, 19-08-2026)",
    "staatscourant": "grotendeels formulierachtige mededelingen; weinig proza",
    "gemeenteblad":  "4,6M vergunningsbesluiten, vrijwel allemaal hetzelfde sjabloon",
    "tractatenblad": "verdragsteksten, sterk vertaald Nederlands",
    # Het oude `wetten.jsonl.gz`: 61.774 officiële publicaties die door een
    # verkeerde zoekvraag onder `wetten` terechtkwamen. Het bestand zelf krijgt
    # geen gewicht; `werker_shard.herlabel` geeft elk document de bron die bij
    # zijn documentnummer hoort, en daar hangt dan het gewicht aan.
    "koop_gemengd":  "verkeerd opgehaalde publicaties, per document herlabeld",
    "koop_overig":   "documentnummer zonder bekend blad; niet te zeggen wat het is",
    "waterschapsblad": "keuren en leggers, grotendeels sjabloon",
    "provinciaalblad": "verordeningen en besluiten, nog niet gemeten",
    "bladgr":        "besluiten van gemeenschappelijke regelingen, nog niet gemeten",
    # Gemeten op 17-08-2026 met clean.archaisme_score() over 800 titels. Per
    # 1000 woorden tegen Wikipedia: ae-spelling 21,0 tegen 0,7 (30x),
    # naamvallen 17,7 tegen 0,8 (21x), gy/uwe/zyne 4,0 tegen 0,01 (400x).
    # Mediane score 31,7. Filteren op de moderne kern helpt niet: onder score 15
    # zit 12% van de titels en daarvan is 78% poëzie, en die scoren laag omdat
    # het korte liedjes zijn en niet omdat de taal modern is.
    #
    # Publiek domein betekent nu eenmaal dat de auteur zeventig jaar dood is,
    # dus dit ís Nederlands van voor 1947. Het gaat wel de gepubliceerde dataset
    # in als historische subset: rechtmatig, netjes beschreven, bruikbaar voor
    # wie juist daarin geïnteresseerd is. Alleen ons model traint er niet op.
    "dbnl":          "pre-1947 spelling en 59% poëzie; verschuift de spelling "
                     "die elke moderne benchmark fout rekent",
    "gutenberg":     "publiek domein is hier ook pre-1955; eerst meten met "
                     "clean.archaisme_score() voordat dit een gewicht krijgt",
    # De Engelse bronnen die niet in ENGELSE_VERDELING staan. Ze zijn wél
    # opgehaald en worden wél geschoond en geshard, want de dataset is het
    # tweede doel van dit project en dit is rechtmatig materiaal met een
    # bruikbare licentie. Ze krijgen alleen geen aandeel in de pretraining,
    # ook niet als `ENGELS_AANDEEL` omhoog gaat: dat budget is klein en gaat
    # naar de registers die het Nederlandse corpus mist.
    "code":          "broncode, geen natuurlijke taal. Gaat de dataset in, "
                     "maar een Nederlands model van 0,5B heeft de capaciteit "
                     "niet om er iets mee te doen",
    "stackexchange": "Engelstalige technische Q&A; register dat het Nederlandse "
                     "corpus al heeft via kamervragen",
    "ubuntu_irc":    "Engelstalige chatlogs; nuttig als dialoogregister, maar "
                     "pas als er gemeten is dat Engels dit model helpt",
    "doab_en":       "Engelstalige open-access boeken",
    "eurlex_en":     "Engelse kolom van EUR-Lex; de Nederlandse kolom staat in "
                     "GEWICHTEN en dezelfde inhoud twee keer is geen winst",
    "libretexts_en": "Engelstalig lesmateriaal",
    "news_en":       "Engelstalig nieuws",
    "oercommons_en": "Engelstalig lesmateriaal",
    "pdreview_en":   "klein, Engelstalig",
    "pressbooks_en": "Engelstalig lesmateriaal",
    "pubmed_en":     "Engelstalige wetenschappelijke artikelen",
}


# --------------------------------------------------------------------------
# Engels: één knop, en niet vijf gewichten die je uit elkaar moet rekenen
# --------------------------------------------------------------------------
#
# Het punt dat hier makkelijk misgaat: hoeveel Engels er op de schijf staat
# bepaalt niet hoeveel Engels het model ziet. Er staat straks meer Engels dan
# Nederlands (enwiki alleen al is groter dan het hele Nederlandse corpus), en
# als de mix de natuurlijke verdeling zou volgen traint dit een Engels model
# dat toevallig ook Nederlands kent. Dat is niet wat we bouwen.
#
# Daarom zijn de Engelse bronnen geen gewone regels in GEWICHTEN. Ze hebben een
# eigen onderlinge verdeling, en één getal bepaalt hoeveel ze samen van de mix
# krijgen. Wat er niet in gaat wordt gewoon niet getrokken: het blijft op de
# schijf staan voor de volgende proef.
#
# Uitgebreid op 06-09-2026, bij het opzetten van de 0,5B-run. De lijst hierboven
# was vijf bronnen groot en gekozen voor een model van 100M, waar elk Engels
# token er een is dat niet naar het Nederlands gaat. Bij 0,5B is die afweging
# anders: er is capaciteit over, en de registers die het Nederlandse corpus
# structureel mist (verhalend proza, wetenschappelijk proza, uitleggend
# lesmateriaal) staan alleen in het Engels op de schijf.
#
# Wat erbij komt en waarom, allemaal met een expliciete open licentie:
#
#   doab_en        5,1G tekens CC BY. Open-access boeken: lange, samenhangende
#                  argumentatie over honderden pagina's. Dat register staat in
#                  geen enkele Nederlandse bron die we hebben.
#   pubmed_en      Wetenschappelijke artikelen, CC BY. Precisie en definities.
#   libretexts_en  Lesmateriaal, CC BY(-SA). Uitleggend, tweede persoon.
#   pressbooks_en  Idem, en deels CC0.
#   news_en        Nieuws, CC BY.
#
# Wat er bewust buiten blijft staat in UITGESLOTEN met de reden erbij: `code`
# en `stackexchange` zijn samen 31G tekens en zouden de mix domineren zonder
# dat een Nederlands model er iets aan heeft, `ubuntu_irc` is chatlog waarvan de
# publiek-domeinstatus op de logbelofte van een kanaal berust, en `eurlex_en` is
# dezelfde tekst als de Nederlandse kolom die al in GEWICHTEN staat.
ENGELSE_VERDELING: dict[str, float] = {
    "wikipedia_en":  0.40,   # encyclopedisch, de tegenhanger van nlwiki
    "gutenberg_en":  0.15,   # verhalend proza, en dat staat nergens anders
    "doab_en":       0.12,   # open-access boeken: lange argumentatie
    "pubmed_en":     0.08,   # wetenschappelijk proza, definities
    "libretexts_en": 0.07,   # lesmateriaal, uitleggend
    "pressbooks_en": 0.06,   # lesmateriaal
    "wikibooks_en":  0.05,   # uitleggend, tweede persoon
    "europarl_en":   0.04,   # parallel met de Nederlandse kolom; helpt vertalen
    "news_en":       0.02,   # nieuws
    "wikinews_en":   0.01,   # nieuws
}

# Het aandeel van de getrokken tokens dat Engels is.
#
# Stond tot 06-09-2026 op 0,0 in afwachting van een proef (drie runs
# op 100M met 0%, 15% en 30%). Die proef is niet gedraaid en het getal hieronder
# is dus geen meting. Wat er wél voor pleit, en waarom het bij 0,5B een andere
# vraag is dan bij 100M:
#
#   - De "curse of multilinguality" (Conneau e.a. 2020) is een capaciteitseffect:
#     meertaligheid schaadt kleine modellen en helpt grote. 0,5B zit niet aan de
#     goede kant van die grens, maar wel vijf keer verder dan 100M.
#   - Het Nederlandse corpus is ~3,6G schone tokens. Een 0,5B-model wil er
#     minstens 10G zien. Zonder Engels moet het Nederlands vier tot zes keer
#     herhaald worden; mét Engels twee tot drie keer over een groter budget.
#   - Vier van de finetuningtaken zijn Engels (gsm8k, dolly, oasst, tldr) en
#     twee zijn vertaaltaken. Een model dat in de pretraining geen Engels heeft
#     gezien moet die taal in de finetuning leren, en dat is de duurste plek.
#
# Wat dit kost, en dat hoort er in dezelfde adem bij: elk Engels token is een
# token dat niet naar het Nederlands gaat, en alle vier de benchmarks zijn
# Nederlands. Als de scores tegenvallen is dit de eerste knop om terug te
# draaien, en dan is die proef alsnog nodig.
ENGELS_AANDEEL = 0.32


def met_engels(aandeel: float | None = None,
               gewichten: dict[str, float] | None = None) -> dict[str, float]:
    """De mix met een vast aandeel Engels erin.

    `aandeel` is het deel van de getrokken tokens dat Engels is, tussen 0 en 1.
    De Nederlandse bronnen houden hun onderlinge verhouding en delen samen de
    rest. Op 0 komt er geen enkel Engels token in, ook als de bestanden er
    staan.

    Waarom een aandeel en geen absolute aantallen: het corpus groeit per week,
    en een gewicht in tokens is over twee weken een ander percentage zonder dat
    iemand er iets aan heeft veranderd.
    """
    aandeel = ENGELS_AANDEEL if aandeel is None else aandeel
    if not 0.0 <= aandeel < 1.0:
        raise ValueError(f"aandeel moet tussen 0 en 1 liggen, niet {aandeel}")
    nl = dict(gewichten if gewichten is not None else GEWICHTEN)
    if aandeel == 0.0:
        return nl

    som_nl = sum(nl.values()) or 1.0
    uit = {b: (w / som_nl) * (1.0 - aandeel) for b, w in nl.items()}
    som_en = sum(ENGELSE_VERDELING.values()) or 1.0
    for b, w in ENGELSE_VERDELING.items():
        uit[b] = (w / som_en) * aandeel
    return uit


def genormaliseerd(beschikbaar: dict[str, int]) -> dict[str, float]:
    """Gewichten voor de bronnen die we echt hebben, opgeteld tot 1.

    Bronnen zonder gewicht krijgen er geen; bronnen met een gewicht maar zonder
    data vallen weg en hun aandeel wordt over de rest verdeeld. Zo blijft de
    verhouding tussen de aanwezige bronnen kloppen ook als een fetcher nog niet
    klaar is.

    De tabel waar dit uit put is `met_engels()` en niet `GEWICHTEN`. Dat was tot
    06-09-2026 andersom, en dat maakte `ENGELS_AANDEEL` een knop die nergens op
    zat: de Engelse bronnen staan niet in GEWICHTEN, dus ze kregen hier geen
    gewicht, en `train.py` trok ze nooit. Je kon de fractie op 0,5 zetten en er
    veranderde niets aan de training.
    """
    tabel = met_engels()
    actief = {b: tabel[b] for b in beschikbaar
              if b in tabel and beschikbaar[b] > 0}
    som = sum(actief.values())
    if not som:
        # Geen enkele bron herkend: val terug op de natuurlijke verdeling.
        totaal = sum(beschikbaar.values()) or 1
        return {b: n / totaal for b, n in beschikbaar.items()}
    return {b: w / som for b, w in actief.items()}


# Hoe vaak een bron herhaald mag worden, per taal.
#
# Herhaalde data is niet gratis en ook niet waardeloos. Muennighoff e.a. (2023,
# "Scaling Data-Constrained Language Models") meten dat tot ongeveer vier epochs
# herhaalde tokens bijna evenveel opleveren als verse, dat het daarna geleidelijk
# minder wordt, en dat het pas rond zestien epochs niets meer toevoegt.
#
# Nederlands staat daarom op zes en niet op vier. Dat is een bewuste stap over
# de comfortgrens: het corpus is ~3,6G schone tokens en een 0,5B-model wil er
# tien tot vijftien zien. De keuze is dan tussen zes epochs Nederlands of een
# groter aandeel Engels, en het eerste is beter voor vier Nederlandse
# benchmarks. Boven de zes gaan we niet, want daar begint het memoriseren te
# winnen van het generaliseren.
#
# Engels staat op anderhalf. Daar is genoeg van (16,7G ruwe tokens tegen 7,1G
# Nederlands), dus herhaling is er nergens voor nodig; de limiet staat er alleen
# om te merken wanneer een Engelse bron toch krap wordt.
MAX_EPOCHS_NL = 6.0
MAX_EPOCHS_EN = 1.5


def max_epochs_van(bron: str, standaard: float = MAX_EPOCHS_NL) -> float:
    """De herhalingslimiet die bij deze bron hoort."""
    return MAX_EPOCHS_EN if bron in ENGELSE_VERDELING else standaard


def _waterfill(gewichten: dict[str, float],
               plafond: dict[str, float]) -> dict[str, float]:
    """Verdeelt 1,0 over `gewichten`, waarbij niemand boven zijn plafond komt.

    Wie door de verdeling boven zijn plafond uitkomt wordt daarop vastgezet, en
    wat hij niet opneemt gaat naar de rest in verhouding tot hun eigen gewicht.
    Dat herhaalt tot niemand meer over zijn plafond gaat; het termineert omdat er
    elke ronde minstens een bron uit `vrij` verdwijnt.

    Passen alle plafonds samen niet in 1,0, dan is er nergens ruimte om naartoe
    te schuiven en komt iedereen op zijn plafond uit, genormaliseerd. Dat is de
    eerlijke uitkomst: je vraagt meer tokens dan dit blok kan leveren.
    """
    vast: dict[str, float] = {}
    vrij = dict(gewichten)
    while vrij:
        ruimte = 1.0 - sum(vast.values())
        som = sum(vrij.values())
        if som <= 0 or ruimte <= 0:
            break
        schaal = ruimte / som
        over = [b for b, w in vrij.items() if w * schaal > plafond[b]]
        if not over:
            return {**vast, **{b: w * schaal for b, w in vrij.items()}}
        for b in over:
            vast[b] = plafond[b]
            del vrij[b]
    som = sum(vast.values()) or 1.0
    return {b: w / som for b, w in vast.items()}


def begrensd(beschikbaar: dict[str, int], budget_tokens: int,
             max_epochs: float = MAX_EPOCHS_NL) -> dict[str, float]:
    """Als `genormaliseerd`, maar geen bron wordt vaker herhaald dan zijn grens.

    De gewenste verhouding gaat ervan uit dat er van elke bron genoeg is. Zolang
    een fetcher nog loopt is dat niet zo, en dan vraagt een gewicht van 12% om
    honderden epochs over een handvol documenten. Het model memoriseert die dan
    woordelijk, en omdat het maar een klein deel van de mix is zie je het niet
    terug in de validatieloss: die is gemiddeld over alle bronnen.

    **Per taal apart verdelen, en dat is de correctie van 06-09-2026.** Er stond
    één water-filling over alle bronnen tegelijk, en die schuift het gewicht van
    een volle bron naar een lege ongeacht de taal. Gemeten op het corpus zoals
    het er staat, met een budget van 14 miljard tokens: de Nederlandse bronnen
    raken hun plafond van zes epochs, hun overschot gaat naar het Engels dat nog
    ruimte heeft, en dan komt de mix uit op 37% Engels met `wikipedia_en` als
    grootste bron van allemaal. `ENGELS_AANDEEL` staat op 0,32 en betekende dus
    niets: het werd 30% bij een budget van 10G en 37% bij 14G.

    Nu krijgt elk taalblok precies zijn aandeel en wordt er alleen bínnen dat
    blok herverdeeld. Wat een Nederlandse bron niet opneemt gaat naar een andere
    Nederlandse bron, nooit naar het Engels.
    """
    gewichten = genormaliseerd(beschikbaar)
    if not budget_tokens or max_epochs <= 0:
        return gewichten

    plafond = {b: min(1.0, max_epochs_van(b, max_epochs) * beschikbaar[b]
                      / budget_tokens)
               for b in gewichten}

    blokken: dict[str, dict[str, float]] = {"nl": {}, "en": {}}
    for b, w in gewichten.items():
        blokken["en" if b in ENGELSE_VERDELING else "nl"][b] = w

    uit: dict[str, float] = {}
    for naam, blok in blokken.items():
        aandeel = sum(blok.values())
        if aandeel <= 0:
            continue
        binnen = {b: w / aandeel for b, w in blok.items()}
        # Het plafond geldt tegen het hele budget, dus omrekenen naar het deel
        # dat dit blok krijgt. Zonder dat is het plafond binnen het blok te ruim.
        blok_plafond = {b: min(1.0, plafond[b] / aandeel) for b in blok}
        for b, w in _waterfill(binnen, blok_plafond).items():
            uit[b] = w * aandeel
    return uit


def haalbaar_budget(beschikbaar: dict[str, int],
                    min_gewicht: float = 0.02) -> int:
    """Het grootste tokenbudget waarbij de dragende bronnen binnen hun grens blijven.

    Dit getal bestaat omdat de vraag "hoeveel stappen kan ik draaien?" nergens
    beantwoord werd. `begrensd` zet een bron die over zijn grens gaat vast op
    zijn plafond en geeft het overschot aan een andere bron van dezelfde taal.
    Dat is de goede reparatie, maar het verschuift wel de mix, en boven een
    zeker budget train je dus iets anders dan je bedoelde.

    `min_gewicht` laat de kleine bronnen buiten beschouwing, en dat is geen
    afronding maar het verschil tussen een bruikbaar en een onbruikbaar getal.
    `rijksoverheid` heeft 0,8M tokens bij een gewicht van 0,5%; die bron alleen
    al drukt de uitkomst naar 0,93G, terwijl hij hooguit een half procent van de
    mix draagt en door `begrensd` gewoon wordt afgetopt. De bronnen die de mix
    daadwerkelijk dragen zijn de bronnen boven de drempel.
    """
    gewichten = genormaliseerd(beschikbaar)
    grenzen = [(max_epochs_van(b) * beschikbaar[b] / w, b)
               for b, w in gewichten.items()
               if w >= min_gewicht and beschikbaar.get(b)]
    return int(min(grenzen)[0]) if grenzen else 0


def rapport(beschikbaar: dict[str, int], stappen_tokens: int) -> str:
    """Toont de gewenste mix, de mix die de training echt krijgt, en de herhaling.

    Tot 16-09-2026 stond hier alleen de gewenste mix, met de herhaling die die
    zou vragen ("wikinews 68,6 keer"). `train.py` traint op `begrensd`, dus die
    waarschuwing ging over iets dat nooit gebeurt en las als een fout.
    """
    mix = genormaliseerd(beschikbaar)
    echt = begrensd(beschikbaar, stappen_tokens)
    totaal = sum(beschikbaar.values())
    regels = [f"{'bron':<18}{'tokens':>14}{'natuurlijk':>12}{'gewenst':>10}"
              f"{'krijgt':>9}{'epochs':>9}", "-" * 72]
    waarschuwingen = []
    afgetopt = []
    for bron in sorted(echt, key=lambda b: -echt[b]):
        n = beschikbaar[bron]
        epochs = echt[bron] * stappen_tokens / max(n, 1)
        teken = " *" if echt[bron] < mix[bron] - 1e-4 else ""
        if teken:
            afgetopt.append(bron)
        regels.append(f"{bron:<18}{n:>14,}{100*n/max(totaal,1):>11.1f}%"
                      f"{100*mix[bron]:>9.1f}%{100*echt[bron]:>8.1f}%"
                      f"{epochs:>9.1f}{teken}")
        grens = max_epochs_van(bron)
        if epochs > grens + 0.05:
            waarschuwingen.append(
                f"  {bron} wordt {epochs:.1f} keer herhaald, boven de grens van "
                f"{grens:.1f}: zijn taal heeft niet genoeg andere tekst om het\n"
                f"     overschot op te vangen. Haal meer op of verklein het budget.")
    if afgetopt:
        regels.append("")
        regels.append(f"  * afgetopt op de herhaalgrens ({MAX_EPOCHS_NL:.0f} voor Nederlands, "
                      f"{MAX_EPOCHS_EN} voor Engels); het verschil gaat naar")
        regels.append("    andere bronnen van dezelfde taal. Meer ophalen van deze bronnen "
                      "brengt de mix dichter bij de bedoeling.")
    genegeerd = [b for b in beschikbaar if b not in mix and beschikbaar[b]]
    if genegeerd:
        regels.append("")
        for b in genegeerd:
            reden = UITGESLOTEN.get(b, "geen gewicht in mix.GEWICHTEN")
            regels.append(f"  niet gebruikt: {b} ({beschikbaar[b]:,} tokens) - {reden}")
    if waarschuwingen:
        regels.append("")
        regels += waarschuwingen
    return "\n".join(regels)


if __name__ == "__main__":
    import json
    from pathlib import Path
    meta = Path(__file__).resolve().parents[2] / "data" / "bin" / "meta.json"
    if not meta.exists():
        raise SystemExit(f"Geen {meta}. Draai eerst src/data/tokenize_corpus.py")
    m = json.loads(meta.read_text(encoding="utf-8"))
    print(rapport(m["tokens_per_bron"], m["train_tokens"]))
