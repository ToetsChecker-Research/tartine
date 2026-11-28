"""Zoeken, vragen, en controleren dat het antwoord er echt stond.

Dit is de plek waar het doel "hallucinaties naar nul" van een
voornemen een mechanisme wordt. De keten is:

    vraag -> passages zoeken -> context bouwen -> model laten lezen ->
    antwoord narekenen tegen de context -> antwoord mét bron, of "Ik weet dit niet."

De laatste stap is de reden dat dit bestand bestaat. Een model van honderd
miljoen parameters dat een context krijgt is een goede lezer maar geen
betrouwbare getuige: het kan een bedrag overnemen dat er net naast staat, of
een jaartal noemen dat het uit zijn pretraining kent. Wij kunnen dat nakijken,
want we hebben de context waar het antwoord uit had moeten komen. Wat niet
narekenbaar is gaat er niet uit.

Dat is streng, en dat is ook de bedoeling: een RAG die zwijgt als hij het niet
zeker weet is bruikbaar, een RAG die een plausibel getal noemt niet.
"""

from __future__ import annotations

import dataclasses
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.prompt import (EINDE, WEET_NIET, is_onthouding,  # noqa: E402
                        knip_herhaling, prompt, splits_denken)
from src.rag.tekst import STOPWOORDEN, woorden, zonder_stopwoorden  # noqa: E402
from src.rag.zoek import INDEX, Treffer, Zoeker            # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

# Hoeveel van het antwoord in de context terug te vinden moet zijn, gewogen
# naar zeldzaamheid. Niet 100%: het model mag "De proceskosten bedragen 1.050
# euro" antwoorden op een context die "veroordeelt eiser in de proceskosten van
# 1.050 euro" zegt. "bedragen" staat er niet, en dat is goed Nederlands en geen
# verzinsel.
#
# Dat onderscheid is precies waar de weging voor is. Een woord dat overal in
# het corpus staat is stopverf en kost bijna niets; een woord dat bijna nergens
# staat is een feit en kost bijna alles. Zonder die weging moet je kiezen
# tussen een controle die elke herformulering afkeurt en een controle die
# "Jansen uit Zwolle" doorlaat, en allebei is fout.
VERANKERING = 0.8

# Welke sjabloon uit src/prompt.py de vraag krijgt.
#
# Variant 0 is de canonieke vorm waarmee evalueer.py en meet_taken.py meten, en
# hij eindigt op "Staat het antwoord er niet in, antwoord dan precies: Ik weet
# dit niet." In de finetuningdata van 18-08 hangt precies die zin samen met het
# antwoord: mét die clausule is 32,2% van de voorbeelden een onthouding, zonder
# 15,7%. Die scheefheid duwt het model naar zwijgen, dus staat dit op 1: dezelfde
# opdracht zonder die zin. Dat mag hier, want de onthouding wordt afgedwongen
# door `verankering()` en niet door een zin in de prompt.
#
# Verwacht er niet te veel van, en dat is het eerlijke deel van deze opmerking.
# De clausule is niet de reden dat dit model een RAG-vraag niet beantwoordt.
# `bouw_instructie.PATRONEN` kent zes vraagsoorten (datum, bedrag, artikel,
# aantal, jaar, instantie) en daarbuiten zwijgt het model of verzint het iets,
# ongeacht de sjabloon. Zodra dat is opgelost hoort dit terug naar 0.
VARIANT = 1

_GETAL = re.compile(r"\d[\d.,]*\d|\d")


def _normaliseer_getal(s: str) -> str:
    """1.050 en 1050 zijn hetzelfde getal, 12,5 en 12.5 ook."""
    return s.strip(".,").replace(".", "").replace(",", "")


def getallen(tekst: str) -> set[str]:
    return {_normaliseer_getal(m) for m in _GETAL.findall(tekst)}


@dataclass
class Antwoord:
    vraag: str
    tekst: str
    onthouden: bool
    reden: str = ""
    gedachte: str = ""
    bronnen: list[Treffer] = field(default_factory=list)
    context: str = ""
    ruw: str = ""                 # wat het model zei voordat er gecontroleerd werd
    verankering: float = 1.0
    ongedekt: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        if self.onthouden:
            return self.tekst
        bronnen = "\n".join(f"  [{i}] {t.bronregel()}"
                            for i, t in enumerate(self.bronnen, 1))
        return f"{self.tekst}\n\nBron:\n{bronnen}" if bronnen else self.tekst


def verankering(antwoord: str, context: str,
                idf=None) -> tuple[float, list[str]]:
    """Welk deel van het antwoord staat in de context?

    Geeft de fractie (gewogen naar zeldzaamheid) die terugkomt, plus de
    woorden die dat niet doen. `idf` is een functie woord -> zeldzaamheid; is
    hij er niet, dan telt elk woord even zwaar en is de controle strenger voor
    herformuleringen. `Motor` geeft de idf van de zoekindex mee.

    Getallen doen niet mee aan die weging maar staan erboven: een getal dat
    niet in de context staat keurt het antwoord af, hoe goed de rest ook gedekt
    is. Dat is waar een hallucinatie het meest kost en tegelijk het makkelijkst
    hard te controleren valt.
    """
    # Cijfers vallen buiten de woordcontrole: "1050" en "1.050" zijn hetzelfde
    # getal maar niet hetzelfde woord, en de getallencontrole hieronder kijkt
    # er preciezer naar dan een stringvergelijking ooit kan.
    kern = [w for w in woorden(antwoord)
            if w not in STOPWOORDEN and len(w) > 1 and not w.isdigit()]
    context_getallen = getallen(context)
    verzonnen = [g for g in getallen(antwoord) if g not in context_getallen]

    if not kern:
        # Niets te controleren behalve de getallen. "Ja." en "1.050 euro"
        # komen hier allebei uit.
        return (0.0, [f"getal:{g}" for g in verzonnen]) if verzonnen else (1.0, [])

    context_woorden = set(woorden(context))
    kleine_context = context.casefold()
    ongedekt: list[str] = []
    for w in set(kern):
        if w in context_woorden:
            continue
        # Samenstellingen en verbuigingen: "proceskosten" mag ook gedekt zijn
        # door "proceskostenveroordeling" in de tekst. Wel een ondergrens, want
        # een substring van drie letters zit overal in.
        if len(w) >= 5 and w in kleine_context:
            continue
        ongedekt.append(w)

    weeg = idf or (lambda _w: 1.0)
    totaal = sum(weeg(w) for w in set(kern))
    mist = sum(weeg(w) for w in ongedekt)
    fractie = 1 - mist / totaal if totaal else 1.0

    if verzonnen:
        ongedekt.extend(f"getal:{g}" for g in verzonnen)
        fractie = 0.0
    return fractie, ongedekt


RAG_OPDRACHT = ("Hieronder staan zoekresultaten. Beantwoord de vraag op basis daarvan en geef "
                "aan uit welk resultaat het antwoord komt.")
_NIET_GEVONDEN = re.compile(r"staat niet in de (?:passages|bronnen|tekst)|geen van de passages|"
                            r"zeggen daar niets over|staat er niet in", re.I)


def _zegt_niet_gevonden(tekst: str) -> bool:
    return bool(_NIET_GEVONDEN.search(tekst))


class Motor:
    """Het model plus de index, klaar om vragen te beantwoorden."""

    def __init__(self, checkpoint: str | Path, tokenizer: str | Path | None = None,
                 index: str | Path = INDEX, device: str | None = None,
                 dekking: float | None = None, drempel: float = VERANKERING,
                 variant: int = VARIANT):
        import torch                                  # pas hier: zoeken kan zonder
        from generate import laad

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = tokenizer or ROOT / "tokenizer" / "boterham.json"
        self.model, self.tok, self.ck = laad(str(checkpoint), str(tokenizer),
                                             self.device)
        if not self.ck.get("sft"):
            print("LET OP: dit checkpoint is niet gefinetuned. Het kent het "
                  "vraag-antwoordformaat niet en gaat de context navertellen.",
                  file=sys.stderr)
        self.zoeker = Zoeker(index) if dekking is None else Zoeker(index, dekking)
        self.drempel = drempel
        self.variant = variant
        self.venster = self.model.config.max_position_embeddings

    # -- context ------------------------------------------------------------

    def _pak(self, vraag: str, treffers: list[Treffer], max_tokens: int,
             max_passages: int) -> tuple[str, list[Treffer]]:
        """Zoveel passages als er in het venster passen, gemeten in tokens.

        Op tekens schatten ging mis: 4.200 tekens rechtspraak is iets heel
        anders dan 4.200 tekens Wiktionary, en een prompt die één token te lang
        is wordt door `genereer` van voren afgekapt. Dan valt de instructie weg
        en niet de context, en dan antwoordt het model op een prompt die het
        nog nooit gezien heeft.
        """
        ruimte = self.venster - max_tokens
        gekozen: list[Treffer] = []
        gezien: set[str] = set()
        for t in treffers:
            if len(gekozen) >= max_passages:
                break
            vinger = " ".join(t.tekst.split())[:200].casefold()
            if vinger in gezien:
                continue
            kandidaat = gekozen + [t]
            prompt = self._prompt(vraag, self._samen(kandidaat))
            if len(self.tok.encode(prompt, add_special_tokens=False).ids) > ruimte:
                if not gekozen:
                    # Zelfs één passage past niet: inkorten tot hij past. De
                    # kop houden, want daar staat waar de passage over gaat.
                    t = self._kort_in(vraag, t, ruimte)
                    gekozen = [t]
                break
            gezien.add(vinger)
            gekozen = kandidaat
        return self._samen(gekozen), gekozen

    @staticmethod
    def _samen(treffers: list[Treffer]) -> str:
        """Genummerde passages in de vorm van de RAG-data van ronde 3 en 4
        ("[1] tekst"), zodat het model met een bronnummer kan antwoorden. Tot
        07-11-2026 ging hier één aaneengeplakte context in de leesvraagvorm
        naartoe, terwijl het model de genummerde vorm geleerd had."""
        return "\n\n".join(f"[{i}] " + (f"{t.titel}. {t.tekst}" if t.titel else t.tekst)
                           for i, t in enumerate(treffers, 1))

    def _prompt(self, vraag: str, context: str) -> str:
        return "<s>" + prompt(f"{RAG_OPDRACHT}\n\n{context}\n\nVraag: {vraag}")

    def _kort_in(self, vraag: str, treffer: Treffer, ruimte: int) -> Treffer:
        tekst = treffer.tekst
        while tekst:
            prompt = self._prompt(vraag, tekst)
            if len(self.tok.encode(prompt, add_special_tokens=False).ids) <= ruimte:
                break
            knip = tekst.rfind(" ", 0, int(len(tekst) * 0.85)) or len(tekst) // 2
            tekst = tekst[:knip]
        return dataclasses.replace(treffer, tekst=tekst)

    # -- antwoorden ---------------------------------------------------------

    def antwoord(self, vraag: str, k: int = 8, max_passages: int = 3,
                 max_tokens: int = 200, bronnen: set[str] | None = None) -> Antwoord:
        from generate import genereer

        treffers = self.zoeker.zoek(vraag, k, bronnen)
        if not treffers:
            return Antwoord(vraag, WEET_NIET, True,
                            reden="geen enkele passage bevat een woord uit de vraag")

        context, gebruikt = self._pak(vraag, treffers, max_tokens, max_passages)
        prompt = self._prompt(vraag, context)

        # Deterministisch, zoals generate.py voor een gefinetuned model doet:
        # bij een extractieve taak is elke afwijking van de brontekst fout.
        ruw = genereer(self.model, self.tok, prompt, self.device,
                       max_new_tokens=max_tokens, temperature=0.0,
                       top_k=0, top_p=1.0, repetition_penalty=1.0, eos=EINDE)
        gedachte, tekst = splits_denken(ruw.strip())
        tekst = knip_herhaling(tekst.replace(EINDE, "").strip())
        # Het bronnummer eruit voor de controle: "[2]" staat niet in de context.
        genoemd = [int(a or b) for a, b in re.findall(r"\[(\d+)\]|(?:bron|passage) (\d+)", tekst)]
        tekst = re.sub(r"^Volgens (?:passage|bron) \d+:\s*|\s*\[\d+\]|\s*\(bron \d+\)", "", tekst).strip()

        if not tekst or is_onthouding(tekst) or _zegt_niet_gevonden(tekst):
            return Antwoord(vraag, WEET_NIET, True, reden="het model onthield zich",
                            gedachte=gedachte, context=context, ruw=tekst)

        fractie, ongedekt = verankering(tekst, context, self.zoeker.idf)
        if fractie < self.drempel:
            return Antwoord(vraag, WEET_NIET, True,
                            reden="het antwoord stond niet in de gevonden tekst",
                            gedachte=gedachte, context=context, ruw=tekst,
                            verankering=fractie, ongedekt=ongedekt)

        bron = [gebruikt[n - 1] for n in genoemd if 1 <= n <= len(gebruikt)]
        return Antwoord(vraag, tekst, False, gedachte=gedachte,
                        bronnen=bron[:1] or self._bronnen(tekst, gebruikt), context=context,
                        ruw=tekst, verankering=fractie, ongedekt=ongedekt)

    @staticmethod
    def _bronnen(antwoord: str, gebruikt: list[Treffer]) -> list[Treffer]:
        """De passages waar het antwoord echt uit komt, beste eerst.

        Niet alle drie de passages noemen als bron: dan wijst de verwijzing
        nergens naar. Een passage telt mee als hij minstens de helft van de
        inhoudswoorden van het antwoord bevat.
        """
        kern = set(zonder_stopwoorden(woorden(antwoord)))
        if not kern:
            return gebruikt[:1]
        gescoord = []
        for t in gebruikt:
            deel = len(kern & set(woorden(t.tekst))) / len(kern)
            if deel >= 0.5:
                gescoord.append((deel, t))
        gescoord.sort(key=lambda x: -x[0])
        return [t for _, t in gescoord[:3]] or gebruikt[:1]
