"""Traint de Boterham-tokenizer op het schone corpus.

Waarom een eigen tokenizer, en waarom dit belangrijker is dan het lijkt:

  Een tokenizer bepaalt hoeveel tekst er in een contextvenster past en hoeveel
  rekenwerk elk woord kost. Meertalige tokenizers verdelen hun 32k-128k plekken
  over honderd talen en hakken Nederlandse samenstellingen fijn:
  "arbeidsongeschiktheidsverzekering" wordt bij Llama zeven tot negen tokens.
  Een tokenizer die alleen Nederlands hoeft te kennen doet dat in drie of vier.

  Dat is geen cosmetiek. Bij dertig procent minder tokens per zin zie je bij
  gelijk rekenbudget dertig procent meer tekst, en past er dertig procent meer
  in je contextvenster. Op een enkele 4060 is dat het verschil tussen wel en
  niet genoeg data kunnen verwerken.

Drie keuzes die afwijken van de eerste versie in deze repo:

  1. Getraind op het volledige schone corpus, niet alleen Wikipedia. Juridisch
     en parlementair Nederlands heeft een eigen woordenschat ("niet-ontvankelijk",
     "amendement", "voorzieningenrechter") die anders per stuk wordt gespeld.
  2. Cijfers worden per stuk getokeniseerd. Zonder dat krijgt "2019" een eigen
     token en "2020" een ander, en leert het model nooit rekenen of jaartallen
     ordenen.
  3. De PII-placeholders zijn special tokens. Anders wordt "[NAAM]" gesplitst in
     vijf stukken en leert het model die haakjes en letters als gewone tekst.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.common import read_jsonl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# `data/schoon` is de gewone plek. BOTERHAM_SCHOON wijst hem ergens anders
# heen, en dat is nodig zodra de shards van een vorige bouw onder een andere
# naam bewaard staan terwijl er een nieuwe bouw draait: dan kan er alvast op de
# oude set gebouwd worden zonder de nieuwe in de weg te zitten.
SCHOON = Path(os.environ.get("BOTERHAM_SCHOON") or (ROOT / "data" / "schoon"))
UIT = ROOT / "tokenizer" / "boterham.json"

PAD, BOS, EOS, UNK, MASK = "<pad>", "<s>", "</s>", "<unk>", "<mask>"

# Placeholders uit src/data/pii.py. Als losse tokens blijven ze atomair en
# leert het model "hier stond een naam" in plaats van de letters n-a-a-m.
PII_TOKENS = ["[NAAM]", "[BSN]", "[IBAN]", "[EMAIL]", "[TELEFOON]", "[POSTCODE]",
              "[KENTEKEN]", "[ADRES]", "[GEBOORTEDATUM]", "[BETAALKAART]"]

# Alvast gereserveerd voor de instructiefase. Ze nu meenemen scheelt later een
# vocabulaire-uitbreiding, wat de embeddings zou verstoren.
#
# <|denken|> en <|einde_denken|> zijn er op 17-08-2026 bij gekomen. Het model
# zet zijn redenering daartussen en daarna pas het antwoord. Waarom aparte
# tokens en niet gewoon de tekst "Denken:": omdat het scheiden dan een
# stringzoektocht wordt die op elke variant stukloopt, terwijl de grens tussen
# redeneren en antwoorden precies het ding is dat we bij het meten en bij het
# tonen nodig hebben. Eén token is bovendien goedkoper dan drie.
#
# Ze moeten hier staan en niet later toegevoegd worden: elke checkpoint hangt
# aan de token-id's, dus een vocabulaire-uitbreiding achteraf maakt bestaande
# gewichten onbruikbaar.
CHAT_TOKENS = ["<|systeem|>", "<|gebruiker|>", "<|boterham|>", "<|einde|>",
               "<|bron|>", "<|einde_bron|>", "<|denken|>", "<|einde_denken|>"]

SPECIALE_TOKENS = [PAD, BOS, EOS, UNK, MASK] + PII_TOKENS + CHAT_TOKENS


# De placeholders zelf horen niet in de trainingsstroom. Ze staan wel in
# `SPECIALE_TOKENS`, dus als token bestaan ze al; laat je ze ook in de tekst
# staan, dan leert BPE er merges bij die alleen in die placeholders voorkomen
# (`EFOON`, `LKAART`, `EDATUM`) en dat zijn plekken in de vocabulaire die
# nergens anders werk doen.
_PLACEHOLDER = re.compile(
    r"\[(?:NAAM|BSN|IBAN|EMAIL|TELEFOON|POSTCODE|KENTEKEN|ADRES|"
    r"GEBOORTEDATUM|BETAALKAART)\]")

RAPPORT = ROOT / "data" / "state" / "corpus_rapport.json"


def _tekens_per_bron(shards: list[Path]) -> dict[str, int]:
    """Aantal tekens per bron, uit het corpusrapport of anders geteld.

    `bouw_corpus.py` telt dit al en schrijft het weg, dus een tweede pass over
    8,4 miljard tekens is meestal niet nodig. Klopt het rapport niet bij het
    aantal shards dat er ligt, dan is het van een ander corpus en wordt er
    alsnog geteld.
    """
    try:
        rapport = json.loads(RAPPORT.read_text(encoding="utf-8"))
        if rapport.get("shards") == len(shards):
            tellen = {b: d["tekens"] for b, d in rapport["bronnen"].items()
                      if d.get("tekens")}
            if tellen:
                print(f"  tekens per bron uit {RAPPORT.name}")
                return tellen
    except (OSError, ValueError, KeyError):
        pass

    print("  tekens per bron tellen (het rapport past niet bij deze shards)...")
    tellen: dict[str, int] = {}
    for shard in shards:
        for doc in read_jsonl(shard):
            tellen[doc["source"]] = tellen.get(doc["source"], 0) + len(doc["text"])
    return tellen


def corpus_regels(doel_tekens: int = 1_200_000_000, seed: int = 20250815,
                  venster: int = 20_000):
    """Levert tekst uit alle shards, met een quotum in tekens per bron.

    Dit stond op een quotum in *documenten* en dat is de verkeerde eenheid. De
    mediane rechtspraakuitspraak is 11.396 tekens en het mediane
    Wikipedia-artikel 1.465, dus 66.666 documenten per bron leverde een stroom
    op die voor 41,9% uit rechtspraak bestond en voor 7,0% uit Wikipedia,
    terwijl `mix.py` 19,0% en 17,1% wil. Gemeten gevolg: Wikipedia is de enige
    bron waarop deze tokenizer slechter werd dan zijn voorganger (1,584 tegen
    1,547 tokens per woord), en het is meteen de bron met de hoogste
    fertiliteit. Op EuroEval is dat de verkeerde kant op, want MMLU-nl,
    SQuAD-nl en WikiLingua-nl zijn encyclopedisch en niet juridisch.

    Het quotum volgt daarom `mix.GEWICHTEN`: de tokenizer ziet de verhouding
    die het model straks ook te zien krijgt. Een bron zonder gewicht krijgt het
    kleinste gewicht dat er is, want hij zit wel in het corpus maar telt niet
    mee in de mix.

    Verder gaat er niets meer in het geheugen. De vorige versie hield élk
    document van alle shards vast om er daarna uit te trekken, en dat is 7,4 GB
    tekst op een machine met 16 GB. Nu wordt per document geloot met een kans
    die uit de teltabel volgt, en lange documenten worden op `venster` tekens
    afgekapt zodat één debat van 200.000 tekens niet zes artikelen verdringt.
    """
    from src.data.mix import GEWICHTEN

    shards = sorted(SCHOON.glob("*.jsonl.gz"))
    if not shards:
        raise SystemExit(f"Geen shards in {SCHOON}. Draai eerst scripts/bouw_corpus.py")

    beschikbaar = _tekens_per_bron(shards)
    laagste = min(GEWICHTEN.values())
    gewicht = {b: GEWICHTEN.get(b, laagste) for b in beschikbaar}
    som = sum(gewicht.values())

    # Kans per bron: hoeveel van zijn tekens er nodig zijn. Meer vragen dan er
    # is kan niet, dus dan gaat alles mee en haalt die bron zijn aandeel niet.
    kans, quotum = {}, {}
    for bron, n in beschikbaar.items():
        quotum[bron] = int(doel_tekens * gewicht[bron] / som)
        kans[bron] = min(1.0, quotum[bron] / max(n, 1))

    print(f"  quotum {doel_tekens/1e9:.2f}G tekens over {len(beschikbaar)} bronnen, "
          f"venster {venster:,} tekens per document")
    for bron in sorted(beschikbaar):
        print(f"  {bron:<16}{quotum[bron]/1e6:>9,.0f}M van "
              f"{beschikbaar[bron]/1e6:>9,.0f}M  (kans {kans[bron]:.2f})")

    rng = random.Random(seed)
    gehaald: dict[str, int] = {}
    for shard in shards:
        for doc in read_jsonl(shard):
            bron = doc["source"]
            if gehaald.get(bron, 0) >= quotum.get(bron, 0):
                continue
            if rng.random() > kans.get(bron, 0.0):
                continue
            tekst = _PLACEHOLDER.sub(" ", doc["text"])[:venster]
            gehaald[bron] = gehaald.get(bron, 0) + len(tekst)
            yield tekst

    totaal = sum(gehaald.values())
    print(f"\n  gelezen: {totaal/1e9:.2f}G tekens")
    for bron, n in sorted(gehaald.items(), key=lambda x: -x[1]):
        print(f"  {bron:<16}{n/1e6:>9,.0f}M  ({100*n/max(totaal,1):>4.1f}% van de stroom)")


def train(vocab_size: int = 32_000, doel_tekens: int = 1_200_000_000,
          min_frequency: int = 2, venster: int = 20_000) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token=None))

    # ByteLevel: elke byte is representeerbaar, dus geen <unk> ooit nodig.
    # Digits: cijfers los, zodat getallen compositioneel worden.
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.ByteLevel(add_prefix_space=True, use_regex=True),
        pre_tokenizers.Digits(individual_digits=True),
    ])
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIALE_TOKENS,
        min_frequency=min_frequency,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    print(f"Tokenizer trainen (vocab {vocab_size:,})...")
    tok.train_from_iterator(corpus_regels(doel_tekens, venster=venster),
                            trainer=trainer)

    # Elk trainingsdocument krijgt <s> ... </s> zodat het model documentgrenzen
    # leert en niet halverwege doorratelt.
    tok.post_processor = processors.TemplateProcessing(
        single=f"{BOS} $A {EOS}",
        special_tokens=[(BOS, tok.token_to_id(BOS)), (EOS, tok.token_to_id(EOS))],
    )

    UIT.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(UIT))
    print(f"\nOpgeslagen: {UIT}")
    return tok


# --------------------------------------------------------------------------
# Meten hoe goed hij is
# --------------------------------------------------------------------------

PROEFZINNEN = [
    "De arbeidsongeschiktheidsverzekering keert uit bij langdurige ziekte.",
    "Het gerechtshof verklaarde het hoger beroep niet-ontvankelijk.",
    "Ik ga even een boterham met pindakaas smeren voor onderweg.",
    "De Tweede Kamer stemde in 2024 over de wijziging van de Omgevingswet.",
    "Verzekeringsmaatschappijen moeten hun klantenbestand beter beveiligen.",
    "Wat een ongelooflijk mooie zonsondergang was dat gisteravond.",
]


def meet(tok: Tokenizer, monster_docs: int = 3000) -> dict:
    """Fertiliteit: tokens per woord. Lager is beter, en direct goedkoper."""
    print("\nCompressie op proefzinnen:")
    for z in PROEFZINNEN:
        ids = tok.encode(z, add_special_tokens=False).ids
        w = len(z.split())
        print(f"  {len(ids):>3} tokens / {w:>2} woorden = {len(ids)/w:.2f}   {z[:58]}")

    # Per bron meten en niet alleen over het geheel. Het gemiddelde verbergt
    # precies wat er mis kan gaan: de vorige tokenizer werd over alle bronnen
    # samen beter en op Wikipedia slechter, en Wikipedia is de bron waar drie
    # van de vier benchmarks uit putten. Een quotum per bron in de trainingsdata
    # heeft alleen zin als de meting hem ook per bron laat zien.
    shards = sorted(SCHOON.glob("*.jsonl.gz"))
    per_bron: dict[str, list[int]] = {}
    tokens = woorden = tekens = docs = 0
    for shard in shards:
        for doc in read_jsonl(shard):
            t = doc["text"]
            n_tok = len(tok.encode(t, add_special_tokens=False).ids)
            n_w = len(t.split())
            tokens += n_tok
            woorden += n_w
            tekens += len(t)
            docs += 1
            rij = per_bron.setdefault(doc.get("source", "?"), [0, 0, 0])
            rij[0] += n_tok
            rij[1] += n_w
            rij[2] += 1
            if docs >= monster_docs:
                break
        if docs >= monster_docs:
            break

    resultaat = {
        "vocab_size": tok.get_vocab_size(),
        "documenten_gemeten": docs,
        "tokens_per_woord": round(tokens / max(woorden, 1), 4),
        "tekens_per_token": round(tekens / max(tokens, 1), 4),
        "per_bron": {b: {"documenten": r[2],
                         "tokens_per_woord": round(r[0] / max(r[1], 1), 4)}
                     for b, r in sorted(per_bron.items())},
    }
    print(f"\nOver {docs:,} documenten uit het corpus:")
    print(f"  tokens per woord : {resultaat['tokens_per_woord']:.3f}")
    print(f"  tekens per token : {resultaat['tekens_per_token']:.3f}")
    print("\n  per bron (tokens per woord, lager is beter):")
    for bron, d in sorted(resultaat["per_bron"].items(),
                          key=lambda x: -x[1]["tokens_per_woord"]):
        print(f"    {bron:<16}{d['tokens_per_woord']:>7.3f}   "
              f"{d['documenten']:>6,} documenten")
    print("\n  Ter vergelijking: meertalige tokenizers zitten op Nederlands rond")
    print("  1.9-2.3 tokens per woord. Elke 0.1 lager is ~5% meer tekst per")
    print("  GPU-uur en per contextvenster.")
    (ROOT / "data" / "state" / "tokenizer_rapport.json").write_text(
        json.dumps(resultaat, indent=2), encoding="utf-8")
    return resultaat


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Boterham-tokenizer trainen")
    p.add_argument("--vocab", type=int, default=32_000)
    p.add_argument("--doel-tekens", type=int, default=1_200_000_000,
                   help="hoeveel tekens er in totaal doorheen gaan, verdeeld "
                        "over de bronnen naar mix.GEWICHTEN")
    p.add_argument("--venster", type=int, default=20_000,
                   help="tekens per document; langere worden afgekapt")
    p.add_argument("--alleen-meten", action="store_true")
    a = p.parse_args()

    if a.alleen_meten:
        meet(Tokenizer.from_file(str(UIT)))
    else:
        meet(train(vocab_size=a.vocab, doel_tekens=a.doel_tekens,
                   venster=a.venster))
