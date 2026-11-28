"""Finetunet een voorgetrainde Boterham op instructiedata.

Dit is een andere taak dan pretraining, en de verschillen zitten niet in de
learning rate maar in de vorm van de data.

  1. Loss alleen op het antwoord. Een instructievoorbeeld is voor 95% prompt:
     bij de extractieve vragen staat er een alinea tekst tegenover een antwoord
     van negen tokens. Train je op alles, dan is 95% van je gradient "leer deze
     rechtbankalinea's nog eens uit je hoofd" en 5% "leer antwoorden". De
     prompttokens krijgen hier label -100 en tellen niet mee.

  2. Voorbeelden hebben een lengte. Pretraining knipt een memmap in vensters van
     precies seq_len en heeft dus geen padding. Hier is de mediaan 166 tokens
     voor een vraag en 1474 voor een samenvatting, in dezelfde dataset. Een
     vaste batchgrootte betekent dan of geheugenoverschot of padding waar je
     tien keer zoveel lucht als tekst doorheen duwt. Dit script vult batches op
     tokenbudget: veel korte voorbeelden samen, lange voorbeelden alleen.

  3. Padding rechts, en geen attention mask. Het model kent alleen causale
     attention zonder mask. Dat kan hier ook: bij padding aan de rechterkant
     ziet geen enkel echt token ooit een padtoken (causaal kijkt alleen naar
     achteren), en de padposities zelf hebben label -100 en tellen niet mee.
     Links padden zou wel stuk gaan.

  4. Loss gewogen op antwoordtokens. Een micro-batch met 24 korte vragen bevat
     ruim 200 antwoordtokens, een micro-batch met een enkele samenvatting maar
     46. Het gemiddelde per micro-batch middelen zou die 46 tokens even zwaar
     laten wegen als die 200. Elke micro-batch wordt daarom gewogen met zijn
     aandeel in de antwoordtokens van de hele optimizerstap.

Draaien:

    python finetune.py                          # 3 epochs vanaf beste.pt
    python finetune.py --epochs 2 --lr 3e-5
    python finetune.py --checkpoint runs/boterham-lite/laatste.pt
    torchrun --standalone --nproc_per_node=4 finetune.py --epochs 2

Daarna meten met:

    python -m src.evaluation.evalueer runs/boterham-lite-sft/beste.pt
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import signal
import sys
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.data.common import read_jsonl  # noqa: E402
from src.model import BoterhamConfig, BoterhamForCausalLM  # noqa: E402
from src.prompt import EINDE  # noqa: E402
from src.wakker import blijf_wakker  # noqa: E402

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
DATA = ROOT / "data" / "instructie" / "instructie.jsonl.gz"
TOKENIZER = ROOT / "tokenizer" / "boterham.json"

NEGEER = -100          # ignore_index van de crossentropy in src/model.py


# --------------------------------------------------------------------------
# Meer dan een GPU
# --------------------------------------------------------------------------

def _verdeling() -> tuple[int, int, int, bool]:
    """(globale rang, lokale rang, wereldgrootte, is hoofdproces)."""
    rang = int(os.environ.get("RANK", 0))
    lokaal = int(os.environ.get("LOCAL_RANK", 0))
    wereld = int(os.environ.get("WORLD_SIZE", 1))
    return rang, lokaal, wereld, rang == 0


RANG, LOKALE_RANG, WERELD, HOOFD = _verdeling()


def zeg(*args, **kwargs):
    """Houd console en log leesbaar: alleen rang nul schrijft tekst."""
    if HOOFD:
        print(*args, **kwargs)


def verdeel_batches(batches: list[np.ndarray], rang: int = RANG,
                    wereld: int = WERELD) -> list[np.ndarray]:
    """Geeft iedere DDP-rang een disjunct, deterministisch deel."""
    return batches[rang::wereld]


def optimizerstappen(epochs: float, batches_per_epoch: int, grad_accum: int,
                     wereld: int = WERELD) -> int:
    """Zelfde epochbudget ongeacht het aantal parallelle GPU's."""
    return max(int(epochs * batches_per_epoch / (grad_accum * wereld)), 1)


def ddp_lossfactor(antwoordtokens: int, globale_antwoordtokens: float,
                   wereld: int = WERELD) -> float:
    """Compenseert dat DDP gradienten middelt in plaats van optelt."""
    return antwoordtokens * wereld / max(globale_antwoordtokens, 1.0)


@dataclass
class FinetuneConfig:
    checkpoint: str = "runs/boterham-lite/beste.pt"
    data: str = str(DATA)
    naam: str = "boterham-lite-sft"
    max_len: int = 2048           # gelijk aan max_position_embeddings van lite
    # Tokens per micro-batch, inclusief padding. Dit is de VRAM-knop.
    #
    # Hier stond eerder 2.048 met de redenering dat compileren onmogelijk is,
    # want elke batch heeft een andere vorm en dan compileert hij zich suf. Dat
    # klopt voor `torch.compile(model)` en niet voor `dynamic=True`: de lengtes
    # zijn al op 64 afgerond, dus het zijn er hooguit 32, en met dynamische
    # vormen compileert hij daar één kernel voor. Gemeten met
    # scripts/bench_finetune.py op de 4060 (8,6 GB), grad_accum 32, over de
    # echte lengteverdeling van instructie.jsonl.gz:
    #
    #     budget   eager              gecompileerd
    #     2.048     4.534 tok/s 4,29G   8.125 tok/s 2,96G
    #     3.072     6.569 tok/s 5,53G  13.676 tok/s 3,50G
    #     4.096         -             15.668 tok/s 4,06G
    #     6.144         -             17.353 tok/s 5,14G   <- hier
    #     8.192         -              9.799 tok/s 6,23G   (hercompilaties)
    #
    # Dat is 3,8x, en het meeste ervan komt doordat inductor de cast naar fp32
    # in `_verlies` invouwt: eager materialiseert daar een [tokens, vocab]-kopie
    # in fp32 en houdt die vast tot de backward. Vandaar dat gecompileerd bij
    # hetzelfde budget minder geheugen gebruikt in plaats van meer.
    micro_tokens: int = 6144
    max_micro_batch: int = 32
    bucket: int = 64              # padlengtes afronden, zie maak_batches
    grad_accum: int = 11          # 11 x 6144 = 68k tokens per optimizerstap
    compile: bool = True
    epochs: float = 3.0
    lr: float = 5e-5
    min_lr_frac: float = 0.05
    warmup_frac: float = 0.03
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    val_frac: float = 0.02
    val_max: int = 1000
    eval_every: int = 100
    log_every: int = 10
    grad_checkpoint: bool = False
    # "adamw8bit" houdt de twee momenten in 8 bit (bitsandbytes). Nodig voor
    # 0,5B op de 4060: gewone AdamW kost 4 bytes gewicht + 4 gradient + 8
    # momenten per parameter, 7,8 GB voor 488M parameters, en de kaart heeft
    # er 8. Met 8-bit momenten is dat 5,9 GB plus activaties.
    optimizer: str = "adamw"
    # Standaard aan: zie de melding in de trainlus.
    stop_bij_uitwijken: bool = True
    # Stoppen na zoveel evaluaties op rij zonder nieuwe beste val-loss. Nul is
    # uit. Een SFT-ronde op een vaste set kan overfitten zonder dat de
    # train-loss het laat zien; dan is doortrainen alleen verbranden van uren.
    geduld: int = 0
    # Waarop `beste.pt` en `geduld` kiezen. "taak" is het gemiddelde van de
    # loss per taak, elke taak even zwaar; "token" is de loss over alle
    # antwoordtokens samen. Tot 22-10-2026 was het "token", en dan beslissen
    # de taken met lange antwoorden: in ronde 3 bleef die maat vanaf stap 100
    # vlak (0,7465 tot 0,7488) omdat samenvatten en wikifeit niet bewogen,
    # terwijl rag van 0,069 naar 0,028 en onthouding van 0,423 naar 0,393
    # zakte. De run stopte op stap 500 van 1.213 en `beste.pt` was stap 100.
    # Het taakgemiddelde daalde in diezelfde run bij elke evaluatie, van
    # 0,4647 naar 0,4556.
    stopmaat: str = "taak"
    seed: int = 20250815


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

class InstructieSet:
    """Alle voorbeelden getokeniseerd, plat in een array.

    Per voorbeeld bewaren we waar het begint, hoe lang het is, en hoeveel
    tokens daarvan prompt zijn. Meer is er niet nodig: de scheiding tussen
    prompt en antwoord is precies de scheiding tussen wat gemaskeerd wordt en
    waar de loss op loopt.
    """

    def __init__(self, ids: np.ndarray, offsets: np.ndarray, lengtes: np.ndarray,
                 promptlen: np.ndarray, taken: np.ndarray, taaknamen: list[str],
                 groepen: np.ndarray | None = None):
        self.ids = ids
        self.offsets = offsets
        self.lengtes = lengtes
        self.promptlen = promptlen
        self.taken = taken
        self.taaknamen = taaknamen
        # De groep waar een voorbeeld bij hoort: het brondocument, het feit, de
        # som. Voorbeelden uit dezelfde groep lijken sterk op elkaar en horen
        # daarom niet aan weerszijden van de val-split te belanden. Zonder
        # groep is elk voorbeeld zijn eigen groep en verandert er niets.
        self.groepen = (np.arange(len(lengtes), dtype=np.int64)
                        if groepen is None else groepen)
        self.antwoordtokens = lengtes.astype(np.int64) - promptlen

    def __len__(self) -> int:
        return len(self.lengtes)

    def rij(self, i: int) -> np.ndarray:
        return self.ids[self.offsets[i]:self.offsets[i] + self.lengtes[i]]

    def deel(self, index: np.ndarray) -> "InstructieSet":
        return InstructieSet(self.ids, self.offsets[index], self.lengtes[index],
                             self.promptlen[index], self.taken[index], self.taaknamen,
                             self.groepen[index])


def _knip(p: list[int], a: list[int], max_len: int) -> tuple[list[int], list[int]]:
    """Past een te lang voorbeeld in het contextvenster.

    Het antwoord wordt eerst begrensd, want een half antwoord leren is erger dan
    een korter antwoord leren. Wat de prompt daarna te veel is gaat uit het
    midden weg: de kop van de prompt draagt de instructie, en de staart draagt
    de vraag plus het <|boterham|>-token waar het model op moet reageren. Een
    van beide weggooien maakt het voorbeeld onbruikbaar.
    """
    a = a[:max_len // 2]
    ruimte = max_len - 1 - len(a)          # -1 voor het <s>-token vooraan
    if len(p) > ruimte:
        staart = min(64, ruimte // 4)
        p = p[:ruimte - staart] + p[-staart:]
    return p, a


# Hoeveel voorbeelden er per keer door de tokenizer gaan. Staat hier als
# modulewaarde zodat scripts/test_laad.py hem kan verzetten: dezelfde data door
# blokken van 137 moet exact dezelfde arrays geven als door blokken van 20.000.
TOKENISEER_BLOK = 20_000


def _groepcode(naam: str) -> int:
    """Groepsnaam naar een geheel getal, stabiel over runs heen.

    `hash()` kan hier niet: die is per proces gezouten, en de codes gaan mee de
    cache in. crc32 is 32 bits en botst dus af en toe; het gevolg van een
    botsing is dat twee onverwante voorbeelden aan dezelfde kant van de split
    komen, en dat is precies wat deze functie wil bereiken. Onschadelijk dus.
    """
    return zlib.crc32(naam.encode("utf-8"))


def splits_op_groep(data: "InstructieSet", n_val: int,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(val, train) indices, waarbij geen groep aan beide kanten staat.

    Waarom dit niet op rij mag. `geenkennis` maakt duizenden voorbeelden met
    hetzelfde antwoord, `kennis` twaalf formuleringen per feit, en
    `qa_en_onthouding` meerdere vragen uit dezelfde alinea. Bij een willekeurige
    trekking heeft vrijwel elk val-voorbeeld een bijna-tweeling in train, en dan
    meet de val-loss of het model die tweeling herkent in plaats van of het de
    taak kan. Gemeten aan de kennis-taak: de score was memoriseren, niet kennen.

    Groepen trekken en niet rijen kost precisie in de omvang van de val-set,
    want een groep kan meerdere voorbeelden bevatten. Er wordt daarom net zo
    lang een groep bijgeteld tot `n_val` gehaald is.
    """
    groepen = data.groepen
    uniek, aantallen = np.unique(groepen, return_counts=True)
    volgorde = rng.permutation(len(uniek))
    # Net zolang groepen erbij tot `n_val` gehaald is. Met de cumulatieve som
    # is dat één zoekactie in plaats van een lus over een half miljoen rijen.
    grens = int(np.searchsorted(np.cumsum(aantallen[volgorde]), n_val) + 1)
    gekozen = uniek[volgorde[:grens]]
    val_masker = np.isin(groepen, gekozen)
    alles = np.arange(len(data))
    return alles[val_masker], alles[~val_masker]


def laad_data(pad: Path, tok: Tokenizer, max_len: int, cache: bool = True) -> InstructieSet:
    bron = Path(pad)
    if not bron.exists():
        raise SystemExit(f"Geen {bron}. Draai eerst python -m src.data.bouw_instructie")

    # De tokenizer hoort in de sleutel. Zonder dat blijft een cache uit een
    # vorige tokenizer geldig lijken terwijl elke token-id verschoven is, en dan
    # traint hij stilzwijgend op onzin. Dat kan hier echt gebeuren: het corpus
    # groeit, dus de tokenizer wordt opnieuw gebouwd.
    tk = TOKENIZER.stat()
    stempel = (f"{bron.stat().st_size}-{int(bron.stat().st_mtime)}-{max_len}"
               f"-{tk.st_size}-{int(tk.st_mtime)}")
    # De naam van de bron hoort in het pad: met één gedeelde cache per map
    # overschreven twee datasets elkaars cache bij elke wissel.
    cachepad = bron.with_name(f"getokend-{bron.name.split('.')[0]}-{max_len}.npz")
    if cache and cachepad.exists():
        z = np.load(cachepad, allow_pickle=False)
        if str(z["stempel"]) == stempel and "groepen" in z:
            print(f"  data       : uit cache ({cachepad.name})")
            return InstructieSet(z["ids"], z["offsets"], z["lengtes"], z["promptlen"],
                                 z["taken"], [str(t) for t in z["taaknamen"]],
                                 z["groepen"])

    print(f"  data       : {bron.name} tokeniseren...")

    # In blokken, en niet in een keer. `encode_batch` geeft per voorbeeld een
    # Encoding terug met ids, tokens, offsets, type_ids, attention_mask en nog
    # twee lijsten, en dat is een veelvoud van de token-ids die we ervan
    # overhouden. Over de hele set tegelijk liep dit op 18-08-2026 op tot 12,1
    # GB privegeheugen op een machine met 16 GB: daarna stond het proces een
    # kwartier met de pagefile te wisselen op 1,4 kern in plaats van te rekenen,
    # met de GPU op 0%. Per blok blijft de piek onder een gigabyte, en het is
    # niet langzamer, want `encode_batch` parallelliseert binnen het blok net zo
    # goed.
    #
    # Deze stap is verder identiek aan de vorige versie: dezelfde volgorde,
    # dezelfde knipregel, dezelfde arrays. Bewaakt door scripts/test_laad.py.
    bos = tok.token_to_id("<s>")
    blokken: list[np.ndarray] = []
    lengtes: list[int] = []
    promptlen: list[int] = []
    taakidx: list[int] = []
    taakcode: dict[str, int] = {}
    groepidx: list[int] = []
    geknipt = 0

    def _verwerk(prompts: list[str], antwoorden: list[str], taken: list[str],
                 groepen: list[int]) -> None:
        nonlocal geknipt
        enc_p = tok.encode_batch(prompts, add_special_tokens=False)
        enc_a = tok.encode_batch(antwoorden, add_special_tokens=False)
        stukken = []
        for p_enc, a_enc, taak, groep in zip(enc_p, enc_a, taken, groepen):
            p, a = list(p_enc.ids), list(a_enc.ids)
            if 1 + len(p) + len(a) > max_len:
                p, a = _knip(p, a, max_len)
                geknipt += 1
            if not a:
                continue
            stukken.append(np.array([bos] + p + a, dtype=np.int32))
            lengtes.append(1 + len(p) + len(a))
            promptlen.append(1 + len(p))
            taakidx.append(taakcode.setdefault(taak, len(taakcode)))
            groepidx.append(groep)
        if stukken:
            blokken.append(np.concatenate(stukken))

    prompts, antwoorden, taken, groepen = [], [], [], []
    for rij, v in enumerate(read_jsonl(bron)):
        prompts.append(v["prompt"])
        antwoorden.append(v["antwoord"])
        taken.append(v.get("taak", "?"))
        # Een voorbeeld zonder `groep` krijgt zijn rijnummer, en is dus alleen
        # met zichzelf verwant. Dat is precies het oude gedrag, dus generatoren
        # die nog geen groep meegeven veranderen niets aan de split. Het getal
        # is negatief zodat het nooit botst met een crc32 van een groepsnaam.
        g = v.get("groep")
        groepen.append(_groepcode(g) if g else -(rij + 1))
        if len(prompts) >= TOKENISEER_BLOK:
            _verwerk(prompts, antwoorden, taken, groepen)
            prompts, antwoorden, taken, groepen = [], [], [], []
    if prompts:
        _verwerk(prompts, antwoorden, taken, groepen)

    # De codes zijn per blok uitgedeeld in volgorde van binnenkomst, en de rest
    # van het script gaat uit van alfabetische taaknamen. Omnummeren kan pas hier,
    # want welke taken er zijn weet je pas na het laatste blok.
    taaknamen = sorted(taakcode)
    hernummer = np.empty(len(taakcode), dtype=np.int8)
    for naam, code in taakcode.items():
        hernummer[code] = taaknamen.index(naam)
    taken_arr = hernummer[np.array(taakidx, dtype=np.int64)]

    ids = np.concatenate(blokken)
    lengtes = np.array(lengtes, dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(lengtes[:-1])]).astype(np.int64)
    set_ = InstructieSet(ids, offsets, lengtes, np.array(promptlen, dtype=np.int32),
                         taken_arr, taaknamen,
                         np.array(groepidx, dtype=np.int64))

    if geknipt:
        print(f"               {geknipt:,} van {len(set_):,} voorbeelden ingekort "
              f"tot {max_len} tokens")
    if cache:
        np.savez(cachepad, stempel=stempel, ids=ids, offsets=offsets, lengtes=lengtes,
                 promptlen=set_.promptlen, taken=set_.taken,
                 taaknamen=np.array(taaknamen), groepen=set_.groepen)
    return set_


def _bucket(lengte: int, stap: int) -> int:
    """Rondt een rijlengte af naar boven op een veelvoud van `stap`.

    Zonder dit heeft vrijwel elke micro-batch een eigen vorm. De caching
    allocator van CUDA houdt per vorm blokken vast en geeft ze niet meteen
    terug, dus de gereserveerde ruimte kruipt omhoog tot Windows stilletjes
    naar systeem-RAM uitwijkt. Met afronding op 64 zijn er hooguit 32
    verschillende vormen en worden diezelfde blokken telkens hergebruikt. Het
    kost een paar procent extra padding en dat is het waard.
    """
    return ((lengte + stap - 1) // stap) * stap


def maak_batches(data: InstructieSet, cfg: FinetuneConfig, rng: np.random.Generator,
                 blok: int = 4096) -> list[np.ndarray]:
    """Groepeert voorbeelden van vergelijkbare lengte in micro-batches.

    Eerst schudden, dan per blok van 4096 op lengte sorteren, dan vullen tot het
    tokenbudget vol is. Zo staat er in een batch weinig padding zonder dat de
    volgorde over epochs heen vastligt: alleen binnen zo'n blok liggen de
    lengtes bij elkaar, en welk voorbeeld in welk blok valt verschilt elke keer.
    """
    volgorde = rng.permutation(len(data))
    batches = []
    for start in range(0, len(volgorde), blok):
        deel = volgorde[start:start + blok]
        deel = deel[np.argsort(data.lengtes[deel], kind="stable")]
        huidig, langste = [], 0
        for i in deel:
            nieuw = max(langste, _bucket(int(data.lengtes[i]), cfg.bucket))
            if huidig and (nieuw * (len(huidig) + 1) > cfg.micro_tokens
                           or len(huidig) >= cfg.max_micro_batch):
                batches.append(np.array(huidig))
                huidig, nieuw = [], _bucket(int(data.lengtes[i]), cfg.bucket)
            huidig.append(i)
            langste = nieuw
        if huidig:
            batches.append(np.array(huidig))
    rng.shuffle(batches)
    return batches


def naar_tensor(data: InstructieSet, batch: np.ndarray, pad_id: int, device: str,
                bucket: int = 64):
    """Bouwt x en y voor een micro-batch.

    y[t] is het token dat op positie t voorspeld moet worden, dus ids[t+1]. De
    loss hoort te lopen vanaf de eerste antwoordpositie: het laatste prompttoken
    (<|boterham|> gevolgd door een regeleinde) is de plek waar het model zijn
    eerste antwoordtoken moet produceren, en die telt dus wel mee.
    """
    b = len(batch)
    lengte = _bucket(int(data.lengtes[batch].max()), bucket)
    x = np.full((b, lengte), pad_id, dtype=np.int64)
    y = np.full((b, lengte), NEGEER, dtype=np.int64)
    antwoordtokens = 0
    for r, i in enumerate(batch):
        rij = data.rij(i).astype(np.int64)
        n, pl = len(rij), int(data.promptlen[i])
        x[r, :n] = rij
        y[r, pl - 1:n - 1] = rij[pl:]
        antwoordtokens += n - pl
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    if device.startswith("cuda"):
        xt = xt.pin_memory().to(device, non_blocking=True)
        yt = yt.pin_memory().to(device, non_blocking=True)
    else:
        xt, yt = xt.to(device), yt.to(device)
    return xt, yt, antwoordtokens


# --------------------------------------------------------------------------
# Learning rate
# --------------------------------------------------------------------------

def herkomst(cfg: FinetuneConfig) -> dict:
    """Wat er nodig is om deze run later na te doen: code, data, omgeving."""
    import hashlib
    import platform
    import subprocess

    def _git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return "?"

    data = Path(cfg.data) if Path(cfg.data).is_absolute() else ROOT / cfg.data
    h = hashlib.sha256()
    with open(data, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return {"git_commit": _git("rev-parse", "HEAD"),
            "git_schoon": _git("status", "--porcelain", "--untracked-files=no") == "",
            "data_sha256": h.hexdigest(), "data_bytes": data.stat().st_size,
            "tokenizer_bytes": TOKENIZER.stat().st_size,
            "torch": torch.__version__, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def stroom(train: "InstructieSet", cfg: FinetuneConfig, overslaan: int = 0):
    """Eigen, niet-overlappend deel van elke geschudde epoch per rang.

    `overslaan` is het aantal micro-batches dat deze rang al gezien heeft. Bij
    hervatten moet de stroom daar verder, en niet vooraan: tot 21-10-2026
    begon een hervatte run de epoch opnieuw, zodat een run in stukken steeds
    dezelfde eerste batches zag en de staart van de epoch nooit. De volgorde
    ligt per epoch vast op de seed, dus doorspoelen geeft exact dezelfde reeks.
    """
    epoch = 0
    while True:
        batches = verdeel_batches(
            maak_batches(train, cfg, np.random.default_rng(cfg.seed + 100 + epoch)))
        if overslaan >= len(batches):
            overslaan -= len(batches)
        else:
            for batch in batches[overslaan:]:
                yield batch, epoch
            overslaan = 0
        epoch += 1


def leerpercentage(stap: int, totaal: int, cfg: FinetuneConfig) -> float:
    """Warmup en daarna cosine. Anders dan bij pretraining is hier wel cosine
    het juiste schema: het aantal stappen ligt vast zodra je epochs kiest, dus
    er valt niets te verlengen, en een afgebouwde learning rate aan het eind
    scheelt merkbaar op een run van een paar honderd stappen."""
    warmup = max(int(totaal * cfg.warmup_frac), 10)
    if stap < warmup:
        return cfg.lr * (stap + 1) / warmup
    voortgang = min((stap - warmup) / max(totaal - warmup, 1), 1.0)
    coef = 0.5 * (1 + math.cos(math.pi * voortgang))
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * coef)


# --------------------------------------------------------------------------
# Evaluatie
# --------------------------------------------------------------------------

@torch.no_grad()
def evalueer(model, data: InstructieSet, batches, pad_id: int, device: str,
             autocast, bucket: int = 64):
    """Loss per taak, gewogen op antwoordtokens.

    Uitgesplitst, want een gemiddelde verbergt precies wat we willen weten. De
    onthoudingsvoorbeelden hebben een antwoord van zes tokens dat altijd
    hetzelfde is; die loss zakt binnen honderd stappen naar bijna nul en trekt
    het gemiddelde omlaag terwijl samenvatten nog nergens is.
    """
    model.eval()
    som = np.zeros(len(data.taaknamen))
    tel = np.zeros(len(data.taaknamen))
    for batch in batches:
        x, y, _ = naar_tensor(data, batch, pad_id, device, bucket)
        with autocast:
            logits = model(x)["logits"]
        verlies = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)).float(), y.reshape(-1),
            ignore_index=NEGEER, reduction="none").view(y.shape)
        per_rij = verlies.sum(dim=1).double().cpu().numpy()
        n_per_rij = (y != NEGEER).sum(dim=1).cpu().numpy()
        for r, i in enumerate(batch):
            t = int(data.taken[i])
            som[t] += per_rij[r]
            tel[t] += n_per_rij[r]
    model.train()
    per_taak = {naam: som[t] / max(tel[t], 1)
                for t, naam in enumerate(data.taaknamen) if tel[t]}
    return float(som.sum() / max(tel.sum(), 1)), per_taak


# --------------------------------------------------------------------------
# Trainen
# --------------------------------------------------------------------------

def finetune(cfg: FinetuneConfig, hervat: bool = True) -> float:
    torch.manual_seed(cfg.seed + RANG)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if WERELD > 1:
        if device != "cuda":
            raise SystemExit("Meerdere rangen zonder CUDA heeft geen zin.")
        torch.cuda.set_device(LOKALE_RANG)
        device = f"cuda:{LOKALE_RANG}"
        dist.init_process_group(backend="nccl")
    uitvoer = RUNS / cfg.naam
    uitvoer.mkdir(parents=True, exist_ok=True)
    wakker = blijf_wakker("finetuning")

    is_cuda = device.startswith("cuda")
    bf16 = is_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    autocast = (torch.amp.autocast("cuda", dtype=dtype) if is_cuda
                else torch.amp.autocast("cpu", enabled=False))
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    ck_pad = Path(cfg.checkpoint)
    if not ck_pad.is_absolute():
        ck_pad = ROOT / ck_pad
    if not ck_pad.exists():
        raise SystemExit(f"Geen checkpoint {ck_pad}. Train eerst met train.py.")
    basis = torch.load(ck_pad, map_location="cpu", weights_only=False)
    basis_stap = basis.get("stap", 0)

    zeg(f"\n{'='*70}")
    zeg(f"BOTERHAM FINETUNING  |  {cfg.naam}")
    zeg(f"{'='*70}")
    zeg(f"  hardware   : {torch.cuda.get_device_name(LOKALE_RANG) if device.startswith('cuda') else 'CPU'}"
          f" | {dtype if device.startswith('cuda') else 'fp32'}")
    zeg(f"  basis      : {ck_pad.relative_to(ROOT) if ck_pad.is_relative_to(ROOT) else ck_pad}"
          f" | stap {basis_stap:,} | val-loss {basis.get('val_loss', float('nan')):.4f}")

    model = BoterhamForCausalLM(BoterhamConfig(**basis["model_config"])).to(device)
    model.load_state_dict(basis["model"])
    # laatste.pt draagt ook de twee AdamW-momenten mee, en dat is bij dit model
    # 800 MB systeemgeheugen dat verder nergens voor nodig is.
    del basis["model"]
    basis.pop("optimizer", None)
    if cfg.grad_checkpoint:
        model.enable_gradient_checkpointing()
    zeg(f"  model      : {model.num_parameters()/1e6:.1f}M params")

    tok = Tokenizer.from_file(str(TOKENIZER))
    # De tokenizer mag geen id's kunnen maken die het model niet kent. Dat kan
    # sinds 18-08-2026 echt gebeuren: `scripts/voeg_denktokens_toe.py` zet
    # <|denken|> en <|einde_denken|> op 32000 en 32001, en een checkpoint van
    # daarvoor heeft 32000 rijen. Zonder deze controle valt dat om als een
    # CUDA-fout ergens in de eerste batch, en die fout wijst nergens naar.
    if tok.get_vocab_size() > model.config.vocab_size:
        raise SystemExit(
            f"\n  De tokenizer heeft {tok.get_vocab_size():,} tokens en dit "
            f"checkpoint {model.config.vocab_size:,}.\n"
            f"  Vergroot het checkpoint eerst:\n"
            f"    python scripts/voeg_denktokens_toe.py --checkpoint {ck_pad}")
    pad_id = tok.token_to_id("<pad>")
    einde_id = tok.token_to_id(EINDE)
    if einde_id is None:
        raise SystemExit(f"De tokenizer kent {EINDE} niet. Bouw hem opnieuw.")

    # Zonder cache tokeniseert elk proces anders tegelijk hetzelfde bestand en
    # schrijft het naar hetzelfde npz-pad. Rang nul bouwt hem; de rest wacht en
    # leest daarna de complete cache. Bij een bestaande cache kost dit alleen
    # een barrier.
    if WERELD > 1:
        if HOOFD:
            data = laad_data(Path(cfg.data), tok, cfg.max_len)
        dist.barrier()
        if not HOOFD:
            data = laad_data(Path(cfg.data), tok, cfg.max_len)
    else:
        data = laad_data(Path(cfg.data), tok, cfg.max_len)
    rng = np.random.default_rng(cfg.seed)
    n_val = min(int(len(data) * cfg.val_frac), cfg.val_max)
    val_i, train_i = splits_op_groep(data, n_val, rng)
    val = data.deel(val_i)
    train = data.deel(train_i)
    n_groepen = len(np.unique(data.groepen))
    zeg(f"  split      : op groep ({n_groepen:,} groepen); geen val-voorbeeld "
          f"heeft een tweeling in train")

    val_batches = maak_batches(val, cfg, np.random.default_rng(cfg.seed + 1))
    per_taak_n = {naam: int((train.taken == t).sum())
                  for t, naam in enumerate(train.taaknamen)}
    zeg(f"  voorbeelden: {len(train):,} train / {len(val):,} val   "
          + "  ".join(f"{n}={a:,}" for n, a in per_taak_n.items()))
    zeg(f"  tokens     : {int(train.lengtes.sum())/1e6:.1f}M totaal, waarvan "
          f"{int(train.antwoordtokens.sum())/1e6:.2f}M antwoord "
          f"({100*train.antwoordtokens.sum()/train.lengtes.sum():.1f}% telt mee "
          f"voor de loss)")

    proef = maak_batches(train, cfg, np.random.default_rng(cfg.seed))
    gevuld = sum(_bucket(int(train.lengtes[b].max()), cfg.bucket) * len(b) for b in proef)
    echt = int(train.lengtes.sum())
    per_epoch = len(proef)
    max_steps = optimizerstappen(cfg.epochs, per_epoch, cfg.grad_accum)
    zeg(f"  batches    : {per_epoch:,} micro-batches per epoch van "
          f"{cfg.micro_tokens} tokens, {100*(gevuld-echt)/gevuld:.1f}% padding")
    zeg(f"  budget     : {cfg.epochs:g} epochs = {max_steps:,} optimizerstappen "
          f"van {cfg.grad_accum} micro-batches x {WERELD} GPU's")
    zeg(f"  lr         : {cfg.lr:.1e} met cosine tot "
          f"{cfg.lr*cfg.min_lr_frac:.1e}, warmup {max(int(max_steps*cfg.warmup_frac),10)} stappen")
    zeg(f"  slaapstand : {'geblokkeerd zolang deze run draait' if wakker else 'niet geblokkeerd'}")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]
    groepen = [{"params": decay, "weight_decay": cfg.weight_decay},
               {"params": rest, "weight_decay": 0.0}]
    if cfg.optimizer == "adamw8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(groepen, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=1e-8)
    else:
        opt = torch.optim.AdamW(groepen, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
                                eps=1e-8, fused=is_cuda)
    zeg(f"  optimizer  : {cfg.optimizer}")

    stap = 0
    beste_val = float("inf")
    zonder_winst = 0
    laatste_pad = uitvoer / "laatste.pt"
    if hervat and laatste_pad.exists():
        ck = torch.load(laatste_pad, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        stap = ck["stap"]
        # Een beste waarde in een andere maat is niet te vergelijken; dan
        # begint de telling opnieuw. Checkpoints van voor de stopmaat zijn
        # op tokens gekozen.
        if (ck.get("config") or {}).get("stopmaat", "token") == cfg.stopmaat:
            beste_val = ck.get("beste_val", float("inf"))
            zonder_winst = ck.get("zonder_winst", 0)
        zeg(f"  hervat     : stap {stap:,}, beste val-loss {beste_val:.4f}, data vanaf "
            f"micro-batch {stap * cfg.grad_accum:,} van deze rang")
    zeg(f"  beste.pt   : laagste val-loss per {cfg.stopmaat}"
        + (" (gemiddelde over de taken, elke taak even zwaar)" if cfg.stopmaat == "taak" else ""))
    if cfg.geduld:
        zeg(f"  stoppen    : na {cfg.geduld} evaluaties zonder nieuwe beste val-loss")

    # Compileren gebeurt ná het hervatten, want de wrapper zet `_orig_mod.` voor
    # elke sleutel en dan past een state_dict van een vorige run niet meer.
    #
    # `kaal` blijft het echte model: dat is wat opgeslagen wordt en wat de
    # evaluatie gebruikt. De eval vraagt de logits op in plaats van de loss en
    # is dus een andere graaf; die door dezelfde compilatie halen levert een
    # tweede set vormen op voor twee seconden werk per evaluatie.
    kaal = model
    if cfg.compile and is_cuda:
        # Net als in train.py: torch.compile is lui en klapt pas bij de eerste
        # forward, meestal op een kapotte triton-installatie. Dus hier forceren,
        # zodat het niet halverwege de run alsnog misgaat.
        try:
            model = torch.compile(model, dynamic=True)
            proef = torch.zeros((2, 64), dtype=torch.long, device=device)
            proef_doel = torch.zeros_like(proef)
            with autocast:
                model(proef, labels=proef_doel)["loss"].backward()
            model.zero_grad(set_to_none=True)
            zeg("  compile    : aan (dynamic=True)")
        except Exception as e:
            model = kaal
            model.zero_grad(set_to_none=True)
            torch._dynamo.reset()
            reden = str(e).strip().splitlines()[-1][:70] if str(e).strip() else type(e).__name__
            zeg(f"  compile    : uit, valt terug op eager ({reden})")

    # Eerst het model compileren en pas daarna de DDP-wrapper plaatsen. Zo kan
    # inductor de volledige laagstapel zien, terwijl DDP alleen de gradienten
    # na de laatste microbatch synchroniseert.
    if WERELD > 1:
        model = DDP(model, device_ids=[LOKALE_RANG], gradient_as_bucket_view=True)
        zeg(f"  verdeling  : {WERELD} rangen (DDP, nccl)")

    logboek = uitvoer / "log.csv"
    nieuw = not logboek.exists()
    log = (open(logboek, "a", newline="", encoding="utf-8") if HOOFD
           else open(os.devnull, "w", newline="", encoding="utf-8"))
    schrijver = csv.writer(log)
    if nieuw:
        schrijver.writerow(["stap", "epoch", "train_loss", "val_loss", "lr",
                            "tokens_per_sec", "vram_gb", "seconden"])
    # max_steps volgt uit epochs maal het aantal batches, dus het staat niet in
    # de dataclass. status.py heeft het wel nodig om voortgang te tonen.
    if HOOFD:
        (uitvoer / "config.json").write_text(
            json.dumps({**asdict(cfg), "max_steps": max_steps,
                        "batches_per_epoch": per_epoch,
                        "wereldgrootte": WERELD, "herkomst": herkomst(cfg)},
                       indent=2), encoding="utf-8")

    stoppen = {"nu": False}

    def _stop(*_):
        zeg("\n  onderbreking ontvangen, checkpoint wegschrijven...")
        stoppen["nu"] = True
    signal.signal(signal.SIGINT, _stop)

    def bewaar(naam: str, val_loss: float, met_optimizer: bool = True):
        if not HOOFD:
            return
        staat = {"model": kaal.state_dict(), "stap": stap, "beste_val": beste_val,
                 "zonder_winst": zonder_winst,
                 "val_loss": val_loss, "config": asdict(cfg),
                 "model_config": asdict(kaal.config),
                 "sft": True, "eos_token_id": einde_id,
                 "basis_checkpoint": str(cfg.checkpoint), "basis_stap": basis_stap}
        if met_optimizer:
            staat["optimizer"] = opt.state_dict()
        # Eerst naast het doel schrijven en dan omwisselen. Valt de laptop
        # halverwege het schrijven uit, dan blijft het vorige checkpoint heel
        # in plaats van een half bestand dat bij hervatten niet laadt.
        tijdelijk = uitvoer / f"{naam}.tmp"
        torch.save(staat, tijdelijk)
        os.replace(tijdelijk, uitvoer / naam)

    bron = stroom(train, cfg, overslaan=stap * cfg.grad_accum)

    # Een nulmeting voordat er iets veranderd is. Zonder dat getal weet je aan
    # het eind niet of de finetuning 0,3 of 1,3 heeft opgeleverd, en juist bij
    # onthouding is dat het hele punt: het basismodel heeft dat antwoord nog
    # nooit gezien.
    if stap == 0 and HOOFD:
        nul, nul_taak = evalueer(kaal, val, val_batches, pad_id, device, autocast, cfg.bucket)
        zeg(f"\n  vooraf     : val-loss {nul:.4f}   "
              + "  ".join(f"{n}={v:.3f}" for n, v in sorted(nul_taak.items())))
    if WERELD > 1:
        dist.barrier()

    zeg(f"\n{'stap':>7} {'loss':>8} {'val':>8} {'lr':>9} {'tok/s':>9} "
          f"{'VRAM':>7} {'voortgang':>10}")
    zeg("-" * 70)

    kaal.train()
    t0 = time.time()
    t_venster = time.time()
    loss_som = tokens_venster = 0.0
    laatste_val = float("nan")
    epoch = 0
    vram_totaal = (torch.cuda.get_device_properties(LOKALE_RANG).total_memory / 1e9
                   if is_cuda else 0)
    gewaarschuwd = {"ja": False}

    while stap < max_steps and not stoppen["nu"]:
        lr = leerpercentage(stap, max_steps, cfg)
        for g in opt.param_groups:
            g["lr"] = lr

        # Eerst de hele stap verzamelen: pas als je alle micro-batches hebt weet
        # je hoeveel antwoordtokens er in deze stap zitten, en dat is de noemer
        # waarmee elke micro-batch gewogen moet worden.
        groep = []
        for _ in range(cfg.grad_accum):
            batch, epoch = next(bron)
            groep.append(batch)
        n_lokaal = sum(int(train.antwoordtokens[b].sum()) for b in groep)
        if WERELD > 1:
            n_globaal_t = torch.tensor(float(n_lokaal), device=device)
            dist.all_reduce(n_globaal_t, op=dist.ReduceOp.SUM)
            n_globaal = float(n_globaal_t.item())
        else:
            n_globaal = float(n_lokaal)

        opt.zero_grad(set_to_none=True)
        micro_som = None
        for micro, batch in enumerate(groep):
            x, y, n_i = naar_tensor(train, batch, pad_id, device, cfg.bucket)
            laatste_micro = micro == len(groep) - 1
            sync = (contextlib.nullcontext() if WERELD == 1 or laatste_micro
                    else model.no_sync())
            with sync:
                with autocast:
                    # DDP middelt gradienten over de rangen. De factor WERELD
                    # maakt daar een globale, per-antwoordtoken gewogen loss
                    # van, ook als de rangen verschillende antwoordlengtes
                    # hebben.
                    verlies = (model(x, labels=y)["loss"]
                               * ddp_lossfactor(n_i, n_globaal))
                verlies.backward()
            micro_som = verlies.detach() if micro_som is None else micro_som + verlies.detach()
            tokens_venster += x.numel()

        torch.nn.utils.clip_grad_norm_(kaal.parameters(), cfg.grad_clip)
        opt.step()
        stap += 1
        loss_som += float(micro_som)

        if stap % cfg.log_every == 0:
            dt = time.time() - t_venster
            vram = torch.cuda.max_memory_allocated() / 1e9 if is_cuda else 0
            if WERELD > 1:
                cijfers = torch.tensor([loss_som, float(tokens_venster)], device=device)
                dist.all_reduce(cijfers, op=dist.ReduceOp.SUM)
                # loss_som bevat de factor WERELD hierboven; het gemiddelde
                # over de rangen is de globale loss. Tokens tellen juist op.
                loss_som = float(cijfers[0].item()) / WERELD
                tokens_venster = float(cijfers[1].item())
            # Windows weigert een OOM te gooien en schuift in plaats daarvan
            # tensors naar systeem-RAM. De run gaat dan gewoon door, vier keer
            # langzamer, en niets in het logboek zegt waarom.
            if is_cuda and not gewaarschuwd["ja"] and vram > 0.92 * vram_totaal:
                gewaarschuwd["ja"] = True
                melding = (
                    f"\n  !! {vram:.1f} GB van {vram_totaal:.1f} GB in gebruik. "
                    f"Waarschijnlijk wordt er naar systeem-RAM uitgeweken.\n"
                    f"     Halveer --micro-tokens en verdubbel --grad-accum: de "
                    f"effectieve batch blijft gelijk\n"
                    f"     en de doorvoer gaat een veelvoud omhoog.\n")
                # Melden en doorgaan heeft op 17-08 negen uur gekost: de run
                # liep door op een achtste van de doorvoer en niemand las het
                # log terug. Standaard stopt hij nu. Een run opnieuw starten
                # kost een commando, een run die doorploegt kost een nacht.
                if cfg.stop_bij_uitwijken:
                    bewaar("laatste.pt", laatste_val)
                    raise SystemExit(
                        melding + "     Gestopt, checkpoint bewaard als laatste.pt.\n"
                        "     Draai met --geen-stop-bij-uitwijken om dit te negeren.\n")
                zeg(melding)
            gem = loss_som / cfg.log_every
            zeg(f"{stap:>7,} {gem:>8.4f} {laatste_val:>8.4f} {lr:>9.2e} "
                  f"{tokens_venster/dt:>9,.0f} {vram:>6.1f}G {100*stap/max_steps:>9.1f}%")
            if HOOFD:
                schrijver.writerow([stap, round(stap * cfg.grad_accum * WERELD / per_epoch, 3),
                                    round(gem, 5), round(laatste_val, 5), lr,
                                    round(tokens_venster / dt), round(vram, 2),
                                    round(time.time() - t0)])
                log.flush()
            loss_som = tokens_venster = 0.0
            t_venster = time.time()

        if stap % cfg.eval_every == 0 or stap == max_steps:
            if HOOFD:
                laatste_val, per_taak = evalueer(kaal, val, val_batches, pad_id, device,
                                                 autocast, cfg.bucket)
                taak_gem = float(np.mean(list(per_taak.values())))
                zeg(f"{'':>7} {'':>8} {laatste_val:>8.4f}    taakgemiddelde={taak_gem:.4f}  " +
                      "  ".join(f"{n}={v:.3f}" for n, v in sorted(per_taak.items())))
                score = taak_gem if cfg.stopmaat == "taak" else laatste_val
                if score < beste_val:
                    beste_val = score
                    zonder_winst = 0
                    bewaar("beste.pt", laatste_val, met_optimizer=False)
                else:
                    zonder_winst += 1
                # Ook tussendoor een hervatbaar punt. Tot 21-10-2026 werd
                # laatste.pt alleen aan het eind of bij Ctrl+C geschreven, dus
                # een crash of een dichtgeklapte laptop kostte de hele run.
                if stap < max_steps:
                    bewaar("laatste.pt", laatste_val)
                if cfg.geduld and zonder_winst >= cfg.geduld:
                    zeg(f"  {zonder_winst} evaluaties zonder winst: vroeg gestopt op stap {stap:,}")
                    stoppen["nu"] = True
            if WERELD > 1:
                # Alle rangen moeten tegelijk stoppen, anders wacht de rest
                # eeuwig op een all_reduce van een rang die al weg is.
                vlag = torch.tensor(float(stoppen["nu"]), device=device)
                dist.broadcast(vlag, src=0)
                stoppen["nu"] = bool(vlag.item())
                dist.barrier()
            t_venster = time.time()
            tokens_venster = 0.0

    bewaar("laatste.pt", laatste_val)
    log.close()
    zeg(f"\n{'='*70}")
    zeg(f"  {stap:,} stappen in {(time.time()-t0)/60:.1f} min | "
          f"{stap*cfg.grad_accum*WERELD/per_epoch:.2f} epochs")
    zeg(f"  beste val-loss {beste_val:.4f}")
    zeg(f"  checkpoints in {uitvoer}")
    kort = uitvoer.relative_to(ROOT).as_posix()
    zeg(f"\n  Meten:       python -m src.evaluation.evalueer {kort}/beste.pt")
    zeg(f"  Uitproberen: python generate.py --chat --checkpoint {kort}/beste.pt")
    zeg(f"{'='*70}")
    if WERELD > 1:
        dist.barrier()
        dist.destroy_process_group()
    return beste_val


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Boterham finetunen op instructiedata")
    p.add_argument("--checkpoint", default=FinetuneConfig.checkpoint)
    p.add_argument("--data", default=FinetuneConfig.data)
    p.add_argument("--naam", default=FinetuneConfig.naam)
    p.add_argument("--epochs", type=float, default=FinetuneConfig.epochs)
    p.add_argument("--lr", type=float, default=FinetuneConfig.lr)
    p.add_argument("--max-len", type=int, default=FinetuneConfig.max_len)
    p.add_argument("--micro-tokens", type=int, default=FinetuneConfig.micro_tokens,
                   help="tokenbudget per micro-batch; verlaag dit bij te weinig VRAM")
    p.add_argument("--max-micro-batch", type=int, default=FinetuneConfig.max_micro_batch,
                   help="maximaal aantal voorbeelden per micro-batch")
    p.add_argument("--grad-accum", type=int, default=FinetuneConfig.grad_accum)
    p.add_argument("--eval-every", type=int, default=FinetuneConfig.eval_every)
    p.add_argument("--val-max", type=int, default=FinetuneConfig.val_max,
                   help="maximum validatievoorbeelden; verlaag alleen voor een rooktest")
    p.add_argument("--log-every", type=int, default=FinetuneConfig.log_every)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--geen-stop-bij-uitwijken", action="store_true",
                   help="doorgaan als CUDA naar systeem-RAM uitwijkt; standaard stopt de run daar")
    p.add_argument("--geen-compile", action="store_true",
                   help="eager draaien; ongeveer 3,8x langzamer, zie de tabel "
                        "bij micro_tokens")
    p.add_argument("--optimizer", default=FinetuneConfig.optimizer, choices=["adamw", "adamw8bit"],
                   help="adamw8bit voor een model dat met gewone AdamW niet in het VRAM past")
    p.add_argument("--geduld", type=int, default=FinetuneConfig.geduld,
                   help="stop na zoveel evaluaties zonder nieuwe beste val-loss; 0 is uit")
    p.add_argument("--stopmaat", default=FinetuneConfig.stopmaat, choices=["taak", "token"],
                   help="waarop beste.pt en --geduld kiezen: gemiddelde per taak of over alle tokens")
    p.add_argument("--opnieuw", action="store_true", help="negeer bestaand checkpoint")
    a = p.parse_args()

    cfg = FinetuneConfig(checkpoint=a.checkpoint, data=a.data, naam=a.naam,
                         epochs=a.epochs, lr=a.lr, max_len=a.max_len,
                         micro_tokens=a.micro_tokens, max_micro_batch=a.max_micro_batch,
                         grad_accum=a.grad_accum,
                         eval_every=a.eval_every, val_max=a.val_max,
                         log_every=a.log_every, grad_checkpoint=a.grad_checkpoint,
                         stop_bij_uitwijken=not a.geen_stop_bij_uitwijken,
                         compile=not a.geen_compile, optimizer=a.optimizer,
                         geduld=a.geduld, stopmaat=a.stopmaat)
    finetune(cfg, hervat=not a.opnieuw)
