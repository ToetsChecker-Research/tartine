"""Traint Boterham op een enkele consumenten-GPU.

De vorige train.py had een aantal problemen die stilletjes je run verpesten:

  - Geen validatiesplit. Je kon niet zien of het model leerde of memoriseerde.
  - Alleen de modelgewichten werden opgeslagen. Bij hervatten begon de optimizer
    met lege momentum-buffers en een teruggezette learning rate, en dan schiet
    de loss omhoog bij elke herstart.
  - batch_size=2 zonder gradient accumulation. Een effectieve batch van 2 x 2048
    tokens geeft zulke luidruchtige gradienten dat een hogere learning rate
    onmogelijk wordt; je traint dan traag om niet om te vallen.
  - Geen warmup. De eerste stappen met AdamW op een verse initialisatie zijn
    precies waar loss-spikes ontstaan.
  - Geen doorvoermeting, dus geen idee of de GPU eigenlijk wel wat doet.

Alles hier is op 8 GB VRAM afgestemd: bf16 (Ada ondersteunt dat native),
gradient accumulation om een fatsoenlijke effectieve batch te halen, optioneel
gradient checkpointing, en een memmap-dataloader die het corpus nooit in het
geheugen trekt.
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
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.model import PRESETS, BoterhamConfig, BoterhamForCausalLM  # noqa: E402
from src.wakker import blijf_wakker  # noqa: E402
from src.data import mix  # noqa: E402

ROOT = Path(__file__).resolve().parent
BIN = ROOT / "data" / "bin"
RUNS = ROOT / "runs"


# --------------------------------------------------------------------------
# Meer dan een GPU
# --------------------------------------------------------------------------
#
# Dit script draaide tot 06-09-2026 op precies een kaart. Dat was geen
# beperking zolang de 4060 het doel was, maar een Scaleway-node heeft er een,
# twee, vier of acht, en op acht is een run van dertig uur er een van vier.
#
# De uitvoering is data-parallel (DDP) en niet model-parallel: dit model past
# met 490M parameters ruim in het geheugen van een enkele H100, dus er valt
# niets te splitsen. Elk proces krijgt hetzelfde model en een eigen deel van de
# batch, en de gradienten worden na de laatste micro-stap een keer opgeteld.
#
# Wat er per rang verschilt:
#   - het CUDA-apparaat (LOCAL_RANK)
#   - de dataseed, anders trekken alle rangen hetzelfde venster en is de
#     effectieve batch niet groter maar alleen duurder
#   - alleen rang 0 print, logt, evalueert en schrijft checkpoints
#
# Starten met torchrun:
#     torchrun --standalone --nproc_per_node=8 train.py --preset base ...
# Zonder torchrun draait alles precies als voorheen, met wereldgrootte 1.
#
# Vanaf ongeveer 1,5B parameters past dat niet meer: gewichten, gradienten en
# twee AdamW-momenten in fp32 zijn 16 bytes per parameter, voor 3B dus 48 GB
# nog voor er een activatie is opgeslagen, en een GCD van een MI250X heeft er
# 64. Met `--verdeling fsdp` krijgt elke rang een plak van gewichten,
# gradienten en optimizerstaat (FSDP2, `fully_shard` per blok). De gewichten
# worden per blok verzameld vlak voor ze nodig zijn en daarna weer losgelaten.
# Checkpoints blijven gewone, volledige state dicts, zodat export en finetunen
# ze zonder FSDP kunnen lezen.
#
# Op LUMI (AMD) heet de backend ook "nccl": PyTorch voor ROCm legt die naam op
# RCCL. Zonder CUDA valt de verdeling terug op gloo, en dat is alleen bedoeld
# om de verdeling op een CPU te testen.
def _verdeling() -> tuple[int, int, int, bool]:
    """(rang, lokale rang, wereldgrootte, is_hoofdproces)."""
    rang = int(os.environ.get("RANK", 0))
    lokaal = int(os.environ.get("LOCAL_RANK", 0))
    wereld = int(os.environ.get("WORLD_SIZE", 1))
    return rang, lokaal, wereld, rang == 0


RANG, LOKALE_RANG, WERELD, HOOFD = _verdeling()


def zeg(*args, **kwargs):
    """Print alleen vanuit het hoofdproces.

    Acht rangen die allemaal dezelfde voortgangsregel schrijven maakt het log
    onleesbaar en de tokens/seconde acht keer te hoog.
    """
    if HOOFD:
        print(*args, **kwargs)


# --------------------------------------------------------------------------
# Instellingen
# --------------------------------------------------------------------------

@dataclass
class TrainConfig:
    preset: str = "lite"
    seq_len: int = 1024
    micro_batch: int = 4              # gemeten optimum op 8 GB VRAM, zie README
    grad_accum: int = 32              # micro_batch * grad_accum = echte batch
    max_steps: int = 20_000
    lr: float = 6e-4
    min_lr_frac: float = 0.1          # het schema zakt tot 10% van de piek
    warmup_steps: int = 500
    schema: str = "wsd"               # "wsd" of "cosine"
    decay_frac: float = 0.15          # laatste 15% van de stappen bouwt af
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_batches: int = 40
    save_every: int = 1000
    log_every: int = 10
    compile: bool = True
    grad_checkpoint: bool = False
    # Standaard aan: zie de melding in de trainlus.
    stop_bij_uitwijken: bool = True
    seed: int = 20250815
    naam: str = "boterham-lite"
    # "ddp": elke rang het hele model. "fsdp": gewichten, gradienten en
    # optimizerstaat verdeeld over de rangen; nodig vanaf ongeveer 1,5B.
    verdeling: str = "ddp"
    # De vocabulaire opvullen tot een veelvoud hiervan. 32.002 is niet deelbaar
    # door 8, en de matrixvermenigvuldiging van de uitvoerlaag loopt daardoor
    # niet over de snelle paden. De extra tokens komen nooit in de data voor en
    # leren alleen dat ze niet voorkomen. Standaard uit, want het verandert de
    # vorm van het model en dus elk bestaand checkpoint.
    vocab_veelvoud: int = 1

    @property
    def tokens_per_step(self) -> int:
        """Tokens per optimizerstap, over alle rangen samen.

        De wereldgrootte hoort hier in en niet alleen in de logregel: dit getal
        bepaalt het tokenbudget, het lr-schema en de mengverhouding. Zonder de
        factor erin denkt een run op acht kaarten dat hij een achtste van de
        tokens ziet die hij werkelijk ziet, en dan klopt de epoch-telling niet
        en de afbouw van de learning rate ook niet.
        """
        return self.micro_batch * self.grad_accum * self.seq_len * WERELD


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def _naar_gpu(x: np.ndarray, y: np.ndarray, device: str):
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    if device.startswith("cuda"):
        # pin_memory + non_blocking laat de kopie overlappen met rekenwerk.
        return (xt.pin_memory().to(device, non_blocking=True),
                yt.pin_memory().to(device, non_blocking=True))
    return xt.to(device), yt.to(device)


class BinData:
    """Leest uit een uint16-memmap. Het bestand mag groter zijn dan je RAM:
    het besturingssysteem haalt alleen de aangeraakte pagina's op."""

    def __init__(self, pad: Path, seq_len: int, device: str, seed: int = 0):
        if not Path(pad).exists():
            raise SystemExit(f"Geen {pad}. Draai eerst src/data/tokenize_corpus.py")
        self.pad = Path(pad)
        self.data = np.memmap(pad, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.device = device
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        if len(self.data) < seq_len + 1:
            raise SystemExit(f"{pad} heeft maar {len(self.data)} tokens")

    def __len__(self) -> int:
        return len(self.data)

    def vensters(self, n: int):
        # +1 omdat de labels een positie opschuiven.
        start = self.rng.integers(0, len(self.data) - self.seq_len - 1, size=n)
        x = np.stack([self.data[i:i + self.seq_len] for i in start]).astype(np.int64)
        y = np.stack([self.data[i + 1:i + 1 + self.seq_len] for i in start]).astype(np.int64)
        return x, y

    def batch(self, n: int):
        return _naar_gpu(*self.vensters(n), self.device)

    # De stand van de generator hoort in het checkpoint. Zonder dit begint de
    # trainingsdata bij elke herstart weer vooraan in dezelfde pseudotoevallige
    # reeks, en ziet het model die vensters nog een keer. Gemeten op 17-08-2026:
    # na een herstart zakte de trainingsloss van 2,73 naar 2,49 en kroop hij pas
    # terug toen de herhaalde voorraad op was. Dat is geen leren, dat is
    # terugzien, en het maakt de loss-curve onleesbaar.
    def staat(self) -> dict:
        return {"rng": self.rng.bit_generator.state}

    def zet_staat(self, staat: dict) -> None:
        self.rng.bit_generator.state = staat["rng"]


class GemengdeData:
    """Bemonstert meerdere bronbestanden volgens een vaste verhouding.

    Zonder dit ziet het model elke bron naar rato van hoeveel er toevallig van
    is opgehaald. Dat was bij ons 57% Wikipedia en 4% gesproken Nederlands, en
    zo'n model kent feiten maar klinkt als een ambtenaar.

    De verhouding staat in src/data/mix.py. Bronnen die zeldzaam maar belangrijk
    zijn worden opgewogen en dus vaker herhaald; bronnen die oververtegenwoordigd
    zijn worden ondergewogen en dus maar deels gezien. Herhalen is niet gratis,
    dus het gewicht wordt begrensd op vier epochs per bron: zolang een fetcher
    nog loopt is er van sommige bronnen te weinig om hun aandeel te vullen.
    """

    def __init__(self, seq_len: int, device: str, meta: dict, seed: int = 0,
                 budget_tokens: int = 0):
        from src.data import mix

        bronnen = meta.get("tokens_per_bron") or {}
        bestanden = meta.get("bestanden_per_bron") or {}
        self.device = device
        self.rng = np.random.default_rng(seed + 999)

        if not bestanden:
            # Corpus van voor de opsplitsing per bron: val terug op een enkele bin.
            # Verder identiek aan het gemengde geval, zodat batch() een pad heeft.
            self.beschikbaar = {"alles": 0}
            self.bronnen = ["alles"]
            self.sets = {"alles": BinData(BIN / "train.bin", seq_len, device, seed)}
            self.kansen = np.array([1.0])
            self.gezien = {"alles": 0}
            return

        self.beschikbaar = bronnen
        self.gewichten = mix.begrensd(bronnen, budget_tokens)
        self.bronnen = sorted(self.gewichten, key=lambda b: -self.gewichten[b])
        self.sets = {b: BinData(BIN / bestanden[b], seq_len, device, seed + i)
                     for i, b in enumerate(self.bronnen)}
        self.kansen = np.array([self.gewichten[b] for b in self.bronnen])
        self.kansen /= self.kansen.sum()
        self.gezien = {b: 0 for b in self.bronnen}

    def __len__(self) -> int:
        return sum(len(s) for s in self.sets.values())

    def batch(self, n: int):
        # Per voorbeeld een bron trekken, niet per batch: anders is elke batch
        # eentonig en krijgt de optimizer een gradient uit maar een register.
        keuze = self.rng.choice(len(self.bronnen), size=n, p=self.kansen)
        xs, ys = [], []
        for i in range(len(self.bronnen)):
            k = int((keuze == i).sum())
            if not k:
                continue
            bron = self.bronnen[i]
            x, y = self.sets[bron].vensters(k)
            xs.append(x); ys.append(y)
            self.gezien[bron] += k
        return _naar_gpu(np.concatenate(xs), np.concatenate(ys), self.device)

    def report(self) -> str:
        totaal = sum(self.gezien.values()) or 1
        return "  ".join(f"{b}={100*n/totaal:.0f}%"
                         for b, n in sorted(self.gezien.items(), key=lambda x: -x[1]))

    def staat(self) -> dict:
        return {"rng": self.rng.bit_generator.state,
                "sets": {b: s.staat() for b, s in self.sets.items()},
                "gezien": dict(self.gezien)}

    def zet_staat(self, staat: dict) -> None:
        """Zet de generatoren terug op de stand uit het checkpoint.

        Bronnen die er niet meer zijn worden overgeslagen en nieuwe bronnen
        beginnen vooraan. Dat is met opzet: verleng je een run, dan herweegt
        mix.begrensd() de mengverhouding en kan de bronnenlijst verschuiven.
        Daar hoeft het hervatten niet op te klappen.
        """
        self.rng.bit_generator.state = staat["rng"]
        gezien = staat.get("gezien") or {}
        for bron, s in (staat.get("sets") or {}).items():
            if bron not in self.sets:
                continue
            self.sets[bron].zet_staat(s)
            # De telling loopt mee met de generator en niet los: een bron die
            # nieuw in de mix komt, begint vooraan en heeft dus ook nul gezien.
            if bron in gezien:
                self.gezien[bron] = gezien[bron]


# --------------------------------------------------------------------------
# Learning rate
# --------------------------------------------------------------------------

def afbouw_start(cfg: TrainConfig) -> int:
    """Eerste stap waarop de learning rate begint te zakken (alleen bij wsd)."""
    return max(cfg.warmup_steps, int(cfg.max_steps * (1 - cfg.decay_frac)))


def lr_bij_hervatten(oud: dict, cfg: TrainConfig, stap: int) -> tuple[float, float]:
    """Learning rate op deze stap volgens het oude en het nieuwe schema.

    Bestaat om één vraag te beantwoorden bij een herstart: springt de learning
    rate omhoog? Dat is de enige manier waarop verlengen schade doet, en het is
    niet af te lezen aan max_steps alleen.
    """
    velden = {f.name for f in fields(TrainConfig)}
    oud_cfg = TrainConfig(**{k: v for k, v in oud.items() if k in velden})
    return leerpercentage(stap, oud_cfg), leerpercentage(stap, cfg)


def leerpercentage(stap: int, cfg: TrainConfig) -> float:
    """Lineaire warmup, daarna wsd of cosine tot min_lr_frac * lr.

    Warmup is niet optioneel: AdamW heeft een paar honderd stappen nodig om
    betrouwbare tweede-momentschattingen op te bouwen. Zonder warmup zet hij
    grote stappen op basis van ruis en dat is waar de eerste loss-spike vandaan
    komt.

    Daarna zijn er twee vormen, en het verschil is praktisch:

      cosine  Zakt vanaf de eerste stap na warmup. Dat dwingt je max_steps
              vooraf vast te leggen, want de hele curve hangt ervan af. Kies je
              te laag, dan stop je met data over; kies je te hoog en breek je af,
              dan is de learning rate nooit afgebouwd en is het model slechter
              dan een run die wel netjes uitliep.

      wsd     Warmup, dan een lange vlakke periode, en pas in de laatste
              decay_frac van de stappen afbouwen. Zolang je nog in het vlakke
              stuk zit is de geschiedenis onafhankelijk van max_steps, dus je
              kunt een run verlengen zodra er meer data binnen is. Dat is
              precies wat hier steeds gebeurt.

    De afbouw is 1 - sqrt(voortgang) en niet lineair: die zakt eerst snel en
    daarna langzaam, en dat werkt in de praktijk beter dan een rechte lijn.
    """
    if stap < cfg.warmup_steps:
        return cfg.lr * (stap + 1) / cfg.warmup_steps

    if cfg.schema == "cosine":
        voortgang = (stap - cfg.warmup_steps) / max(cfg.max_steps - cfg.warmup_steps, 1)
        voortgang = min(voortgang, 1.0)
        coef = 0.5 * (1 + math.cos(math.pi * voortgang))
        return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * coef)

    start = afbouw_start(cfg)
    if stap < start:
        return cfg.lr
    voortgang = (stap - start) / max(cfg.max_steps - start, 1)
    coef = 1.0 - math.sqrt(min(voortgang, 1.0))
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * coef)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def maak_optimizer(model, cfg: TrainConfig, fused: bool):
    """Weight decay hoort alleen op matrices, niet op normalisatiegewichten of
    biases. Die decayen zou het model actief slechter maken."""
    decay, geen_decay = [], []
    for naam, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else geen_decay).append(p)
    groepen = [{"params": decay, "weight_decay": cfg.weight_decay},
               {"params": geen_decay, "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groepen, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
                            eps=1e-8, fused=fused)
    zeg(f"  optimizer  : AdamW{' (fused)' if fused else ''} | "
          f"{sum(p.numel() for p in decay)/1e6:.1f}M met decay, "
          f"{sum(p.numel() for p in geen_decay)/1e3:.0f}k zonder")
    return opt


def _volledig(**kw):
    """Opties voor een volledige state dict in plaats van een per rang."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions
    return StateDictOptions(full_state_dict=True, **kw)


def verdeel_fsdp(model, bf16: bool):
    """FSDP2: elk blok een eigen eenheid, daarna het geheel.

    Per blok, zodat er op elk moment maar de gewichten van een blok volledig in
    het geheugen staan. De wortel vangt wat overblijft: de embeddings (gedeeld
    met lm_head), de laatste norm. In bf16 verzamelen en in fp32 optellen: de
    helft van het verkeer, en de gradientsom verliest geen precisie.
    """
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    kw = {}
    if bf16:
        kw["mp_policy"] = MixedPrecisionPolicy(param_dtype=torch.bfloat16,
                                               reduce_dtype=torch.float32)
    for blok in model.layers:
        fully_shard(blok, **kw)
    fully_shard(model, **kw)
    return model


def laad_checkpoint(model, opt, ck: dict, fsdp: bool) -> None:
    """Gewichten en optimizerstaat terugzetten, met of zonder FSDP.

    Een FSDP-checkpoint bewaart de optimizerstaat per parameternaam, een
    DDP-checkpoint per volgnummer. Daarom staat het formaat in het bestand.
    """
    from torch.distributed.checkpoint.state_dict import (
        set_model_state_dict, set_optimizer_state_dict)
    op_naam = ck.get("optimizer_formaat") == "naam"
    if fsdp:
        set_model_state_dict(model, ck["model"], options=_volledig())
        if not op_naam:
            raise SystemExit(
                "  Dit checkpoint komt uit een run zonder FSDP; de optimizerstaat\n"
                "  is daar per volgnummer bewaard en past niet op een verdeeld model.\n"
                "  Hervat met --verdeling ddp of begin opnieuw met --opnieuw.")
        set_optimizer_state_dict(model, opt, ck["optimizer"], options=_volledig())
        return
    model.load_state_dict(ck["model"])
    if op_naam:
        set_optimizer_state_dict(model, opt, ck["optimizer"], options=_volledig())
    else:
        opt.load_state_dict(ck["optimizer"])


@torch.no_grad()
def evalueer(model, data: BinData, batches: int, micro_batch: int, autocast) -> float:
    # De generator terugzetten, zodat elke evaluatie exact dezelfde vensters
    # ziet. Zonder dit trekt hij elke keer een nieuwe steekproef uit val.bin en
    # vergelijk je stap 500 en stap 750 op verschillende tekst. Een deel van de
    # curve is dan ruis, en `beste.pt` wordt bewaard op grond van die ruis: je
    # houdt niet het beste model over maar het model dat een makkelijke
    # steekproef trof.
    data.rng = np.random.default_rng(data.seed)

    model.eval()
    totaal = 0.0
    verliezen = []
    for _ in range(batches):
        x, y = data.batch(micro_batch)
        with autocast:
            verliezen.append(model(x, labels=y)["loss"])
    # Een keer synchroniseren in plaats van per batch.
    totaal = float(torch.stack(verliezen).mean())
    model.train()
    return totaal


def train(cfg: TrainConfig, hervat: bool = True):
    # Elke rang een eigen seed voor de data, dezelfde voor de gewichten. De
    # gewichten moeten identiek beginnen (DDP controleert dat niet), de vensters
    # juist niet.
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed + RANG)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fsdp = cfg.verdeling == "fsdp"
    if fsdp and WERELD == 1:
        raise SystemExit("--verdeling fsdp heeft meer dan een rang nodig "
                         "(torchrun of srun).")

    if WERELD > 1:
        if device == "cuda":
            torch.cuda.set_device(LOKALE_RANG)
            device = f"cuda:{LOKALE_RANG}"
            backend = "nccl"            # op ROCm is dit RCCL
        else:
            backend = "gloo"            # alleen om de verdeling te testen
        dist.init_process_group(backend=backend)
    # Bij meer dan een kaart is het apparaat "cuda:3" en niet "cuda". Tot
    # 28-11-2026 stond hieronder overal `device == "cuda"`, en dan gingen bij
    # DDP bf16, torch.compile en de fused optimizer stil uit.
    is_cuda = device.startswith("cuda")

    meta = json.loads((BIN / "meta.json").read_text(encoding="utf-8"))
    uitvoer = RUNS / cfg.naam
    uitvoer.mkdir(parents=True, exist_ok=True)

    # Een run van een nacht is weg zodra de laptop in slaap valt. Dit blijft
    # gelden tot dit proces eindigt, dus er valt niets terug te zetten.
    wakker = blijf_wakker("training")

    # bf16 op Ada (sm_89): geen GradScaler nodig, geen overflow-gedoe, en
    # numeriek stabieler dan fp16 bij grote logits.
    bf16 = is_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    autocast = (torch.amp.autocast("cuda", dtype=dtype) if is_cuda
                else torch.amp.autocast("cpu", enabled=False))
    scaler = torch.amp.GradScaler("cuda", enabled=(is_cuda and not bf16))
    if fsdp and scaler.is_enabled():
        raise SystemExit("FSDP draait hier alleen in bf16; deze kaart kan geen bf16.")

    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # De losslaag rekent bewust in fp32 (bf16 verliest precisie bij een
        # vocabulaire van 32.000). Met 'high' mag dat over de tensor cores in
        # plaats van over de trage fp32-eenheden, met hetzelfde resultaat.
        torch.set_float32_matmul_precision("high")

    veelvoud = max(cfg.vocab_veelvoud, 1)
    vocab = -(-meta["vocab_size"] // veelvoud) * veelvoud
    model = BoterhamForCausalLM(BoterhamConfig(
        **{**PRESETS[cfg.preset], "vocab_size": vocab,
           "max_position_embeddings": max(cfg.seq_len, 2048)})).to(device)
    if cfg.grad_checkpoint:
        model.enable_gradient_checkpointing()
    # Verdelen voor de optimizer er is: die moet de verdeelde parameters
    # vasthouden en niet de volledige.
    if fsdp:
        verdeel_fsdp(model, bf16)

    zeg(f"\n{'='*70}")
    zeg(f"BOTERHAM TRAINING  |  {cfg.naam}")
    zeg(f"{'='*70}")
    zeg(f"  hardware   : {torch.cuda.get_device_name(0) if is_cuda else 'CPU'}"
          f"{f' ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)' if is_cuda else ''}"
          f" | {dtype if is_cuda else 'fp32'}")
    # Onder FSDP is elke parameter een plak; numel() van een DTensor geeft de
    # volledige vorm, dus de telling klopt nog steeds.
    zeg(f"  model      : {cfg.preset} | {model.num_parameters()/1e6:.1f}M params "
          f"({model.num_non_embedding_parameters()/1e6:.1f}M zonder embeddings)"
          f"{f' | vocab {vocab:,}' if vocab != meta['vocab_size'] else ''}")
    zeg(f"  batch      : {cfg.micro_batch} x {cfg.grad_accum} x {cfg.seq_len} = "
          f"{cfg.tokens_per_step:,} tokens per stap")
    zeg(f"  budget     : {cfg.max_steps:,} stappen = "
          f"{cfg.max_steps*cfg.tokens_per_step/1e9:.2f}B tokens")
    if cfg.schema == "wsd":
        start = afbouw_start(cfg)
        zeg(f"  schema     : wsd | warmup tot {cfg.warmup_steps:,}, vlak tot "
              f"{start:,}, daarna afbouw")
        zeg(f"               verlengen kan zolang je voor stap {start:,} zit: "
              f"zet --steps hoger en hervat")
    else:
        zeg(f"  schema     : cosine | max_steps ligt hiermee vast, verlengen "
              f"kan niet zonder de curve te breken")
    zeg(f"  slaapstand : {'geblokkeerd zolang deze run draait' if wakker else 'niet geblokkeerd'}")

    budget = cfg.max_steps * cfg.tokens_per_step
    # Een eigen dataseed per rang. Tot 28-11-2026 kreeg elke rang cfg.seed, en
    # dan trekken alle rangen dezelfde vensters: de batch wordt niet groter,
    # alleen duurder. np.random.seed hierboven raakt deze generatoren niet.
    train_data = GemengdeData(cfg.seq_len, device, meta,
                              cfg.seed + 7919 * RANG, budget)
    val_data = BinData(BIN / "val.bin", cfg.seq_len, device, cfg.seed + 1)
    if getattr(train_data, "gewichten", None):
        # Epochs per bron erbij: een aandeel van 20% betekent iets heel anders
        # bij een bron van 240M tokens dan bij een van 1M.
        zeg("  mengsel    : " + "  ".join(
            f"{b} {100*w:.0f}% ({w*budget/max(train_data.beschikbaar[b],1):.1f}ep)"
            for b, w in sorted(train_data.gewichten.items(), key=lambda x: -x[1])))
    epochs = cfg.max_steps * cfg.tokens_per_step / len(train_data)
    zeg(f"  corpus     : {len(train_data)/1e9:.2f}B train / "
          f"{len(val_data)/1e6:.1f}M val tokens  ->  {epochs:.2f} epochs")

    # Het aandeel per taal expliciet, want dat is de duurste keuze in de mix en
    # hij is uit een tabel met dertig regels niet af te lezen.
    gewichten = getattr(train_data, "gewichten", None) or {}
    if gewichten:
        deel_en = sum(w for b, w in gewichten.items()
                      if b in mix.ENGELSE_VERDELING)
        zeg(f"  talen      : Nederlands {100*(1-deel_en):.1f}%  "
            f"Engels {100*deel_en:.1f}%")

        # Boven dit budget topt `mix.begrensd` bronnen af en verschuift hun
        # gewicht naar de ruime. De mix die je krijgt is dan niet meer de mix
        # die je koos, en dat is het soort verschil dat je anders pas na dertig
        # GPU-uur ontdekt.
        haalbaar = mix.haalbaar_budget(train_data.beschikbaar)
        if haalbaar and budget > haalbaar:
            zeg(f"  LET OP: dit budget is {budget/1e9:.1f}B tokens en de mix draagt "
                f"tot {haalbaar/1e9:.1f}B.\n"
                f"             Daarboven worden de krappe bronnen afgetopt en gaat "
                f"hun gewicht naar de ruime.\n"
                f"             Hierboven staat wat er werkelijk getrokken wordt; "
                f"korter draaien of meer ophalen.")

    te_vaak = [(b, w * budget / max(train_data.beschikbaar.get(b, 1), 1))
               for b, w in gewichten.items()]
    te_vaak = [(b, e) for b, e in te_vaak if e > mix.max_epochs_van(b) + 0.05]
    if te_vaak:
        ergste = sorted(te_vaak, key=lambda x: -x[1])[:3]
        zeg("  LET OP: " + ", ".join(f"{b} {e:.1f} epochs" for b, e in ergste)
            + f" (grens {mix.MAX_EPOCHS_NL:.0f} voor Nederlands en "
              f"{mix.MAX_EPOCHS_EN:.1f} voor Engels).\n"
              f"             Boven die grens memoriseert het model in plaats van "
              f"te generaliseren.")

    # Fused AdamW alleen zonder FSDP: met verdeelde parameters is foreach de
    # route die PyTorch test, en de winst van fused is klein naast de rest.
    opt = maak_optimizer(model, cfg, fused=is_cuda and not fsdp)

    stap = 0
    beste_val = float("inf")
    ckpt_pad = uitvoer / "laatste.pt"
    if hervat and ckpt_pad.exists():
        # Elke rang leest zelf. Op een gedeeld bestandssysteem kost dat niets
        # extra, en het voorkomt een broadcast van een paar GB.
        ck = torch.load(ckpt_pad, map_location="cpu" if fsdp else device,
                        weights_only=False)
        laad_checkpoint(model, opt, ck, fsdp)
        stap = ck["stap"]
        beste_val = ck.get("beste_val", float("inf"))
        # De optimizerstaat meenemen is het punt: zonder momentum-buffers en
        # zonder de juiste plek in het lr-schema veert de loss bij elke
        # herstart omhoog.
        zeg(f"  hervat     : stap {stap:,}, beste val-loss {beste_val:.4f}")

        # Per rang een eigen stand. Een checkpoint van voor 28-11-2026 heeft er
        # een, en die hoort dan bij rang 0; de andere rangen beginnen vers op
        # hun eigen seed.
        per_rang = ck.get("data_per_rang")
        if per_rang and len(per_rang) == WERELD:
            eigen = per_rang[RANG]
        else:
            eigen = ck.get("data") if RANG == 0 else None
        if eigen is not None:
            try:
                train_data.zet_staat(eigen)
                zeg("  data       : generatorstand hersteld, geen herhaalde vensters")
            except Exception as e:
                zeg(f"  data       : generatorstand niet te herstellen ({e}),\n"
                      f"               de eerstvolgende vensters zijn al eens gezien")
        else:
            # Checkpoints van voor deze wijziging hebben de stand niet.
            zeg("  data       : dit checkpoint heeft geen generatorstand, de "
                  "eerstvolgende\n               vensters zijn al eens gezien")

        # Het schema van toen bepaalt of hervatten zin heeft. Stilzwijgend van
        # cosine naar wsd springen zet de learning rate midden in een run weer
        # omhoog, en dat kost je de convergentie zonder dat er iets misgaat.
        oud = ck.get("config") or {}
        oud_schema = oud.get("schema", "cosine")
        if oud_schema != cfg.schema:
            zeg(f"  LET OP: dit checkpoint is getraind met '{oud_schema}', "
                  f"nu draait '{cfg.schema}'.\n"
                  f"             De learning rate springt daardoor. Gebruik "
                  f"--schema {oud_schema} of begin opnieuw.")
        else:
            # Niet kijken of de níeuwe afbouw al begonnen is, maar of de lr
            # omhoog springt. Dat scheelt, en het gat zat precies daar: verleng
            # je van 12.000 naar 16.000 op stap 11.000, dan ligt de nieuwe
            # afbouw op 13.600 en gaat een check op `stap >= afbouw_start(cfg)`
            # er vrolijk langs, terwijl de oude afbouw op 10.200 al liep en de
            # lr terugspringt naar de top. Zo verlies je stil je convergentie.
            was, wordt = lr_bij_hervatten(oud, cfg, stap)
            if wordt > was * 1.001:
                oud_max = oud.get("max_steps", cfg.max_steps)
                zeg(f"  LET OP: de learning rate springt van {was:.2e} terug "
                      f"naar {wordt:.2e}.\n"
                      f"             Bij max_steps {oud_max:,} was de afbouw hier "
                      f"al bezig. Verlengen kan alleen zolang je in het\n"
                      f"             vlakke stuk zit, en dat liep tot stap "
                      f"{int(oud_max * (1 - oud.get('decay_frac', cfg.decay_frac))):,}.")

    # Het onverpakte model, voor de FSDP-aanroepen en de checkpoints. Onder
    # FSDP2 is dit zelf het verdeelde model: fully_shard verpakt niet maar
    # past het object ter plekke aan.
    kern = model
    if cfg.compile and is_cuda:
        # torch.compile is lui: de aanroep zelf slaagt altijd en de backend klapt
        # pas bij de eerste forward. Op Windows is dat vaak een kapotte
        # triton-installatie. We forceren de compilatie hier met een proefstap,
        # zodat een fout nu naar boven komt en niet halverwege de nacht.
        # De proefstap draait op de vorm waarop straks ook getraind wordt. Op
        # een kleinere vorm is het goedkoper, maar dan ziet dynamo bij stap 1
        # een tweede vorm, hercompileert hij, en markeert hij batch en lengte
        # daarna als dynamisch. Gemeten op 20-09 met lite op 2 x 2048: die
        # hercompilatie kostte 7,2 s die in het eerste logvenster terechtkwam,
        # en de doorvoer daarna lag structureel lager dan met vaste vormen.
        ongecompileerd = model
        try:
            model = torch.compile(model)
            # Twee aparte tensors, want dynamo bewaakt ook of het dezelfde
            # tensor is: met `labels=proef` faalt bij stap 1 de guard
            # `input_ids is labels` en hercompileert hij alsnog.
            proef = torch.zeros((cfg.micro_batch, cfg.seq_len),
                                dtype=torch.long, device=device)
            proef_doel = torch.zeros_like(proef)
            with autocast:
                model(proef, labels=proef_doel)["loss"].backward()
            model.zero_grad(set_to_none=True)
            zeg("  compile    : aan")
        except Exception as e:
            model = ongecompileerd
            model.zero_grad(set_to_none=True)
            torch._dynamo.reset()
            reden = str(e).strip().splitlines()[-1][:70] if str(e).strip() else type(e).__name__
            zeg(f"  compile    : uit, valt terug op eager ({reden})")

    # DDP pas na torch.compile: andersom compileert hij de wrapper en verliest
    # hij de graafoptimalisatie over de laagblokken heen.
    if WERELD > 1 and not fsdp:
        model = DDP(model, device_ids=[LOKALE_RANG] if is_cuda else None,
                    gradient_as_bucket_view=True)
    if WERELD > 1:
        zeg(f"  verdeling  : {WERELD} rangen ({'FSDP2' if fsdp else 'DDP'}, "
            f"{dist.get_backend()})")

    logboek = uitvoer / "log.csv"
    nieuw = not logboek.exists()
    log = (open(logboek, "a", newline="", encoding="utf-8") if HOOFD
           else open(os.devnull, "w", newline="", encoding="utf-8"))
    schrijver = csv.writer(log)
    if nieuw:
        schrijver.writerow(["stap", "tokens", "train_loss", "val_loss", "lr",
                            "tokens_per_sec", "vram_gb", "seconden"])
    if HOOFD:
        (uitvoer / "config.json").write_text(
            json.dumps({**asdict(cfg), "wereldgrootte": WERELD}, indent=2),
            encoding="utf-8")

    stoppen = {"nu": False, "uitgeweken": ""}
    def _stop(*_):
        zeg("\n  onderbreking ontvangen, checkpoint wegschrijven...")
        stoppen["nu"] = True
    signal.signal(signal.SIGINT, _stop)
    # Slurm stuurt SIGTERM voor de tijdslimiet (met `--signal=TERM@300` vijf
    # minuten ervoor). Zonder deze regel is alles sinds het laatste checkpoint
    # weg; met deze regel volgt er een laatste.pt en hervat de volgende job daar.
    signal.signal(signal.SIGTERM, _stop)

    def moet_stoppen() -> bool:
        """Stopt iedereen zodra één rang wil stoppen.

        Onder torchrun krijgt meestal alleen rang 0 de Ctrl-C. Stopt die alleen,
        dan blijven de andere rangen hangen op de eerstvolgende all-reduce en
        moet de node hard af, met de uren die erin zitten. Een all-reduce van
        één bool is verwaarloosbaar naast een optimizerstap, en hij staat op de
        logregel en niet op elke stap.
        """
        if WERELD == 1:
            return stoppen["nu"]
        vlag = torch.tensor([1.0 if stoppen["nu"] else 0.0], device=device)
        dist.all_reduce(vlag, op=dist.ReduceOp.MAX)
        stoppen["nu"] = bool(vlag.item())
        return stoppen["nu"]

    def bewaar(naam: str, val_loss: float, met_optimizer: bool = True):
        """Moet op elke rang aangeroepen worden.

        Onder FSDP heeft geen enkele rang het hele model; het verzamelen is een
        collectieve stap waar iedereen aan meedoet. Ook de datastand verschilt
        per rang. Daarna schrijft alleen het hoofdproces: acht rangen die
        hetzelfde bestand openen leveren een half checkpoint op.
        """
        if fsdp:
            from torch.distributed.checkpoint.state_dict import (
                get_model_state_dict, get_optimizer_state_dict)
            opties = _volledig(cpu_offload=True)
            gewichten = get_model_state_dict(kern, options=opties)
            optimizer = (get_optimizer_state_dict(kern, opt, options=opties)
                         if met_optimizer else None)
        else:
            gewichten = optimizer = None
        datastanden = [train_data.staat()]
        if met_optimizer and WERELD > 1:
            datastanden = [None] * WERELD
            dist.all_gather_object(datastanden, train_data.staat())
        if not HOOFD:
            return
        if not fsdp:
            kaal = model
            for attribuut in ("module", "_orig_mod"):     # DDP, dan torch.compile
                kaal = getattr(kaal, attribuut, kaal)
            gewichten = kaal.state_dict()
            optimizer = opt.state_dict() if met_optimizer else None
        staat = {
            "model": gewichten, "stap": stap, "beste_val": beste_val,
            "val_loss": val_loss, "config": asdict(cfg),
            "model_config": asdict(kern.config),
        }
        # Alleen laatste.pt wordt hervat, en daar is de optimizerstaat voor
        # nodig. In beste.pt is hij dood gewicht: twee AdamW-momenten zijn bij
        # dit model 800 MB, en dat bestand wordt bij elke verbetering opnieuw
        # weggeschreven.
        if met_optimizer:
            staat["optimizer"] = optimizer
            staat["optimizer_formaat"] = "naam" if fsdp else "volgnummer"
            # Alleen bij laatste.pt, want alleen die wordt hervat. De stand van
            # de dataloader is een paar honderd bytes per rang.
            staat["data"] = datastanden[0]
            staat["data_per_rang"] = datastanden
        torch.save(staat, uitvoer / naam)

    zeg(f"\n{'stap':>7} {'loss':>8} {'val':>8} {'lr':>9} {'tok/s':>9} "
          f"{'VRAM':>7} {'voortgang':>10}")
    zeg("-" * 70)

    vram_totaal = (torch.cuda.get_device_properties(device).total_memory / 1e9
                   if is_cuda else 0)
    waarschuwing = {"gegeven": False}

    model.train()
    t0 = time.time()
    t_venster = time.time()
    loss_som = 0.0
    laatste_val = float("nan")

    while stap < cfg.max_steps and not stoppen["nu"]:
        lr = leerpercentage(stap, cfg)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        micro_som = None
        for micro in range(cfg.grad_accum):
            x, y = train_data.batch(cfg.micro_batch)
            # Alleen bij de laatste micro-stap de gradienten over de rangen
            # optellen. Zonder dit doet DDP dat bij elke micro-stap, en dan
            # staat de netwerkkaart grad_accum keer per optimizerstap de hele
            # gradient rond te sturen in plaats van een keer.
            laatste = micro == cfg.grad_accum - 1
            if fsdp:
                # FSDP2 heeft geen no_sync(); dit is dezelfde knop.
                kern.set_requires_gradient_sync(laatste)
                sync = contextlib.nullcontext()
            else:
                sync = contextlib.nullcontext() if (WERELD == 1 or laatste) \
                    else model.no_sync()
            with sync:
                with autocast:
                    loss = model(x, labels=y)["loss"] / cfg.grad_accum
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
            # Hier .item() aanroepen laat de CPU wachten tot de GPU klaar is, en
            # dat gebeurt dan grad_accum keer per stap: bij 32 accumulaties zijn
            # dat 32 synchronisaties die het klaarzetten van de volgende batch
            # blokkeren. Optellen op de tensor en pas na de optimizerstap een
            # keer uitlezen kost hetzelfde getal zonder dat wachten.
            micro_som = loss.detach() if micro_som is None else micro_som + loss.detach()

        if scaler.is_enabled():
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        if scaler.is_enabled():
            scaler.step(opt); scaler.update()
        else:
            opt.step()

        stap += 1
        # Pas hier uitlezen: de optimizerstap staat dan al in de wachtrij van de
        # GPU en die hoeft niet op deze ene waarde te wachten.
        loss_som += float(micro_som)

        if stap % cfg.log_every == 0:
            dt = time.time() - t_venster
            tps = cfg.log_every * cfg.tokens_per_step / dt
            vram = torch.cuda.max_memory_allocated() / 1e9 if is_cuda else 0

            # Windows laat CUDA stilletjes uitwijken naar systeem-RAM in plaats
            # van OOM te gooien. Je run gaat dan door met zeven achtste minder
            # doorvoer en niets in de logs zegt waarom. Gemeten op deze 4060:
            # micro_batch 4 geeft 14.300 tok/s bij 6,6 GB, micro_batch 8 geeft
            # 2.100 tok/s bij 11,8 GB. Daarom hier een expliciete waarschuwing.
            if is_cuda and not waarschuwing["gegeven"] and vram > 0.92 * vram_totaal:
                waarschuwing["gegeven"] = True
                melding = (
                    f"\n  !! rang {RANG}: {vram:.1f} GB in gebruik van "
                    f"{vram_totaal:.1f} GB. "
                    f"Waarschijnlijk wordt er naar systeem-RAM uitgeweken.\n"
                    f"     Verlaag --micro-batch en verhoog --grad-accum met "
                    f"dezelfde factor: de effectieve batch blijft gelijk\n"
                    f"     en de doorvoer kan een veelvoud omhoog.\n")
                # Alleen melden was niet genoeg: op 17-08 liep de run negen uur
                # door op een achtste van de doorvoer. Standaard stopt hij hier,
                # met een checkpoint, zodat hervatten een commando is. Niet met
                # een directe exit: bij meer rangen moet iedereen samen stoppen,
                # anders wachten de anderen eeuwig op een collectieve stap.
                print(melding, flush=True)
                if cfg.stop_bij_uitwijken:
                    stoppen["nu"] = True
                    stoppen["uitgeweken"] = melding
            gem = loss_som / cfg.log_every
            zeg(f"{stap:>7,} {gem:>8.4f} {laatste_val:>8.4f} {lr:>9.2e} "
                  f"{tps:>9,.0f} {vram:>6.1f}G {100*stap/cfg.max_steps:>9.1f}%")
            schrijver.writerow([stap, stap * cfg.tokens_per_step, round(gem, 5),
                                round(laatste_val, 5), lr, round(tps), round(vram, 2),
                                round(time.time() - t0)])
            log.flush()
            loss_som = 0.0
            t_venster = time.time()
            moet_stoppen()

        if stap % cfg.eval_every == 0:
            laatste_val = evalueer(model, val_data, cfg.eval_batches,
                                   cfg.micro_batch, autocast)
            if WERELD > 1:
                # Iedereen dezelfde waarde, anders besluit de ene rang tot een
                # beste.pt en de andere niet, en onder FSDP hangt dan de run.
                v = torch.tensor([laatste_val], device=device)
                dist.all_reduce(v)
                laatste_val = float(v.item()) / WERELD
            ppl = math.exp(min(laatste_val, 20))
            zeg(f"{'':>7} {'':>8} {laatste_val:>8.4f} {'':>9} {'':>9} {'':>7}"
                  f"   val-perplexiteit {ppl:,.1f}")
            if laatste_val < beste_val:
                beste_val = laatste_val
                bewaar("beste.pt", laatste_val)
            t_venster = time.time()

        if stap % cfg.save_every == 0:
            bewaar("laatste.pt", laatste_val)

    bewaar("laatste.pt", laatste_val)
    log.close()
    if stoppen["uitgeweken"]:
        if WERELD > 1:
            dist.barrier()
            dist.destroy_process_group()
        raise SystemExit(
            stoppen["uitgeweken"] + "     Gestopt, checkpoint bewaard als laatste.pt.\n"
            "     Draai met --geen-stop-bij-uitwijken om dit te negeren.\n")
    duur = time.time() - t0
    zeg(f"\n{'='*70}")
    zeg(f"  {stap:,} stappen in {duur/60:.1f} min | "
          f"{stap*cfg.tokens_per_step/1e6:.0f}M tokens gezien")
    zeg(f"  beste val-loss {beste_val:.4f} (perplexiteit {math.exp(min(beste_val,20)):,.1f})")
    zeg(f"  checkpoints in {uitvoer}")
    zeg(f"{'='*70}")
    if WERELD > 1:
        # Wachten voordat het proces weg is: rang 0 schrijft nog en de andere
        # rangen mogen de groep niet onder hem uit trekken.
        dist.barrier()
        dist.destroy_process_group()
    return beste_val


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Boterham trainen")
    p.add_argument("--preset", default="lite", choices=list(PRESETS))
    p.add_argument("--naam", default=None)
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=32)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--schema", default="wsd", choices=["wsd", "cosine"],
                   help="wsd laat je een run verlengen zodra er meer data is")
    p.add_argument("--decay-frac", type=float, default=0.15,
                   help="deel van de stappen dat afbouwt (alleen bij wsd)")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--geen-compile", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--geen-stop-bij-uitwijken", action="store_true",
                   help="doorgaan als CUDA naar systeem-RAM uitwijkt; standaard stopt de run daar")
    p.add_argument("--opnieuw", action="store_true", help="negeer bestaand checkpoint")
    p.add_argument("--verdeling", default="ddp", choices=["ddp", "fsdp"],
                   help="fsdp verdeelt gewichten en optimizerstaat; nodig vanaf ~1,5B")
    p.add_argument("--vocab-veelvoud", type=int, default=1,
                   help="vocabulaire opvullen tot een veelvoud, bv. 128; alleen voor nieuwe runs")
    p.add_argument("--seed", type=int, default=TrainConfig.seed)
    a = p.parse_args()

    cfg = TrainConfig(
        preset=a.preset, naam=a.naam or f"boterham-{a.preset}", max_steps=a.steps,
        seq_len=a.seq_len, micro_batch=a.micro_batch, grad_accum=a.grad_accum,
        lr=a.lr, warmup_steps=a.warmup, eval_every=a.eval_every,
        save_every=a.save_every, compile=not a.geen_compile,
        grad_checkpoint=a.grad_checkpoint,
        stop_bij_uitwijken=not a.geen_stop_bij_uitwijken,
        schema=a.schema, decay_frac=a.decay_frac, verdeling=a.verdeling,
        vocab_veelvoud=a.vocab_veelvoud, seed=a.seed)
    train(cfg, hervat=not a.opnieuw)
