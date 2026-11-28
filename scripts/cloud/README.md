# Boterham op een gehuurde GPU

> Voor de 0,5B-run: gebruik `node.sh`. Dat script doet alles wat hieronder met
> de hand staat, plus een bewaker die ingrijpt als de run stilvalt en het
> checkpoint naar de Hub duwt voordat de machine weg mag.
>
>     bash scripts/cloud/node.sh opzetten
>     bash scripts/cloud/node.sh data
>     bash scripts/cloud/node.sh proef
>     bash scripts/cloud/node.sh pretrainen 37
>     bash scripts/cloud/node.sh finetunen
>     bash scripts/cloud/node.sh uitleveren

Voor alleen finetunen op een verse node vervangt `finetune-data` de stap
`data`. Die haalt alleen tokenizer, instructiedata en het 0,5B-checkpoint op;
de twintig GB aan pretraining-tokenstromen zijn dan niet nodig.

    bash scripts/cloud/node.sh finetune-data
    bash scripts/cloud/node.sh finetunen

Zonder variabelen herhaalt `finetunen` ronde 1. Voor ronde 2 gaan het
SFT-checkpoint van ronde 1 en `ronde2-schoon.jsonl.gz` eerst met `scp` naar de
node (ze staan niet op de Hub), en dan:

    FT_CHECKPOINT=runs/boterham-0.5B-sft/beste.pt FT_NAAM=boterham-0.5B-r2 \
    FT_DATA=data/instructie/ronde2-schoon.jsonl.gz FT_EPOCHS=1 FT_LR=2e-5 \
    FT_GEDULD=4 bash scripts/cloud/node.sh finetunen

Vanaf de laptop doet `scaleway.sh opzetten-finetune` het opzetten, het
uploaden en de hashcontrole in één stap, zonder de tokenstromen:

    bash scripts/cloud/scaleway.sh koppel 51.x.x.x l4
    bash scripts/cloud/scaleway.sh opzetten-finetune runs/boterham-0.5B-r2/beste.pt data/instructie/ronde3-schoon.jsonl.gz
    bash scripts/cloud/scaleway.sh ssh "cd ~/boterham && FT_CHECKPOINT=runs/boterham-0.5B-r2/beste.pt \
      FT_NAAM=boterham-0.5B-r3 FT_DATA=data/instructie/ronde3-schoon.jsonl.gz FT_EPOCHS=1 \
      FT_LR=2e-5 bash scripts/cloud/node.sh finetunen"

Gemeten op 22-10-2026 op een L4: 10.600 tot 10.900 tokens/s, 17 tot 19 GB VRAM.
Ronde 2 (55 miljoen tokens, 1.006 stappen) duurde 105 minuten, ronde 3 (70
miljoen tokens, 1.213 stappen) 126 minuten. Uploaden gaat met ongeveer 2,4 MB/s,
dus een checkpoint van 2 GB kost 13 minuten; downloaden is veel sneller.

L4's zijn bij Scaleway vaak uitverkocht. Een vrije kaart staat soms maar een
paar minuten in de lijst, dus wie wacht moet regelmatig kijken met
`scw instance server-type list zone=fr-par-2` (en `pl-waw-2`, `fr-par-1`).
Een mislukte start laat een gearchiveerde server achter die opslag en een IP
kost: verwijder die met `with-volumes=all with-ip=true`.

Waarom dit loont, gemeten op de RTX 4060 Laptop van dit project:

| | 4060 Laptop (8 GB) | L4 (24 GB) | H100 (80 GB) |
|---|---:|---:|---:|
| prijs | eigen machine | €0,79/uur | €2,87/uur |
| `lite` op 2B tokens | ~37 uur | ~9 uur (**€7**) | ~2 uur (€6) |
| `base` op 4B tokens | past niet in 8 GB | ~70 uur (€55) | ~10 uur (**€27**) |

De 4060 haalt met micro-batch 4 aanhoudend **15.000 tokens/s bij 5,9 GB VRAM**,
gemeten terwijl er vier fetchers naast draaiden.

Die getallen lagen lang op 7.000-9.000 tokens/s, en dat had niets met de kaart
te maken. `torch.compile` viel stil terug op eager omdat de triton-versie niet
bij torch paste: torch 2.7 wil triton 3.3, er stond 3.6, en dan mislukt de
import van `triton_key`. `train.py` vangt dat netjes af en traint gewoon door,
dus je merkt het alleen aan de regel `compile : uit` en aan een doorvoer die
bijna de helft scheelt.

**Controleer dit op elke gehuurde instance voordat je een lange run start.** Een
uur H100 die op eager draait kost je het dubbele voor hetzelfde resultaat:

```bash
python -c "import torch; from src.model import build_model; \
  m=torch.compile(build_model('tiny').cuda()); \
  x=torch.zeros((1,64),dtype=torch.long,device='cuda'); \
  m(x,labels=x)['loss'].backward(); print('compile werkt')"
```

Met 8 GB blijft micro-batch 4 wel de bovengrens: micro-batch 8 loopt over naar
systeem-RAM en zakt naar 2.112 tokens/s. Meer VRAM lost dat op, en dat is precies
wat je huurt. De 0,5B (`base`) past sowieso niet: alleen al gewichten, gradienten
en de twee AdamW-momenten zijn 7,8 GB, voordat er een activatie is berekend.

Let op de onderste rij: voor `base` is de H100 niet alleen sneller maar ook
**goedkoper in totaal**. Zes keer de rekenkracht voor 3,5 keer de prijs.

## Wat je uploadt

Alleen de tokenstromen en de tokenizer, niet het ruwe corpus:

```
data/bin/       train-*.bin, val.bin, meta.json
tokenizer/      boterham.json
```

Dat is klein: tokens zijn uint16, dus 2 bytes per stuk. Bij 4 miljard tokens is
het 8 GB. Het ruwe corpus (ruim 1 GB gecomprimeerd aan JSONL) hoeft niet mee;
dat is alleen nodig om de bins opnieuw te maken.

## Instance

Afgelezen van de Scaleway-API op 20-09-2026, prijzen per uur exclusief btw.
Let op de zones: PAR-2 biedt alleen de H100 aan, en **pl-waw-2 (Warschau) is
de enige zone waar zowel een L4 als een H100 los te krijgen is**, voor dezelfde
prijs.

| doel | instance | prijs | waar |
|---|---|---:|---|
| rooktest | `L4-1-24G` | €0,7875 | pl-waw-2 |
| `lite` volledig | `L4-1-24G` | €0,7875 | pl-waw-2 |
| `base` volledig | `H100-1-80G` | €2,8665 | pl-waw-2 of fr-par-2 |

Kies een image met NVIDIA-drivers erin: `ubuntu_noble_gpu_os_12`. Op kale
Ubuntu ben je een uur kwijt aan CUDA installeren op een klok die loopt.

### Uitstoot per kaart en per zone

De console noemt bij elke zone een `gCO2e/hour`, en dat getal hangt aan de
kaart *en* aan het stroomnet van het land. Afgelezen op 20-09-2026:

| kaart | PAR 1 | PAR 2 | WAW 2 |
|---|---:|---:|---:|
| L4-1-24G | 7,44 | 8,5 | 33,58 |
| H100-1-80G | niet aangeboden | **31,588** | niet afgelezen |

Frankrijk draait grotendeels op kernenergie en Polen op kolen, en dat is het
hele verschil: voor de L4 scheelt Warschau een factor vier. Voor de H100 is de
Poolse waarde hier niet afgelezen, maar met diezelfde factor kom je rond de
125 gCO2e/uur uit.

Wat dat betekent voor een run op de H100 in PAR 2:

| duur | uitstoot |
|---|---:|
| 10 uur | 0,32 kg |
| 35 uur | 1,1 kg |
| 86 uur | 2,7 kg |

Klein in absolute zin, en dat is ook het punt: het hoort bij de claim dat dit
zonder staatssteun en zonder supercomputer kan. Een getal dat je kunt noemen is
meer waard dan een getal dat je moet uitleggen, dus lees het af bij het huren en
schrijf het op.

Neem 100 GB block storage: 8 GB bins, en checkpoints van ongeveer 6 GB per stuk
(gewichten plus de twee AdamW-momenten).

## Volgorde die je credits spaart

1. **Rooktest van een uur op de L4 (€0,79).** Upload de bins, draai honderd
   stappen, kijk of de doorvoer klopt met wat je verwacht. Eén euro verzekering
   op een run van tientallen.
2. **`lite` volledig op de L4.** Dat is je bewijs dat de hele keten werkt, met
   echte EuroEval-cijfers.
3. **Pas dan `base` op de H100.**

En houd de helft van je tegoed achter. Niemand krijgt een run van tien uur in
één keer goed; het verschil tussen "ik heb een model" en "ik had één kans"
is of je een tweede poging kunt betalen.

## Opzetten

```bash
# op de instance
git clone <jouw repo> boterham && cd boterham
bash scripts/cloud/setup.sh

# vanaf je laptop: alleen bins en tokenizer
scp -r data/bin tokenizer root@<ip>:/root/boterham/data/

# rooktest
python train.py --preset lite --naam rooktest --steps 100 \
    --micro-batch 16 --grad-accum 8 --eval-every 50

# de echte run, losgekoppeld zodat je ssh mag afsluiten
tmux new -s boterham
python train.py --preset lite --steps 16000 --micro-batch 16 --grad-accum 8
# Ctrl+B dan D om los te koppelen; `tmux attach -t boterham` om terug te kijken
```

Vanaf je laptop kun je ondertussen `python status.py` blijven draaien op de
instance via ssh.

## Batchgrootte per kaart

`micro_batch` is wat er tegelijk op de kaart past, `grad_accum` hoe vaak dat
wordt opgeteld voordat de optimizer een stap zet. Het product bepaalt de
effectieve batch en dus het leergedrag; alleen de verdeling verandert per kaart.

| kaart | preset | micro_batch | grad_accum | tokens per stap |
|---|---|---:|---:|---:|
| 4060 8 GB | lite | 4 | 32 | 131.072 |
| L4 24 GB | lite | 16 | 8 | 131.072 |
| H100 80 GB | lite | 48 | 3 | 147.456 |
| H100 80 GB | base | 16 | 8 | 131.072 |

Begin lager dan de tabel en kijk naar de VRAM-regel in de logs. `train.py`
waarschuwt zodra je boven 92% van het geheugen komt, want daarboven wijkt CUDA
stilletjes uit naar systeem-RAM en zakt je doorvoer met een factor zeven zonder
dat er een foutmelding komt.

## Afsluiten

Een instance die je vergeet te verwijderen kost gewoon geld. Na het downloaden
van je checkpoint:

```bash
scp root@<ip>:/root/boterham/runs/boterham-lite/beste.pt ./runs/
# en daarna de instance verwijderen in de Scaleway-console
```
