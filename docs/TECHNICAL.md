# Boterham, technical

For anyone working on the data, the training or the measurements. The general
explanation is in the [README](../README.md).

## The pipeline at a glance

| step | script | output |
|---|---|---|
| fetch | `scripts/haal_alles_op.py`, `src/data/fetch_*.py` | `data/corpus/` |
| cleaning, PII, dedup, decontamination | `scripts/bouw_corpus.py` | `data/schoon/`, `DATASHEET.md` |
| tokenizer and token streams | `src/build_tokenizer.py`, `src/data/tokenize_corpus.py` | `tokenizer/boterham.json`, `data/bin/` |
| pretraining | `train.py` (on the H100 via `scripts/cloud/node.sh`) | `runs/<naam>/beste.pt` |
| finetuning data | `src/data/bouw_instructie.py`, `src/data/bouw_ronde2.py` | `data/instructie/*.jsonl.gz` |
| final cleaning | `src/data/schoon_ronde.py` | `data/instructie/ronde2-schoon.jsonl.gz` |
| finetuning | `finetune.py` | `runs/<naam>/beste.pt`, `log.csv`, `config.json` |
| export | `src/evaluation/export_hf.py` | `export/<naam>/` (Hugging Face format) |
| measurement | `src/evaluation/ijkset.py`, `scripts/proef_taken.py`, EuroEval | `runs/ijkset/`, `euroeval_benchmark_results.jsonl` |

## The model

| | value |
|---|---|
| preset | `base` |
| parameters | 488.3M (447.4M without the shared embeddings) |
| layers, width | 26 layers, width 1,280, SwiGLU 3,456 |
| attention | 20 query heads, 4 key/value heads (GQA), RoPE, QK-norm |
| context | 2,048 tokens |
| tokenizer | custom byte-level BPE, 32,002 tokens, digits split individually, chat and thinking tokens |
| export | `Qwen3ForCausalLM`; logits match our own implementation to within 9.5e-06 |

The architecture is in `src/model.py` and was trained from scratch: it contains
no weights from any other model.

## Data

### Pretraining

The corpus is public as
[`ToetsChecker-Research/beleg`](https://huggingface.co/datasets/ToetsChecker-Research/beleg):
4,218,472 documents, 35.6 billion characters, 29 sources. Roughly two thirds is
Dutch (Wikipedia, Handelingen, Kamerstukken, case law, legislation, Staatsblad,
Europarl, EUR-Lex) and one third English (English Wikipedia, Common Pile). All
sources are public domain (Article 11 of the Dutch Copyright Act) or openly
licensed; the license, counts and what each filter removed are listed per
source in [`DATASHEET.md`](../DATASHEET.md).

What happens to each document: normalization and quality filters per source
(`src/data/clean.py`), personal data replaced according to a per-source policy
(`src/data/pii.py`), exact and near duplicates removed with MinHash and LSH
(`src/data/dedup.py`), and every document that shares a 13-gram with a EuroEval
test set is removed in its entirety (`src/data/decontaminate.py`).

The mixing ratios are in `src/data/mix.py`, with the reasoning per source. The
0.5B run saw 8.0 billion tokens; above 5.0 billion the small sources are
repeated, with a cap of six epochs per source.

### Finetuning, round 2

Round 1 (575,211 examples) showed six gaps in the probe battery: for ScaLA and
MMLU the label came after a thinking block; abstention was a type check ("is
there a year in the text?") instead of reading; the multiple-choice set
contained not a single knowledge question; summarization was 97% case law; the
model refused everything that came without a text; and multi-turn
conversations existed only in English. `src/data/bouw_ronde2.py` builds a
separate part for each gap; the details are in the docstrings there.

The mix then goes through `src/data/schoon_ronde.py`. Measured on 2026-10-21:

| step | removed | mainly |
|---|---:|---|
| exact duplicates | 16,990 | `som` 5,869, `opdracht` 4,851, `gesprek` 3,572 |
| more than three answers to the same prompt | 3,470 | `opdracht` 3,331 |
| translation pair with different numbers than the source | 263 | alignment errors in EUR-Lex |
| resembles the calibration set or the probe battery | 131 | `som` 59, `opdracht` 50 |
| **remaining** | **315,248** | of 336,102 |

Composition after cleaning, per task: `meerkeuze` 54,994, `som` 52,072,
`extractief` 41,079, `taal` 39,076, `wikifeit` 29,957, `grammatica` 25,000,
`onthouding` 17,469, `samenvatten` 12,395, `vertalen` 11,443, `openvraag`
10,000, `gesprek` 8,103, `onbestaand` 6,578, `opdracht` 2,730, `geenkennis`
2,000, `kennis` 1,328, `onbegrepen` 986, `valse_premisse` 38. "I don't know"
answers make up 6.9% of all answers. The step writes the exact report to
`data/state/schoon_ronde2.json`.

Two known limitations, left in deliberately:

- 4,395 new summaries is not much; two thirds of the Wikipedia candidates fail
  the grounding gate. More can be obtained with `wiki_scan --romp-kans 0.3`.
- The English conversations (Dolly, Aya, OpenAssistant) outnumber the Dutch
  ones. There is no large Dutch conversation dataset that is written by humans
  and has an open license.

### Finetuning, round 3

Round 2 showed four new problems on the calibration set and EuroEval. The model
said "Ik ken geen plaats die Maastricht heet" ("I know of no place called
Maastricht"), because the question form of `onbestaand` predicted the refusal.
When an attribute was missing, it took a value of the same type ("Hoe breed is
de brug?", "How wide is the bridge?", got "240 meter"). On ScaLA it said "ja"
(yes) 90% of the time. And it answered a standalone who-question by saying who
made it. There was also no RAG data. `src/data/bouw_ronde3.py` builds one part
per issue; the reasoning is in the docstrings.

| part | count | what |
|---|---:|---|
| `scala` | 20,660 | 10,330 sentence pairs from Wikipedia introductions: two adjacent words swapped (7,573) or an article, preposition or auxiliary verb removed (2,757), in the EuroEval format with examples as earlier turns |
| `rag` | 19,416 | 3 to 5 numbered passages, answer with the passage number; 3,524 without the answer in any passage; 1,916 citizen questions from Rijksoverheid (CC0) |
| `bekend` | 12,000 | the questions from `onbestaand` about real places, people and works, with the answer from the introduction |
| `squadparen` | 10,000 | an unanswerable SQuAD-nl question next to an answerable one about the same paragraph |
| `attribuut` | 8,000 | length given and width asked, born given and died asked, founded and dissolved, population and mayor |
| `koppen` | 5,001 | a headline for a Wikinews article, summaries as a bulleted list or in a requested number of sentences |
| `makers` | 3,000 | "Wie heeft X ontworpen?" ("Who designed X?") with the real answer |

On top of that comes repetition from round 2 (capped per task, `onbestaand`
reduced to 3,500, identity once per question) and 12,000 case law summaries from
round 1 that were not yet in round 2. After decontamination (3,915 removed,
mostly SQuAD paragraphs that overlap with a Wikipedia test set) and
`schoon_ronde`, **210,122** remain, 70.2 million tokens. "I don't know" is 8.9%
of the answers; with the old abstention repetition at 6,000 it was 10.2%, and
the EuroEval SQuAD test does not contain a single unanswerable question.

Two checks make the difference for `scala`. A swapped pair only counts if that
order never occurs in 630,000 introductions and the correct order does, and
then only if both words occur at least 50 times; with a rare word in it, every
pair has a count of zero and the count says nothing. Removing a word is only
allowed for words whose removal breaks the sentence; removing an adjective
mostly produced a correct sentence in the trial. The subjects of the
calibration set (Maastricht, Rembrandt, ...) are on a blocklist, so that the
calibration set measures behavior and not memory.

```bash
python -m src.data.bouw_ronde3 --deel alles    # seven parts, a few minutes
python -m src.data.bouw_ronde3 --deel mix      # ronde3-schoon.jsonl.gz
```

### Finetuning, round 4

Two reasons. The TNO report (GPTNL-DEL-4002, figure 21) measures GPT-NL on
seven Dutch tasks, not four: also sentiment (DBRD), named entity recognition
(CoNLL-nl) and common sense (HellaSwag-nl). There was nothing in the data for
those. And a chat test with 38 questions as people actually type them
(`scripts/chattest.py`) showed that round 3 only recognizes a task by the
format it was trained on: a text with a question below it, without "Tekst:"
and "Vraag:", returned the first paragraph. `src/data/bouw_ronde4.py` builds
seven parts:

| part | count | what |
|---|---:|---|
| `formaten` | 30,000 | reading questions and search results in ten formats: without labels, question above the text, documents in the system message, a long text with the relevant paragraph somewhere in the middle, first the text and the question later. A quarter without an answer |
| `ner` | 16,000 | Wikipedia sentences with names labeled as person, location, organization or miscellaneous; 70% in the EuroEval JSON format |
| `vervolg` | 16,000 | which of four sentences comes next (the HellaSwag format); 2,819 from recipes |
| `sentiment` | 11,091 | statements from parliamentary debates with a clear judgment, neutral ones from legislation and Wikipedia |
| `systeem` | 8,000 | existing examples with a role or rule as the system message |
| `uitleg` | 7,500 | long answers: Rijksoverheid pages, recipes, introductions of large Wikipedia articles, and Rijksoverheid summaries |
| `doorvragen` | 6,000 | two or three questions in one conversation; only the last one counts |

Plus 125,251 examples repeated from round 3, with `extractief` at everything
available (28,721), because reading dropped in round 3. After decontamination
and `schoon_ronde`: **220,878 examples, 73.4 million tokens**.

The checks: a name only counts if the article about that name gives its type
and every capital letter in the sentence is accounted for (in Dutch only names
and adjectives derived from them are capitalized); a judgment follows from a
fixed word list, with no negation before it and no "maar" ("but") in the
sentence; the real next sentence is the real one, and the distractors come from
at least four sentences further on or from a different document; an answer
appears verbatim in the text or is the text of the source itself.

```bash
python -m src.data.bouw_ronde4 --deel alles    # seven parts, about 25 minutes
python -m src.data.bouw_ronde4 --deel mix      # ronde4-schoon.jsonl.gz, 14 minutes
```

## Training

### Pretraining

`train.py`, preset `base`, on one H100 PCIe (Scaleway, 2026-09-20 and 21):
15,266 steps of 524,288 tokens (8.0 billion), micro-batch 16, warmup followed by
a constant rate with decay from step 12,976 (wsd), peak lr 3e-4,
`torch.compile` on, 72,650 tokens per second, 31 hours, about EUR 89.
Resumable: the model, the optimizer and the position in the lr schedule are
stored in the checkpoint. The runbook for the rented GPU is in
[`scripts/cloud/README.md`](../scripts/cloud/README.md).

### More than one GPU

`train.py` runs on several GPUs through `torchrun` or Slurm (`srun`), with two
modes:

| `--verdeling` | what each GPU holds | when |
|---|---|---|
| `ddp` (default) | the whole model, its own part of the batch | up to about 0.5B |
| `fsdp` | a slice of the weights, gradients and optimizer state (FSDP2, one unit per block) | from about 1.5B, where AdamW in fp32 no longer fits on a 64 GB GPU |

Under FSDP the weights are gathered in bf16 and the gradients summed in fp32.
Checkpoints stay ordinary full state dicts, so export and finetuning read them
without FSDP. Each rank keeps its own data generator state in the checkpoint,
so a resumed run does not repeat windows. On SIGTERM (which Slurm sends before
the time limit with `--signal=TERM@300`) the run writes `laatste.pt` and the
next job resumes from it. `--vocab-veelvoud 128` pads the vocabulary for new
runs so the output projection is aligned.

Tested so far with two ranks on a CPU (gloo): training, resuming, and loading
an FSDP checkpoint into a plain model with identical validation loss. Not yet
tested on AMD hardware. The Slurm script for LUMI-G is
[`scripts/lumi/train.sbatch`](../scripts/lumi/train.sbatch); the lines marked
`VERIFIEER` need checking on the system itself.

```bash
sbatch --nodes=4 --time=12:00:00 scripts/lumi/train.sbatch \
    --preset 1.5B --verdeling fsdp --vocab-veelvoud 128 --naam boterham-1.5B
```

### Finetuning

`finetune.py`. What it does and why:

| component | choice | reason |
|---|---|---|
| loss | only on the answer tokens (the prompt gets label -100) | 78% (round 2) to 96% (round 1) of the tokens are prompt; otherwise the model memorizes court paragraphs |
| weighting | per answer token across the whole optimizer step, also across GPUs | otherwise a micro-batch with one summary counts as much as one with twenty questions |
| batches | filled by token budget, lengths rounded to 64 | a fixed batch size gives either wasted memory or three quarters padding |
| schedule | 3% warmup, then cosine down to 5% of the peak | the number of steps is fixed, so decaying until the end is possible |
| optimizer | AdamW (8-bit on the laptop) | plain AdamW takes 7.8 GB for 488M parameters, and the GPU has 8 |
| val split | by group (source document, fact, sum) | otherwise every val example has a near twin in train and the val loss measures memory |
| checkpoints | `beste.pt` at every new best val loss, `laatste.pt` (with optimizer) at every evaluation | a crash or a closed laptop lid costs at most `--eval-every` steps |
| resuming | data continues where it left off | see below |
| early stopping | `--geduld N`: stop after N evaluations without improvement | continuing to train on a fixed set that has overfit wastes compute |
| stopping metric | `beste.pt` and `--geduld` look at the mean of the loss per task, each task weighted equally (`--stopmaat token` for the old metric) | the loss over all tokens is dominated by the long answers; see below |
| provenance | `config.json` records the git commit, the sha256 of the data, and the torch and GPU versions | a run can only be repeated if you know which code and data it ran on |

Full finetuning, no LoRA. At 0.5B parameters it fits on any GPU with 8 GB or
more, and LoRA would route the two things that need to change most here (the
first answer token in classification, and the choice between answering and
refusing) through a narrow channel without memory requiring it.

Three bugs fixed on 2026-10-21, with what they cost:

1. **Resuming restarted the epoch.** After a restart the data stream began
   again at batch zero. A run executed in pieces therefore kept seeing the same
   beginning and never the tail. Now `stroom()` fast-forwards to
   `stap x grad_accum`; `scripts/test_finetune_hervat.py` proves that the
   sequence is exactly equal to that of an uninterrupted run.
2. **`laatste.pt` was only written at the end.** Only a Ctrl+C or the end of the
   run produced a resumable point; any other stop lost everything. Now it is
   written at every evaluation, and atomically (first `.tmp`, then swapped), so
   that a power failure during writing does not destroy the previous checkpoint.
3. **One token cache for all datasets.** `getokend-2048.npz` was shared by every
   file in `data/instructie/`, so switching between datasets meant tokenizing
   again every time. Now the cache carries the name of its source.

A fourth was added on 2026-10-22: **early stopping looked at the wrong
metric.** Round 3 stopped with `--geduld 4` at step 500 of 1,213, with
`beste.pt` at step 100. The val loss over all tokens stayed flat from step 100
onward (0.7465 to 0.7488), because `samenvatten` and `wikifeit`, with their
long answers, dominate the mean and barely moved. Meanwhile `rag` dropped from
0.069 to 0.028 and `onthouding` from 0.423 to 0.393. The mean per task
decreased at every evaluation (0.4647 to 0.4556), and that is now the default.
The run was completed from step 500 without early stopping; the final
checkpoint reached 0.7431 over all tokens and 55.9 on the calibration set,
against 53.2 at step 100.

Also measured on 2026-10-21, eight steps per setting on the real data:

| micro-batch | grad_accum | tokens/s | peak VRAM | per step |
|---:|---:|---:|---:|---:|
| 2,048 | 32 | 3,300 to 3,500 | 6.4 GB | 17 s |
| 4,096 | 16 | 3,200 to 3,450 | 6.9 GB | 17 s |

Equally fast, so 2,048: that leaves 0.5 GB more headroom before Windows falls
back to system memory when VRAM is full (that gives no error, only a multiple
of the compute time). The smoke test of 2026-10-08 at 4,096 reached 700 to
2,500 tokens per second, 43 s per step; that did not reproduce now. The cause
has not been established. Most likely other processes were using the GPU or
system memory at the time, because the difference is not in the setting. The
global batch stays the same: 32 x 2,048 = 16 x 4,096 = 65,536 tokens per step.

## Measurement

Three yardsticks, each for something different:

| yardstick | what | when |
|---|---|---|
| **calibration set** (`src/evaluation/ijkset.py`) | 122 fixed questions in nine categories, one score from 0 to 100; never used to build data | after every round, and for every reference model |
| probe battery (`scripts/proef_taken.py`) | 140 tasks for finding errors, with the raw output and the top 5 of the first token | when looking for gaps; not for comparing rounds, because round 2 was built on it |
| EuroEval 18 | the official Dutch benchmarks GPT-NL was measured on | for the numbers that are published |

### The calibration set

Categories: reading (SQuAD format, 18), abstention with a near miss (14),
grammar (ScaLA format, 20), multiple choice (MMLU format, 20), summarization
(WikiLingua format, 5), knowledge (15), nonexistent things (10), arithmetic
(10), language and instructions (10). The calibration score is the mean of the
category scores; the EuroEval core is the mean over reading, grammar, multiple
choice and summarization.

The texts were newly written, with invented names, so that no model can
retrieve the answer from memory. The checks work for any model: an "I don't
know" is recognized in many phrasings, and in classification the first word
counts. Every result carries a fingerprint of the questions and the checks;
results with a different fingerprint are not to be compared.
`src/data/schoon_ronde.py` keeps anything resembling it out of the training
data.

```bash
python -m src.evaluation.ijkset --model export/boterham-0.5B --naam boterham-r1
python -m src.evaluation.ijkset --model Qwen/Qwen3.5-2B --naam qwen3.5-2b --batch 8
python -m src.evaluation.ijkset --vergelijk runs/ijkset/boterham-r1.json runs/ijkset/qwen3.5-2b.json
```

Results on fingerprint `f87aad16826b` (one minute per model on the 4060 or the
L4). r3 step 100 is the checkpoint where the first attempt at round 3 stopped;
see Finetuning.

| category | r1 | r2 | r3 step 100 | r3 | Qwen3.5-2B |
|---|---:|---:|---:|---:|---:|
| reading (`lezen`) | 15/18 | 17/18 | 15/18 | 13/18 | 18/18 |
| abstention (`onthouding`) | 0/14 | 3/14 | 5/14 | 6/14 | 11/14 |
| grammar (`grammatica`) | 9/20 | 11/20 | 10/20 | 14/20 | 11/20 |
| multiple choice (`meerkeuze`) | 7/20 | 8/20 | 8/20 | 7/20 | 17/20 |
| summarization (`samenvatten`) | 0/5 | 2/5 | 3/5 | 3/5 | 1/5 |
| knowledge (`kennis`) | 4/15 | 3/15 | 6/15 | 5/15 | 12/15 |
| nonexistent (`onbestaand`) | 6/10 | 9/10 | 8/10 | 8/10 | 1/10 |
| arithmetic (`rekenen`) | 2/10 | 5/10 | 4/10 | 5/10 | 7/10 |
| language (`taal`) | 3/10 | 6/10 | 5/10 | 6/10 | 8/10 |
| **EuroEval core** | **40.8** | **57.4** | **58.3** | **59.3** | **65.0** |
| **calibration score** | **33.3** | **52.3** | **53.2** | **55.9** | **64.3** |

What round 3 changed, looking at individual answers: "In welke provincie ligt
Maastricht?" ("In which province is Maastricht?") and "Wie schreef Romeo en
Julia?" ("Who wrote Romeo and Juliet?") now get the correct answer instead of
"I don't know that one" (both are on the blocklist, so not from the training
data), and "Hoe breed is de brug?" ("How wide is the bridge?") gets "De tekst
noemt dat niet" ("The text does not mention that") instead of the length.
Reading went from 17 to 13: the model sometimes picks the wrong span
("Zuiderzee" for "Van wie kwam het plan?", "Whose plan was it?") or half a
name. In the mix, the plain reading repetition went from 40,000 to 20,000; that
is the first suspect.

Why Qwen3.5-2B as the reference. GPT-NL has no public weights (as of October
2026), so it cannot be run on the calibration set. Qwen3.5-2B is the strongest
model that fits on the 4060 in bf16 and was already available locally. It is
four times as large and trained on data we deliberately do not use, so it is an
upper bound to look at and not an equal opponent. We compare against GPT-NL
itself on EuroEval.

What stands out: Qwen writes summaries longer than 60% of the source and almost
always says "no" on grammar; Boterham copies the document or refuses when
summarizing. Boterham answers every abstention question with a word from the
text of the requested type (the alderman when asked about the mayor), and that
is exactly the gap the `bijna` pairs in round 2 are meant to close.

### EuroEval

| task | metric | GPT-NL | r1 (2026-09-22) | r2 (2026-10-22) | r3 (2026-10-22) |
|---|---|---:|---:|---:|---:|
| SQuAD-nl | F1 | 51.0 | 45.2 (EM 35.1) | 45.1 (EM 35.3) | not yet measured |
| ScaLA-nl | MCC | 19.0 | -2.2 | -3.1 | +4.6 at step 100 |
| MMLU-nl | MCC | 2.0 | -0.8 (acc 24.5) | -0.8 (acc 24.4) | -1.3 at step 100 |
| WikiLingua-nl | BERTScore (EuroEval 15.16) | 61.0 | not measured | not measured | 54.3 (ROUGE-L 8.8) |

The GPT-NL figures come from a technical document by TNO (end of 2025) and are
not from our own EuroEval run; no version is given. MMLU-nl and ScaLA-nl are
marked as unofficial in EuroEval 18. EuroEval runs in its own environment
(`.venv-euroeval`) against `src/evaluation/serveer.py`.

Round 2 retained reading comprehension and stayed at chance level on ScaLA and
MMLU: on ScaLA the model said "ja" (yes) for 90% of the sentences. The gain on
the calibration set in grammar and multiple choice was therefore in the form of
the answer and not in the judgment. The ScaLA pairs of round 3 brought it above
zero for the first time after 100 steps.

**WikiLingua and BERTScore.** EuroEval 18 scores summarization with chrF++; up
to and including version 15 it was BERTScore (F1 with
`microsoft/mdeberta-v3-base`, times 100) plus ROUGE-L, and that is the metric
behind GPT-NL's 61.0. That is why WikiLingua also runs in EuroEval 15.16, in
its own environment `.venv-ee15`. That version has no upper bounds on its
dependencies, so the rest has to come from the same period:

```bash
python3 -m venv .venv-ee15
.venv-ee15/bin/pip install "euroeval==15.16.0"
.venv-ee15/bin/pip install "transformers>=4.51,<4.56" "datasets>=3,<4" "huggingface_hub<1.0" "pyarrow<18"
cd ~/ee15 && ~/boterham/.venv-ee15/bin/euroeval --model openai/boterham-r3 \
  --api-base http://127.0.0.1:8123/v1 --api-key dummy \
  --dataset wiki-lingua-nl --evaluate-test-split --num-iterations 1
```

The round 3 result is in `runs/euroeval15/`: BERTScore 54.3 and ROUGE-L 8.8,
from one iteration over the full test set of 1,296 documents, so without an
error margin. Run WikiLingua with `--num-iterations 1`. Each iteration picks a
different few-shot example and therefore regenerates all 1,296 summaries; on an
L4 that takes 15 to 18 minutes per iteration, and the default of ten iterations
takes three hours. Two runs at once against the same server are not faster.

## Starting a run

### On a rented L4 (Scaleway, EUR 0.79 per hour)

This is how rounds 2 and 3 were run on 2026-10-22. The steps are in
[`scripts/cloud/README.md`](../scripts/cloud/README.md); in short:

```bash
bash scripts/cloud/scaleway.sh koppel 51.x.x.x l4
bash scripts/cloud/scaleway.sh opzetten-finetune runs/boterham-0.5B-r2/beste.pt data/instructie/ronde3-schoon.jsonl.gz
# on the node:
FT_CHECKPOINT=runs/boterham-0.5B-r2/beste.pt FT_NAAM=boterham-0.5B-r3 \
FT_DATA=data/instructie/ronde3-schoon.jsonl.gz FT_EPOCHS=1 FT_LR=2e-5 \
bash scripts/cloud/node.sh finetunen
```

| | round 2 | round 3 |
|---|---:|---:|
| starting from | r1 | r2 |
| examples, tokens | 315,248, 55.0M | 210,122, 70.2M |
| steps | 1,006 | 1,213 |
| tokens/s | 8,900 to 10,900 | 10,600 to 10,900 |
| duration | 105 min | 126 min (52 + 74, see Finetuning) |
| val loss start to end | 1.170 to 0.676 | 0.782 to 0.743 |
| calibration score | 33.3 to 52.3 | 52.3 to 55.9 |

The whole day, including waiting for a free GPU, setup, two rounds and the
measurements, cost about EUR 5 in L4 hours (16:58 to 23:10).

### Round 2 on the laptop (RTX 4060, 8 GB)

This is how round 2 started; after step 200 it was moved to the L4, because
it made the laptop too slow to work on at the same time.

```bash
python -m src.data.schoon_ronde data/instructie/ronde2.jsonl.gz    # if ronde2-schoon does not exist yet

python finetune.py --checkpoint runs/boterham-0.5B-sft/beste.pt \
  --data data/instructie/ronde2-schoon.jsonl.gz --naam boterham-0.5B-r2 \
  --epochs 1 --lr 2e-5 --optimizer adamw8bit --grad-checkpoint \
  --micro-tokens 2048 --grad-accum 32 --eval-every 100 --geduld 4
```

1,140 optimizer steps of 65,536 tokens. Measured at 17 seconds per step, so
about **6 hours of compute plus 12 evaluations**, and no cost other than
electricity. Resumable: running the same command again continues from the last
evaluation. Set the lid-close action in the power settings to "do nothing";
the wake lock in `finetune.py` prevents sleep, but not the lid.

Status at 2026-10-21 23:35: paused after step 200, with `laatste.pt` at that
point. The same command continues from there. Val loss per evaluation:

| step | val loss | `meerkeuze` | `grammatica` | `onbestaand` | `opdracht` | `taal` | `extractief` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.170 | 2.364 | 0.823 | 3.010 | 2.883 | 2.932 | 0.243 |
| 100 | 0.715 | 0.390 | 0.147 | 0.082 | 0.405 | 0.923 | 0.261 |
| 200 | 0.701 | 0.354 | 0.146 | 0.077 | 0.260 | 0.811 | 0.258 |

`extractief` goes up slightly at the first evaluation. That is the task on
which Boterham is closest to GPT-NL, so that column is the first one to watch
as the run continues.

`runs/boterham-0.5B-sft/beste.pt` is round 1, restored from the export with
`python scripts/hf_naar_native.py`.

### Round 2 on a rented L4 (Scaleway, EUR 0.79 per hour)

```bash
bash scripts/cloud/node.sh opzetten
bash scripts/cloud/node.sh finetune-data
# scp runs/boterham-0.5B-sft/beste.pt and data/instructie/ronde2-schoon.jsonl.gz to the node
FT_CHECKPOINT=runs/boterham-0.5B-sft/beste.pt FT_NAAM=boterham-0.5B-r2 \
FT_DATA=data/instructie/ronde2-schoon.jsonl.gz FT_EPOCHS=1 FT_LR=2e-5 \
FT_GEDULD=4 bash scripts/cloud/node.sh finetunen
```

`finetune-data` fetches the tokenizer from the Hub; the round 2 checkpoint and
data are not there and are copied with `scp`. Estimated, not measured: around
two hours including setup, so about **EUR 2**.

### After the run

```bash
python -m src.evaluation.export_hf runs/boterham-0.5B-r2/beste.pt --uit export/boterham-0.5B-r2
python -m src.evaluation.ijkset --model export/boterham-0.5B-r2 --naam boterham-r2
python -m src.evaluation.ijkset --vergelijk runs/ijkset/boterham-r1.json runs/ijkset/boterham-r2.json runs/ijkset/qwen3.5-2b.json
python scripts/proef_taken.py --model export/boterham-0.5B-r2 --uit logs/proef/r2.json
```

Then run EuroEval on all four tasks, against `src/evaluation/serveer.py` as
described under EuroEval.

### Checks

```bash
python scripts/test_model.py              # after every change to the model
python scripts/test_finetune_hervat.py    # resuming continues the data
python scripts/test_finetune_ddp.py       # distribution across GPUs
python scripts/test_laad.py               # tokenizing in chunks gives the same arrays
```

## Structure

```
src/model.py                 architecture
src/prompt.py                prompt format, shared by data, training and measurement
src/build_tokenizer.py       BPE tokenizer, digits split, PII placeholders atomic
src/data/
  fetch_*.py                 one fetcher per source
  clean.py, pii.py           cleaning and personal data, policy per source
  dedup.py, decontaminate.py duplicates and benchmark overlap
  mix.py                     mixing ratios, with the reasoning
  bouw_*.py                  finetuning data per task; bouw_ronde2.py for round 2
  schoon_ronde.py            final cleaning of a finetuning mix
  keuring.py, verkenner.py   reviewing data by hand and browsing it
  publiceer_hf.py            corpus to parquet and to Hugging Face
src/evaluation/
  ijkset.py                  the fixed calibration set with a single score
  evalueer.py                perplexity per source, own val tasks
  serveer.py                 OpenAI-compatible server for EuroEval
  export_hf.py               checkpoint to Hugging Face format
src/rag/                     BM25 search index over the corpus, with answer checking
train.py                     pretraining, also across multiple GPUs (torchrun)
finetune.py                  finetuning, also across multiple GPUs
chat.py                      local chat with an export
scripts/cloud/               runbook and scripts for a rented GPU
scripts/proef_taken.py       probe battery for finding errors
runs/                        log.csv and config.json per run, calibration set results
```

## Background per component

Below are the design choices per component, with the measurements that
supported them. The numbers reflect the moment the choice was made; the
current state is described above.

### Where the gains are

Not more parameters, but less waste. Three places where that becomes concrete:

**Data.** A corpus with thirty percent duplicates gives away thirty percent of
your GPU hours to drilling in the same paragraph. With little compute, dedup is
not hygiene but speed.

**Tokenizer.** Multilingual tokenizers spread their slots over a hundred
languages and chop up Dutch compounds: `arbeidsongeschiktheidsverzekering`
becomes seven to nine tokens with Llama. A tokenizer that only needs to know
Dutch does it in three. Thirty percent fewer tokens per sentence is thirty
percent more text per GPU hour and per context window.

**Sources.** Article 11 of the Dutch Copyright Act states that there is no
copyright on laws, decrees and judicial decisions of the public authorities.
`repository.overheid.nl` holds 8.6 million such documents, free and open.
Among them are 62,000 Handelingen: verbatim transcripts of parliamentary
debates, so naturally spoken Dutch with interruptions and argumentation. That
kind of language is almost absent from Wikipedia, and it is exactly what a
model needs to become fluent rather than encyclopedic.

### Models

| preset | total | without embeddings | layers | width |
|---|---:|---:|---:|---:|
| `tiny` | 21.7M | 9.4M | 6 | 384 |
| `lite` | 100.1M | 75.5M | 12 | 768 |
| `base` | 488.3M | 447.4M | 26 | 1280 |
| `1.5B` | 1.48B | 1.42B | 32 | 2048 |
| `3B` | 2.84B | 2.75B | 40 | 2560 |

The `1.5B` and `3B` presets are untrained and meant for `--verdeling fsdp`.

Architecture: pre-norm RMSNorm, grouped-query attention, RoPE, SwiGLU, tied
embeddings, QK-norm and z-loss. See [`src/model.py`](../src/model.py).

### Staying honest

The four benchmarks are not neutral with respect to our sources:

- **SQuAD-nl** is built on Dutch Wikipedia paragraphs.
- **ScaLA-nl** comes from the UD treebanks Alpino and LassySmall (news and Wikipedia).
- **WikiLingua-nl** is based on WikiHow articles.
- **MMLU-nl** is a translation of MMLU.

We train on Wikipedia. Without a countermeasure, the SQuAD paragraphs would be
in the corpus verbatim and a high score would mean nothing.

That is why decontamination is a hard gate, not an option:
[`src/data/decontaminate.py`](../src/data/decontaminate.py) builds an index of
13-gram hashes over all test sets, and every training document that shares even
one of them is removed in its entirety. On a first sample of 129,000 Wikipedia
chunks the contamination was 0.043%; the hits included a malaria article that
appears verbatim in SQuAD-nl.

The EuroEval repositories on Hugging Face are gated (HTTP 401), precisely to
prevent contamination. **Without `HF_TOKEN`** the index falls back to the public
source sets EuroEval is derived from (SQuAD-nl via GroNLP and the NFI,
WikiLingua via esdurmus, MMLU via cais, ScaLA via the UD treebanks). That covers
the bulk of the same text, but not all of it. **With a token** decontamination
is done against the real test sets. Set that token if you publish scores.

`DATASHEET.md` is generated automatically and contains, per source, the
license, the counts and what each step removed. That file is the evidence. It
covers all build rounds together, including the additions that leave the
existing shards untouched; `python scripts/schrijf_datasheet.py` regenerates it
from the reports in `data/state`, and with `--controleer` it also checks the
shards and reports every discrepancy.

### What of SQuAD-nl is in the training data, and why that is acceptable

The finetuning data contains 60,000 reading questions from the **train split**
of `GroNLP/squad-nl-v2.0` (CC BY-SA 4.0). That belongs here, because a reader
should be able to weigh it without having to discover it.

Why it does not undermine the score, checked per id against the dataset that
EuroEval 18 uses:

| EuroEval split | from GroNLP train | from dev | from test |
|---|---:|---:|---:|
| train (few-shot) | 1,024 | 0 | 0 |
| val | 0 | 256 | 0 |
| test (2,048) | **0** | 1,689 | 359 |

Not a single test example comes from the train split. SQuAD splits by
Wikipedia article, so the separation goes deeper than the question: the 442
titles in train and the 35 in dev are disjoint, and none of the 886 context
paragraphs in the EuroEval test appears in train. The 1,024 ids that EuroEval
puts in the prompt as few-shot examples have also been left out, even though
they are not test data.

What is also in there and what you should know: one in six of those examples
uses EuroEval's own instruction wording ("Beantwoord de volgende vraag over de
bovenstaande tekst in maximaal 3 woorden", "Answer the following question about
the text above in at most 3 words"). That is a public template and not test
data, but it is targeted practice on the format of the measurement. To
reproduce without it: `--eurovorm 0`.

Every document carries a `collection` field (`nederlands`, `engels` or
`bench`). Anyone who wants to verify the scores on a model that has not seen a
single benchmark text can filter out `bench` and retrain.

### Parallel processing on Windows

The corpus pipeline costs about 24 milliseconds per document and is fully
independent per document, so it should run on all cores. The obvious solution,
`multiprocessing.Pool`, does not work here: Windows starts child processes with
`spawn`, and for that they open a handle to their parent. If the main process
runs detached in the background, that fails with `OSError: [WinError 87]` and
the whole run crashes.

That is a particularly nasty bug, because it works in the foreground. It hits
exactly the long run you leave going overnight.

`scripts/bouw_corpus.py` therefore starts plain `python -m` subprocesses that
each read their own part and write their own part file. No handshake, no
megabytes of pickled text going back and forth, and a worker that crashes does
not take the rest down with it.

### Downloading without taking the source down

`repository.overheid.nl` does not publish a rate limit but does enforce one.
With sixteen parallel workers it answered almost every request with HTTP 429,
and our fetcher caught that with `except: return None`. The result: 125 fetched
index pages yielded 325 documents instead of well over 14,000. The progress bar
kept going. Two percent succeeded and nothing said so.

The lesson is not "use fewer workers". The lesson is:

1. **A rejected request must be retried, not thrown away.** Otherwise you lose
   data without noticing.
2. **Errors you swallow still exist.** `Throttle.report()` counts them and
   prints them after every run.

`Throttle` in [`src/data/common.py`](../src/data/common.py) regulates itself
with AIMD, the same principle as TCP congestion control: increase slowly on
success, halve immediately on a 429. That way you find the limit of a server
that does not publish it, without taking it down. After the fix: 97.7%
succeeded.

### Finetuning without external data

For three of the four benchmarks the training data can be made from our own
corpus, without translated English sets and without anything distilled from
another model:

| task | benchmark | where it comes from |
|---|---|---|
| summarization | WikiLingua-nl | the `inhoudsindicatie` of each ruling is a summary written by the court itself |
| extractive QA | SQuAD-nl | a question about a paragraph; the answer is a verbatim passage from it |
| abstention | our own goal | the same question, but the answer is not in the text |

That last one comes from no benchmark but from the goal of bringing
hallucinations down to zero. Each pair has the same question form and differs
only in whether the answer is in the context, so that the model learns to look
instead of guess. See [`src/data/bouw_instructie.py`](../src/data/bouw_instructie.py).

Training on that data is done by [`finetune.py`](../finetune.py), and that is
something other than `train.py` with a lower learning rate:

- **The loss only runs on the answer.** Of the 14.2 million tokens in the
  instruction set only 4.1% is answer; the rest is context and instruction. If
  you trained on everything, 96% of your gradient would go to memorizing court
  paragraphs the model has already seen in pretraining. The prompt tokens
  therefore get label -100.
- **Batches are filled by token budget, not by count.** An extractive question
  has a median of 166 tokens and a summary 1,474, in the same dataset. A fixed
  batch size then means either wasted memory or three quarters air. Examples
  of similar length go together until the budget is full, and the padding
  length is rounded to 64 so that only a handful of tensor shapes exist.
- **Padding is on the right, and there is no attention mask.** That is fine
  here: causal attention only looks backward, so no real token ever sees a pad
  token, and the pad positions themselves do not count in the loss. Left
  padding would break.
- **The token budget is 2,048 and not the 4,096 of pretraining.** That run was
  compiled; that is not possible here, because every batch has a different
  shape. Measured on the 4060: eager mode takes 4.9 GB at 2,048 tokens and
  9.7 GB at 4,096, and the latter does not fit in 8 GB. Windows then does not
  throw an OOM but silently moves to system RAM, and throughput drops from
  8,500 to 2,200 tokens per second.

The rest of the conversational ability has to come from permissively licensed
instruction data: Aya and OpenAssistant (both Apache 2.0, written by humans)
and Tatoeba (CC BY 2.0). What does *not* go in, and why: sets like
`ultrachat_200k_dutch` are listed as Apache 2.0 but were generated *by* a model
trained on scraped data, and `mc4_nl_cleaned` is ODC-BY but is still a web
crawl. That is the line we draw: crossing it costs the whole argument.

### Asking the corpus questions

A model of 100 million parameters can learn Dutch but cannot memorize the
facts, and a model that has to name a fact anyway makes one up. That is why the
corpus sits next to it as memory: the question first goes through a search
index, and the model gets to read the passages where the answer should be.
That is exactly the task it was finetuned on.

```bash
python -m src.rag.bouw_index                   # one time, eleven minutes
python -m src.rag.vraag "Waar komt de aardappel vandaan?"
python -m src.rag.vraag                        # conversation, line by line
python -m src.rag.vraag --zonder-model "..."   # search only, no GPU
```

The index over the whole clean corpus: 1,199,738 documents, 9,613,985
passages, 944 million postings, 8.9 GB on disk. A search takes 135 to 500 ms.

**BM25, not embeddings.** Every good Dutch embedding model was trained on
scraped data. Putting that on the retrieval side costs exactly the argument
this project stands on, and BM25 is also strong on what gets asked here: a
name, an amount, an ECLI, an article number.

**The answer is verified.** What the model says only goes out if it can be
found back in the context. Every number must appear in it verbatim, and the
content words must match for 80%, weighted by rarity: a common verb the model
adds itself costs almost nothing, while a name that appears nowhere in the text
rejects the answer. Whatever fails the check becomes "Ik weet dit niet." ("I
don't know."), with the reason attached. An answer that does pass gets its
sources: title, source and url for each passage the model saw.

See [`src/rag/motor.py`](../src/rag/motor.py) for the pipeline and
[`scripts/test_rag.py`](../scripts/test_rag.py) for what is guarded.

### The corpus in the browser

A corpus of 1.2 million documents in 24 gzip files cannot be inspected:
`zcat | head` gives the start of shard 0 and nothing else. That is why there is
a browser next to it. It puts the whole corpus behind a local web server, with
the counts per source, the funnel of the filters, browsing, a full document
view and full-text search. The instruction data gets the same treatment.

```bash
python -m src.data.verkenner --bouw
```

```bash
python -m src.data.verkenner
```

The build step exists because gzip is a stream and has no addresses: to read
document 800,000 you would have to decompress everything before it. The corpus
therefore goes once through the block store from
[`src/rag/blokstore.py`](../src/rag/blokstore.py): blocks of 128 documents,
compressed separately, with a table of start offsets alongside. A lookup then
costs one seek and one decompression. The metadata (source, id, url, license,
length) goes to parquet, so counting and filtering per source does not touch
the text.

Rerun the build step after every corpus build. If `data/schoon/` is empty
because a build is running, the browser falls back to the newest
`data/schoon-vorig-*`, because that is exactly the moment you need it.

### Finding what the filters miss

```bash
python scripts/doorlicht.py --per-bron 3000
```

`bouw_corpus.py` reports how many documents were removed per filter. That says
how often the filters hit and nothing about what got through.
`scripts/doorlicht.py` looks the other way: a sample per source, and then six
signals that each point to a known kind of junk. The same first line in many
documents (header line), a line that appears in more than 5% of the documents
(template), single letters with spaces between them (OCR), an email address or
IBAN that redaction missed, a block of text that appears twice in the same
document, and documents that consist of more than half digits and punctuation.

Each signal is a ratio with a sample size, not a verdict. "Wij
Willem-Alexander, bij de gratie Gods" in the Staatsblad belongs there; the same
line in Wikipedia is an error. The outcome is a list to look at, and the place
to fix something is [`src/data/clean.py`](../src/data/clean.py).

### Reviewing the data by hand

Until now every quality claim about this corpus came from a filter that judges
itself. That finds exactly the errors it was built for and no others: 69.5% of
the Wikipedia documents kept a header line without any counter complaining,
because the filter did not look at header lines.

`src/data/keuring.py` puts a pair of eyes against that. It serves a web page
with one item per screen, `1` good, `2` doubtful, `3` remove, and a letter for
the reason. The items alternate between four buckets: pretraining and
finetuning, each in Dutch and English. Pretraining documents come from
`data/corpus` and first go through the same cleaning as in the corpus build, so
that you review what the model reads. The text is shown in full, because
footers and appendices sit precisely at the end of a document.

The sample does not run out: per source a thread reads through the file with
random jumps and refills the pool for as long as reviewing continues. What
comes out is a rejection rate per source with a 95% interval below it, and that
is the starting point of every filter fix.

```bash
python -m src.data.keuring                                 # review on port 8300
python -m src.data.keuring --rapport                       # the results
python -m src.data.keuring --set instructie --poort 8301   # finetuning only
```

New reviewers find a walkthrough at `/uitleg`.

Several people can review at the same time. Everyone enters a name and goes
through the sample in the same order, so that the report also measures how
often reviewers agree (Cohen's kappa per pair). To share the page with people
who are not at this laptop:

```bash
python -m src.data.keuring --code <geheime-code>
tailscale funnel 8300     # https address; share it with ?code=<geheime-code> appended
```

The `instructie` set is usually worth the most per minute of reviewing: an
error in an instruction example teaches the model something wrong, while a
messy paragraph in the corpus is mostly noise.

The judgments go to `data/state/keuring-<set>.jsonl`, append-only. Undoing
(`u`) writes a line with `ongedaan` instead of deleting the previous one, so it
stays visible when a judgment changed meaning.

### Publishing the dataset

The dataset is the second goal of this project and in the long run the lasting
one. `src/data/publiceer_hf.py` converts `data/schoon/*.jsonl.gz` to parquet
with a fixed schema, writes the dataset card with the per-source table in it,
and can push the folder to the Hub.

```bash
# sample dataset: at most 300 documents per source, ready in a few minutes
python -m src.data.publiceer_hf --uit export/dataset-monster --per-bron-max 300

# the whole corpus
python -m src.data.publiceer_hf --uit export/dataset

# and only then publish (HF_TOKEN from the environment or from .env)
python -m src.data.publiceer_hf --uit export/dataset --push <naam>/boterham-nl
```

Each source is its own config, so anyone who only wants case law does not have
to pull the whole corpus:

```python
from datasets import load_dataset
recht = load_dataset("<naam>/boterham-nl", "rechtspraak", split="train")
```

Parquet rather than the jsonl.gz files as they are stored, for three reasons:
the dataset viewer only works on parquet with a fixed schema; `meta` differs
per source and is therefore included as JSON text so the schema stays stable;
and column-wise with zstd it is about a third smaller than gzipped jsonl.
`--push` is separate from the conversion, because uploading is the only step
here that cannot be undone.

### Privacy

Rechtspraak.nl only pseudonymizes the parties to the proceedings
(`[verzoeker]`, `[L]`). Lawyers, prosecutors, judges, clerks and experts appear
in full, including initials: in a sample of forty rulings we found more than
four names per case. Those are replaced as well, together with BSN numbers
(validated with the eleven test), IBANs (97 check), phone numbers, postal
codes, license plates and addresses.

The policy differs per source, and that is deliberate. In Handelingen the names
of members of parliament are kept: they are office holders in a record that the
States General publishes precisely so that it can be scrutinized, and erasing
them destroys the speaker structure the model needs to learn dialogue, without
protecting anyone. See `BELEID` in [`src/data/pii.py`](../src/data/pii.py).

### Why `verouderd/` exists

The first version of this project had no attention. `BoterhamBlock.forward`
computed `attn_outputs = self.o_proj(q)`: no keys, no values, no softmax, no
causal mask. `k_proj` and `v_proj` were created but never used. It was a stack
of position-blind MLPs. The loss went down nicely, because the model learned
the unigram distribution, and nothing in the code broke.

That is why [`scripts/test_model.py`](../scripts/test_model.py) now exists. It
checks, among other things, that changing token 0 affects the last prediction,
that the KV cache produces exactly the same result as a full forward pass, and
that *every* parameter receives a gradient. Run it after every change to the
model.
