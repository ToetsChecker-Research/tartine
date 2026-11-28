"""Figuren voor verslag en README, rechtstreeks uit de meetbestanden in de repo.

    .venv-euroeval/Scripts/python scripts/grafieken.py [--uit docs/figuren]

Bronnen (allemaal in git, zodat elke figuur na te rekenen is):
  runs/boterham-0.5B/log.csv            voortrainen 0,5B (kopie van de log op de Hub)
  runs/boterham-0.5B-sft/log.csv        finetunen ronde 1 (idem)
  runs/boterham-0.5B-r2/log.csv         ronde 2
  runs/boterham-0.5B-r3/log.csv         ronde 3
  runs/boterham-0.5B-r4-proef/log.csv   ronde 4, proef
  runs/boterham-0.5B-r4/log.csv         ronde 4, finale
  euroeval_benchmark_results.jsonl      EuroEval 18: lite en ronde 1 tot en met 4
  runs/euroeval15/...jsonl              EuroEval 15.16: WikiLingua-nl met BERTScore
  runs/ijkset/*.json                    ijkset, per vraag goed of fout

Onzekerheid:
  EuroEval  95%-interval = 1,96 * s / sqrt(n) over de n bootstrap-iteraties
            die EuroEval per toets draait (raw_results).
  ijkset    95%-percentielinterval uit 10.000 bootstrap-trekkingen, binnen
            elke soort opnieuw getrokken, zodat de weging per soort gelijk blijft.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

WORTEL = Path(__file__).resolve().parent.parent

# Kleur volgt de rol: de rondes zijn geordend, dus één blauwe ramp van licht
# naar donker (gevalideerd als ordinale ramp op wit). Qwen is een ander model
# en krijgt de tweede categorische kleur. Referentielijnen zijn inkt, geen kleur.
RONDE = {"ronde 1": "#a8cbf3", "ronde 2": "#6fa6ea", "ronde 3": "#2a78d6",
         "ronde 4 proef": "#1a5aa8", "ronde 4 finale": "#0d3a73"}
LITE = "#b5b3ab"
QWEN = "#eb6834"
INKT = "#0b0b0b"
INKT2 = "#52514e"
GEDEMPT = "#898781"
RASTER = "#e1e0d9"
AS = "#c3c2b7"
LICHTBLAUW = "#cde2fb"

# GPT-NL uit het TNO-rapport (GPTNL-DEL-4002). "IT" is het gefinetunede model
# (figuur 21, epoch 2), de eerlijke tegenstander voor een instructiemodel;
# "basis" is het voorgetrainde model (p. 47-48). SQuAD-nl is bij TNO exact
# match, niet F1. WikiLingua is BERTScore, gemeten in EuroEval 15.16.
GPTNL_IT = {"dbrd": 85.36, "conll": 47.82, "scala": 1.18, "squad": 34.37,
            "mmlu": 2.28, "hellaswag": 3.71, "wikilingua": 61.97}
GPTNL_BASIS = {"dbrd": 90.0, "conll": 36.0, "scala": 19.0, "squad": 51.0,
               "mmlu": 2.0, "hellaswag": -2.0, "wikilingua": 61.0}

# Alle gemeten Boterham-modellen, in volgorde. Naam = modelnaam in EuroEval.
MODELLEN = [("lite", "boterham"), ("ronde 1", "boterham-0.5b-final"), ("ronde 2", "boterham-r2"),
            ("ronde 3", "boterham-r3"), ("ronde 4 proef", "boterham-r4-proef"),
            ("ronde 4 finale", "boterham-r4")]

# (titel, ondertitel, EuroEval-taak, metriek, sleutel in GPTNL_*)
TAKEN = [
    ("ScaLA-nl", "grammatica, MCC", "scala-nl", "mcc", "scala"),
    ("SQuAD-nl", "leesvragen, exact match", "squad-nl", "em", "squad"),
    ("CoNLL-nl", "namen herkennen, F1 zonder MISC", "conll-nl", "micro_f1_no_misc", "conll"),
    ("DBRD", "sentiment, MCC", "dbrd", "mcc", "dbrd"),
    ("WikiLingua-nl", "samenvatten, BERTScore", None, "bertscore", "wikilingua"),
    ("HellaSwag-nl", "gezond verstand, MCC", "hellaswag-nl", "mcc", "hellaswag"),
    ("MMLU-nl", "kennis, MCC", "mmlu-nl", "mcc", "mmlu"),
]


def stijl():
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.labelcolor": INKT2,
        "axes.edgecolor": AS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": RASTER,
        "grid.linewidth": 0.6,
        "xtick.color": GEDEMPT,
        "ytick.color": GEDEMPT,
        "xtick.labelcolor": INKT2,
        "ytick.labelcolor": INKT2,
        "xtick.major.size": 3,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "svg.fonttype": "none",
    })


def komma(decimalen=1):
    """As-labels met een decimale komma, zoals in een Nederlandse tekst."""
    def f(x, _pos):
        s = f"{x:,.{decimalen}f}".replace(",", " ").replace(".", ",").replace(" ", ".")
        return s.replace("-", "−")
    return FuncFormatter(f)


def nl(x, d=1):
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def bewaar(fig, uit, naam, marge=None):
    for ext in ("png", "svg"):
        extra = {} if marge is None else {"pad_inches": marge}
        fig.savefig(uit / f"{naam}.{ext}", facecolor="white", **extra)
    plt.close(fig)
    print(f"  {naam}.png / .svg")


def lees_log(pad):
    rijen = list(csv.DictReader(open(WORTEL / pad, encoding="utf8")))
    def kol(n):
        return np.array([float(r[n]) for r in rijen])
    return {k: kol(k) for k in rijen[0].keys()}


def val_punten(log, x="stap"):
    """De log herhaalt de laatste val-loss op elke regel tot de volgende meting.
    Alleen de regels waarop een nieuwe meting binnenkomt zijn echte punten."""
    v = log["val_loss"]
    idx = [i for i in range(len(v)) if not np.isnan(v[i]) and (i == 0 or np.isnan(v[i - 1]) or v[i] != v[i - 1])]
    return log[x][idx], v[idx]


def ema(y, alfa=0.05):
    uit = np.empty_like(y)
    m = y[0]
    for i, v in enumerate(y):
        m = alfa * v + (1 - alfa) * m
        uit[i] = m
    return uit


# --------------------------------------------------------------------------
# Figuur 1: voortrainen
# --------------------------------------------------------------------------

def fig_voortrainen(uit):
    log = lees_log("runs/boterham-0.5B/log.csv")
    cfg = json.load(open(WORTEL / "runs/boterham-0.5B/config.json", encoding="utf8"))
    tok = log["tokens"] / 1e9
    stap = log["stap"]
    vt, vv = val_punten(log, "tokens")
    vt = vt / 1e9
    afbouw_stap = round(cfg["max_steps"] * (1 - cfg["decay_frac"]))
    afbouw_tok = np.interp(afbouw_stap, stap, tok)
    lite_val = 2.9782  # boterham-lite-v2 op dezelfde val.bin, gemeten 20-09-2026

    fig, (ax, axl) = plt.subplots(
        2, 1, figsize=(6.6, 4.6), sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.12})

    ax.plot(tok, log["train_loss"], color=LICHTBLAUW, lw=0.8, zorder=1,
            label="trainingsverlies (per 10 stappen)")
    ax.plot(tok, ema(log["train_loss"]), color="#5598e7", lw=1.2, zorder=2,
            label="trainingsverlies, voortschrijdend gemiddelde")
    ax.plot(vt, vv, color=RONDE["ronde 3"], lw=2, zorder=3,
            label="validatieverlies (49,3M tokens, nooit getraind)")

    ax.axhline(lite_val, color=GEDEMPT, lw=1, ls=(0, (1, 2)), zorder=1)
    ax.text(6.7, lite_val + 0.04, f"boterham-lite (100M), eindstand op dezelfde validatieset: {nl(lite_val, 2)}",
            ha="right", va="bottom", fontsize=8, color=INKT2)

    for a in (ax, axl):
        a.axvline(afbouw_tok, color=INKT, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(afbouw_tok + 0.08, 3.55, "begin afbouw\nleersnelheid", ha="left", va="top",
            fontsize=8, color=INKT2)

    eind_t, eind_v = vt[-1], vv[-1]
    ax.plot([eind_t], [eind_v], "o", ms=5, color=RONDE["ronde 3"], mec="white", mew=1.2, zorder=4)
    ax.annotate(f"{nl(eind_v, 3)}\n(ppl {nl(math.exp(eind_v), 1)})", (eind_t, eind_v),
                xytext=(-4, -22), textcoords="offset points", ha="right", fontsize=8, color=INKT)

    ax.set_ylim(1.6, 3.6)
    ax.yaxis.set_major_locator(MultipleLocator(0.4))
    ax.yaxis.set_major_formatter(komma(1))
    ax.set_ylabel("kruisentropie (nats per token)")
    ax.set_title("Voortrainen van boterham-0.5B: verlies tegen gelezen tokens")
    ax.legend(loc="upper right", bbox_to_anchor=(0.84, 0.62))

    axl.plot(tok, log["lr"] * 1e4, color=INKT2, lw=1.4)
    axl.set_ylabel("leersnelheid\n(×10⁻⁴)")
    axl.set_ylim(0, 3.4)
    axl.yaxis.set_major_locator(MultipleLocator(1.5))
    axl.yaxis.set_major_formatter(komma(1))
    axl.set_xlabel("gelezen tokens (miljard)")
    axl.xaxis.set_major_formatter(komma(0))
    axl.set_xlim(0, tok[-1] * 1.01)
    axl.text(0.15, 0.6, "opwarmen", fontsize=7.5, color=GEDEMPT)
    axl.text(3.4, 3.4 * 0.62, "stabiel", fontsize=7.5, color=GEDEMPT)
    axl.text(afbouw_tok + 0.45, 2.5, "afbouwen", fontsize=7.5, color=GEDEMPT)

    bewaar(fig, uit, "fig1-voortrainen")


# --------------------------------------------------------------------------
# Figuur 2: finetunen, alle rondes
# --------------------------------------------------------------------------

def fig_finetunen(uit):
    rondes = [
        ("ronde 1", "runs/boterham-0.5B-sft/log.csv", "4× L4"),
        ("ronde 2", "runs/boterham-0.5B-r2/log.csv", "L4"),
        ("ronde 3", "runs/boterham-0.5B-r3/log.csv", "L4"),
        ("ronde 4 proef", "runs/boterham-0.5B-r4-proef/log.csv", "L4"),
        ("ronde 4 finale", "runs/boterham-0.5B-r4/log.csv", "L4"),
    ]
    # Alleen de lijnen in de figuur; de getallen per ronde gaan naar het bijschrift.
    fig, assen = plt.subplots(1, len(rondes), figsize=(10.2, 3.0), gridspec_kw={"wspace": 0.32})
    print("\nFinetunen (voor het bijschrift):")
    for ax, (naam, pad, kaart) in zip(assen, rondes):
        log = lees_log(pad)
        s = log["stap"]
        vs, vv = val_punten(log)
        ax.plot(s, log["train_loss"], color=LICHTBLAUW, lw=0.8)
        ax.plot(s, ema(log["train_loss"], 0.1), color="#5598e7", lw=1.3)
        ax.plot(vs, vv, color=RONDE["ronde 4 finale"], lw=2.2, marker="o", ms=3.5, mec="white", mew=0.8)
        uren = log["seconden"][-1] / 3600
        print(f"  {naam}: val {nl(vv[0], 3)} -> {nl(min(vv), 3)}, {int(s[-1])} stappen, {nl(uren, 1)} u, {kaart}")
        ax.set_title(naam[0].upper() + naam[1:])
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter(komma(2))
        ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
        ax.set_xlabel("stap")
        onder = min(vv.min(), log["train_loss"].min())
        boven = max(vv.max(), np.percentile(log["train_loss"], 99))
        marge = (boven - onder) * 0.12
        ax.set_ylim(onder - marge, boven + marge)
    assen[0].set_ylabel("kruisentropie (nats per token)")
    hand = [plt.Line2D([], [], color=LICHTBLAUW, lw=1.5), plt.Line2D([], [], color="#5598e7", lw=1.5),
            plt.Line2D([], [], color=RONDE["ronde 4 finale"], lw=2, marker="o", ms=3.5, mec="white")]
    fig.legend(hand, ["trainingsverlies", "voortschrijdend gemiddelde", "validatieverlies"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.15))
    fig.suptitle("Finetunen: verlies per ronde (elke ronde heeft een eigen validatieset)",
                 x=0.09, ha="left", fontsize=10, fontweight="bold", y=1.07)
    bewaar(fig, uit, "fig2-finetunen")


# --------------------------------------------------------------------------
# EuroEval: inlezen
# --------------------------------------------------------------------------

def euroeval_records():
    """EuroEval 18 per (taak, model) en WikiLingua (EuroEval 15.16) per model."""
    uit = {}
    for regel in open(WORTEL / "euroeval_benchmark_results.jsonl", encoding="utf8"):
        if not regel.strip():
            continue
        d = json.loads(regel)
        taak, model = d["evaluation_id"].split("/")[0], d["model_info"]["name"].split("/")[-1]
        raw = json.loads(d["eval_library"]["additional_details"]["raw_results"])
        totaal = {e["evaluation_name"]: e["score_details"]["score"] for e in d["evaluation_results"]}
        # Een latere proefmeting met minder iteraties overschrijft de volledige niet.
        if (taak, model) not in uit or len(raw) >= len(uit[(taak, model)][0]):
            uit[(taak, model)] = (raw, totaal)
    for regel in open(WORTEL / "runs/euroeval15/euroeval_benchmark_results.jsonl", encoding="utf8"):
        if regel.strip():
            d = json.loads(regel)
            uit[("wikilingua", d["model"].split("/")[-1])] = d["results"]["total"]["test_bertscore"]
    return uit


def score_ci(rec, metriek):
    """Gemiddelde en 95%-interval over de iteraties. EuroEval slaat MCC als
    fractie op en F1 als percentage; de schaal volgt uit het gerapporteerde totaal."""
    raw, totaal = rec
    sleutel = f"test_{metriek}" if f"test_{metriek}" in raw[0] else metriek
    x = np.array([r[sleutel] for r in raw], dtype=float)
    doel = totaal[f"test_{metriek}"]
    schaal = 100 if abs(x.mean() * 100 - doel) < abs(x.mean() - doel) else 1
    x = x * schaal
    assert abs(x.mean() - doel) < 1e-6, (metriek, x.mean(), totaal)
    ci = 1.96 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else None
    return x.mean(), ci


def score(recs, taak, metriek, model):
    """(waarde, interval), of (None, None) als dit model deze taak niet deed."""
    if taak is None:
        w = recs.get(("wikilingua", model))
        return (w, None) if w is not None else (None, None)
    if (taak, model) not in recs:
        return None, None
    return score_ci(recs[(taak, model)], metriek)


# --------------------------------------------------------------------------
# Figuur 3: EuroEval, alle taken en alle rondes naast GPT-NL
# --------------------------------------------------------------------------

def fig_euroeval(uit):
    recs = euroeval_records()
    kleur = {"lite": LITE, **RONDE}
    fig, assen = plt.subplots(2, 4, figsize=(11.0, 5.8), gridspec_kw={"hspace": 0.7, "wspace": 0.3})
    tabel = []
    for ax, (titel, sub, taak, met, gk) in zip(assen.flat, TAKEN):
        waarden = []
        for i, (lab, mid) in enumerate(MODELLEN):
            w, ci = score(recs, taak, met, mid)
            if w is None:
                ax.text(i, 0, "×", ha="center", va="bottom", fontsize=8, color=GEDEMPT)
                continue
            waarden.append((w, ci or 0))
            tabel.append((titel, lab, w, ci))
            ax.bar(i, w, width=0.68, color=kleur[lab], lw=0, zorder=2)
            if ci is not None:
                ax.errorbar(i, w, yerr=ci, fmt="none", ecolor=INKT, elinewidth=0.8, capsize=2, zorder=4)
            ax.annotate(nl(w), (i, max(w + (ci or 0), 0)), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.6, color=INKT)
        it, basis = GPTNL_IT[gk], GPTNL_BASIS[gk]
        ax.axhline(it, color=INKT, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.axhline(basis, color=GEDEMPT, lw=1, ls=(0, (1, 2)), zorder=1)
        top = max([w + c for w, c in waarden] + [it, basis])
        bodem = min([w - c for w, c in waarden] + [it, basis, 0])
        span = top - bodem
        ax.set_ylim(bodem - 0.06 * span if bodem < 0 else 0, top + 0.2 * span)
        ax.axhline(0, color=INKT2 if met == "mcc" else AS, lw=0.8, zorder=1)
        ax.set_xticks(range(len(MODELLEN)), ["lite", "r1", "r2", "r3", "r4\nproef", "r4\nfinale"], fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(komma(0))
        ax.set_xlim(-0.6, len(MODELLEN) - 0.4)
        ax.set_title(titel, loc="left", pad=14)
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=7, color=INKT2, va="bottom")
    # het achtste vak is de legenda
    leeg = assen.flat[-1]
    leeg.axis("off")
    hand = [Patch(color=kleur[lab]) for lab, _ in MODELLEN] + [
        plt.Line2D([], [], color=INKT, lw=1, ls=(0, (4, 3))),
        plt.Line2D([], [], color=GEDEMPT, lw=1, ls=(0, (1, 2))),
        plt.Line2D([], [], color=INKT, lw=0.8, marker="|", ms=7, ls="none")]
    labels = ["boterham-lite (100M)", "0,5B ronde 1", "0,5B ronde 2", "0,5B ronde 3", "0,5B ronde 4, proef",
              "0,5B ronde 4, finale", "GPT-NL 26B, gefinetuned", "GPT-NL 26B, basismodel",
              "95%-interval (10 herhalingen)"]
    hand.append(plt.Line2D([], [], color=GEDEMPT, marker="x", ms=5, ls="none"))
    labels.append("niet gemeten")
    leeg.legend(hand, labels, loc="center left", fontsize=7.5, handlelength=1.6, labelspacing=0.55)
    fig.suptitle("EuroEval (Nederlands): alle rondes van Boterham naast GPT-NL. Bij MCC is 0 gokken",
                 x=0.09, ha="left", fontsize=10, fontweight="bold", y=1.0)
    bewaar(fig, uit, "fig3-euroeval")
    return tabel


# --------------------------------------------------------------------------
# Figuur 4: ijkset
# --------------------------------------------------------------------------

SOORTEN = ["lezen", "onthouding", "grammatica", "meerkeuze", "samenvatten",
           "kennis", "onbestaand", "rekenen", "taal"]
KERN = ["lezen", "grammatica", "meerkeuze", "samenvatten"]


def ijkset(naam):
    d = json.load(open(WORTEL / f"runs/ijkset/{naam}.json", encoding="utf8"))
    per = {}
    for it in d["items"]:
        per.setdefault(it["cat"], []).append(1.0 if it["goed"] else 0.0)
    return d["vingerafdruk"], {k: np.array(v) for k, v in per.items()}


def ijkscore(per, soorten):
    return 100 * np.mean([per[s].mean() for s in soorten])


def bootstrap(per, soorten, n=10_000, zaad=20261104):
    rng = np.random.default_rng(zaad)
    uit = np.empty(n)
    for b in range(n):
        uit[b] = 100 * np.mean([rng.choice(per[s], len(per[s])).mean() for s in soorten])
    return np.percentile(uit, [2.5, 97.5])


def fig_ijkset(uit):
    rondes = [("ronde 1", "boterham-r1"), ("ronde 2", "boterham-r2"), ("ronde 3", "boterham-r3"),
              ("ronde 4 proef", "boterham-r4-proef"), ("ronde 4 finale", "boterham-r4")]
    modellen = rondes + [("Qwen3.5-2B", "qwen3.5-2b")]
    data, vingers = {}, set()
    for lab, naam in modellen:
        v, per = ijkset(naam)
        vingers.add(v)
        data[lab] = per
    assert len(vingers) == 1, f"ijkset-uitslagen met verschillende vragen: {vingers}"
    kleur = {**RONDE, "Qwen3.5-2B": QWEN}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.0),
                                   gridspec_kw={"width_ratios": [1.2, 1.3], "wspace": 0.55})
    tabel = []
    for j, (soorten, label, mk) in enumerate([(SOORTEN, "ijkscore (9 soorten)", "o"),
                                              (KERN, "EuroEval-kern (4 soorten)", "s")]):
        dx = -0.1 if j == 0 else 0.1
        xs, ys = [], []
        for i, (lab, _) in enumerate(rondes):
            y = ijkscore(data[lab], soorten)
            lo, hi = bootstrap(data[lab], soorten)
            tabel.append((label, lab, y, lo, hi))
            ax1.errorbar(i + dx, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=INKT2,
                         elinewidth=0.9, capsize=2.5, zorder=2)
            xs.append(i + dx)
            ys.append(y)
        ax1.plot(xs, ys, color=RONDE["ronde 4 finale"] if j == 0 else "#5598e7", lw=1.4,
                 marker=mk, ms=6, mec="white", mew=1, zorder=3, label=label)
        q = ijkscore(data["Qwen3.5-2B"], soorten)
        lo, hi = bootstrap(data["Qwen3.5-2B"], soorten)
        tabel.append((label, "Qwen3.5-2B", q, lo, hi))
        ax1.axhline(q, color=QWEN, lw=1, ls=(0, (4, 3)) if j == 0 else (0, (1, 2)), zorder=1)
        if j == 0:
            qwen_ijk = q
        for x, y in zip(xs, ys):
            ax1.annotate(nl(y), (x, y), xytext=(0, -13) if j == 0 else (0, 13), textcoords="offset points",
                         ha="center", va="center", fontsize=7, color=INKT, zorder=5,
                         bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    ax1.text(-0.45, 84,
             f"Qwen3.5-2B: ijkscore {nl(qwen_ijk)} (streep), kern {nl(q)} (stip)",
             ha="left", va="top", fontsize=7.5, color=INKT2)
    ax1.set_xticks(range(len(rondes)), ["r1", "r2", "r3", "r4\nproef", "r4\nfinale"])
    ax1.set_xlim(-0.5, len(rondes) - 0.5)
    ax1.set_ylim(15, 85)
    ax1.tick_params(axis="x", length=0)
    ax1.grid(axis="x", visible=False)
    ax1.set_ylabel("score (0 tot 100)")
    ax1.yaxis.set_major_formatter(komma(0))
    ax1.set_title("Totaalscore per ronde")
    ax1.legend(loc="lower right", fontsize=7.5, bbox_to_anchor=(1.02, 0.0))

    ys = np.arange(len(SOORTEN))[::-1]
    for y, s in zip(ys, SOORTEN):
        r = [100 * data[l][s].mean() for l, _ in rondes]
        ax2.plot([min(r), max(r)], [y, y], color=RASTER, lw=3, solid_capstyle="round", zorder=1)
    for lab, _ in modellen:
        mk = "D" if lab == "Qwen3.5-2B" else "o"
        ax2.scatter([100 * data[lab][s].mean() for s in SOORTEN], ys, s=32 if mk == "o" else 26,
                    marker=mk, color=kleur[lab], edgecolor="white", lw=1, zorder=3,
                    label=lab.replace("ronde ", "r"))
    ax2.set_yticks(ys, [f"{s} (n={len(data['ronde 3'][s])})" for s in SOORTEN])
    ax2.set_xlim(-3, 103)
    ax2.xaxis.set_major_locator(MultipleLocator(25))
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax2.grid(axis="y", visible=False)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlabel("goed beantwoord")
    ax2.set_title("Per soort vraag")
    ax2.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.42, -0.17), fontsize=7.5,
               handletextpad=0.2, columnspacing=0.9)
    fig.suptitle("Ijkset (122 nieuw geschreven vragen, verzonnen namen): voortgang per finetuneronde",
                 x=0.07, ha="left", fontsize=10, fontweight="bold", y=1.02)
    bewaar(fig, uit, "fig4-ijkset")
    return tabel


# --------------------------------------------------------------------------
# Figuur 5: rekenkosten, op een gewone (lineaire) schaal
# --------------------------------------------------------------------------

# Bedragen van de Scaleway-console (verbruik per product, project Boterham,
# alle maanden samen, stand 09-11-2026), in euro exclusief btw. De facturen
# bevestigen het: september EUR 101,86 voor korting, EUR 100 tegoed eraf.
# De L4-post omvat alle finetunerondes en proeven; de H100 het voortrainen.
KOSTEN = [("H100: voortrainen 0,5B", 95.42),
          ("L4: alle finetunerondes en proeven", 24.55),
          ("opslag (block storage)", 1.21),
          ("IP-adressen", 0.42)]
SUBSIDIE_GPTNL = 13.5e6
# Gratis tegoed van Scaleway, verrekend met de huur van de GPU's.
TEGOED_SCALEWAY = 100.0


def euro(w):
    if w >= 1e6:
        return f"€ {nl(w / 1e6)} miljoen"
    return f"€ {nl(w, 2)}"


def fig_kosten(uit):
    totaal = sum(b for _, b in KOSTEN)
    zelf = totaal - TEGOED_SCALEWAY
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.2, 5.2),
                                  gridspec_kw={"height_ratios": [len(KOSTEN) + 3, 1.8], "hspace": 0.6})

    # Boven: waar het geld van Boterham heen ging, en wat er na het tegoed overblijft.
    labels = [p for p, _ in KOSTEN] + ["Scaleway, totaal", "tegoed van Scaleway (gratis)", "zelf betaald"]
    waarden = [b for _, b in KOSTEN] + [totaal, TEGOED_SCALEWAY, zelf]
    kleuren = [LICHTBLAUW] * len(KOSTEN) + ["#5598e7", RASTER, RONDE["ronde 4 finale"]]
    teksten = [euro(w) for w in waarden[:-2]] + [f"− {euro(TEGOED_SCALEWAY)}", euro(zelf)]
    ys = np.arange(len(labels))[::-1]
    ax.barh(ys, waarden, height=0.62, color=kleuren, zorder=2)
    for y, w, t in zip(ys, waarden, teksten):
        ax.text(w + totaal * 0.012, y, t, va="center", fontsize=7.5, color=INKT)
    ax.axhline(ys[len(KOSTEN)] + 0.5, color=AS, lw=0.8)
    ax.set_xlim(0, totaal * 1.15)
    ax.set_yticks(ys, labels)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"€ {x:.0f}"))
    ax.set_title(f"Wat Boterham kostte: {euro(totaal)} bij Scaleway, {euro(zelf)} na het tegoed")

    # Onder: beide op dezelfde schaal, zodat de verhouding klopt.
    ax2.barh([1], [SUBSIDIE_GPTNL], height=0.6, color=GEDEMPT, zorder=2)
    ax2.barh([0], [zelf], height=0.6, color=RONDE["ronde 4 finale"], zorder=3)
    ax2.set_xlim(0, SUBSIDIE_GPTNL * 1.02)
    ax2.set_ylim(-0.6, 1.6)
    ax2.set_yticks([1, 0], ["GPT-NL, overheidssubsidie", "Boterham, zelf betaald"])
    ax2.tick_params(axis="y", length=0)
    ax2.grid(axis="y", visible=False)
    ax2.xaxis.set_major_locator(MultipleLocator(2e6))
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "€ 0" if x == 0 else f"€ {x / 1e6:.0f} mln"))
    ax2.text(SUBSIDIE_GPTNL * 0.98, 1, "€ 13,5 miljoen", va="center", ha="right", fontsize=7.5, color="white")
    keer = round(SUBSIDIE_GPTNL / zelf, -3)
    ax2.text(SUBSIDIE_GPTNL * 0.012, 0, f"{euro(zelf)}: op deze schaal is het onzichtbaar. "
             f"Het budget van GPT-NL is ongeveer {f'{keer:,.0f}'.replace(',', '.')} keer zo groot.",
             va="center", ha="left", fontsize=7.5, color=INKT)
    ax2.set_title("Op dezelfde schaal naast de subsidie voor GPT-NL")
    ax2.text(0, -0.95, "Bedragen excl. btw", transform=ax2.transAxes, fontsize=7, color=GEDEMPT)
    bewaar(fig, uit, "fig5-kosten")


# --------------------------------------------------------------------------
# Figuur 6: scorebord, als tabel naast GPT-NL
# --------------------------------------------------------------------------

# Het model in de uitgelichte kolom. De proef van ronde 4 is op geen
# EuroEval-taak duidelijk slechter dan de finale en op ScaLA en DBRD beter.
UITGELICHT = ("Boterham 0,5B", "ronde 4 (proef)", "boterham-r4-proef")

SB_ACHTER = "#ffffff"
SB_LIJN = "#e1e0d9"
SB_TEKST = "#0b0b0b"
SB_VAAL = "#898781"
SB_BLAUW = "#2f5fe0"
SB_OP_BLAUW = "#ffffff"
SB_RAND = "#2f5fe0"
SB_GRIJS = "#ecebe6"
SB_GOK = "#f6f5f1"
GOKGROEPEN = {"Kennis en\nredeneren"}


def fig_scorebord(uit):
    recs = euroeval_records()
    kolommen = [UITGELICHT,
                ("Boterham 0,5B", "ronde 4 (finale)", "boterham-r4"),
                ("Boterham 0,5B", "ronde 3", "boterham-r3"),
                ("GPT-NL 26B", "gefinetuned", "gptnl-it"),
                ("GPT-NL 26B", "basismodel", "gptnl-basis")]
    groepen = [("Taalbegrip", ["ScaLA-nl", "CoNLL-nl"]),
               ("Lezen en\nsamenvatten", ["SQuAD-nl", "WikiLingua-nl"]),
               ("Classificeren", ["DBRD"]),
               ("Kennis en\nredeneren", ["HellaSwag-nl", "MMLU-nl"])]
    per_titel = {t[0]: t for t in TAKEN}
    maat = {"mcc": "MCC", "em": "exact match", "micro_f1_no_misc": "F1", "bertscore": "BERTScore"}

    def waarde(kol, titel):
        _, _, taak, met, gk = per_titel[titel]
        if kol == "gptnl-it":
            return GPTNL_IT[gk]
        if kol == "gptnl-basis":
            return GPTNL_BASIS[gk]
        return score(recs, taak, met, kol)[0]

    rijen = [(g, t) for g, ts in groepen for t in ts]
    b_groep, b_naam, b_maat, b_kol = 1.3, 1.6, 0.95, 1.3
    x_kol = [b_groep + b_naam + b_maat + i * b_kol for i in range(len(kolommen))]
    breedte = x_kol[-1] + b_kol + 0.05
    rij_h, kop_h = 0.52, 0.9
    hoogte = kop_h + (len(rijen) + 1) * rij_h

    fig = plt.figure(figsize=(breedte, hoogte + 0.45), facecolor=SB_ACHTER)
    ax = fig.add_axes([0, 0.45 / (hoogte + 0.45), 1, hoogte / (hoogte + 0.45)])
    ax.set_facecolor(SB_ACHTER)
    ax.set_xlim(0, breedte)
    ax.set_ylim(hoogte, 0)
    ax.axis("off")

    def cel(x, y, kleur):
        ax.add_patch(plt.Rectangle((x, y), b_kol, rij_h, color=kleur, lw=0, zorder=1))

    def midden(x, y, tekst, vet=False, kleur=SB_TEKST, grootte=10.5):
        ax.text(x + b_kol / 2, y + rij_h / 2, tekst, color=kleur, fontsize=grootte,
                fontweight="bold" if vet else "normal", ha="center", va="center", zorder=2)

    ax.text(b_groep + 0.1, kop_h / 2, "Benchmark", color=SB_TEKST, fontsize=10.5, va="center")
    for x, (naam, sub, kol) in zip(x_kol, kolommen):
        kl = SB_VAAL if kol == "gptnl-basis" else SB_TEKST
        ax.text(x + b_kol / 2, kop_h * 0.36, naam, color=kl, fontsize=9.5, ha="center", va="center")
        ax.text(x + b_kol / 2, kop_h * 0.66, sub, color=kl, fontsize=9.5, ha="center", va="center")
    ax.plot([0, breedte], [kop_h, kop_h], color=SB_LIJN, lw=1)

    vorige = None
    for r, (groep, titel) in enumerate(rijen):
        y = kop_h + r * rij_h
        met = per_titel[titel][3]
        if groep != vorige:
            if r:
                ax.plot([0, breedte], [y, y], color=SB_LIJN, lw=1)
            ax.text(0.15, y + 0.12, groep, color=SB_VAAL, fontsize=7.5, va="top", linespacing=1.3)
            if groep in GOKGROEPEN:
                # Alle modellen zitten hier rond MCC 0: wie "voor" staat zegt niets.
                ax.add_patch(plt.Rectangle((x_kol[0], y), len(kolommen) * b_kol, 2 * rij_h,
                                           color=SB_GOK, lw=0, zorder=0.5))
                ax.text(0.15, y + 0.52, "alle modellen\nrond gokniveau:\nverschil zegt niets",
                        color=SB_TEKST, fontsize=7, va="top", linespacing=1.3,
                        bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.6", fc=SB_GRIJS, ec="none"))
            vorige = groep
        else:
            ax.plot([b_groep, breedte], [y, y], color=SB_LIJN, lw=0.8)
        ax.text(b_groep + 0.1, y + rij_h / 2, titel, color=SB_TEKST, fontsize=10.5,
                fontweight="semibold", va="center")
        ax.text(x_kol[0] - 0.12, y + rij_h / 2, maat[met], color=SB_VAAL, fontsize=7.5,
                va="center", ha="right")
        waarden = [waarde(k[2], titel) for k in kolommen]
        # Het basismodel van GPT-NL telt niet mee voor de markering: Boterham is
        # een instructiemodel, dus de eerlijke tegenstander is GPT-NL gefinetuned.
        beste = max(w for w, k in zip(waarden, kolommen) if w is not None and k[2] != "gptnl-basis")
        gok = groep in GOKGROEPEN
        for i, (x, w) in enumerate(zip(x_kol, waarden)):
            if w is None:
                midden(x, y, "—", kleur=SB_VAAL)
                continue
            referentie = kolommen[i][2] == "gptnl-basis"
            top = not referentie and not gok and abs(w - beste) < 1e-9
            if top:
                cel(x, y, SB_BLAUW if i == 0 else SB_GRIJS)
            midden(x, y, nl(w), vet=top, kleur=SB_OP_BLAUW if top and i == 0 else
                   (SB_VAAL if referentie or gok else SB_TEKST))

    # onderste rij: hoe groot elk model is
    y = kop_h + len(rijen) * rij_h
    ax.plot([0, breedte], [y, y], color=SB_LIJN, lw=1)
    ax.text(0.15, y + 0.12, "Omvang", color=SB_VAAL, fontsize=7.5, va="top")
    ax.text(b_groep + 0.1, y + rij_h / 2, "Parameters", color=SB_TEKST, fontsize=10.5,
            fontweight="semibold", va="center")
    for i, (x, k) in enumerate(zip(x_kol, kolommen)):
        if i == 0:
            cel(x, y, SB_BLAUW)
        midden(x, y, "26 miljard" if k[2].startswith("gptnl") else "0,49 miljard", vet=i == 0, grootte=10,
               kleur=SB_OP_BLAUW if i == 0 else (SB_VAAL if k[2] == "gptnl-basis" else SB_TEKST))

    ax.add_patch(plt.Rectangle((x_kol[0], 0.03), b_kol, hoogte - 0.03, fill=False,
                               ec=SB_RAND, lw=1.5, zorder=3))
    fig.text(0.012, 0.2 / (hoogte + 0.45),
             "EuroEval 18 (WikiLingua: 15.16). Bij MCC is 0 gokken. Gemarkeerd: hoogste per rij tegen GPT-NL "
             "gefinetuned, want Boterham is ook gefinetuned. GPT-NL: TNO-rapport GPTNL-DEL-4002.",
             color=SB_VAAL, fontsize=7, va="center")
    for ext in ("png", "svg"):
        fig.savefig(uit / f"fig6-scorebord.{ext}", facecolor=SB_ACHTER)
    plt.close(fig)
    print("  fig6-scorebord.png / .svg")


# --------------------------------------------------------------------------
# Figuur 7: uitstoot
# --------------------------------------------------------------------------

# Uitstoot per product volgens de Scaleway-console ("My footprint", project
# Boterham, heel 2026, stand 09-11-2026), in gram CO2e. Samen 1.941 g; de
# console meldt 1,94 kg. De finale van 09-11 (L4 in PAR 2, ongeveer 5,4 uur)
# was toen nog niet verwerkt: november toont alleen de proef (53,77 g).
UITSTOOT_SCALEWAY = [
    ("H100, PAR 2: voortrainen (33,3 u)", 779.63),
    ("L4 x4, WAW 2: finetunen ronde 1 (3,3 u)", 408.05),
    ("opslag, PAR 2", 356.60),
    ("opslag, WAW 2", 201.26),
    ("opslag, PAR 1", 92.58),
    ("L4, PAR 1: proef ronde 4 (6,1 u)", 53.77),
    ("L4, PAR 2: rooktest, ronde 2 en 3 (6,5 u)", 49.52),
]
# Schattingen, apart gehouden van wat Scaleway meet:
# - finale ronde 4: 5,4 uur tegen de 10,08 g/uur die de console voor een L4 in
#   PAR 2 noemde op 08-11-2026;
# Het werk op de laptop zit er niet in.
# Gemiddelde nieuwe personenauto in de EU, 2023: ongeveer 107 g CO2 per km
# (EEA, WLTP). Een ruwe maat om een paar kilo CO2 voor te stellen.
AUTO_G_PER_KM = 107
# Een gewone douchekop geeft ongeveer 8 liter per minuut.
DOUCHE_L_PER_MIN = 8
UITSTOOT_GESCHAT = [
    ("L4, PAR 2: finale ronde 4 (5,4 u, nog niet verwerkt)", 5.4 * 10.08),
]
# Waterverbruik volgens dezelfde pagina, in ml (samen 1,39 L).
WATER_SCALEWAY = [
    ("H100, PAR 2", 1050.0), ("L4 x4, WAW 2", 0.0), ("opslag, PAR 2", 275.5), ("opslag, WAW 2", 0.0),
    ("opslag, PAR 1", 2.47), ("L4, PAR 1", 2.24), ("L4, PAR 2", 54.06),
]
# Llama 3 8B volgens de modelkaart van Meta: 1,3 miljoen GPU-uren, 390 t CO2e
# (locatiegebonden). Een open model van vergelijkbare aard, maar zestien keer
# zo groot; voor GPT-NL is geen uitstoot gepubliceerd.
LLAMA3_8B_KG = 390_000


def gram(g):
    return f"{nl(g / 1000, 2)} kg" if g >= 1000 else f"{g:.0f} g"


def fig_uitstoot(uit):
    # Per soort werk samengevoegd; de zones staan in UITSTOOT_SCALEWAY en WATER_SCALEWAY.
    def som(lijst, woord):
        return sum(v for n, v in lijst if woord in n)

    co2 = [("voortrainen (H100)", som(UITSTOOT_SCALEWAY, "H100"), False),
           ("opslag", som(UITSTOOT_SCALEWAY, "opslag"), False),
           ("finetunen (L4)", som(UITSTOOT_SCALEWAY, "L4"), False),
           ("finale ronde 4, geschat", UITSTOOT_GESCHAT[0][1], True)]
    water = [("voortrainen (H100)", som(WATER_SCALEWAY, "H100"), False),
             ("opslag", som(WATER_SCALEWAY, "opslag"), False),
             ("finetunen (L4)", som(WATER_SCALEWAY, "L4"), False)]
    kleur = {"voortrainen (H100)": RONDE["ronde 4 finale"], "opslag": "#5598e7",
             "finetunen (L4)": LICHTBLAUW, "finale ronde 4, geschat": "white"}
    co2_tot = sum(v for _, v, _ in co2)
    water_tot = sum(v for _, v, _ in water)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6), gridspec_kw={"wspace": 0.55})

    def donut(a, delen, midden, onder, eenheid):
        totaal = sum(v for _, v, _ in delen)
        wiggen, _ = a.pie([v for _, v, _ in delen], colors=[kleur[n] for n, _, _ in delen],
                          startangle=90, counterclock=False,
                          wedgeprops=dict(width=0.34, edgecolor="white", linewidth=1.5))
        for w, (naam, v, geschat) in zip(wiggen, delen):
            if geschat:
                w.set_hatch("////")
                w.set_edgecolor("#5598e7")
                w.set_linewidth(0.8)
            hoek = np.deg2rad((w.theta1 + w.theta2) / 2)
            x, y = np.cos(hoek), np.sin(hoek)
            waarde = (f"{v:.0f} g" if eenheid == "g" else
                      (f"{nl(v / 1000, 2)} L" if v >= 1000 else f"{v:.0f} ml"))
            a.annotate(f"{naam}\n{waarde} ({100 * v / totaal:.0f}%)", (0.83 * x, 0.83 * y),
                       xytext=(1.32 * x, 1.22 * y), ha="left" if x >= 0 else "right", va="center",
                       fontsize=7.5, color=INKT, linespacing=1.3,
                       arrowprops=dict(arrowstyle="-", color=AS, lw=0.8))
        a.text(0, 0.08, midden, ha="center", va="center", fontsize=15, fontweight="bold", color=INKT)
        a.text(0, -0.2, onder, ha="center", va="center", fontsize=8, color=INKT2)
        a.set_aspect("equal")

    auto_km = round(co2_tot / AUTO_G_PER_KM)
    donut(ax, co2, f"{nl(co2_tot / 1000, 1)} kg", "CO2e", "g")
    donut(ax2, water, f"{nl(water_tot / 1000, 1)} L", "water", "ml")
    ax.text(0.5, -0.12, f"Evenveel als ongeveer {auto_km} km autorijden",
            transform=ax.transAxes, ha="center", fontsize=9, fontweight="bold", color=INKT)
    douche_s = round(water_tot / 1000 / DOUCHE_L_PER_MIN * 60, -1)
    ax2.text(0.5, -0.12, f"Evenveel als ongeveer {douche_s:.0f} seconden douchen",
             transform=ax2.transAxes, ha="center", fontsize=9, fontweight="bold", color=INKT)
    fig.suptitle("Wat het trainen van Boterham de omgeving kostte", x=0.02, ha="left",
                 fontsize=10.5, fontweight="bold", y=1.04)
    bewaar(fig, uit, "fig7-uitstoot", marge=0.4)


# --------------------------------------------------------------------------
# Figuur 8: het corpus per bron
# --------------------------------------------------------------------------

LICENTIE_SOORT = {"pd": "publiek domein", "cc0": "publiek domein", "cc-by": "CC BY(-SA)",
                  "eu-reuse": "EU-hergebruik", "cvte": "CvTE, met bronvermelding"}
BRONNAAM = {
    "wikipedia_en": "Wikipedia (Engels)", "rechtspraak": "Rechtspraak.nl", "doab_en": "DOAB, open boeken (Engels)",
    "eurlex_en": "EUR-Lex (Engels)", "wikipedia": "Wikipedia", "eurlex": "EUR-Lex", "gutenberg_en": "Project Gutenberg (Engels)",
    "handelingen": "Handelingen", "pubmed_en": "PubMed open access (Engels)", "pressbooks_en": "Pressbooks (Engels)",
    "wikibooks_en": "Wikibooks (Engels)", "kamervragen": "Kamervragen", "europarl_en": "Europarl (Engels)",
    "libretexts_en": "LibreTexts (Engels)", "news_en": "Nieuws (Engels)", "kamerstukken": "Kamerstukken",
    "europarl": "Europarl", "kamerdebatten": "Kamerdebatten", "wetten": "Wetten",
}


def licentie(bron):
    from src.data.common import BRON_LICENTIE
    code = BRON_LICENTIE.get(bron, "")
    for sleutel, naam in LICENTIE_SOORT.items():
        if code.startswith(sleutel):
            return naam
    return "open licentie" if bron.endswith("_en") else "publiek domein"


def fig_corpus(uit):
    import sys
    sys.path.insert(0, str(WORTEL))
    d = json.load(open(WORTEL / "runs/corpus/tokens_per_bron.json", encoding="utf8"))
    tpb = d["tokens_per_bron"]
    totaal = sum(tpb.values())
    nl_tok = sum(v for k, v in tpb.items() if not k.endswith("_en"))
    gesorteerd = sorted(tpb.items(), key=lambda kv: -kv[1])
    top = [kv for kv in gesorteerd if kv[1] >= 50e6]
    rest = [kv for kv in gesorteerd if kv[1] < 50e6]

    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    rijen = top + [("Overig", sum(v for _, v in rest))]
    ys = np.arange(len(rijen))[::-1]
    for y, (bron, v) in zip(ys, rijen):
        engels = bron.endswith("_en")
        kleur = GEDEMPT if bron == "Overig" else (LICHTBLAUW if engels else RONDE["ronde 4 finale"])
        ax.barh(y, v / 1e9, height=0.66, color=kleur, zorder=2)
        tekst = f"{nl(v / 1e9, 2)} mld" if v >= 1e9 else f"{v / 1e6:.0f} mln"
        extra = f"{len(rest)} kleinere bronnen" if bron == "Overig" else licentie(bron)
        ax.text(v / 1e9 + 0.04, y, f"{tekst}  ·  {extra}", va="center", fontsize=7.2, color=INKT2)
    ax.set_yticks(ys, [BRONNAAM.get(b, b) for b, _ in rijen])
    ax.set_xlim(0, max(tpb.values()) / 1e9 * 1.45)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(komma(1))
    ax.set_xlabel("tokens (miljard)")
    mix_nl = sum(v for k, v in d["mengverhouding"].items() if not k.endswith("_en"))
    ax.set_title(f"Het corpus: {nl(totaal / 1e9, 1)} miljard tokens uit {len(tpb)} bronnen. "
                 f"{100 * nl_tok / totaal:.0f}% Nederlands, in de trainingsmix {100 * mix_nl:.0f}%")
    ax.legend([Patch(color=RONDE["ronde 4 finale"]), Patch(color=LICHTBLAUW)], ["Nederlands", "Engels"],
              loc="lower right", fontsize=8)
    bewaar(fig, uit, "fig8-corpus", marge=0.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uit", default="docs/figuren")
    a = ap.parse_args()
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    uit = WORTEL / a.uit
    uit.mkdir(parents=True, exist_ok=True)
    stijl()
    print(f"figuren naar {uit}")
    fig_voortrainen(uit)
    fig_finetunen(uit)
    t3 = fig_euroeval(uit)
    t4 = fig_ijkset(uit)
    fig_kosten(uit)
    fig_scorebord(uit)
    fig_uitstoot(uit)
    fig_corpus(uit)
    print("\nEuroEval (95%-interval):")
    for titel, lab, w, ci in t3:
        print(f"  {titel:14s} {lab:8s} {nl(w):>6s}" + (f" ± {nl(ci)}" if ci else ""))
    print("\nIjkset (95%-bootstrapinterval):")
    for label, lab, y, lo, hi in t4:
        print(f"  {label:26s} {lab:11s} {nl(y):>5s}  [{nl(lo)}; {nl(hi)}]")


if __name__ == "__main__":
    main()
