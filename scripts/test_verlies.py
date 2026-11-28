"""Houdt de herschreven loss tegen de rechttoe-rechtaan versie aan.

model.py rekent cross-entropy niet meer via F.cross_entropy uit maar als
z - logit[doel], met z uit een enkele logsumexp. Dat scheelt een reductie over
de volle [tokens, vocab], een halve gigabyte log-softmax, en een Python-tak op
een GPU-tensor. Het mag geen ander getal opleveren, ook niet met ignore_index,
want anders is een lopende run niet te hervatten.
"""
import pathlib
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.model import BoterhamConfig, BoterhamForCausalLM  # noqa: E402

ok = True


def check(naam, voorwaarde, detail=""):
    global ok
    ok &= bool(voorwaarde)
    print(f"[{'OK ' if voorwaarde else 'FOUT'}] {naam} {detail}")


def oude_versie(logits, labels, w, ignore_index=-100):
    """Precies zoals het was, als ijkpunt."""
    flat = logits.view(-1, logits.size(-1)).float()
    target = labels.reshape(-1)
    loss = F.cross_entropy(flat, target, ignore_index=ignore_index)
    if w > 0:
        z = torch.logsumexp(flat, dim=-1)
        mask = target != ignore_index
        if mask.all():
            loss = loss + w * z.pow(2).mean()
        elif mask.any():
            loss = loss + w * z[mask].pow(2).mean()
    return loss


dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

cfg = BoterhamConfig(vocab_size=257, hidden_size=96, intermediate_size=256,
                     num_hidden_layers=2, num_attention_heads=6,
                     num_key_value_heads=2, max_position_embeddings=64)
model = BoterhamForCausalLM(cfg).to(dev).eval()

B, S = 3, 24
ids = torch.randint(0, cfg.vocab_size, (B, S), device=dev)
labels_vol = torch.randint(0, cfg.vocab_size, (B, S), device=dev)

# Een realistisch finetune-masker: het begin is prompt en telt niet mee.
labels_deels = labels_vol.clone()
labels_deels[:, :10] = -100

# En het pathologische geval waar alles gemaskeerd is.
labels_leeg = torch.full_like(labels_vol, -100)

for gewicht in (1e-4, 0.0):
    model.config.z_loss_weight = gewicht
    for naam, labels in (("zonder masker", labels_vol),
                         ("met ignore_index", labels_deels)):
        with torch.no_grad():
            logits = model(ids)["logits"]
            nieuw = model._verlies(logits, labels, -100).item()
            oud = oude_versie(logits, labels, gewicht).item()
        rel = abs(nieuw - oud) / max(abs(oud), 1e-9)
        check(f"z_loss={gewicht:g}, {naam}", rel < 1e-6,
              f"{nieuw:.10f} vs {oud:.10f}  (rel {rel:.1e})")

# Gradienten, want daar hangt de training aan en niet aan het getal zelf.
model.config.z_loss_weight = 1e-4
for naam, labels in (("zonder masker", labels_vol),
                     ("met ignore_index", labels_deels)):
    grads = {}
    for wie, fn in (("nieuw", lambda lg: model._verlies(lg, labels, -100)),
                    ("oud", lambda lg: oude_versie(lg, labels, 1e-4))):
        model.zero_grad(set_to_none=True)
        fn(model(ids)["logits"]).backward()
        grads[wie] = torch.cat([p.grad.flatten() for p in model.parameters()
                                if p.grad is not None]).float().clone()
    d = (grads["nieuw"] - grads["oud"]).abs().max().item()
    schaal = grads["oud"].abs().max().item()
    check(f"gradienten gelijk, {naam}", d < 1e-5 * max(schaal, 1.0),
          f"max verschil {d:.2e} op schaal {schaal:.2f}")

# Alles gemaskeerd: de oude versie gaf nan, de nieuwe geeft 0. Dat is een
# bewuste afwijking, want een deling door nul is geen informatie. Hij hoort
# nooit op te treden; als hij optreedt is er iets mis met de labels.
with torch.no_grad():
    leeg = model._verlies(model(ids)["logits"], labels_leeg, -100).item()
check("alles gemaskeerd geeft 0 in plaats van nan", leeg == 0.0, f"{leeg}")

# De loss uit forward() is dezelfde, en logits horen er niet meer bij te zitten.
with torch.no_grad():
    uit = model(ids, labels=labels_vol)
check("forward geeft dezelfde loss",
      abs(uit["loss"].item() - oude_versie(model(ids)["logits"], labels_vol, 1e-4).item()) < 1e-6,
      f"{uit['loss'].item():.10f}")
check("geen logits in de uitvoer bij labels", "logits" not in uit,
      str(sorted(uit.keys())))
check("wel logits zonder labels", "logits" in model(ids), "")

print("\n" + ("ALLES GOED" if ok else "ER ZIJN FOUTEN"))
sys.exit(0 if ok else 1)
