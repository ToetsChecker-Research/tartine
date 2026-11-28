"""Bewijst dat repeat_kv hetzelfde uitrekent als enable_gqa, en dat de
KV-cache de onherhaalde koppen bewaart.

Aanleiding: model.py koos enable_gqa=True, en op een PyTorch-build zonder
FlashAttention valt SDPA daarmee terug op de math-backend. Dat is tien keer zo
traag. De omweg via repeat_kv moet exact dezelfde functie berekenen, anders is
een lopende run niet te hervatten.
"""
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.model import BoterhamConfig, BoterhamForCausalLM  # noqa: E402

ok = True


def check(naam, voorwaarde, detail=""):
    global ok
    ok &= bool(voorwaarde)
    print(f"[{'OK ' if voorwaarde else 'FOUT'}] {naam} {detail}")


dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

cfg = BoterhamConfig(vocab_size=512, hidden_size=96, intermediate_size=256,
                     num_hidden_layers=3, num_attention_heads=6,
                     num_key_value_heads=2, max_position_embeddings=64)
model = BoterhamForCausalLM(cfg).to(dev).eval()
x = torch.randint(0, cfg.vocab_size, (2, 32), device=dev)

# 1. Beide paden geven dezelfde logits.
with torch.no_grad():
    for laag in model.layers:
        laag.self_attn.gqa_in_kernel = False
    via_repeat = model(x)["logits"].float()
    for laag in model.layers:
        laag.self_attn.gqa_in_kernel = True
    via_gqa = model(x)["logits"].float()
    for laag in model.layers:
        laag.self_attn.gqa_in_kernel = False

verschil = (via_repeat - via_gqa).abs().max().item()
schaal = via_gqa.abs().max().item()
check("repeat_kv geeft dezelfde logits als enable_gqa",
      verschil < 1e-4 * max(schaal, 1.0), f"max verschil {verschil:.2e} op schaal {schaal:.2f}")

# 2. Dezelfde loss, want daar hangt het hervatten aan.
with torch.no_grad():
    for laag in model.layers:
        laag.self_attn.gqa_in_kernel = True
    l_gqa = model(x, labels=x)["loss"].item()
    for laag in model.layers:
        laag.self_attn.gqa_in_kernel = False
    l_rep = model(x, labels=x)["loss"].item()
check("dezelfde loss", abs(l_gqa - l_rep) < 1e-5, f"{l_gqa:.8f} vs {l_rep:.8f}")

# 3. De KV-cache bewaart de onherhaalde koppen. Deed hij dat niet, dan groeide
#    hij per token met een factor n_rep en klopte de tweede stap al niet meer.
with torch.no_grad():
    uit = model(x[:, :16])
    caches = uit["kv_caches"]
check("cache heeft num_key_value_heads koppen",
      caches[0][0].shape[1] == cfg.num_key_value_heads,
      f"{tuple(caches[0][0].shape)}")

# 4. Stap voor stap decoderen met cache geeft hetzelfde als in een keer.
with torch.no_grad():
    vol = model(x)["logits"].float()
    caches = None
    stuks = []
    for i in range(x.shape[1]):
        u = model(x[:, i:i + 1], kv_caches=caches)
        caches = u["kv_caches"]
        stuks.append(u["logits"].float())
    incr = torch.cat(stuks, dim=1)

d = (vol - incr).abs().max().item()
check("cache-decoding gelijk aan volledige forward", d < 2e-3, f"max verschil {d:.2e}")

# 5. De gradienten zijn gelijk, anders veranderen we de training.
grads = {}
for modus in (True, False):
    model.zero_grad(set_to_none=True)
    for laag in model.layers:
        laag.self_attn.gqa_in_kernel = modus
    model(x, labels=x)["loss"].backward()
    grads[modus] = torch.cat([p.grad.flatten() for p in model.parameters()
                              if p.grad is not None]).float().clone()
gd = (grads[True] - grads[False]).abs().max().item()
gs = grads[True].abs().max().item()
check("dezelfde gradienten", gd < 1e-4 * max(gs, 1.0),
      f"max verschil {gd:.2e} op schaal {gs:.2f}")

print("\n" + ("ALLES GOED" if ok else "ER ZIJN FOUTEN"))
sys.exit(0 if ok else 1)
