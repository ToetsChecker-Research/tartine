"""Bewijst dat de architectuur doet wat hij belooft.

De oude Boterham faalde stilletjes: de loss daalde netjes terwijl er helemaal
geen attention in het model zat. Deze test vangt precies dat soort fouten.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch
from src.model import build_model

torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
ok = True


def check(name, condition, detail=""):
    global ok
    ok &= bool(condition)
    print(f"[{'OK ' if condition else 'FOUT'}] {name} {detail}")


m = build_model("tiny").to(dev).eval()
B, S, V = 2, 64, m.config.vocab_size
ids = torch.randint(0, V, (B, S), device=dev)

# 1. Vorm van de output
out = m(ids)
check("output-vorm", out["logits"].shape == (B, S, V), str(tuple(out["logits"].shape)))

# 2. Causaliteit: token t mag NIETS van token t+1 zien.
#    Dit is de test die de kapotte versie zou hebben gepakt.
ids2 = ids.clone()
ids2[:, S // 2:] = torch.randint(0, V, (B, S - S // 2), device=dev)
a, b = m(ids)["logits"], m(ids2)["logits"]
prefix_gelijk = torch.allclose(a[:, :S // 2], b[:, :S // 2], atol=1e-4)
suffix_anders = not torch.allclose(a[:, S // 2:], b[:, S // 2:], atol=1e-4)
check("causaal masker (verleden ongewijzigd)", prefix_gelijk)
check("toekomst beinvloedt output wel", suffix_anders)

# 3. Contextgevoeligheid: verander ALLEEN token 0, dan moet de laatste
#    voorspelling veranderen. Zonder attention gebeurt er niets.
ids3 = ids.clone()
ids3[:, 0] = (ids3[:, 0] + 1) % V
delta = (m(ids3)["logits"][:, -1] - a[:, -1]).abs().max().item()
check("attention leest context", delta > 1e-3, f"delta={delta:.4f}")

# 4. Positiegevoeligheid (RoPE): omgedraaide invoer geeft andere output.
rev = m(ids.flip(1))["logits"][:, -1]
check("RoPE geeft positie-informatie", not torch.allclose(rev, a[:, -1], atol=1e-4))

# 5. KV-cache moet exact hetzelfde geven als een volledige forward.
with torch.no_grad():
    full = m(ids)["logits"]
    caches, stapsgewijs = None, []
    for t in range(S):
        o = m(ids[:, t:t + 1], kv_caches=caches)
        caches = o["kv_caches"]
        stapsgewijs.append(o["logits"][:, -1])
    inc = torch.stack(stapsgewijs, dim=1)
maxdiff = (full - inc).abs().max().item()
check("KV-cache == volledige forward", maxdiff < 2e-3, f"maxdiff={maxdiff:.2e}")

# 6. Alle gewichten krijgen gradient. Vangt ongebruikte lagen (k_proj/v_proj!).
#    Labels los van de invoer trekken: met getiede embeddings is "voorspel het
#    token dat je net kreeg" triviaal, en dan zegt de loss niets.
m.train()
labels = torch.randint(0, V, (B, S), device=dev)
loss = m(ids, labels=labels)["loss"]
loss.backward()
dood = [n for n, p in m.named_parameters()
        if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
check("geen ongebruikte parameters", not dood, str(dood[:5]))

# 7. Initiele loss moet ongeveer ln(vocab_size) zijn.
verwacht = torch.log(torch.tensor(float(V))).item()
check("init-loss ~ ln(V)", abs(loss.item() - verwacht) < 0.7,
      f"{loss.item():.3f} vs {verwacht:.3f}")

# 8. Weight tying werkt echt.
check("embeddings getied", m.embed_tokens.weight.data_ptr() == m.lm_head.weight.data_ptr())

print("\n" + ("ALLES GOED" if ok else "ER ZIJN FOUTEN"))
sys.exit(0 if ok else 1)
