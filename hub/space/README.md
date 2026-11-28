---
title: Boterham
emoji: 🥪
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: true
license: apache-2.0
short_description: Vragen over een Nederlandse tekst en samenvatten
models:
  - ToetsChecker-Research/boterham
datasets:
  - ToetsChecker-Research/beleg
---

# Boterham

Een Nederlands taalmodel van 0,5 miljard parameters, getraind op open data.
Deze Space biedt de twee taken waarvoor het model gemaakt is: een vraag over
een tekst die je zelf plakt, en een samenvatting van die tekst. De opdracht
eromheen ligt vast en is dezelfde als waarop het model getraind en gemeten is.

Een antwoord wordt alleen getoond als het letterlijk in de tekst staat. Staat
het er niet in, dan is het antwoord "Ik weet dit niet."

Model en scores: [ToetsChecker-Research/boterham](https://huggingface.co/ToetsChecker-Research/boterham).
Dataset: [ToetsChecker-Research/beleg](https://huggingface.co/datasets/ToetsChecker-Research/beleg).
Voorbeeldteksten: Rijksoverheid.nl, CC0.
