# Modellinstallation für SDMLX 0.3.0 RC1

Entpacke den Ordner `sdmlx` nach `ComfyUI/custom_nodes/`. Installiere mit dem Python deiner Comfy-Umgebung `python -m pip install -r custom_nodes/sdmlx/requirements.txt` und starte Comfy neu. Im Vorlagenmenü erscheinen unter **sdmlx** neun Standardworkflows und drei Qwen-Speed-Patch-Beispiele. Über **Open** kannst du jede JSON aus `example_workflows/` auch direkt öffnen.

Alle Pfade beginnen im konfigurierten Comfy-Modellordner. Lade die jeweils verlinkten Gewichte vor dem ersten Lauf und behalte Unterordner und Dateinamen bei. Aktualisiere die Modellauswahl nach dem Kopieren. Wo schon ein passendes vollständiges Paket vorhanden ist, kannst du es im Universal Loader wählen. Ein fehlendes Modell verhindert die Ausführung, die Vorlage lässt sich trotzdem öffnen.

## GGUF für kleinere Macs

Lege die GGUF-Datei des Diffusionsmodells in einen konfigurierten Comfy-Ordner für `diffusion_models` oder `checkpoints`. Unterordner funktionieren ebenfalls. Aktualisiere die Modellauswahl und wähle die Datei im **SDMLX Loader Universal**. Textencoder und VAE richten sich weiterhin nach der jeweiligen Modellfamilie.

FLUX.1, FLUX.2 Klein (4B und 9B) und Krea 2 können quantisierte Matrizen während der Berechnung gepackt halten. Q4_0, Q4_1 und Q4_K belegen vier Bit pro Gewicht plus Skalen und Offsets. Q8_0, Q5_K und IQ4_NL verwenden acht Bit plus Skalen und Offsets. Ein GGUF kann mehrere Blocktypen enthalten. Weitere vom GGUF-Decoder unterstützte Typen können beim Laden auf 16 Bit anwachsen. LTX-2.3 verwendet seinen eigenen Paketkonverter. Der tatsächliche RAM-Bedarf hängt zusätzlich von Encoder, VAE, Bildgröße und Workflow ab.

## Qwen Image 2.1

Die kürzeste Einrichtung verwendet drei offizielle Comfy-Einzeldateien. Lege `qwen_image_2.1_bf16.safetensors` unter `models/diffusion_models/`, `qwen3vl_8b_bf16.safetensors` unter `models/text_encoders/` und `qwen_image_2.1_vae_bf16.safetensors` unter `models/vae/` ab. Der Universal Loader verknüpft Encoder und VAE bei der Konvertierung des DiT. Der Standardworkflow benötigt keinen Prompt Enhancer. Als Alternative unterstützt die Suite die vollständige HF-Begleitstruktur aus dem Hinweisfeld der Vorlage. [Offizielle Einzeldateien](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/tree/aacf31a6d48e707f352ecba714cee0680da3479b)

Im Feld **Speed Patch** stehen für Qwen 2.1 drei optionale Rezepte zur Auswahl: **Qwen Turbo r128** (8 Schritte, Rank‑128-Ableitung des offiziellen Turbo-Modells), **Pruna v0.2** (6 Schritte) und **Pruna v0.2 upsampled** (6 Schritte). Alle drei verwenden CFG 1, ein leeres Negativ-Prompt-Feld und Patch-Stärke 1. Der Standardworkflow startet mit **None**.

## Krea 2 Turbo

Lade die drei Komponenten aus derselben [Krea-2-Turbo-Revision](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7).

| Inhalt aus dem Repository | Ziel im Comfy-Modellordner |
|---|---|
| `turbo.safetensors` | `diffusion_models/krea2/Krea-2-Turbo/turbo.safetensors` |
| Ordner `text_encoder/` einschließlich Gewichten und Konfiguration | `text_encoders/krea2/Krea-2-Turbo/text_encoder/` |
| Ordner `vae/` einschließlich Gewichten und Konfiguration | `vae/krea2/Krea-2-Turbo/vae/` |

## MOSS SFT und DMD8

- [diffusion_models/moss_image_sft_bf16.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/blob/530a4c94f92c35ef6818b1b035a983fe9dcf5f54/diffusion_models/moss_image_sft_bf16.safetensors)
  → `models/diffusion_models/moss_image_sft_bf16.safetensors`.
- [text_encoders/qwen3.5_9b_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/blob/530a4c94f92c35ef6818b1b035a983fe9dcf5f54/text_encoders/qwen3.5_9b_int8_convrot.safetensors)
  → `models/text_encoders/qwen3.5_9b_int8_convrot.safetensors`.
- **Kleine Original-VAE** [vae/diffusion_pytorch_model.safetensors](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/blob/fc5de0d56fc910cbca6f6625a70f5f582b26deb1/vae/diffusion_pytorch_model.safetensors)
  → `models/vae/moss_image_small_vae.safetensors` (beim Ablegen entsprechend umbenennen).
- **Zusätzlich für DMD8** [lora.safetensors](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd/blob/f95df83b5e90ae91ea412434b3f9b7f1c8c6314f/lora.safetensors)
  → `models/loras/MOSS_Image_SFT_8_steps_dmd_v0.1.safetensors`.
  Die Vorlage verwendet die Version `lora.safetensors` aus der verlinkten Revision.

## LTX‑2.3 Dev, Custom Dev, Distilled und Custom Distilled

1. Lege den vollständigen Inhalt des MLX-Q8-Bundles unter `models/SDMLX/LTX-2.3/ltx-2.3-mlx-q8.sdmlx/` ab. Dazu gehören die Konfigurationen, `split_model.json`, Codecs, Connector, Distilled-Transformer und Spatial Upscaler 1.1. Damit kannst du die beiden Distilled-Vorlagen verwenden. [LTX‑2.3 MLX-Q8](https://huggingface.co/dgrauet/ltx-2.3-mlx-q8/tree/6671a7572a530862d1d60ce393b5d93491e3f76b)
2. Lege alle Dateien des Gemma3-Encoders einschließlich beider Gewichtedateien unter `models/text_encoders/gemma-3-12b-it-4bit/` ab. Der CLIP Loader verpackt diesen Ordner beim ersten Laden mit `type=ltx2`. [Gemma3 12B MLX 4 Bit](https://huggingface.co/mlx-community/gemma-3-12b-it-4bit/tree/86cc6a8dedbc456dd0e4af01a9d09f396f77e558)
3. Für **Dev und Custom Dev** lege zusätzlich `ltx-2.3-22b-dev.safetensors` unter `models/diffusion_models/` ab und wähle die Datei im Universal Loader. Er übernimmt die gemeinsamen Komponenten aus dem vollständigen 2.3-Bundle. Bei späteren Läufen kannst du direkt das erzeugte Dev-Paket wählen. [Offizieller Dev-Checkpoint](https://huggingface.co/Lightricks/LTX-2.3/blob/main/ltx-2.3-22b-dev.safetensors)

## LTX‑2.5 Native Distilled

Lade den Teilsatz **Distilled + Conv** der festgelegten Revision herunter. Er enthält den **Gemma4**-Encoder, Tokenizer, Connector, Codecs und Upscaler 1.0. Falls die Quelle eine Freischaltung verlangt, melde dich dort mit deinem eigenen Konto an. Alle benötigten Dateien und Größen stehen im [Dateiverzeichnis](../resources/ltx25_manual_inventory.json). Das lokale Paketwerkzeug erzeugt daraus den validierten Modellordner mit Manifest. [LTX‑2.5 MLX-Q8](https://huggingface.co/dgrauet/ltx-2.5-mlx-q8/tree/746ca9aacb697d2c739f544d68b584214dedcc75)

## Zusätzliche Python-Laufzeiten

Für MOSS legt die Suite bei der ersten Ausführung eine eigene Komponentenlaufzeit im Comfy-Benutzerordner unter `SDMLX/runtimes/` an. Dafür wird einmalig Zugriff auf den Python-Paketindex benötigt.

Für LTX‑2.5 installierst du zusätzlich die gebündelte Laufzeit mit Python 3.13 und packst das heruntergeladene Modell mit dem lokalen Werkzeug. Beide Befehle laufen im installierten Suite-Ordner. Die Quelldateien bleiben erhalten. Der Zielordner des Modells muss neu sein. [Laufzeitanleitung](LTX25_RUNTIME_SETUP.md)

```sh
python3.13 install_ltx25_runtime.py
python3.13 tools/package_ltx25_local.py --source /Pfad/zum/Download --destination /Pfad/zu/ComfyUI/models/SDMLX/LTX-2.5/ltx-2.5-distilled-mlx-q8-lab.sdmlx
```

## Startrezepte

| Vorlage | Einstellungen |
|---|---|
| Qwen Image 2.1 | 1024 × 1024, 25 Schritte, CFG 1, Euler/simple |
| [Qwen Turbo r128](../example_workflows/Qwen_Image_2_1_Turbo_r128_8_Step.json) | 1024 × 1024, 8 Schritte, CFG 1, Euler/simple mit Patchkurve |
| [Pruna v0.2](../example_workflows/Qwen_Image_2_1_Pruna_v0_2_6_Step.json) | 1024 × 1024, 6 Schritte, CFG 1, Euler/simple mit Patchkurve |
| [Pruna v0.2 upsampled](../example_workflows/Qwen_Image_2_1_Pruna_v0_2_Upsampled_6_Step.json) | 1024 × 1024, 6 Schritte, CFG 1, Euler/simple mit Patchkurve |
| Krea 2 Turbo | 1024 × 1024, 8 Schritte, CFG 1, Euler/simple |
| MOSS SFT | 1024 × 1024, 25 Schritte, CFG 2,5, `er_sde` / `simple` |
| MOSS DMD8 | 1024 × 1024, 8 Schritte, CFG 1, `euler` / `MOSSImageScheduler`, Original-DMD-LoRA mit Stärke 1 |
| LTX‑2.3 | 704 × 448, 25 Frames, 24 fps. Dev und Custom Dev verwenden das Dev-Modell; Destillationsrezepte das passende Distilled-Modell. |
| LTX‑2.5 | 704 × 448, 25 Frames, 24 fps, natives 8+3-Rezept mit paketlokalem Gemma4 |
