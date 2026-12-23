# Medical VLM Explainability

Model-intrinsic explanations for radiology image captioning: instead of attaching a
separate post-hoc explainer, the captioning model's **own decoder attention** over
image patches is read back to show which regions drove each generated word.

Work by the **CS_Morgan Lab**, Morgan State University, for the
**ImageCLEFmedical Caption 2026** task (caption prediction + explainability subtasks).

**Result:** the explainability submission placed **1st among participating teams** in
the radiologist-judged evaluation, winning **6 of 9** criteria.

## Models

Trained adapters are on the Hugging Face Hub — this repo is the code that produced
and analysed them.

**Collection:** [Radiology Image Captioning — LLaVA-OneVision-Qwen2 0.5B & 7B](https://huggingface.co/collections/HoqueMahmudul/radiology-image-captioning-llava-onevision-qwen2-05b-and-7b-6a6ba050db6724ead6f9173d)

| Model | Scale | Method | Hugging Face |
|---|---|---|---|
| LLaVA-OneVision | 7B | QDoRA | [link](https://huggingface.co/HoqueMahmudul/llava-onevision-7b-qdora-radiology-image-caption) |
| LLaVA-OneVision | 7B | QLoRA | [link](https://huggingface.co/HoqueMahmudul/llava-onevision-7b-qlora-radiology-image-caption) |
| LLaVA-OneVision | 0.5B | QDoRA | [link](https://huggingface.co/HoqueMahmudul/llava-onevision-0.5b-qdora-radiology-image-caption) |
| LLaVA-OneVision | 0.5B | QLoRA | [link](https://huggingface.co/HoqueMahmudul/llava-onevision-0.5b-qlora-radiology-image-caption) |
| LLaVA-OneVision | 0.5B | LoRA | [link](https://huggingface.co/HoqueMahmudul/llava-onevision-0.5b-lora-radiology-image-caption) |

Each is a PEFT adapter loaded on top of its `llava-hf/llava-onevision-qwen2-*-ov-hf`
base model. 72B adapters were also trained and analysed but fell outside the
submission window.

## The problem this solves

Attention can be read as an explanation — but only from *some* layers. Many layers
attend to the same fixed image patches regardless of the input, the attention-sink /
register behaviour documented for transformers. Averaging over the final layers, the
common default, produces a confident-looking heatmap dominated by that fixed
bookkeeping.

So the pipeline first **identifies which layers actually carry input-dependent spatial
signal**, using four per-layer diagnostics computed over 983–1,000 validation images
per model:

| Diagnostic | What it measures | Grounding layer |
|---|---|---|
| **Entropy** | `H = −Σ p·log p` over the 729 image patches — focused vs smeared | low |
| **Pairwise correlation** | Pearson correlation between different words' attention vectors — do words attend to *different* places? | **low** |
| **Top-k overlap** | Jaccard between words' top-10 attended patches | **low** |
| **Peak-to-mean** | `max(attn)/mean(attn)` — sharp peak vs vague blob | high |

Peak-to-mean alone is ambiguous and this is the crux:

- high peak-to-mean **+ high** correlation → **register** (sharp, but always the same place)
- high peak-to-mean **+ low** correlation → **grounding** (sharp, and it moves with the word)

### What the diagnostics found

Separation between the most grounding-like and most register-like layer, per model:

| Model | Layers | Images | Correlation (min → max) | Top-k overlap (min → max) | Grounding layer depth |
|---|---|---|---|---|---|
| 0.5B | 24 | 983 | 0.305 → 0.842 (**2.8×**) | 0.101 → 0.438 (**4.3×**) | L5 / 24 = **21%** |
| 7B | 28 | 1,000 | 0.341 → 0.904 (**2.6×**) | 0.113 → 0.616 (**5.5×**) | L15 / 28 = **54%** |

The grounding layer sits at 21% of network depth in the 0.5B model and 54% in the 7B
model, so **layer-selection heuristics do not transfer across model sizes** — the
diagnostic has to be re-run per model. QLoRA and QDoRA produce near-identical curves at
both scales,
indicating the attention structure is a property of the base architecture rather than
of the adapter method.

## Pipeline

```
train.py                       fine-tune LLaVA-OneVision with LoRA / QLoRA / QDoRA
  └─ data_pipeline.py          dataset loading, deterministic ID-prefix split, prompt

generate_captions.py           validation captions
test_generate_captions.py      test-set captions (resumable, multi-GPU sharded)

attention_explainability.py    PHASE 1: caption, then a second forward pass with the
                               eager attention backend to capture per-layer attention
                               → attention.npz per image
  ├─ compute_layer_entropy.py      Shannon entropy per layer
  ├─ compute_layer_diagnostics.py  correlation, top-k Jaccard, peak-to-mean per layer
  └─ phase1_plots.py               the four diagnostic curves

render_layer_comparison.py     candidate-layer renders for visual review
visualize_one.py               single-image panel: original | heatmap | bbox | per-word
clef_capture.py                capture for the 8 official CLEF explainability images
clef_render.py                 submission renders
```

Attention is restricted to the **729 base-crop tokens** (the 27×27 SigLIP grid), which
map cleanly onto image coordinates; the high-resolution anyres tiles are discarded to
keep the spatial correspondence exact. Sub-word attention is averaged within each word
and a 24-word stoplist limits analysis to content words. Heatmaps are built per word,
combined, then turned into a bounding box via Gaussian smoothing (σ=8), Otsu
thresholding, connected components, and selection of the highest-mean region.

## Environment

```
transformers==5.3.0
peft==0.18.1
bitsandbytes==0.49.2
torch==2.11.0+cu128
```

Trained on one node of 8× A100 40GB with bf16, 4-bit NF4 quantisation and gradient
checkpointing, via `torchrun`. Attention capture requires
`attn_implementation="eager"` — fused kernels do not return intermediate attention
weights, which is also why the longest anyres sequences exhaust GPU memory.

`configs/slurm/` holds representative job scripts; set the account and the `/path/to/...`
placeholders for your own cluster. Default paths in the Python scripts point at the NCSA
Delta filesystem and are meant to be overridden by CLI arguments.

## Data

ROCOv2 via ImageCLEFmedical 2026 — a captioned development pool of 116,604 images
split by image-ID prefix into 97,364 train / 19,240 validation, plus a 15,249-image
test set released without reference captions and 8 images for the explainability
subtask.

**The dataset is not redistributed here.** Obtain it from ImageCLEF / ROCOv2 directly.

## Citation

```bibtex
@inproceedings{hoque2026csmorgan,
  title     = {Model-Intrinsic Attention as Explanation for Radiology Image Captioning},
  author    = {Hoque, Mahmudul and Chowdhury, Raisa Nusrat and
               Oluwafemi, Ejiga Peter Ojonugwa and Islam, Okib Ul and
               Hoque, Rahmanul and Rahman, Md Mahmudur},
  booktitle = {CLEF 2026 Working Notes},
  series    = {CEUR Workshop Proceedings},
  publisher = {CEUR-WS.org},
  address   = {Jena, Germany},
  year      = {2026}
}
```

## Notes and limitations

- Heatmaps come from base-crop attention only, at roughly 14-pixel patch granularity.
- Faithfulness has been validated with a masking test on the 0.5B and 7B models: masking
  the regions highlighted by the grounding layer lowers caption log-likelihood 4 to 6
  times more than masking random regions.
- Each layer yields a single thresholded bounding box — suited to a focal finding, not
  a multi-focal or bilateral one.
- The radiologist evaluation covers a small image set, so per-criterion patterns are
  indicative rather than statistically established.
- **Not a medical device.** Not validated for clinical or diagnostic use.

## Contact

Mahmudul Hoque, Morgan State University — [@hoquemahmudul](https://github.com/HoqueMahmudul) · [Hugging Face](https://huggingface.co/HoqueMahmudul)
