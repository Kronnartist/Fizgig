# Krea 2 Lab

Use **Training → Krea 2 → Krea 2 Lab** in the app window or browser. For an existing checkout of this fork, run the normal updater to install the new OpenCLIP dependency. The scoring models run locally. Follow the model usage terms in [Face backends](FACE_BACKENDS.md) when choosing whether to enable identity scoring.

## First identity run on a 5090

1. Choose a folder of one person's photos in Start. Choose **Krea 2 Identity 5090 (rank 32, 1 MP)** in Presets. This is an experimental starting point for LoRA training. It uses all 33 block groups, Muon, learning rate 5e-5, batch 1, 30 epochs, EMA 0.98, attention without padding and automatic precision and swap planning. The first-visit preset remains Ultra Fast.
2. Open **Krea 2 Lab → Check dataset**. The read-only scan checks the top level for unreadable files, possible duplicate compositions, native pixel counts, framing, missing or repeated captions, long descriptions and missing trigger text. Visual hashes can collide. Inspect flagged pairs before changing a dataset. A 150-word warning is a writing guideline, not a tokenizer limit.
3. On Samples use a fixed nonzero seed, a portrait and a second prompt that asks for a new setting or pose. Keep the face visible. For example, use `{trigger}, a three-quarter portrait outdoors, blue jacket, looking back over one shoulder`. Pick three clear references in the Samples likeness tool if available. Otherwise the scorer uses up to three detected faces from the first 24 pictures in filename order. Use one person per image because the largest face is matched.
4. Enable **Recommend an identity checkpoint** in the training settings. Enable **Compare RAW and Turbo** for paired images. Keep Turbo on for this option. The first run may fetch the AdaFace and detection weights and about 605 MB of OpenCLIP weights. No photos go to the model host.
5. Save and preview at the same interval. Only epochs with both a numbered checkpoint and a scheduled preview are evaluated. Manual and epoch-zero previews are excluded. Open **Krea 2 Lab → Refresh results** to review the latest 24 reports and expand a run for details.

The options apply to standard Krea 2 LoRA and LoKR training. Slider and full fine-tune runs use the existing trainer. Identity scoring, early stopping and paired renders are all off by default.

## Reading the scores

Each ordinary preview is compared with the reference faces using AdaFace ViT and with its text using OpenCLIP ViT-B/32 (LAION-2B). The per-epoch values are mean cosine similarities. These are relative signals, not probabilities. CLIP can miss fine prompt details and truncates long text. Extra LoRA strength previews are excluded.

The report recommends separate epochs for likeness, prompt match and balance. **Balance = 0.5 × face similarity + image/text similarity.** This weighting and the decline thresholds below are heuristics. Inspect the samples before choosing a deployment checkpoint. Scores are grouped by prompt, references and sampling settings. A missing face skips the check. Unavailable scoring models disable scoring for the run while training continues.

**Stop on sustained decline** is optional and requires scoring. Starting at epoch 6, three consecutive comparable checks after the best epoch must each be down by at least 0.015 in balance and either 0.02 in prompt match or 0.04 in likeness. A plateau alone never triggers a stop. A changed recipe or failed check breaks the streak. Early stopping waits for a local epoch boundary outside a shared training round. Pause takes priority. The normal final model and any requested end state reflect the last completed epoch. The recommended earlier checkpoint keeps its numbered filename.

**RAW and Turbo** uses the same training weights, first prompt, canvas and seed. RAW runs without the Turbo adapter for 28 steps at CFG 4.5. Turbo uses your current Samples recipe. Both renders run locally, even when a preview helper is available. This adds a full guided render per validation round. When paired, the scores refer to the regular Turbo previews. Open the comparison for a visual check of RAW.

Reports live under `<output>/krea2_lab/<run>/report.json`, alongside the RAW images and paired PNGs. They contain prompts, reference filenames and measured settings. They are separate from the training checkpoints. Remove this folder separately when clearing an experiment.

## Comparing ranks, learning rates and blocks

Start with a fresh standard LoRA. In **Model Area to Train**, Full Model includes all 28 transformer blocks, four text-fusion blocks and the input/output group. All image blocks isolates blocks 0–27. Early + middle uses 0–17 and Middle + late uses 10–27. Custom lets you pick individual groups. These are experimental comparisons. No block group is assumed to maximize likeness.

In **Krea 2 Lab → Plan a LoRA experiment**, enter comma-separated ranks and rates, an epoch budget per run and one or more block groups. The default grid is ranks 16 and 32 at 5e-5 and 1e-4 for eight epochs each. Add a second block group for eight runs. The maximum is 12 runs. Use a different base name when repeating an experiment.

Preview the grid, review the names and queue the snapshot. The queue must be empty and idle. **Start queue** runs the jobs sequentially. Alpha follows rank, learning rates stay constant, per-image rate changes and auto-recaption are off, performance profiling is on and saves and enabled samples run every epoch. Keep scoring on to compare completed runs with matching validation settings. Leave early stopping off for equal-length comparisons. Budget disk space for every checkpoint and sample.

## Performance and reproducibility

**Performance profile** records per-epoch wall time, steps and CUDA peak allocated and reserved GiB before scheduled validation. The first epoch includes warm-up. Interactive renders can affect the measurements. On RTX 5090 it transfers only valid rows of heavily padded CPU captions, then restores their positions on the GPU before batching. The training mask and valid embeddings stay unchanged. Other cards retain the standard transfer path.

A short RTX 5090 desktop check used one repeated 992 × 992 image, INT8 with zero blocks swapped, rank 32, batch 1, all 264 LoRA modules, four one-step epochs and previews off. Mean time over the final three steps was 2.32 s with padded attention and 2.03 s with native grouped-query attention. Peak reserved memory was 18.86 and 18.57 GiB respectively. These measurements describe this workload only. Different buckets, prompt lengths, compilation and GPU load can change the result.

To benchmark caption transfers and one RAW block without training, run the following from the fork's root in PowerShell using Fizgig's environment.

```powershell
$env:PYTHONPATH = "src"
.\venv\Scripts\python.exe -m fizgig.scripts.profile_krea2 .\user_data\models\krea2_raw_bf16.safetensors
```

The benchmark uses synthetic inputs and frozen weights. The trainer also accepts `--krea2_lab profile,score,stop,pair` with `--krea2_folder <photos>` for references. Select only the flags needed. Scoring and pairing require scheduled previews. Pairing also requires the Turbo LoRA.
