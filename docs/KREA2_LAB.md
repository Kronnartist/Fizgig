# Krea 2 Lab

Use **Training → Krea 2 → Krea 2 Lab** in the app window or browser. For an existing checkout of this fork, run the normal updater to install the new OpenCLIP dependency. The scoring models run locally. Follow the model usage terms in [Face backends](FACE_BACKENDS.md) when choosing whether to enable identity scoring.

## First identity run on a 5090

1. Choose a folder of one person's photos in Start. Choose **Krea 2 Identity 5090 (rank 32, 1 MP)** in Presets. This is an experimental starting point for LoRA training. It uses all 33 block groups, Muon, learning rate 5e-5, batch 1, 30 epochs, EMA 0.98, attention without padding and automatic precision and swap planning. The first-visit preset remains Ultra Fast.
2. Open **Krea 2 Lab → Check dataset**. The read-only scan checks the top level for unreadable files, possible duplicate compositions, native pixel counts, framing, missing or repeated captions, long descriptions and missing trigger text. Visual hashes can collide. Inspect flagged pairs before changing a dataset. A 150-word warning is a writing guideline, not a tokenizer limit.
3. On Samples use a fixed nonzero seed, a portrait and a second prompt that asks for a new setting or pose. Keep the face visible. For example, use `{trigger}, a three-quarter portrait outdoors, blue jacket, looking back over one shoulder`. Pick three clear references in the Samples likeness tool if available. Otherwise the scorer uses up to three detected faces from the first 24 pictures in filename order. Use one person per image because the largest face is matched.
4. Enable **Recommend an identity checkpoint** in the training settings. Enable **Compare RAW and Turbo** for paired images. Keep Turbo on for this option. The first run may fetch the AdaFace and detection weights and about 605 MB of OpenCLIP weights. No photos go to the model host.
5. Save and preview at the same interval. Only epochs with both a numbered checkpoint and a scheduled preview are evaluated. Manual and epoch-zero previews are excluded. Open **Krea 2 Lab → Refresh results** to review the latest 24 reports and expand a run for details.

The options apply to standard Krea 2 LoRA and LoKR training. Slider and full fine-tune runs use the existing trainer. Identity scoring, early stopping and paired renders are all off by default.

## Review and balance photos

Open **Krea 2 Lab → Review and balance photos** for one subject at a time. The CPU scan checks top-level photos. AdaFace compares each face with the saved Samples references or the single face with the most similar neighbors. A cosine similarity below 0.30 flags a possible identity mismatch. Check the reference names, especially if the folder contains several people. The scan keeps embeddings in memory.

The suggested selection skips possible duplicates, groups, faces it cannot identify and identity warnings. The ranking favors detail and variety across framing, head direction, expression, pose, clothing and backgrounds. A small face, low texture, compression blocks and interpolation patterns can affect the detail assessment. OpenCLIP labels for makeup, smoothing, expressions and poses are guesses. Edge and torso crops can include unrelated objects. Inspect the thumbnails and click through to the originals before exporting.

Set a target count and click **Balance selection**. Adjust individual checkboxes, then choose **Copy selected to new folder**. This creates independent photos, matching captions (.txt, .caption, .cap or .json) and masks in a new `training_data/Krea2-curated-*` folder in this installation. The source stays unchanged. **Use this folder for training** switches the active dataset. You can switch back on Start.

## Photo presets

These are experimental starting points. They use Muon, batch 1, EMA 0.98 and native GQA. They leave scoring and strength calibration off. Choose the preset first, then enable the checks you want.

| Preset | Rank | MP | Learning rate | Epochs | Use |
| --- | ---: | ---: | ---: | ---: | --- |
| Identity Ultra | 64 | 1 | 4e-5 | 28 | Face-only boost for mixed portrait distances |
| Natural Skin | 16 | 1.5 | 3e-5 | 20 | Detailed originals with limited retouching |
| Identity Flexible | 16 | 1 | 5e-5 | 24 | Early and middle blocks for pose and style experiments |
| Small Dataset | 8 | 0.75 | 4e-5 | 18 | Lower capacity for a small collection |
| Large Dataset | 32 | 1 | 5e-5 | 10 | Fewer passes for a large collection |
| Full Body | 32 | 1.5 | 5e-5 | 24 | Face and hair boost for wider compositions |
| Multi-Identity | 32 | 1 | 4e-5 | 24 | Two balanced subject folders with Fizgig LoRA Isolation. Supply separate triggers and class words |
| 5090 Maximum Speed | 8 | 0.25 | 1e-4 | 16 | Quick tests using fixed INT8, early and middle blocks, no loss watch |

## Keep identity tests separate from creative previews

Enable **Recommend an identity checkpoint** or **Calibrate top 3 after training**, then open **Pinned identity prompts**. The **Add three angle prompts** button fills an empty field with a portrait, a three-quarter view and a profile. Review the prompts and set your trigger word before starting. Each line adds a preview. Use a single line for a cheaper test. A line can use `{trigger}` and `--seed 77`. Unspecified identity seeds start at 1234 and increase by one per line.

Pinned prompts render first. Only their images enter identity scoring, RAW comparisons and strength calibration. The Samples tab holds creative prompts, which still appear in the gallery. With three pins and one creative prompt, one ordinary check makes four previews and a scheduled RAW comparison makes three more. An empty pinned field keeps the original behavior of scoring all Samples prompts.

For runs launched with this version, a live Samples edit also updates the saved Krea 2 run used by **Continue** and **Resume**. Turning live previews off restores the launch values. The pinned field stays fixed during training. Changing the creative text or seed leaves pinned scores comparable. Changing the canvas, sampling steps, guidance, Turbo strength or identity recipe can start a new comparison group. A warning flags likely negative lists in positive prompts without editing them.

## Reading the scores

Each scored preview is compared with the reference faces using AdaFace ViT and with its text using OpenCLIP ViT-B/32 (LAION-2B). The per-epoch values are mean cosine similarities. These are relative signals, not probabilities. CLIP can miss fine prompt details and truncates long text. The ordinary checkpoint ranking uses strength 1.00. The calibration results have a separate ranking.

The report recommends separate epochs for likeness, prompt match and balance. **Balance = 0.5 × face similarity + image/text similarity.** This weighting and the decline thresholds below are heuristics. Inspect the samples before choosing a deployment checkpoint. Scores are grouped by prompt, references and sampling settings. A missing or ambiguous face in a required preview skips that mode for the check. A group photo in an unscored creative preview has no effect. Unavailable scoring models disable scoring for the run while training continues.

**Prioritize likeness** is on by default for scored runs in the app. It recommends the highest AdaFace result with CLIP breaking ties. Turn it off to rank by balance. **Stop on sustained decline** stays optional. Starting at epoch 6, likeness-first stopping requires three consecutive comparable face scores at least 0.04 below the best. With balance selected, the three checks must each drop at least 0.015 in balance and either 0.02 in prompt match or 0.04 in likeness. A plateau alone never triggers a stop. A changed recipe or failed check breaks the streak. Early stopping waits for a local epoch boundary outside a shared training round. Pause takes priority. The normal final model and any requested end state reflect the last completed epoch. The recommended earlier checkpoint keeps its numbered filename.

**Check flexibility** is a separate advisory. From epoch 6, the Lab looks for three comparable checks with face scores at least 0.03 higher and CLIP scores at least 0.02 lower than the earlier best prompt match. Compare the indicated checkpoints on unfamiliar poses, outfits and backgrounds. The pattern can have other causes and never stops training by itself.

**Likeness by estimated view** groups the generated faces using nose displacement from the eye midpoint along the eye axis. The boundaries are 0.18 and 0.50 times the eye separation. This is a rough visual cue, especially for profiles where one eye may be occluded. Missing angles stay blank. Compare the actual images and avoid treating the estimates as measured head rotation.

### Choose the validation schedule

Use **Compare RAW and Turbo** for side-by-side previews, or **Calibrate top 3 after training** to include identity scoring and test LoRA strength. Both use **Validation schedule**. Keep the Turbo adapter enabled in Samples with a fixed nonzero seed. Scoring alone still uses the ordinary preview without adding any RAW images.

| Schedule | During training | After training, if calibration is on |
| --- | --- | --- |
| **Turbo first** (default) | Turbo at each check. RAW every 3 checks by default, adjustable to 1, 2, 3, 4, 6 or 8. | Rank by Turbo likeness. Up to 11 extra Turbo images per prompt. |
| **Turbo only** | Skip RAW. | Same Turbo shortlist and strength tests. |
| **Full** | RAW and Turbo at each check. | Rank by average likeness across both modes. Up to 30 extra images per prompt. |

One check is a scheduled preview with a saved checkpoint. If these coincide every two epochs, the default RAW checks fall at epochs 6, 12, 18 and so on. A resume counts earlier checks with the same preview settings. Changing the prompts or seeds starts a separate count. **Refresh results** shows the next RAW check. The schedule applies to new launches and resumes. Older settings without a schedule use the app default.

Turbo uses the training model with your Samples Turbo adapter and settings. RAW uses the same canvas and seeds without the adapter, at 28 steps and CFG 4.5. The Lab pairs the first prompt visually. When scoring is enabled it measures all prompts in each scheduled mode. The report lists separate picks for balance, likeness and prompt match. A missed face in one mode leaves the other score available. Turbo first and Turbo only use Turbo scores for early stopping. Full requires sustained decline in both modes.

### Calibrate the three closest identity matches

After a normal finish or early stop, Fizgig saves the final LoRA and any requested resume state. The Lab then selects up to three available numbered checkpoints with the highest AdaFace similarity at strength 1.00 for the latest matching recipe and references. Prompt similarity breaks ties. A pause or manual stop before the final save skips calibration.

- **Turbo first** and **Turbo only** use every valid Turbo candidate, including epochs without RAW scores. They test 0.65, 0.90 and 1.20 on each and reuse the 1.00 measurements. Only the strongest checkpoint gets a second pass at one or two nearby strengths. A low winner at 0.65 also gets a 0.50 test. The recommendation is for Turbo.
- **Full** requires both scores and tests 0.50, 0.65, 0.80, 0.90, 1.00 and 1.20 in each mode. It recommends a strength separately for RAW and Turbo.

Both schedules reuse matching measurements on resume. **Refresh results** shows progress and the strongest measured face match, with prompt match breaking ties. Each schedule searches a different set of strengths and may select a different winner. The final model, resume state and Turbo adapter strength stay unchanged. Compare the images before choosing a deployment strength.

Reports live under `<output>/krea2_lab/<run>/report.json`, alongside the RAW images and paired PNGs. They contain prompts, reference filenames and measured settings. They are separate from the training checkpoints. Remove this folder separately when clearing an experiment.

## Auto Profiler for a Krea 2 person LoRA

On **Profiler**, choose a Lab run under **Krea 2 Auto Profiler**. Check the three reference photos,
trigger, epoch and load strength. Use **768 px** for a first pass or **1024 px** to test at higher
resolution. Choose **Start Auto Profiler** for a saved run or **Queue after training** while it trains.
Keep Fizgig open. The queue is local to that app session and waits for a successful finish, including
any scheduled strength calibration. A pause, stop or failure cancels the automatic start. The original
checkpoints and training settings stay in place.

**Live previews** shows the six most recent renders and an estimated time remaining. The page refreshes
every four seconds. After completion, **Compare results** opens the report in the same location. The
report contains generated face previews. Keep it private if you share a machine.

The profiler selects the calibrated Turbo winner from the latest Lab prompt recipe when available.
Otherwise it uses the best available Turbo face score at 1.00 on that recipe. Three original photos,
one person, a named trigger and a configured Turbo workbench are required. The Studio sampling model
can differ from the training preview model. Compare scores within the same report.

- The opening portrait uses seed 1234, with and without the trigger. It tests the complete LoRA, the
  base, each group alone and each group removed. Changes in resemblance without the trigger estimate
  identity bleed. The search screens up to five combinations of block multipliers.
- Up to three candidates are saved temporarily, reloaded with neutral sliders and compared to the
  original on a waist-up and a candid prompt, each with seeds 5678 and 9012. This takes up to 82
  renders for nine groups. If an original pair lacks a single scorable face, the profiler tries
  up to two fixed backup seeds before opening any candidate. It tests fewer finalists when needed to
  stay within budget. All mixes use the same final pairs. An incomplete original stops exports and
  incomplete measurements on a candidate disqualify it.
- Both mean and worst-view likeness must hold, and average bleed must stay level or fall. A drop in
  likeness or increase in bleed over 0.02 on any paired test fails. A passing candidate needs at
  least 0.005 mean likeness gain or 0.01 mean bleed reduction. These are practical heuristics.
  Check the images for facial detail, expression, prompt following and artifacts.

Distinct winning files go under **AutoProfiler** beside the checkpoints. Identity Max prioritizes
average likeness, Balanced includes the weakest view and bleed, and Low Bleed prioritizes the drop
in unprompted resemblance. A single file can win multiple categories. Use the reported global
strength on the exported copy. The file already contains the block multipliers. If nothing passes,
keep the original. The report and JSON measurements are still saved in the profiles folder.

## Comparing ranks, learning rates and blocks

Start with a fresh standard LoRA. In **Model Area to Train**, Full Model includes all 28 transformer blocks, four text-fusion blocks and the input/output group. All image blocks isolates blocks 0–27. Early + middle uses 0–17 and Middle + late uses 10–27. Custom lets you pick individual groups. These are experimental comparisons. No block group is assumed to maximize likeness.

In **Krea 2 Lab → Plan a LoRA experiment**, enter comma-separated ranks and rates, an epoch budget per run and one or more block groups. The default grid is ranks 16 and 32 at 5e-5 and 1e-4 for eight epochs each. Add a second block group for eight runs. The maximum is 12 runs. Use a different base name when repeating an experiment.

Preview the grid, review the names and queue the snapshot. The queue must be empty and idle. **Start queue** runs the jobs sequentially. Alpha follows rank, learning rates stay constant, per-image rate changes and auto-recaption are off, performance profiling is on and saves and enabled samples run every epoch. Keep scoring on to compare completed runs with matching validation settings. Leave early stopping off for equal-length comparisons. Budget disk space for every checkpoint and sample.

## Performance and reproducibility

**Performance profile** records per-epoch wall time, steps and CUDA peak allocated and reserved GiB before scheduled validation. The first epoch includes warm-up. Interactive renders can affect the measurements. On RTX 5090 it transfers only valid rows of heavily padded CPU captions, then restores their positions on the GPU before batching. The training mask and valid embeddings stay unchanged. Other cards retain the standard transfer path.

A short RTX 5090 desktop check used one repeated 992 × 992 image, INT8 with zero blocks swapped, rank 32, batch 1, all 264 LoRA modules, four one-step epochs and previews off. Mean time over the final three steps was 2.32 s with padded attention and 2.03 s with native grouped-query attention. Peak reserved memory was 18.86 and 18.57 GiB respectively. These measurements describe this workload only. Different buckets, prompt lengths, compilation and GPU load can change the result.

With **Performance profile** on the RTX 5090, previews can reuse fused text features and rotary position values across the denoising steps of one image. Positive and negative branches have independent caches. Each image and each strength starts fresh. This path requires evaluation mode, no block swapping and at least 2 GiB reported free before the loop. It leaves training gradients and the training memory planner alone. The CPU scorer also retains up to 64 OpenCLIP prompt embeddings per session.

To benchmark caption transfers and one RAW block without training, run the following from the fork's root in PowerShell using Fizgig's environment.

```powershell
$env:PYTHONPATH = "src"
.\venv\Scripts\python.exe -m fizgig.scripts.profile_krea2 .\user_data\models\krea2_raw_bf16.safetensors
```

The benchmark uses synthetic inputs and frozen weights. The trainer also accepts `--krea2_lab profile,score,stop,pair` with `--krea2_folder <photos>` for references. Select only the flags needed. Scoring and pairing require scheduled previews. Pairing also requires the Turbo LoRA. Add `calibrate` to the comma-separated list to test the top three after training. For `pair` or `calibrate`, pass `--krea2_raw_every 3` for the app default or `--krea2_raw_every 0` for Turbo only. Omitting the CLI interval preserves the full paired behavior of existing scripts. For identity-first ranking add `--krea2_identity_first`. With `--krea2_identity_count N`, place the N fixed prompts first in the preview file, with per-line seeds supplied through `--sample_prompt_seeds`. The remaining lines are creative previews.
