# Krea 2 Lab

Use **Training → Krea 2 → Krea 2 Lab** in the app window or browser. For an existing checkout of this fork, run the normal updater to install the new OpenCLIP dependency. The scoring models run locally. Follow the model usage terms in [Face backends](FACE_BACKENDS.md) when choosing whether to enable identity scoring.

## One-click setup for a new person LoRA

Choose the photo folder on **Start**, set its trigger in **Captions**, then open **Training → Krea 2 → Set up for best identity**. This runs local photo analysis and checks the proposed training command before applying the settings to your draft. Use **Undo setup** before editing to restore the prior draft. **Start training** remains a separate action.

The RTX 5090 setup uses a full-model LoRA with Attention Only off, Muon, a fixed learning rate, automatic precision and no image upscaling. It adapts rank, resolution, weighting and epoch count to the folder. All photos remain in training. It chooses three Lab references for the run and leaves your saved gallery selection alone. Look through the warnings for weak photos, masks, missing captions and repeated poses.

The schedule targets up to 1,920 updates at batch one, with at least one epoch. Smaller or less varied datasets get fewer passes. Every epoch is saved. Up to nine scheduled 768 px Turbo preview rounds include three fixed identity views plus your existing creative prompts. The final calibration compares up to three scored checkpoints. Automatic caption rewriting and overnight profiling stay off. This is a starting recommendation. Compare saved previews to judge the result.

## Smart Identity 5090 for a fresh dataset

1. Choose a photo folder, a distinct trigger and a new output name on **Start**. Select **Krea 2 Smart Identity 5090 (analyse in Lab)** on Training. This preset is for a fresh, single-person Muon LoRA.
2. Open **Krea 2 Lab → Analyse for Smart Identity**. Check the suggested reference photos, missing angles and repeated expressions, outfits, poses and backgrounds. Review captions that repeatedly specify facial traits. Metadata can suggest a source but cannot establish how an image was made. The mask check estimates coverage over the inner face. No files are edited or excluded.
3. Expand the setting changes and use **Apply recommendations** if they fit. Use **Undo settings** before changing the form or folder. Analyse again after changing photos. The displayed eligible count describes the suggested selection. Training still uses the whole folder unless you choose a new subset.
4. Review your fixed prompts, nonzero seeds, Turbo settings and three reference photos in Samples. Check the training plan before starting. Training health shows recent advice and pairs the protected pick with the latest view when a different checkpoint, matched recipe, seed and unambiguous files exist. Advice never changes learning rate or stops the run.

The starting recipe uses rank 16 and 3e-5 with limited coverage, otherwise rank 32 and 5e-5. Both use constant learning rate, batch one and full targets. The median native resolution guides the target. The epoch estimate counts every image and caps at 30 passes. Repeats, cropping and buckets affect the actual step count. These are heuristics. Compare your own matched previews before increasing capacity. Calibration follows training on up to three saved Turbo candidates.

## Test identity and prompt changes

**Profiler → 30-scene benchmark** tests 15 pairs of prompts that change one detail. All four combinations of trigger and LoRA on or off use identical seeds. Quick, Deep and Ultimate render 120, 240 and 360 images respectively. The optional Lab test strength applies only to this measurement. A standalone LoRA uses the strength entered with the file. The benchmark never publishes a LoRA.

Read face coverage first. Identity averages measured faces. Prompt fit uses OpenCLIP without the trigger in its scoring text. The local vision check compares prompted images with their alternatives in both answer orders. The report marks lost, gained and uncertain details. Trigger effect compares the active LoRA with and without its trigger. Leakage measures extra reference resemblance when the trigger is absent. If faces also disappear after adding the trigger with the LoRA off, inspect the base model’s interpretation of that word. No metric by itself establishes likeness or compliance with a complex prompt.

Compare runs within the same comparison group. Changing prompts, trigger, seeds, references, model files, Studio settings, size or vision mode can change the group. The recent-results panel pairs identity only on jointly scorable faces and shows how many faces or details were lost. Inspect the pictures for the hardest scenes, especially after any loss of coverage.

## Auto Profiler V4.1

From a saved Lab run, enable **V4 · Compare saved epochs** and **V4.1 · Verify finalists and test a blend**. This optional mode requires the local vision check. It measures two block reductions on six kinds of edits in both directions. The effects are local to these images and are shown for diagnosis. A second search seed rechecks the shortlist and runners-up. Separate validation and independent scenes stay out of the search. The original is checked for measurable faces before the block search starts. Framing tests explicitly request the full face. For a generic subject such as “person”, the initial clothing and head-angle checks use solo portraits with a plain background. If an original control has a missing face, the whole pair can use up to two replacement seeds. Each comparison must use the same final seeds. Failed candidates get no special retries.

If the base model crops faces, open **Review and edit test prompts → 6 clothed portraits**. This fills the prompt box with a headshot, indoor portrait, winter clothing, beach lighting, musical instruments and a café portrait pair. Set **Prompt subject** to a suitable class, for example **adult person** for a neutral adult subject. You can edit each line before starting. This pack does not change the fixed benchmark.

When a second complete, copy-free epoch has matching run metadata and linear LoRA layout, V4.1 also tests a 50/50 mixture of their effective updates. Concatenating the factors doubles the rank and roughly doubles adapter storage. Neither source changes. The blend is temporary unless it passes both sets of checks and is selected. An unmodified strength recommendation never needs another copy of the file.

## What's new in the identity workflow

- **Training → Krea 2 Lab → Refresh results** shows a view check per fixed prompt, the best identity epoch for that prompt and the current gap. Expand each row to see the exact wording. The angle warning needs at least three known observations. It measures approximate head direction only. Inspect framing separately. The timing estimate uses up to five recent training epochs and excludes sampling and calibration.
- **Check dataset** now checks mask size, coverage and disconnected regions. Some detached areas belong to the subject, so inspect them before editing. **Review and balance photos** suggests varied reference views and relative angle weights. Weight suggestions do not change sampling. With nine eligible faces and three suggestions, exclude the reference groups before copying the remaining selection. The groups use visual similarity. Check source provenance manually for related edits. Use the held-out originals separately when evaluating the new subset. A Lab run still uses the references saved for its own folder.
- **Attention Identity** and **Attention Capacity** are experimental rank 32 and 64 presets. They adapt attention Q, K, V, output and gate projections within the selected blocks. MLP and input/output projections stay frozen. Start a fresh standard LoRA for each layout. A resume checks the saved layout before loading weights.
- In **Plan a LoRA experiment**, use one rank and one rate to compare all modules with attention only. For a separate test compare ordinary training with Differential Output Preservation (DOP). Set the class and trigger under Subjects. These comparisons turn off early stopping and overnight profiling to keep jobs comparable. Keep seed, dataset, resolution, optimizer, schedule and preview recipe fixed. Jobs stay on hold until started. Both options together multiply the run count by four.

## Auto Profiler V4 for saved epochs

In **Profiler**, select a single-person **Lab run** and enable **V4 · Compare saved epochs**. Use a descriptive Prompt subject such as `person` or `woman`. Check the chosen Studio checkpoint and sampling settings before starting. Quick at 768 px is a first pass. Repeat at the intended resolution to verify a result. V3 remains available for individual files and automatic Overnight jobs.

1. Re-read saved Turbo checks for the latest matching recipe. Keep the calibrated Lab choice at its measured strength, or the existing fallback. Include up to three other epochs at 1.00 for a total of two to four saved checkpoints. An earlier epoch with better prompt fit can enter the test within 0.060 of the highest face score. Training recommendations and top-three calibration are unchanged.
2. Render the Studio model at LoRA strength zero, then the saved epochs. Use four prompts covering two clothing and pose contrasts, three seeds and both trigger states. This adds 72–120 images before retries. A failed base face check retries the whole matched pair once. Missing base or incumbent measurements prevent export. Inspect the local live page and the final side-by-side report. Leakage is the difference in average no-trigger likeness against the same base scenes. Face similarity and CLIP are relative signals.
3. Check full-frame pixel similarity against up to 512 evenly spaced training photos. A mean absolute RGB difference below 0.018 on 32-pixel thumbnails flags a possible copy. This conservative heuristic can miss crops and other forms of memorization. It can also flag a false match. No source files are edited.
4. Only a paired improvement over the current Lab choice can change the source. Search strengths and block settings on separate scenes. Recheck saved mixes. If the source changed, require the final candidates to pass against both the new source and the original Lab checkpoint on independent scenes. A same-strength control is included for a block change at another strength.
5. With **Vision double-check**, the independent scenes include additional checks of setting, clothing and other visible details in both answer orders. An unclear object makes its color uncertain. Lost confirmed details block export. Review the thumbnails and try unfamiliar prompts before adopting any result.

Interrupted comparisons reuse valid frames only when the setup, checkpoints, indexed photo thumbnails and references match. Stop cancels future work. On desktop RTX 5090 with automatic or zero block swapping the queue waits for 20 GiB free according to Fizgig’s memory monitor. This is a precaution and does not guarantee a fit. Explicit positive swap counts bypass this wait. The profiler can keep a subset of prompt encodings resident, up to 2 GiB with 7 GiB left for renders. The report records actual cache use and timing. If the worker reports an exception, the live page keeps the last stage and error.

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

With the original scoring options, after a normal finish or early stop Fizgig saves the final LoRA and any requested resume state. The Lab then selects up to three available numbered checkpoints with the highest AdaFace similarity at strength 1.00 for the latest matching recipe and references. Prompt similarity breaks ties. A pause or manual stop before the final save skips calibration.

- **Turbo first** and **Turbo only** use every valid Turbo candidate, including epochs without RAW scores. They test 0.65, 0.90 and 1.20 on each and reuse the 1.00 measurements. Only the strongest checkpoint gets a second pass at one or two nearby strengths. A low winner at 0.65 also gets a 0.50 test. The recommendation is for Turbo.
- **Full** requires both scores and tests 0.50, 0.65, 0.80, 0.90, 1.00 and 1.20 in each mode. It recommends a strength separately for RAW and Turbo.

Both schedules reuse matching measurements on resume. **Refresh results** shows progress and the strongest measured face match, with prompt match breaking ties. Each schedule searches a different set of strengths and may select a different winner. The final model, resume state and Turbo adapter strength stay unchanged. Compare the images before choosing a deployment strength.

Reports live under `<output>/krea2_lab/<run>/report.json`, alongside the RAW images and paired PNGs. They contain prompts, reference filenames and measured settings. They are separate from the training checkpoints. Remove this folder separately when clearing an experiment.

## Overnight workflow for one person

On the web app’s Training tab, choose a Krea 2 preset first. Set a distinct trigger, a fixed
nonzero Samples seed, the Turbo adapter and a preview schedule that coincides with numbered
saves. Have three clear, single-person reference photos available. For the most useful comparison,
pin several short identity prompts that vary the setting, clothing and camera angle.

Turn on **Automatically optimize after training** and start the run. This opt-in setting includes
performance monitoring, identity scoring, protected checkpoint selection, post-training strength
calibration and a queued **Deep** profile at **768 px** with two-way tests, independent checks,
vision verification and resume enabled. It leaves early stopping off unless you enable it.
Keep the app open. Use **Krea 2 Lab → Refresh results** to monitor training and **Open Auto
Profiler** for queued work, live previews, cancellation and completed comparisons.

The queue waits for a successful finish. Running or queued training takes priority. A paused,
stopped, failed or superseded run cannot start the pending profile. A new resume queues its own
job if the setting remains on. Stopping the profile queue cancels other pending profiles too.
An interrupted profile can reuse completed frames. Training restart still uses the normal saved
training state. An interrupted training run and an interrupted profile have separate recovery paths.

### Protected checkpoint selection

**Protect identity and prompt fit** also works without overnight mode. It includes scoring and
overrides the likeness-only option. Select **Calibrate top 3 after training** as well to test
strengths without automatically launching the Profiler.

- Protected checks remove the trigger from the scoring text. When a training prompt exceeds
  CLIP’s 75 content tokens, the scorer splits it at clause or word boundaries and averages the
  section scores. The generated prompt stays intact. A change of scoring method creates a new
  comparison group.
- The graphs plot the actual cosine scores for identity, prompt fit and weakest identity view.
  Each graph has its own range. The highlighted point is the protected recommendation at 1.00.
  Gaps mark missing or incompatible checks. Historical runs can show a retrospective comparison
  while keeping their saved recommendation.
- The shortlist considers checkpoints within 0.030 of the highest face similarity first. The
  balanced choice minimizes the larger of the losses on face and prompt scores, using 0.030
  and 0.012 respectively as scales, and also considers the weakest prompt and face. It adds
  distinct leaders on identity and creativity where available, then fills any remaining slots.
  Calibration checks up to three **available** saved checkpoints. Full mode considers both
  RAW and Turbo. The final recommendation for each mode is made separately.
- Compared with the same checkpoint at 1.00, a changed strength must preserve mean likeness
  and prompt fit. A per-prompt identity drop over 0.020 or prompt drop over 0.010 disqualifies
  it. The profiler also rejects new near copies and gains below both 0.003 identity and 0.001
  prompt fit. These are practical heuristics. The notes column explains rejected strengths.
- The plateau signal needs four consecutive matching measurements with a range of at most
  0.008 identity and 0.005 prompt fit. A small thumbnail-distance check flags possible copies
  of one of the three references or another preview. Similar framing can cause false positives.
  Neither signal proves overfitting or stops a run.
- In protected mode, optional early stopping requires three consecutive comparable losses at
  epoch 6 or later against an earlier protected pick. Each needs an identity drop of 0.040
  without a prompt gain above 0.002, or a prompt drop of 0.012 without an identity gain above
  0.005. A gap breaks the streak. With Full validation both modes must decline. The existing
  scoring and stop rules still apply when protected mode is off.

## Krea 2 Auto Profiler V3

Use **Profiler → Krea 2 Auto Profiler V3** to compare a trained LoRA against different strengths
and block settings. The goal is a closer match to your prompts while preserving the person, object
or style. Auto Profiler does not retrain the LoRA. It can recommend keeping the original.

### Choose a starting file

- **Lab run** uses the calibrated Turbo pick for the latest Lab recipe or the strongest saved
  Turbo likeness measured at 1.00 for that recipe. Check the epoch, trigger, strength and three
  original reference photos. This source is for single-person runs. **Queue after training** waits
  for training and calibration to finish successfully. Keep the app open. Pausing, stopping or a
  failure cancels the queued start.
- **LoRA file** accepts a recognized Krea 2 `.safetensors` file, including a specific saved epoch or a
  downloaded LoRA. Confirm its trigger, starting strength (0.10 to 2.00) and 1 to 12 local references.
  Model EQ files and LoRAs without a distinct trigger are unsupported. **Person** uses AdaFace
  and requires one clear face per reference. Include several angles. Each represented view gets
  equal weight. **Object or character** and **Style** use OpenCLIP on the whole reference image.
  Vary backgrounds and compositions so they do not dominate the comparison.

Set a Krea 2 Turbo checkpoint or Turbo LoRA in Preferences. The job waits for Studio to finish
any active render. Comparisons use the same Studio settings throughout. Try **Quick** at **768 px**
first. Select **1024 px** to evaluate the file at that resolution.

### Test the changes that matter to you

Expand **Review and edit test prompts**. Choose 4 to 10 distinct lines. The first two guide the
search. All later lines are reserved for the final comparison. Use examples from your actual work.
Leave out the trigger. The profiler adds it for generation and leaves it out of the scoring text.
Use `{subject}` to insert the prompt subject. For a person test, for example, set it to `person`.

```text
a {subject} in a red sweater in a cafe | a {subject} in a blue sweater in a cafe
a {subject} playing guitar in a park | a {subject} playing violin in a park
a {subject} holding a yellow umbrella | a {subject} holding a green umbrella
a side profile photo of a {subject} | a front-facing photo of a {subject}
a {subject} reading in a library | a {subject} reading at the beach
a {subject} with a black dog | a {subject} with a white dog
```

After `|`, change one detail you want to test. Keep both descriptions short enough for the
77-token CLIP context including special tokens. Long prompts are rejected to avoid silently
ignoring details. **Save prompts on this device** stores one set per subject type in this browser.
It can be restored with **Load saved prompts**. Saved prompts stay on this device.

**Two-way prompt tests** is on by default. From line three onward, each paired line generates
both versions with the same seed, each with and without the trigger. One-way mode only renders
the left description and still scores against both. A line without an alternative checks overall
prompt fit. Include at least one validation pair for two-way mode.

| Search | Block tests | Search seeds | Validation seeds | One-way renders | Two-way renders |
| --- | --- | ---: | ---: | ---: | ---: |
| Quick | Groups | 1 | 1 | ≤ 156 | ≤ 212 |
| Deep | Individual | 1 | 2 | ≤ 344 | ≤ 456 |
| Ultimate | Individual | 2 | 3 | ≤ 1328 | ≤ 1568 |

These upper bounds assume the six default lines and 33 active blocks. They include strength
comparisons, independent tests and one replacement seed per unscorable original group. The panel updates the
estimate as you edit the lines. The actual run can be shorter. Ultimate also checks both search prompts without the trigger on the first seed.
It penalizes extra resemblance to the references during search. All three depths check
untriggered images again in validation. It does not guarantee a better file.

### Read the decision

**Live previews** shows the current render, a matching original where available, scores and estimated
time remaining. It refreshes every four seconds. **Compare results** opens the finished HTML report.
The profiles folder also holds JSON measurements. The report includes generated pictures and
the files include prompts and local paths. Review before sharing.

1. The search checks strength alone and measures what happens when each block or group is
   reduced. It normalizes the total magnitude of the LoRA updates to separate redistribution
   from changing global strength. The block table shows the estimated effect of reducing each
   group on the first two scenes. Studio ranks groups by absolute change in prompt score.
2. Finalists are saved temporarily and reloaded with neutral sliders. They must pass against the
   starting file and, if strength changed, against that file at the proposed strength. The same
   validation prompts and seeds are used in each comparison. If the original cannot be scored,
   both directions get one shared replacement seed. Incomplete results cannot win.
3. **Prompt fit** is OpenCLIP image-to-text similarity. **Margin** is the score for the requested
   description minus the score for its alternative. **Response** averages both directions for a
   seed. This cancels a fixed preference for one description. A positive response suggests the
   images changed in the requested direction. Inspect the pictures to check exact colors, object
   counts, text, actions, left and right, facial details and artifacts.
4. With the trigger, average prompt fit, margin and reference similarity must hold or improve.
   Two-way response must stay positive on average and cannot decline on average. A previously
   positive response or margin cannot turn nonpositive. The checks also limit individual losses,
   loss of requested head angles and extra resemblance without the trigger. View estimates use
   coarse facial landmarks. The tolerances are heuristics. Scores are comparable within a run.
5. Passing candidates are ranked separately for the three objectives below. Use neutral block
   sliders and the reported global strength on each exported file. **AutoProfiler** sits beside
   the Lab checkpoints for Lab runs and under the default LoRA output directory for standalone files.
   The source file stays intact.

### V3 independent checks, performance and recovery

The **10-scene challenge** loads an editable extended set. For people it covers clothing, color,
expression, angle, framing, environment, light, action, accessories and artistic style. The
object and style sets have their own scenes. For an object or character, supply a short subject
even when the custom prompts do not use the placeholder. The independent tests use that subject.

V3 renders the original validation pairs before the block search. An unusable pair gets one
matched retry. If that also fails, the report identifies the line and seed so you can edit the
prompt before spending time on block trials. These measurements stay out of the search.
The independent scenes are still rendered only after selection.

Before the last round the profiler freezes up to three passing selections. **Balanced** favors
prompt fit, identity, weak-view fidelity, alternative separation and limited unprompted resemblance.
**Identity Max** favors likeness while preserving the prompt checks. **Creative** prioritizes
prompt fit and alternative separation. A single trial can earn several roles. A strength-only
winner uses the original file. Distinct winning block mixes have their own filenames and load
strengths. If nothing passes, keep the original.

The frozen choices face two new prompt pairs in Quick, three in Deep, or four with two seeds
in Ultimate. Each pair uses unseen seeds and tests both directions with and without the trigger.
These independent tests can veto a choice. They cannot promote a rejected trial or tune a
replacement. A report with no passing selection can include the strongest rejected attempt as
a diagnostic comparison. Failure to measure an original group after one retry prevents export.

**Vision double-check** uses the local Krea 2 Qwen3-VL encoder after releasing the denoiser.
For each triggered independent test it chooses between the two descriptions or “cannot tell”
with the answers shown in both orders. It requires the same description in both orders with
at least 0.55 answer-token probability in each. Losing a confirmed detail, increasing the number
of preferred alternatives or failing to confirm any detail blocks promotion. A model load error
leaves the profile resumable. Vision scores on thumbnails are fallible, especially with fine
details and counts. Review the images. Turn the option off before starting to run without it.

The block report shows prompt and reference changes and pixel changes inside the original face
rectangle, just below it and in the outer band. These are local estimates on the search images.
They are sensitive to pose, lighting and composition. They cannot assign a universal function to
a block or prove better skin quality.

On a 5090 without low-memory mode or block swapping, cached text encodings can stay in VRAM
if they fit in 2 GiB with 7 GiB left free. The per-image cache for text fusion and positional
calculations resets for each new render. A single background CPU worker scores images while
the next render runs. Reports include measured time, peak reserved VRAM and the number of
new and resumed frames. All score and image processing is local. First use may require model files.

With **Resume matching work** on, choose the interrupted job and click **Restore setup**. Review
the inputs, then click **Start Auto Profiler**. Changed files or settings start a fresh comparison.
Frame records under `Krea2-Resume` in the profiles directory include generated thumbnails and
scores. Checks include file content for the source LoRA and references, model paths, sizes and
modification times, software and GPU information, scenes and sampling settings. Damaged or
incomplete frames render again. Completed runs start fresh. Keep this directory private. Removing
it while idle clears stored frames and prevents later recovery. The final HTML and JSON remain
in the profiles directory. **Recent comparisons** links to recent reports after an app restart.

The paired tests draw on [Winoground](https://arxiv.org/abs/2204.03162), and the local visual
question check draws on [TIFA](https://arxiv.org/abs/2303.11897). These are custom diagnostics
for this application. They do not produce published benchmark scores.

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
