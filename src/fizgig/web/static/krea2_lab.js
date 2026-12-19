"use strict";

// The fork guide only navigates. It never changes form values, queues work or starts a scan.
const k2Options = [
  ["ATTENTION_ONLY", "Attention only"], ["PROFILE", "Profiling"], ["SCORE", "Identity scoring"], ["PAIR", "RAW + Turbo"],
  ["STOP", "Early stop"], ["CALIBRATE", "Top 3 after training"], ["VALIDATION", "Validation"],
  ["IDENTITY_FIRST", "Likeness first"], ["IDENTITY_PROMPTS", "Pinned prompts"],
  ["SMART", "Protect prompt fit"], ["OVERNIGHT", "Overnight"],
];

const k2Presets = [
  ["Smart Identity 5090", "Choose a person folder, then open Krea 2 Lab → Analyse for Smart Identity. Review the proposed settings before applying."],
  ["Identity 5090", "Start here for portraits. Rank 32 trains all blocks at 1 MP."],
  ["Attention Identity", "Experimental rank 32. Compare with Identity 5090 on the same images and seeds."],
  ["Attention Capacity", "Experimental rank 64. Compare with Attention Identity to isolate the effect of rank."],
  ["Identity Ultra", "Rank 64 gives the LoRA more capacity. Face boost puts extra weight on facial detail."],
  ["Natural Skin", "A lower learning rate and 1.5 MP target suit detailed, lightly retouched photos."],
  ["Identity Flexible", "Try early and middle blocks when you want to vary poses and styling."],
  ["Small Dataset", "Rank 8 limits capacity for a small photo collection."],
  ["Large Dataset", "Ten passes keep the step count down on a large collection."],
  ["Full Body", "A 1.5 MP target and face and hair boost help when faces occupy less of the frame."],
  ["Multi-Identity", "Use two subject folders, each with its own trigger and class. Isolation helps keep them separate."],
  ["5090 Maximum Speed", "Quick trials at 0.25 MP with INT8 and fewer blocks. This is a fixed preset."],
  ["LoKR", "Try a Kronecker adapter with factor 8 and a learning rate of 0.00005."],
];

function k2PresetNote(name) {
  const preset = k2Presets.find(([label]) => name.startsWith("✨ Krea 2 " + label + " ("));
  return preset ? preset[1] : "";
}

function k2Reveal(node) {
  if (!node) return;
  const section = node.closest(".section-card[data-section]");
  if (section?.querySelector(":scope > .card-content.collapsed"))
    section.querySelector(".collapsible-header").click();
  for (let p = node.parentElement; p; p = p.parentElement)
    if (p.tagName === "DETAILS") p.open = true;
  const target = node.closest(".form-row") || node;
  node.focus({preventScroll: true});
  target.scrollIntoView({block: "center", inline: "nearest"});
  target.classList.add("k2-located");
  setTimeout(() => target.classList.remove("k2-located"), 2300);
}

// One-click setup is a draft operation. Stage the complete proposal off the form, including the
// ordinary preset, the folder-specific recipe and the exact training plan, before changing anything.
const k2AutoLabel = "Smart Identity 5090";
const k2AutoLines = text => String(text || "").split(/\r?\n/).filter(s => s.trim() && !s.trim().startsWith("#"));

function k2AutoSchedule(review) {
  // Make the last epoch a scored checkpoint. Limit the number of preview rounds, not the
  // number of saved checkpoints. The step estimate is for batch one without repeats.
  const {total, eligible} = review;
  const limited = eligible < 16 || eligible < total * .55 ||
    ["front", "image left", "image right"].filter(k => !review.angles[k]).length >= 2;
  const passes = limited ? 20 : 45;
  const maxEpochs = Math.max(1, Math.floor(Math.min(1920, eligible * passes) / total));
  const every = Math.max(1, Math.ceil(maxEpochs / 9));
  const epochs = Math.floor(maxEpochs / every) * every;
  return {epochs, every, steps: epochs * total};
}

function k2AutoGuard() {
  if (S.family !== "krea2" || ctxKind() !== "draft" || jobAlive())
    return "Use your new training setup after the active or paused job finishes.";
  const v = S.values;
  if (v.RESUME_TRAINING || v.__continue || v.FAMILY_FT_CONTINUE)
    return "This setup is for a new LoRA. Clear the resume selection first.";
  if (v.FAMILY_MULTICONCEPT || v.FAMILY_MULTI_PERSON || v.FAMILY_REG_ON || v.TRAIN_SUBFOLDERS ||
      v.CONTEXT_LORA_PATH || (v.FAMILY_KIND && v.FAMILY_KIND !== "Standard LoRA"))
    return "Choose a single person in one folder using a standard LoRA without a context LoRA or regularisation.";
  if (!S.imageFolder) return "Choose a training folder on Start first.";
  const word = String(v.CAPTION_TRIGGER_WORD || "").trim().replace(/,+$/, "");
  if (!word || word.toLowerCase() === "trigger_word" || /[\r\n|]/.test(word))
    return "Set the folder’s trigger word in Captions first.";
  return "";
}

async function k2AutoProposal(body) {
  const preset = S.fam.form.presets.find(p => p.name.startsWith("✨ Krea 2 " + k2AutoLabel + " ("));
  if (!preset) throw new Error("Smart Identity 5090 is unavailable. Update Fizgig and reopen Training.");
  const {values} = await api("/api/preset", {...body, name: preset.name});
  // Request the Lab's fixed views for this subject, even when an earlier experiment had its own pins.
  values.KREA2_IDENTITY_PROMPTS = "";
  values.TRAINING_BLOCKS = {};
  const staged = {...body, values};
  const review = await api("/api/krea2/smart", staged);
  if (!review.reasons?.length || !review.eligible || !review.total)
    throw new Error(review.warnings?.at(-1)?.text || "Check the dataset and trigger word.");
  // Older running servers have the original review endpoint until the next app restart.
  let masks = review.mask_ready;
  if (masks === undefined) {
    const scan = await api("/api/krea2/dataset", staged);
    if (scan.total !== review.total) throw new Error("The folder changed during analysis. Run setup again.");
    masks = scan.masked === scan.total && !review.warnings.some(w => /mask weak|mask size|unreadable mask|review masks/i.test(w.text));
  }
  const schedule = k2AutoSchedule(review);
  const pins = review.patch.KREA2_IDENTITY_PROMPTS;
  if (!k2AutoLines(pins).length) throw new Error("No identity views were available. Run the Lab’s dataset check.");

  Object.assign(values, review.patch, {
    // Full Model alone selects the block range. Clear the separate module filter as well.
    TARGET_LAYERS: "Full Model", TRAINING_BLOCKS: {}, KREA2_ATTENTION_ONLY: false,
    KREA2_AUTO_RECAPTION: false, KREA2_OVERNIGHT: false, KREA2_STOP: false,
    KREA2_PAIR: false, KREA2_IDENTITY_FIRST: true, KREA2_IDENTITY_PROMPTS: pins,
    KREA2_SMART: true, KREA2_SCORE: true, KREA2_CALIBRATE: true, KREA2_VALIDATION: "Turbo only",
    MASKED_TRAINING: masks, MASK_PRIOR: "Off", MASK_FLOOR: "0.1 (recommended)", BACKGROUND_KEPT: "Auto",
    FACE_BOOST: !masks && review.distant >= .45 * review.eligible && Number(review.native) >= .65,
    FACE_BOOST_AREA: "Face only", STAGE_MP: "Off", ENABLE_BUCKET: true, BUCKET_NO_UPSCALE: true,
    CAPTION_DROPOUT: "Off", MAX_TRAIN_EPOCHS: String(schedule.epochs), SAVE_EVERY_N_EPOCHS: "1",
    SAVE_LATER: false, SAVE_STATE: true, SAVE_STATE_ON_TRAIN_END: true, KEEP_LAST_N_STATES: "2",
    SAMPLE_ENABLED: true, SAMPLE_AT_FIRST: false, SAMPLE_EVERY_N_EPOCHS: String(schedule.every),
    SAMPLE_LATER: false, SAMPLE_CHECKPOINT: false, FAMILY_PREVIEW_LOOK: false,
    SAMPLE_WIDTH: "768", SAMPLE_HEIGHT: "768", SAMPLE_STEPS: "10", SAMPLE_CFG_SCALE: "1",
    FAMILY_TURBO_ON: true, FAMILY_TURBO_STRENGTH: "1.0", SAMPLE_SEED: "1234",
    LORA_NAME: String(values.LORA_NAME || "").trim() || folderBase(body.image_folder) + "_krea2",
    __preset: ""
  });
  if (review.references?.length === 3)
    values.KREA2_AUTO_REFS = {folder:body.image_folder, names:review.references};
  // The recipe is adaptive. Do not present it as a stock preset. Check the actual command, including
  // model paths, optional Turbo weights and name collisions, just as the regular Check button does.
  let plan = await api("/api/plan", staged);
  if (plan.problems?.some(p => p.startsWith("A run named "))) {
    const query = new URLSearchParams({name:values.LORA_NAME, dir:values.LORA_OUTPUT_DIR || ""});
    values.LORA_NAME = (await api("/api/runs/next_name?" + query)).name;
    plan = await api("/api/plan", staged);
  }
  if (plan.problems?.length) throw new Error(plan.problems.join(" "));
  const cmd = plan.stages?.at(-1)?.cmd;
  if (!cmd?.includes("--krea2_lab") || cmd.includes("--krea2_attention_only") || cmd.includes("--train_blocks"))
    throw new Error("The plan did not select all Krea 2 LoRA layers. Check the model and training mode.");
  const referencesApplied = cmd.includes("--krea2_reference_names");
  return {values, review, schedule, referencesApplied, warnings:plan.warnings || []};
}

function k2AutoStatus() {
  const layers = $("k2AutoLayers");
  if (!layers) return;
  const v = S.values, attention = !!v.KREA2_ATTENTION_ONLY;
  const conflict = attention && String(v.__preset || "").includes(k2AutoLabel);
  layers.textContent = (conflict ? "Preset changed · " : "") + (attention ? "Attention only ON"
    : (v.TARGET_LAYERS || "Full Model") + " · Attention only OFF");
  layers.classList.toggle("caution", attention);
  const last = S.k2Auto;
  const shown = $("k2AutoSummary");
  if (!last || last.folder !== S.imageFolder || v !== last.values) {
    shown.hidden = true;
    return;
  }
  shown.hidden = false;
  const changed = last.snapshot !== JSON.stringify(runBody());
  $("k2AutoUndo").disabled = changed || ctxKind() !== "draft" || jobAlive();
  $("k2AutoChanged").hidden = !changed;
}

function k2AutoCard() {
  const note = el("div", {class:"field-hint", role:"status", "aria-live":"polite"});
  const setup = el("button", {id:"k2AutoSetup", type:"button", class:"btn btn-primary", text:"Set up for best identity"});
  const undo = el("button", {id:"k2AutoUndo", type:"button", class:"btn btn-sm", text:"Undo setup"});
  const result = el("div", {id:"k2AutoSummary", hidden:true});
  const details = el("div");
  result.append(el("div", {class:"k2-auto-head"}, el("strong", {text:"Applied to your draft"}), undo),
    el("div", {id:"k2AutoChanged", class:"caution", hidden:true,
      text:"Settings changed after setup. Run it again to recalculate."}), details);
  const card = el("section", {class:"section-card k2-auto", "aria-label":"Automatic Krea 2 setup"},
    el("div", {class:"k2-auto-head"}, setup, el("strong", {id:"k2AutoLayers"})),
    el("div", {class:"field-hint", text:"One person · Krea 2 · RTX 5090. Analyse photos and apply a full-model LoRA setup. Training starts separately."}),
    note, result);
  const message = (text, error=false) => {
    note.textContent = text;
    note.classList.toggle("caution", error);
  };
  const render = run => {
    const {review:r, schedule:s, values:v, warnings} = run;
    const fixed = k2AutoLines(v.KREA2_IDENTITY_PROMPTS).length;
    const creative = k2AutoLines(v.SAMPLE_PROMPT).length;
    const items = [
      ["Training", v.LORA_NAME + " · " + s.epochs + " epochs · ~" + s.steps + " steps"],
      ["LoRA", "Rank " + v.NETWORK_DIM + " · alpha " + v.NETWORK_ALPHA + " · Muon " + v.LEARNING_RATE + " · fixed LR"],
      ["Photos", r.eligible + "/" + r.total + " suggested · " + v.DATASET_MEGAPIXELS + " MP cap · " +
        (v.MASKED_TRAINING ? "masks on" : v.FACE_BOOST ? "face boost" : "standard weighting")],
      ["Previews", fixed + " scored + " + creative + " creative every " + s.every + (s.every === 1 ? " epoch" : " epochs") + " · 768 px"],
      ["Selection", "Save every epoch · calibrate up to 3 checkpoints for likeness and prompt fit"]
    ];
    const list = el("dl", {}, items.flatMap(([title,value]) => [el("dt",{text:title}),el("dd",{text:value})]));
    const labels = new Map(S.fam.form.sections.flatMap(sec => sec.rows).filter(Boolean).map(row => [row.key,row.label]));
    const changed = Object.keys(v).filter(k => !k.startsWith("__") && JSON.stringify(v[k]) !== JSON.stringify(run.before[k]));
    const show = x => typeof x === "boolean" ? (x ? "On" : "Off") : typeof x === "object" ? JSON.stringify(x) : String(x ?? "") || "—";
    const diff = el("details", {}, el("summary", {text:"Review " + changed.length + " changes"}),
      changed.map(k => el("p",{text:(labels.get(k) || k) + " · " + show(run.before[k]) + " → " + show(v[k])})));
    const issues = [...r.warnings.map(w => w.text), ...warnings.map(w => w.message || w.text || String(w))];
    details.replaceChildren(list, diff);
    if (issues.length) details.append(el("details", {}, el("summary", {text:issues.length + " checks to review"}),
      issues.map(text => el("p",{text}))));
    if (r.references?.length) details.append(el("div", {class:"field-hint",
      text:(run.referencesApplied ? "Lab references for this run" : "Suggested reference photos") + " · " + r.references.join(", ")}));
    if (!run.referencesApplied && v.KREA2_AUTO_REFS)
      details.append(el("div", {class:"caution", text:"Restart Fizgig to use the automatic Lab references. This server still uses the gallery selection."}));
  };
  // Redraw the form controls, including prompt editors and block pickers. Keep the user's current
  // folder, trigger, model paths and creative prompts. Never send a live sample update or a start.
  const apply = async values => {
    S.values = values;
    S.presetBack = "";
    renderSections("samples", $("samplesForm"));
    renderSections("training", $("trainingForm"));
    await Promise.all([renderPresets(), refreshState()]);
    if (S.values === values && ctxKind() === "draft") saveState();
  };
  setup.onclick = async () => {
    const reason = k2AutoGuard();
    if (reason) return message(reason, true);
    const snapshot = JSON.stringify(runBody());
    const body = JSON.parse(snapshot);
    setup.disabled = undo.disabled = true;
    message("Checking faces, angles, masks and captions on CPU…");
    try {
      const proposal = await k2AutoProposal(body);
      if (!card.isConnected) return;
      if (snapshot !== JSON.stringify(runBody()) || k2AutoGuard())
        throw new Error("The draft or run changed during analysis. Your settings were kept. Run setup again.");
      S.k2Auto = {...proposal, before:body.values, folder:body.image_folder};
      await apply(proposal.values);
      if (S.k2Auto?.values === S.values) {
        S.k2Auto.snapshot = JSON.stringify(runBody());
        k2AutoStatus();
      }
    } catch (e) {
      if (card.isConnected) message(e.message, true);
      else if (S.family === "krea2") showProblems([e.message]);
    } finally {
      setup.disabled = false;
      k2AutoStatus();
    }
  };
  undo.onclick = async () => {
    const last = S.k2Auto;
    if (!last || last.snapshot !== JSON.stringify(runBody()) || jobAlive() || ctxKind() !== "draft") return;
    S.k2Auto = null;
    try { await apply(last.before); }
    catch (e) { showProblems([e.message]); }
  };
  if (S.k2Auto?.values === S.values) render(S.k2Auto);
  return card;
}

function k2Guide() {
  const start = $("k2Start");
  if (start) start.onclick = () => {
    showTab("training");
    $("k2About").open = true;
    k2Reveal($("k2About").querySelector("summary"));
  };
  const about = el("details", {id: "k2About", open: !!S.k2GuideOpen});
  about.addEventListener("toggle", () => { if (about.isConnected) S.k2GuideOpen = about.open; });
  const call = (text, onclick) => el("button", {type: "button", class: "btn btn-sm", text, onclick});
  const jump = (key) => k2Reveal($("f_KREA2_" + key));
  const text = (title, message) => el("div", {class: "k2-copy"}, el("strong", {text: title}), el("p", {text: message}));
  const topics = [
    ["Photos", () => [
      text("Start a new identity", "Use Set up for best identity to analyse one person’s folder, apply settings and check the plan. For a proposal you can inspect first, use Analyse for Smart Identity."),
      call("Show automatic setup", () => k2Reveal($("k2AutoSetup"))),
      call("Show Smart Identity", () => k2Reveal($("k2Smart"))),
      text("Check your dataset", "Run the quick check to find missing captions, repeated text, low-resolution images and possible duplicates."),
      text("Balance your selection", "Review one person’s photos at a time. The Lab suggests a mix of angles, expressions and framing. Check the face and quality warnings, then copy your picks with captions and masks to a new folder. Your originals stay untouched."),
      call("Show dataset tools", () => k2Reveal($("k2Inspect")))]],
    ["Presets", () => [
      text("Choose a starting point", "Choose the starting preset before selecting individual Lab options. Test portrait presets with the same seed and prompts."),
      el("div", {class: "k2-recipes"}, k2Presets.map(([name, note]) => text(name, note))),
      call("Show preset picker", () => k2Reveal($("presets")))]],
    ["Scoring", () => [
      text("Find the best epoch", "Identity scoring uses AdaFace for likeness and OpenCLIP for prompt match. The report picks an epoch for each and one for balance. Use a visible face, a fixed seed and matching save and preview intervals."),
      text("Choose a validation schedule", "Turbo first scores every saved preview with your Turbo settings. RAW adds a comparison at 28 steps and CFG 4.5 every third check by default. Choose Turbo only to skip RAW. Full compares both every time and waits for both to decline before early stopping."),
      text("Find a LoRA strength", "After the final save, Turbo first checks up to three saved epochs, then refines the winner. Protect identity and prompt fit includes the weakest views in selection."),
      text("Overnight", "Automatically optimize after training includes scoring, protected selection and calibration. It queues a Deep 768 px profile with independent prompt tests. Keep Fizgig open and follow progress on Profiler."),
      call("Show overnight switch", () => jump("OVERNIGHT")),
      call("Show validation schedule", () => jump("VALIDATION")),
      call("Show results button", () => k2Reveal($("k2Results")))]],
    ["Identity", () => [
      text("Keep the face test fixed", "Pin a portrait, three-quarter view and profile before launch. Only these prompts count toward scores and calibration. Change creative prompts in Samples while training. Continue remembers live changes."),
      text("Read the angles", "Results group faces by their estimated view from eye and nose landmarks. Check the images when a view is missing. A profile prompt can still produce a front view."),
      text("Watch for lost flexibility", "Likeness first ranks by the face score. A drop in prompt match as likeness improves flags an earlier checkpoint for comparison. The warning alone never stops training."),
      call("Show pinned prompts", () => jump("IDENTITY_PROMPTS"))]],
    ["Checkpoint tests", () => [
      text("Compare the photos", "Training loss alone cannot tell whether the face or the outfit is right. Expand a matched view in Refresh results to compare the current preview with the protected pick."),
      text("Check your LoRA", "Run the 30-scene benchmark twice at different strengths. Compare matched faces, lost details and resemblance without the trigger. Open the report to see each example."),
      text("Test changes", "For a completed Lab run, enable V4 and V4.1. The Profiler checks multiple epochs and a compatible 50/50 blend. Only candidates that pass the identity, prompt and independent vision checks can be published."),
      call("Open Profiler", () => showTab("profiler"))]],
    ["Performance", () => [
      text("See where time and memory go", "The profile records time per step and peak VRAM by epoch. On the RTX 5090 it also skips transferring unused caption padding. The new photo presets enable native grouped-query attention."),
      text("Spend less time on previews", "With the RTX 5090 profile, each preview reuses text and position calculations across denoising steps when memory permits. New prompts, images and strengths each start with a fresh cache."),
      text("Compare training settings", "Compare ranks, learning rates and block groups across up to 12 runs. Preview the list before queueing. You choose when to start the queue."),
      call("Show experiment planner", () => k2Reveal($("k2Plan")))]],
  ];
  const nav = el("div", {class: "k2-topics", role: "group", "aria-label": "Guide topics"});
  const panel = el("div", {class: "k2-panel", id: "k2Topic"});
  const select = i => {
    S.k2GuideTopic = i;
    [...nav.children].forEach((b, j) => b.setAttribute("aria-pressed", String(j === i)));
    panel.replaceChildren(...topics[i][1]());
  };
  topics.forEach(([name], i) => nav.append(el("button", {type: "button", "aria-controls": "k2Topic",
    onclick: () => select(i)}, el("span", {"aria-hidden": "true", text: "0" + (i + 1)}), name)));
  select(S.k2GuideTopic || 0);
  about.append(el("summary", {}, el("span", {class: "k2-brand", text: "Kronnartist fork"}),
    el("strong", {text: "What’s new in Krea 2?"}), el("span", {class: "k2-caret", "aria-hidden": "true"})), nav, panel);
  const links = el("div", {class: "k2-shortcuts", id: "k2Links"},
    el("span", {text: "Jump to setting"}), k2Options.map(([key, name]) =>
      el("button", {type: "button", onclick: () => jump(key)}, name, el("b"))));
  return el("section", {class: "section-card k2-guide", "aria-label": "Krea 2 fork guide"}, about, links,
    el("p", {id: "k2Context", hidden: true}));
}

function k2IdentityState(available, scoring) {
  const field = $("f_KREA2_IDENTITY_PROMPTS");
  if (!field || !available) return 0;
  const lines = value => String(value || "").split(/\r?\n/).map(s => s.trim()).filter(s => s && !s.startsWith("#"));
  const fixed = lines(field.value);
  const creative = lines(S.values.SAMPLE_PROMPT);
  const count = fixed.length;
  let note = $("k2PinnedNote");
  if (!note) {
    const add = el("button", {class: "btn btn-sm", type: "button", id: "k2Angles", text: "Add three angle prompts",
      onclick: () => {
        if (field.disabled || field.readOnly || field.value.trim()) return;
        field.value = [
          "{trigger}, close portrait facing the camera, neutral expression, soft daylight, plain background --seed 1234",
          "{trigger}, waist-up photograph of one person, head turned 45 degrees to the left in three-quarter view, both eyes visible, dark jacket, hands on hips, outdoors in open shade --seed 1235",
          "{trigger}, side profile portrait facing left, hair behind the ear, soft window light --seed 1236",
        ].join("\n");
        field.dispatchEvent(new Event("input", {bubbles: true}));
      }});
    note = el("span", {id: "k2PinnedNote", class: "field-hint", "aria-live": "polite"});
    field.insertAdjacentElement("afterend", el("div", {class: "k2-line"}, add, note));
  }
  $("k2Angles").hidden = !!field.value.trim();
  const bad = [...fixed, ...creative].some(s => /^negative( prompt)?\s*:/i.test(s) ||
    (s.match(/\b(blurry|deformed|watermark|bad anatomy|low quality|extra fingers|worst quality)\b/gi) || []).length >= 3);
  note.textContent = (!scoring ? "Enable scoring or calibration to use pinned prompts."
    : count ? count + " scored per check · " + creative.length + " creative in Samples"
    : "Scoring all " + creative.length + " Samples prompts.") +
    (bad ? " Check the positive prompts. A line looks like a negative prompt." : "");
  return count;
}

function k2GuideState(hidden) {
  const links = $("k2Links");
  if (!links) return;
  const note = $("k2Context");
  const overnight = !!S.values.KREA2_OVERNIGHT;
  const smart = overnight || S.values.KREA2_SMART;
  const calibrate = overnight || !!S.values.KREA2_CALIBRATE;
  const available = !hidden.has("KREA2_PROFILE");
  const enabled = calibrate || S.values.KREA2_PAIR;
  const scoring = calibrate || smart || S.values.KREA2_SCORE;
  const pinned = k2IdentityState(available, scoring);
  const schedule = S.values.KREA2_VALIDATION || $("f_KREA2_VALIDATION")?.value || "Full";
  const full = schedule.startsWith("Full");
  const only = schedule === "Turbo only";
  links.hidden = !available;
  note.textContent = !available ? "Lab checks are available for standard Krea 2 LoRA and LoKR runs."
    : overnight ? "Overnight enabled. Training, calibration and Deep 768 px profiling run in sequence. Keep the app open. Follow progress on Profiler."
    : !scoring && S.values.KREA2_STOP ? "Enable identity scoring to use early stop."
    : !enabled ? ""
    : !$("f_KREA2_VALIDATION") ? "Restart Fizgig after training to load the new validation schedules."
    : schedule + ". " + (only ? "RAW comparisons are off. " : "") +
      (calibrate ? "Identity scoring included. After the final save, up to " + (full ? "30 RAW and Turbo" : "11 Turbo") +
        " images per prompt for strength testing." : "A check is a scheduled preview with a saved checkpoint.");
  note.hidden = !note.textContent;
  links.querySelectorAll("button").forEach((button, i) => {
    const key = k2Options[i][0];
    const included = (calibrate && (key === "SCORE" || (key === "PAIR" && !only))) ||
      (smart && key === "SCORE") || (overnight && ["CALIBRATE", "SMART", "PROFILE"].includes(key));
    const on = key === "VALIDATION" ? enabled : key === "IDENTITY_PROMPTS" ? scoring && pinned > 0
      : key === "IDENTITY_FIRST" ? !smart && scoring && S.values.KREA2_IDENTITY_FIRST !== false
      : included || (key === "PAIR" ? !only && enabled : !!S.values["KREA2_" + key]);
    const input = $("f_KREA2_" + key);
    button.hidden = !input;
    button.disabled = !input || hidden.has("KREA2_" + key);
    button.classList.toggle("k2-on", on);
    button.querySelector("b").textContent = key === "VALIDATION" ? schedule.split(" - ")[0]
      : key === "IDENTITY_PROMPTS" ? String(pinned) : included ? "Included" : on ? "On" : "Off";
    input?.closest(".form-row")?.classList.add("k2-feature");
  });
}

// Cosine similarities stay on their original scales. Gaps never join two incompatible checks.
function k2TrainingHealth(run) {
  const h = run.health?.turbo?.latest ? run.health.turbo : run.health?.raw;
  if (!h?.latest) return null;
  const data = h.history.slice(-40), latest = h.latest;
  const fmt = x => Number.isFinite(x) ? x.toFixed(3) : "—";
  const status = el("b", {class: "k2-health-state", text: h.status});
  if (h.declining || h.prompt_loss || latest.repeated) status.classList.add("caution");
  const head = el("div", {class: "k2-health-head"},
    el("strong", {text: "Training health · " + (h.mode === "turbo" ? "Turbo" : "RAW")}), status);
  const grid = el("div", {class: "k2-health-scores"});
  function graph(key, name, color) {
    const numbers = data.filter(Boolean).map(p => p[key]);
    const low = Math.min(...numbers) - .002, high = Math.max(...numbers) + .002;
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 260 66");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", name + " by epoch");
    let prior = null;
    for (const [i, p] of data.entries()) {
      if (!p) { prior = null; continue; }
      const x = 6 + 248 * i / Math.max(1, data.length-1), y = 60 - 54 * (p[key]-low) / (high-low);
      const add = (tag, attrs) => {
        const n = document.createElementNS(svg.namespaceURI, tag);
        for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
        svg.append(n);
        return n;
      };
      if (prior) add("line", {x1:prior.x, y1:prior.y, x2:x, y2:y, stroke:color, "stroke-width":2});
      const best = p.epoch === h.recommended;
      const dot = add("circle", {cx:x, cy:y, r:best ? 5 : 3, fill:color, stroke:best ? "white" : color});
      const title = document.createElementNS(svg.namespaceURI, "title");
      title.textContent = "Epoch " + p.epoch + " · " + fmt(p[key]);
      dot.append(title);
      prior = {x,y};
    }
    grid.append(el("div", {class:"k2-signal"},
      el("div", {class:"k2-health-head"}, el("span", {text:name}), el("strong", {text:fmt(latest[key])})),
      svg, el("small", {text:"Range " + fmt(Math.min(...numbers)) + " – " + fmt(Math.max(...numbers))})));
  }
  graph("face", "Identity", "#58cfba");
  graph("clip", "Prompt fit", "#8db9ff");
  graph("floor", "Weakest identity", "#efbc78");
  const top = el("div", {class:"k2-shortlist"});
  for (const item of run.calibration?.shortlist?.length ? run.calibration.shortlist : h.shortlist) {
    top.append(el("div", {}, el("strong", {text:item.role + " · E" + item.epoch}),
      el("small", {text:"ID " + fmt(item.face) + " · Prompt " + fmt(item.clip)})));
  }
  let reason = h.declining ? "Three comparable checks declined. Review the recommended checkpoint before continuing." :
    h.prompt_loss ? "Prompt fit has fallen across three checks. Check whether stronger likeness is limiting edits." :
    h.plateau ? "The last four scores changed very little. Compare the pictures before extending training." :
    latest.repeated ? "A preview was very similar to a reference or another preview. Review for copying." :
    "The shortlist weighs likeness and prompt fit, including the weakest views. A stronger average can hide a weaker scene.";
  const first = data.find(Boolean);
  const label = "E" + (first?.epoch ?? latest.epoch) + " to E" + latest.epoch +
    " · " + latest.count + " prompt" + (latest.count === 1 ? "" : "s") +
    " per check · Separate scales · White ring marks the protected pick at 1.00";
  const review = el("div", {class:"k2-checkpoints"});
  const d = run.diagnostics, timing = run.timing;
  const note = run.advice?.at(-1);
  if (note) {
    review.append(el("strong", {text:(run.result === "finished" ? "At the final check · " : "Suggested next step · ") + note.action}),
      el("small", {text:note.why + " Advice only. No training settings changed."}));
    if (run.advice.length > 1) {
      review.append(el("small", {text:"Recent guidance · " +
        run.advice.map(e => "E"+e.epoch+" "+e.action).join(" → ")}));
    }
  }
  if (d?.mode === h.mode && d.epoch === latest.epoch) {
    if (d.prompts.length) review.append(el("strong", {text:"View checks · E" + d.epoch}));
    for (const p of d.prompts) {
      review.append(el("details", {}, el("summary", {text:"#"+p.index+" · "+(p.view || "unknown")+
        " · ID "+fmt(p.face)+" · Prompt "+fmt(p.clip)+" · Best ID E"+p.peak+" ("+fmt(p.gap)+" from best)"}),
        el("small", {text:p.prompt || "Prompt unavailable"})));
      const pair = run.matches?.find(m => m.index === p.index);
      if (pair) {
        const pictures = el("div", {class:"k2-matched"});
        for (const [path, title] of [[pair.best, "Pick E"+h.recommended], [pair.latest, "Latest E"+latest.epoch]]) {
          const url = mediaUrl(path);
          pictures.append(el("a", {href:url, target:"_blank", rel:"noopener"},
            el("img", {loading:"lazy", src:url.replace("/api/media?", "/api/thumb?"), alt:title}),
            el("small", {text:title+" · Seed "+pair.seed})));
        }
        review.lastElementChild.append(pictures);
      }
    }
    for (const text of d.warnings) review.append(el("p", {class:"k2-health-state caution", text}));
    review.append(el("small", {text:"Studio comparison candidates at 1.00 · "+
      d.candidates.map(p => "E"+p.epoch+" "+p.role).join(" · ")+". Saved files are verified at dispatch."}));
  }
  if (timing?.seconds) review.append(el("p", {text:timing.seconds+" s per epoch · "+timing.peak+" GiB peak reserved"+
    (run.result === "running" && timing.remaining ? " · ~"+Math.ceil(timing.remaining/60)+" min training left, excluding previews and calibration" : "")}));
  return el("section", {class:"k2-health"}, head, grid, el("small", {text:label}), top, review,
    note ? null : el("p", {text:reason}), run.objective !== "protected" ?
      el("small", {text:"Retrospective comparison only. The original training recommendation is unchanged."}) : null);
}

// Constructed only for Krea 2. Use the same form snapshot, authenticated requests and queue as Training.
function krea2Lab() {
  const card = el("details", {class: "section-card k2-lab"});
  const body = el("div", {class: "card-content"});
  card.append(el("summary", {class: "card-title", text: "Krea 2 Lab · Dataset, experiments and results"}), body);
  const hint = text => el("p", {class: "field-hint", text});
  const line = (...kids) => el("div", {class: "k2-line"}, ...kids);
  const field = (name, input) => el("label", {}, name, input);
  const button = (text, onclick, id) => el("button", {type: "button", class: "btn", text, onclick, id});
  const table = (heads, rows) => el("div", {class: "k2-table"}, el("table", {},
    el("thead", {}, el("tr", {}, heads.map(text => el("th", {text})))),
    el("tbody", {}, rows.map(row => el("tr", {}, row.map(text => el("td", {text})))))));
  const output = el("div", {"aria-live": "polite"});
  let ticket = 0;
  async function request(action, data, draw, quiet = false) {
    const id = ++ticket;
    if (!quiet) output.replaceChildren(hint("Working…"));
    if (action === "review" || action === "smart") output.append(hint("Running face and image analysis locally on CPU. Large folders can take several minutes."));
    try {
      const r = await api("/api/krea2/" + action, data);
      if (id === ticket) {
        const saved = new Map();
        const key = node => node.querySelector(":scope > summary")?.textContent;
        if (quiet) output.querySelectorAll("details").forEach(node => saved.set(key(node), node.open));
        output.replaceChildren();
        draw(r);
        if (quiet) output.querySelectorAll("details").forEach(node => {
          if (saved.has(key(node))) node.open = saved.get(key(node));
        });
        if (action === "reports" && r.runs.some(run => run.result === "running")) {
          output.prepend(hint("Live training results refresh every 12 seconds while this panel is visible."));
          const tick = () => {
            if (id !== ticket || !card.isConnected) return;
            if (!card.open || document.hidden || !card.getClientRects().length) setTimeout(tick, 12000);
            else results(true);
          };
          setTimeout(tick, 12000);
        }
      }
    } catch (e) {
      if (id === ticket) output.replaceChildren(el("p", {role: "alert", text: e.message}));
    }
  }
  function smart() {
    const snapshot = JSON.stringify(runBody());
    request("smart", JSON.parse(snapshot), r => {
      const panel = el("section", {class:"k2-health k2-recipe", id:"k2Recipe"});
      output.append(panel);
      panel.append(el("div", {class:"k2-health-head"}, el("strong", {text:"Dataset health · Smart Identity"}),
        el("span", {class:"k2-health-state", text:r.eligible + " / " + r.total + " suggested"})),
        hint("Median " + r.native + " MP · " + r.distant + " distant faces · " +
          Object.entries(r.angles).map(([k,v]) => k + " " + v).join(" · ")));
      if (r.references.length) panel.append(hint("Suggested references · " + r.references.join(", ")));
      if (r.priority.length) panel.append(hint("Priority photos · " + r.priority.join(", ")));
      if (r.warnings.length) panel.append(el("details", {},
        el("summary", {text:r.warnings.length + " items to review"}),
        ...r.warnings.map(x => el("div", {}, el("p", {text:x.text}), hint(x.examples.join(" · "))))));
      if (!r.reasons.length) {
        panel.append(el("p", {role:"alert", text:r.warnings.at(-1)?.text || "Check the dataset."}));
        return;
      }
      const fmt = v => v == null || v === "" ? "—" : typeof v === "object" ? JSON.stringify(v)
        : typeof v === "boolean" ? v ? "On" : "Off" : String(v);
      const labels = new Map(S.fam.form.sections.flatMap(s=>s.rows).filter(Boolean).map(row=>[row.key,row.label]));
      panel.append(el("strong", {text:"Suggested starting settings"}),
        ...r.reasons.map(hint), el("details", {}, el("summary", {text:"Review " + r.changes.length + " setting changes"}),
          table(["Setting", "Current", "Suggested"], r.changes.map(c=>[labels.get(c.key) || c.key,fmt(c.before),fmt(c.after)]))));
      const status = el("p", {role:"status"});
      let previous, applied;
      const stale = "The folder, form or run has changed. Analyse again.";
      const apply = button("Apply recommendations", async () => {
        apply.disabled = true;
        try {
          const current = await api("/api/run");
          if (!panel.isConnected || JSON.stringify(runBody()) !== (applied || snapshot)
              || current.running || ["starting","running","paused","pausing"].includes(current.state)) {
            status.textContent = stale;
            return;
          }
          const undo = !!applied;
          if (undo) S.values = previous;
          else {
            previous = JSON.parse(JSON.stringify(S.values));
            Object.assign(S.values, r.patch);
          }
          syncInputs(Object.keys(r.patch));
          await refreshState();
          saveStateSoon();
          applied = undo ? null : JSON.stringify(runBody());
          apply.textContent = undo ? "Apply recommendations" : "Undo settings";
          status.textContent = undo ? "Previous settings restored." : "Settings applied. Check Samples and references before starting.";
        } catch(e) { status.textContent = e.message; }
        finally { apply.disabled = false; }
      }, "k2ApplyRecipe");
      if (r.changes.length) panel.append(line(apply), status);
      else panel.append(hint("The suggested settings already match the form."));
      panel.append(hint("Recommendations are estimates. Photos, captions and sampling weights stay unchanged. Applying never starts training."));
    });
  }
  function inspect() {
    request("dataset", runBody(), r => {
      output.append(el("strong", {text: r.total + " images · " + (r.masked || 0) + " masks · " +
        Object.entries(r.ratios).map(([k, v]) => v + " " + k).join(" · ")}));
      if (!r.issues.length) output.append(hint("No issues found in the checks run."));
      for (const issue of r.issues) {
        output.append(el("p", {}, el("strong", {text: issue.count + " · "}), issue.note,
          issue.examples.length ? hint(issue.examples.join(", ")) : null));
      }
    });
  }
  function review() {
    const {family, image_folder} = runBody();
    const ext = S.values.DATASET_CAPTION_EXT || ".txt";
    request("review", {family, image_folder}, r => {
      const eligible = r.rows.filter(row => row.rank).length;
      const count = el("input", {type: "number", min: 1, max: eligible, value: eligible});
      const summary = el("strong");
      const status = el("div", {role: "status"});
      const grid = el("div", {class: "k2-review"});
      const entries = r.rows.map(row => {
        const check = el("input", {type: "checkbox", checked: !!row.rank, onchange: update});
        const card = el("div", {class: "k2-photo"},
          el("a", {href: mediaUrl(row.path), target: "_blank", rel: "noopener"},
            el("img", {loading: "lazy", alt: row.name, src: mediaUrl(row.path).replace("/api/media?", "/api/thumb?")})),
          field(row.name, check), hint(row.tags.join(" · ")),
          hint((row.rank ? "Pick " + row.rank : "Review") +
            (row.identity == null ? "" : " · Face " + row.identity.toFixed(3))),
          row.weight_hint ? hint("Angle weight suggestion ×" + row.weight_hint.toFixed(2)) : null,
          row.group_size > 1 ? hint(row.group_size + " related photos") : null,
          row.flags.length ? el("p", {text: row.flags.join(" · ")}) : null);
        grid.append(card);
        return {row, check};
      });
      const selected = () => entries.filter(e => e.check.checked).map(e => e.row);
      function update() {
        const rows = selected();
        const coverage = ["framings", "angles", "expressions", "poses"].map((label, i) =>
          new Set(rows.map(row => row.tags[i]).filter(tag => tag !== "unknown")).size + " " + label);
        summary.textContent = rows.length + " / " + r.rows.length + " selected · " + coverage.join(" · ");
        save.disabled = !rows.length;
      }
      function choose(test) {
        for (const {row, check} of entries) check.checked = !!test(row);
        update();
      }
      const save = button("Copy selected to new folder", async () => {
        save.disabled = true;
        status.replaceChildren(hint("Copying photos, captions and masks…"));
        try {
          const names = selected().map(row => row.name);
          const result = await api("/api/krea2/subset", {family, image_folder, ext, names});
          status.replaceChildren(hint("Copied " + result.count + " photos and " + result.sidecars +
            " sidecars to " + result.folder), button("Use this folder for training", () => {
              const folder = $("imageFolder");
              folder.value = result.folder;
              folder.dispatchEvent(new Event("change"));
            }));
        } catch (e) {
          status.replaceChildren(hint(e.message));
        } finally {
          update();
        }
      });
      const advice = r.advice;
      if (advice?.suggested.length) {
        output.append(hint("Suggested references · " + advice.suggested.join(", ") +
          ". Angle weights are suggestions only. Review related photos before splitting."));
        if (advice.missing.length) output.append(hint("Missing among eligible faces · " + advice.missing.join(", ")));
        if (advice.held.length) output.append(button("Exclude suggested references and related photos (" + advice.held.length + ")", () => {
          for (const {row, check} of entries) if (advice.held.includes(row.name)) check.checked = false;
          update();
          status.replaceChildren(hint("Review the selection before copying. Recheck after using Balance or Select all. Use the originals for a separate test."));
        }));
      }
      output.append(hint(image_folder + " · Face references from Samples or the most common face · " +
          (r.references.join(", ") || "None found")),
        hint("Treat every label as a suggestion. Click a photo to inspect it. Balanced picks favor variety and skip " +
          "likely repeats, unclear faces, groups and possible identity mismatches. You can include any readable photo."),
        line(field("Target size", count), button("Balance selection", () =>
          choose(row => row.rank && row.rank <= Math.floor(Number(count.value)))), button("Select all", () => choose(() => true)),
          button("Clear", () => choose(() => false))), line(summary), grid, line(save), status);
      for (const error of r.errors) output.append(hint(error.name + " · " + error.error));
      update();
    });
  }
  function results(quiet = false) {
    request("reports", {}, r => {
      if (!r.runs.length) {
        output.append(hint("No reports yet. Start a standard run with a Krea 2 Lab option enabled, then refresh here."));
        return;
      }
      const fmt = n => Number.isFinite(n) ? n.toFixed(3) : "—";
      const pick = n => n ? "E" + n : "—";
      output.append(hint("Higher is better. Face and CLIP are cosine similarities. Balance = 0.5 × face + CLIP. " +
        "Compare only matching prompts, references, seeds and sampling recipes."));
      // Compare like with like. A live prompt change or another dataset creates a separate group.
      const groups = new Map();
      for (const d of r.runs) {
        const best = d.checks.find(c => c.epoch === d.best);
        if (!best?.signature || d.result !== "finished") continue;
        const key = best.signature + "/" + (d.objective || "balance");
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push({name: d.name, identity: d.objective === "identity", ...best});
      }
      for (const group of groups.values()) {
        if (group.length < 2) continue;
        const metric = group[0].identity ? "face" : "balance";
        const lead = group.sort((a, b) => b[metric] - a[metric] || b.clip - a.clip)[0];
        output.append(hint("Highest " + metric + " score across " + group.length + " matching completed runs · " +
          lead.name + " · " + pick(lead.epoch) + " · " + fmt(lead[metric])));
      }
      output.append(table(["Run", "Rank", "LR", "Blocks", "Best RAW", "Best Turbo", "Best preview", "Balance", "Latest ms/step", "Peak GiB"],
        r.runs.map(d => {
          const best = d.checks.find(c => c.epoch === d.best);
          return [d.name, d.settings.rank, d.settings.lr, d.settings.blocks.length || "All",
            pick(d.modes?.raw?.best), pick(d.modes?.turbo?.best), pick(d.best),
            fmt(best?.balance), d.profile.at(-1)?.ms ?? "—",
            d.profile.length ? Math.max(...d.profile.map(p => p.reserved)) : "—"];
        })));
      for (const d of r.runs) {
        const details = el("details", {}, el("summary", {text: d.name + " · " + d.result +
          (d.declining ? " · Possible overtraining" : "")}));
        const cfg = d.settings;
        const health = k2TrainingHealth(d);
        if (health) details.append(health);
        if (d === r.runs[0]) details.open = true;
        details.append(hint([cfg.gpu, cfg.precision, cfg.native_gqa ? "Native GQA" : "", cfg.optimizer, cfg.swap + " swapped", "Seed " + cfg.seed,
          cfg.compact ? "Compact transfers" : "", cfg.blocks.join(", ")].filter(Boolean).join(" · ")));
        const latest = d.checks.at(-1);
        const segmented = latest?.per_prompt?.filter(p => p.sections > 1).length;
        if (segmented) details.append(hint(segmented + " long prompt(s) scored in sections to include late details."));
        if (latest?.repeat_warning) details.append(hint(latest.repeat_warning + ". Review the images for possible copying."));
        if (d.stopped) details.append(hint("Early stop at epoch " + d.stopped + "."));
        const identity = d.objective === "identity";
        if (d.objective && d.checks.length) details.append(hint((d.objective === "protected" ? "Protected selection" : identity ? "Likeness first" : "Balance first") +
          (cfg.pinned ? " · " + cfg.pinned + " pinned identity prompts" : " · All Samples prompts scored")));
        const turboFirst = Number.isInteger(d.raw_every);
        if (turboFirst) {
          const last = d.checks.at(-1);
          const every = d.raw_every;
          const remaining = every && last?.check ? every - last.check % every : null;
          const cadence = !every ? "Turbo only" : every === 1 ? "Turbo first · RAW every check"
            : "Turbo first · RAW every " + every + " checks" +
              (remaining ? " · Next RAW in " + remaining + (remaining === 1 ? " check" : " checks") : "");
          details.append(hint(cadence + ". Turbo scores determine early stopping and the strength shortlist."));
        }
        const sweep = d.calibration;
        if (sweep) {
          const interrupted = ["stopped", "failed", "paused"].includes(d.result) &&
            ["pending", "running"].includes(sweep.status);
          const status = interrupted ? "incomplete" : sweep.status === "pending" ? "scheduled after the final save" :
            sweep.status === "running" ? (sweep.refine ? "refining " : "testing ") +
              pick(sweep.current ?? sweep.epochs[0]) + (sweep.mode ? " · " + sweep.mode : "") :
            sweep.status;
          details.append(el("strong", {text: "Post-training calibration · " + status}));
          if (sweep.reason) details.append(hint(sweep.reason));
          if (sweep.shortlist?.length) details.append(hint("Protected shortlist at 1.00 · " +
            sweep.epochs.map(pick).join(" · ") + " · " + (sweep.completed || []).length + " of " +
            sweep.epochs.length + " checked. Scores include prompt fit and the weakest identity view."));
          else if (sweep.epochs.length) details.append(hint((turboFirst ? "Highest Turbo face similarity" :
            "Highest average face similarity") + " at 1.00 · " +
            sweep.epochs.map(pick).join(" · ") + " · " + (sweep.completed || []).length + " of " +
            sweep.epochs.length + " checked. Each mode favors likeness, with prompt match breaking ties."));
        }
        const modes = Object.entries(d.modes || {});
        const title = mode => mode === "raw" ? "RAW" : "Turbo";
        if (modes.length) {
          if (d.divergent) details.append(el("strong", {text: "RAW and Turbo favor different checkpoints."}));
          details.append(table(["Mode at 1.00", d.objective === "protected" ? "Protected pick" : "Best balance", "Best face", "Best prompt", "Trend"],
            modes.map(([mode, m]) => [title(mode), pick(d.objective === "protected" ? m.best : m.balanced || m.best), pick(m.likeness), pick(m.adherence),
              m.declining ? "Declining" : m.tradeoff ? "Check flexibility" : "—"])));
          for (const [mode, m] of modes) {
            const w = m.tradeoff;
            if (w) details.append(el("strong", {text: title(mode) + " · Check flexibility"}),
              hint("For three checks likeness rose while prompt match fell. Compare " + pick(w.baseline) + " with " +
                pick(w.current) + " for pose and clothing. Face +" + fmt(w.face_gain) + " · CLIP −" + fmt(w.clip_drop) +
                ". This warning alone does not stop training."));
            const chosen = d.checks.find(c => c.epoch === m.best);
            const points = chosen?.modes?.[mode]?.per_prompt;
            if (points?.some(p => p.view)) {
              details.append(el("strong", {text: title(mode) + " pick at 1.00 · " + pick(m.best)}),
                table(["Estimated view", "Face", "CLIP", "Seed", "Identity prompt"],
                  points.map((p, i) => [p.view || "unknown", fmt(p.face), fmt(p.clip),
                    chosen.recipe.seeds[i], chosen.recipe.prompts[i]])));
            }
          }
          const angles = d.checks.flatMap(c => Object.entries(c.modes || {}).filter(([, m]) => m.views)
            .map(([mode, m]) => [pick(c.epoch), title(mode), ...["front", "three-quarter", "profile"].map(
              view => fmt(m.views[view]?.face))]));
          if (angles.length) details.append(el("details", {}, el("summary", {text: "Likeness by estimated view"}),
            hint("Mean face score by observed eye and nose position. A dash means no face in that view. " +
              "The estimate can be wrong, especially in profile. Compare matching prompts and seeds."),
            table(["Epoch", "Mode", "Front", "Three-quarter", "Profile"], angles)));
          for (const [mode, p] of Object.entries(d.calibrated || {})) {
            details.append(el("strong", {text: title(mode) + " · " + d.name + "-" +
              String(p.epoch).padStart(6, "0") + ".safetensors · LoRA strength " + p.strength.toFixed(2)}),
              hint("Face " + fmt(p.face) + " · CLIP " + fmt(p.clip) + " · Balance " + fmt(p.balance)));
          }
          const rows = d.checks.flatMap(c => Object.entries(c.modes || {}).map(([mode, m]) =>
            [pick(c.epoch), title(mode), fmt(m.face), fmt(m.clip), fmt(m.balance), c.recipe.seeds.join(", ")]));
          details.append(table(["Epoch", "Mode", "Face", "CLIP", "Balance", "Seeds"], rows));
          for (const c of d.checks) {
            if (!c.grid || (sweep && !sweep.epochs.includes(c.epoch))) continue;
            const strengths = sweep?.strengths && [...sweep.strengths,
              ...(sweep.refine?.epoch === c.epoch ? sweep.refine.strengths : [])];
            const scores = Object.entries(c.grid).filter(([mode]) => !turboFirst || mode === "turbo")
              .flatMap(([mode, grid]) => grid.filter(p => !strengths || strengths.includes(p.strength)).map(p =>
              [title(mode), p.strength.toFixed(2), fmt(p.face), fmt(p.clip), fmt(p.balance), p.error || p.guard || ""]));
            details.append(el("details", {}, el("summary", {text: pick(c.epoch) + " · Strength scores"}),
              table(["Mode", "Strength", "Face", "CLIP", "Balance", "Notes"], scores)));
          }
        }
        if (d.best && modes.length < 2) {
          details.append(el("strong", {text: (d.objective === "protected" ? "Protected pick at 1.00" : identity ? "Best likeness at 1.00" : turboFirst ? "Best balance at 1.00" : "Recommended") + " · " + d.name + "-" +
            String(d.best).padStart(6, "0") + ".safetensors"}),
            hint("Likeness " + pick(d.likeness) + " · Prompt match " + pick(d.adherence) +
              " · References " + (d.references || []).join(", ")));
          const best = d.checks.find(c => c.epoch === d.best);
          if (best?.per_prompt && !best.views) best.per_prompt.forEach((p, i) => {
            details.append(hint("Face " + fmt(p.face) + " · CLIP " + fmt(p.clip) + " · " + best.recipe.prompts[i]));
          });
        }
        if (d.profile.length) details.append(table(["Epoch", "Steps", "Seconds", "ms/step", "Allocated GiB", "Reserved GiB"],
          d.profile.map(p => [p.epoch, p.steps, p.seconds, p.ms, p.allocated, p.reserved])));
        if (d.checks.length && !modes.length) details.append(table(["Epoch", "Face", "CLIP", "Balance", "Steps", "CFG", "Turbo", "Seeds"],
          d.checks.map(c => [c.epoch, fmt(c.face), fmt(c.clip), fmt(c.balance), c.recipe.steps,
            c.recipe.cfg, c.recipe.turbo, c.recipe.seeds.join(", ")])));
        for (const c of d.checks) {
          for (const message of [c.score_error, c.raw_error, c.pair_error, ...Object.values(c.grid_errors || {})]) if (message) details.append(hint(pick(c.epoch) + " · " + message));
          if (c.pair) details.append(el("details", {}, el("summary", {text: pick(c.epoch) + " · RAW and Turbo"}),
            el("a", {href: mediaUrl(c.pair), target: "_blank", rel: "noopener"},
              el("img", {loading: "lazy", src: mediaUrl(c.pair), alt: "RAW on the left and Turbo on the right"}))));
        }
        output.append(details);
      }
    }, quiet === true);
  }
  const ranks = el("input", {value: "16,32", type: "text"});
  const rates = el("input", {value: "5e-5,1e-4", type: "text"});
  const epochs = el("input", {value: "8", type: "number", min: 1, max: 500});
  const areaRow = S.fam.form.sections.flatMap(s => s.rows).find(r => r?.key === "TARGET_LAYERS");
  const areas = (areaRow?.choices || []).filter(a => a !== "Custom").map((name, i) =>
    [name, el("input", {type: "checkbox", checked: i === 0})]);
  const compareAttention = el("input", {type:"checkbox"}), compareDop = el("input", {type:"checkbox"});
  function plan() {
    const snapshot = JSON.parse(JSON.stringify({...runBody(), grid: {ranks: ranks.value, rates: rates.value,
      epochs: epochs.value, compare_dop: compareDop.checked, compare_attention: compareAttention.checked, areas: areas.filter(([, box]) => box.checked).map(([a]) => a)}}));
    request("plan", snapshot, r => {
      output.append(table(["Run", "Rank", "LR", "Area", "Epochs"],
        r.jobs.map(j => [j.name, j.rank, j.lr, j.area, j.epochs])),
        hint("These jobs use the settings captured when you clicked Preview. Preview again after any changes."),
        button("Queue these " + r.jobs.length + " runs on hold", () => request("queue", snapshot, data => {
          output.append(hint(data.jobs.length + " runs queued. Review the queue and press Start queue when ready."));
          pollRun();
        })));
    });
  }
  body.append(hint("For a person, use Set up for best identity above or review the Smart Identity recommendations here. " +
    "Use a fixed seed and a sample showing the face in a new pose or setting."),
    line(button("Analyse for Smart Identity", smart, "k2Smart"), button("Check dataset", inspect, "k2Inspect"), button("Review and balance photos", review), button("Refresh results", results, "k2Results"),
      button("Open Auto Profiler", () => showTab("profiler"), "k2AutoProfile")),
    hint("Review one subject per folder. Photos stay local. First use may download face models and OpenCLIP (~605 MB). " +
      "Copying creates an independent subset under training_data and leaves your source files alone."),
    hint("Calibrate top 3 after training includes identity scoring. Use the validation schedule to choose how often " +
      "RAW runs. Turbo first refines the best Turbo match. Full tests both modes on all three checkpoints."),
    el("details", {}, el("summary", {id: "k2Plan", text: "Plan a LoRA experiment"}),
      hint("One run per combination, up to 12. Alpha matches rank. Rates are constant, without per-image adjustments or recaptioning. Each run profiles performance, " +
        "saves every epoch and previews every epoch if Samples are on. Other settings come from the current form."),
      line(field("Ranks", ranks), field("Learning rates", rates), field("Epochs per run", epochs)),
      line(field("Compare all modules with attention only at each rank", compareAttention),
        field("Compare output preservation (DOP) on and off", compareDop)),
      hint("These comparisons disable early stop and overnight profiling. DOP needs a single subject, trigger and class in Subjects."),
      line(areas.map(([name, box]) => field(name, box))), button("Preview experiment", plan)), output);
  return card;
}
