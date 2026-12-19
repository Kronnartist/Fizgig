"use strict";

// Constructed only for Krea 2. Use the same form snapshot, authenticated requests and queue as Training.
function krea2Lab() {
  const card = el("details", {class: "section-card k2-lab"});
  const body = el("div", {class: "card-content"});
  card.append(el("summary", {class: "card-title", text: "Krea 2 Lab · Dataset, experiments and results"}), body);
  const hint = text => el("p", {class: "field-hint", text});
  const line = (...kids) => el("div", {class: "k2-line"}, ...kids);
  const field = (name, input) => el("label", {}, name, input);
  const button = (text, onclick) => el("button", {type: "button", class: "btn", text, onclick});
  const table = (heads, rows) => el("div", {class: "k2-table"}, el("table", {},
    el("thead", {}, el("tr", {}, heads.map(text => el("th", {text})))),
    el("tbody", {}, rows.map(row => el("tr", {}, row.map(text => el("td", {text})))))));
  const output = el("div", {"aria-live": "polite"});
  let ticket = 0;
  async function request(action, data, draw) {
    const id = ++ticket;
    output.replaceChildren(hint("Working…"));
    if (action === "review") output.append(hint("Running face and image analysis locally on CPU. Large folders can take several minutes."));
    try {
      const r = await api("/api/krea2/" + action, data);
      if (id === ticket) {
        output.replaceChildren();
        draw(r);
      }
    } catch (e) {
      if (id === ticket) output.replaceChildren(el("p", {role: "alert", text: e.message}));
    }
  }
  function inspect() {
    request("dataset", runBody(), r => {
      output.append(el("strong", {text: r.total + " images · " +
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
  function results() {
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
        if (!groups.has(best.signature)) groups.set(best.signature, []);
        groups.get(best.signature).push({name: d.name, ...best});
      }
      for (const group of groups.values()) {
        if (group.length < 2) continue;
        const lead = group.sort((a, b) => b.balance - a.balance)[0];
        output.append(hint("Highest balance across " + group.length + " matching completed runs · " + lead.name +
          " · " + pick(lead.epoch) + " · " + fmt(lead.balance)));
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
        details.append(hint([cfg.gpu, cfg.precision, cfg.native_gqa ? "Native GQA" : "", cfg.optimizer, cfg.swap + " swapped", "Seed " + cfg.seed,
          cfg.compact ? "Compact transfers" : "", cfg.blocks.join(", ")].filter(Boolean).join(" · ")));
        if (d.stopped) details.append(hint("Early stop at epoch " + d.stopped + "."));
        const modes = Object.entries(d.modes || {});
        const title = mode => mode === "raw" ? "RAW" : "Turbo";
        if (modes.length) {
          if (d.divergent) details.append(el("strong", {text: "RAW and Turbo favor different checkpoints."}));
          details.append(table(["Mode at 1.00", "Best balance", "Best face", "Best prompt", "Trend"],
            modes.map(([mode, m]) => [title(mode), pick(m.best), pick(m.likeness), pick(m.adherence),
              m.declining ? "Possible overtraining" : "—"])));
          for (const [mode, p] of Object.entries(d.calibrated || {})) {
            details.append(el("strong", {text: title(mode) + " · " + d.name + "-" +
              String(p.epoch).padStart(6, "0") + ".safetensors · LoRA strength " + p.strength.toFixed(2)}),
              hint("Face " + fmt(p.face) + " · CLIP " + fmt(p.clip) + " · Balance " + fmt(p.balance)));
          }
          const rows = d.checks.flatMap(c => Object.entries(c.modes || {}).map(([mode, m]) =>
            [pick(c.epoch), title(mode), fmt(m.face), fmt(m.clip), fmt(m.balance), c.recipe.seeds.join(", ")]));
          details.append(table(["Epoch", "Mode", "Face", "CLIP", "Balance", "Seeds"], rows));
          for (const c of d.checks) {
            if (!c.grid) continue;
            const scores = Object.entries(c.grid).flatMap(([mode, grid]) => grid.map(p =>
              [title(mode), p.strength.toFixed(2), fmt(p.face), fmt(p.clip), fmt(p.balance), p.error || ""]));
            details.append(el("details", {}, el("summary", {text: pick(c.epoch) + " · Strength scores"}),
              table(["Mode", "Strength", "Face", "CLIP", "Balance", "Notes"], scores)));
          }
        }
        if (d.best && modes.length < 2) {
          details.append(el("strong", {text: "Recommended · " + d.name + "-" +
            String(d.best).padStart(6, "0") + ".safetensors"}),
            hint("Likeness " + pick(d.likeness) + " · Prompt match " + pick(d.adherence) +
              " · References " + (d.references || []).join(", ")));
          const best = d.checks.find(c => c.epoch === d.best);
          if (best?.per_prompt) best.per_prompt.forEach((p, i) => {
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
    });
  }
  const ranks = el("input", {value: "16,32", type: "text"});
  const rates = el("input", {value: "5e-5,1e-4", type: "text"});
  const epochs = el("input", {value: "8", type: "number", min: 1, max: 500});
  const areaRow = S.fam.form.sections.flatMap(s => s.rows).find(r => r?.key === "TARGET_LAYERS");
  const areas = (areaRow?.choices || []).filter(a => a !== "Custom").map((name, i) =>
    [name, el("input", {type: "checkbox", checked: i === 0})]);
  function plan() {
    const snapshot = JSON.parse(JSON.stringify({...runBody(), grid: {ranks: ranks.value, rates: rates.value,
      epochs: epochs.value, areas: areas.filter(([, box]) => box.checked).map(([a]) => a)}}));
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
  body.append(hint("For a person, try the Identity 5090 preset. Enable scoring or RAW comparison in the training settings below. " +
    "Use a fixed seed and a sample showing the face in a new pose or setting."),
    line(button("Check dataset", inspect), button("Review and balance photos", review), button("Refresh results", results)),
    hint("Review one subject per folder. Photos stay local. First use may download face models and OpenCLIP (~605 MB). " +
      "Copying creates an independent subset under training_data and leaves your source files alone."),
    hint("Enable scoring and RAW comparison together for separate epoch picks. Find the best LoRA strength includes " +
      "both and adds ten renders per prompt whenever either mode sets a new best."),
    el("details", {}, el("summary", {text: "Plan a LoRA experiment"}),
      hint("One run per combination, up to 12. Alpha matches rank. Rates are constant, without per-image adjustments or recaptioning. Each run profiles performance, " +
        "saves every epoch and previews every epoch if Samples are on. Other settings come from the current form."),
      line(field("Ranks", ranks), field("Learning rates", rates), field("Epochs per run", epochs)),
      line(areas.map(([name, box]) => field(name, box))), button("Preview experiment", plan)), output);
  return card;
}
