// Run with node --test checks/test_krea2_auto_setup.cjs. No running server, GPU or photo files.
const {test} = require("node:test");
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {runInNewContext} = require("node:vm");
const source = readFileSync(join(__dirname, "../src/fizgig/web/static/krea2_lab.js"), "utf8");

function setup() {
  const name = "✨ Krea 2 Smart Identity 5090 (analyse in Lab)";
  const S = {family:"krea2", imageFolder:"portraits", fam:{form:{presets:[{name}]}},
    values:{CAPTION_TRIGGER_WORD:"alice", KREA2_ATTENTION_ONLY:true, KREA2_OVERNIGHT:true,
      SAMPLE_PROMPT:"alice, at the theatre", LORA_NAME:"Saved", NETWORK_DIM:"64", __preset:name}};
  const review = {eligible:41, total:41, native:.6, distant:0, mask_ready:true,
    references:["front.png","left.png","right.png"], angles:{front:31,"image left":4,"image right":6},
    reasons:["valid"], warnings:[], patch:{NETWORK_DIM:"32", KREA2_IDENTITY_PROMPTS:"one\ntwo\nthree"}};
  const calls = [];
  const api = async (path, body) => {
    calls.push(path);
    if (path === "/api/preset") return {values:{...body.values, OPTIMIZER_TYPE:"muon"}};
    if (path === "/api/krea2/smart") return review;
    if (path.startsWith("/api/runs/next_name?")) return {name:"Saved_2"};
    if (path === "/api/plan") {
      if (body.values.LORA_NAME === "Saved") return {problems:["A run named Saved already exists."]};
      return {problems:[],stages:[{cmd:["--krea2_lab","smart","--krea2_reference_names"]}]};
    }
    throw Error(path);
  };
  const context = {S, api, URLSearchParams, ctxKind:()=>"draft", jobAlive:()=>false};
  runInNewContext(source, context);
  return {S, body:{family:S.family, image_folder:S.imageFolder, values:S.values}, calls, review, context};
}

test("preflight fixes stale layer filters and preserves the original draft", async () => {
  const {context,body,calls} = setup();
  const before = JSON.stringify(body);
  const {values, schedule, referencesApplied} = await context.k2AutoProposal(body);
  assert.equal(values.LORA_NAME,"Saved_2");
  assert.equal(values.TARGET_LAYERS,"Full Model");
  assert.equal(values.KREA2_ATTENTION_ONLY,false);
  assert.equal(values.KREA2_OVERNIGHT,false);
  assert.equal(values.MASKED_TRAINING,true);
  assert.equal(values.FACE_BOOST,false);
  assert.equal(values.NETWORK_DIM,"32");
  assert.equal(values.SAMPLE_PROMPT,body.values.SAMPLE_PROMPT);
  assert.equal(values.KREA2_AUTO_REFS.folder,body.image_folder);
  assert.equal(referencesApplied,true);
  assert.equal(values.SAMPLE_EVERY_N_EPOCHS,"5");
  assert.equal(schedule.steps,1845);
  assert.equal(JSON.stringify(body),before);
  assert.equal(calls.length,5);
});

test("the last saved epoch is scored, with at most nine regular preview rounds", () => {
  const {context,review} = setup();
  for (const total of [3,9,16,25,41,64,115,600,2000]) {
    const {epochs,every,steps} = context.k2AutoSchedule({...review,total,eligible:total});
    assert.ok(every>=1 && epochs>=every && epochs%every===0 && epochs/every<=9);
    assert.ok(steps<=Math.max(1920,total));
  }
});

test("block a resume, a live job, a missing trigger, and non-draft contexts", () => {
  const {context,S} = setup();
  assert.equal(context.k2AutoGuard(),"");
  for (const key of ["RESUME_TRAINING","__continue","TRAIN_SUBFOLDERS","FAMILY_MULTICONCEPT","FAMILY_REG_ON"]) {
    S.values[key]=true;
    assert.ok(context.k2AutoGuard());
    delete S.values[key];
  }
  S.values.CAPTION_TRIGGER_WORD="";
  assert.ok(context.k2AutoGuard());
  S.values.CAPTION_TRIGGER_WORD="alice";
  context.jobAlive=()=>true;
  assert.ok(context.k2AutoGuard());
  context.jobAlive=()=>false;
  context.ctxKind=()=>"run";
  assert.ok(context.k2AutoGuard());
});

test("reject incomplete analysis, model errors and a restricted launch command", async () => {
  const {context,body,review} = setup();
  const before=JSON.stringify(body);
  review.reasons=[];
  await assert.rejects(context.k2AutoProposal(body),/dataset/);
  review.reasons=["valid"];
  const original=context.api;
  context.api=(path,data)=>path==="/api/plan"?{problems:["Missing model"]}:original(path,data);
  await assert.rejects(context.k2AutoProposal(body),/Missing model/);
  context.api=(path,data)=>path==="/api/plan"?{stages:[{cmd:["--krea2_lab","--krea2_attention_only"]}]}:original(path,data);
  await assert.rejects(context.k2AutoProposal(body),/all Krea 2/);
  assert.equal(JSON.stringify(body),before);
});
