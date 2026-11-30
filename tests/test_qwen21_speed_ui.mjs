// Frontend callback contract, no browser/server/model required.
import fs from "node:fs";
import vm from "node:vm";
import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
const source = fs.readFileSync(process.env.SDMLX_SPEED_UI_SOURCE ||
  new URL("../web/js/sdmlx_ksampler.js", import.meta.url), "utf8");
let extension;
vm.runInNewContext(source.replace(/^import .*\n/, ""), {
  app: { registerExtension: value => extension = value }, setTimeout: fn => fn(),
});
class Sampler {
  constructor() {
    this.comfyClass = "SDMLX_KSampler";
    this.inputs = [];
    this.properties = {};
    this.widgets = Object.entries({steps:25,cfg:1,sampler_name:"euler",scheduler:"simple",
      denoise:1,patch_strength:1,speed_patch:"None",spectrum_acceleration:"off"})
      .map(([name,value]) => ({name,value,options:{},inputEl:{disabled:false,readOnly:false}}));
  }
}
await extension.beforeRegisterNodeDef(Sampler,{name:"SDMLX_KSampler"});
class Detailer extends Sampler {
  constructor() { super(); this.comfyClass = "SDMLX_InpaintDetailer"; }
}
await extension.beforeRegisterNodeDef(Detailer,{name:"SDMLX_InpaintDetailer"});
const node = new Sampler(); node.onNodeCreated();
const w = (n, name) => n.widgets.find(widget => widget.name === name);
const choose = (n, value) => {w(n,"speed_patch").value=value; w(n,"speed_patch").callback(value);};
const lightning4 = "Qwen Image 2.1 / LightX2V Lightning / 4-step";
const lightningPreset = {steps:4,cfg:1,sampler_name:"dpmpp_2m",scheduler:"beta",denoise:1,patch_strength:1};
for (const Node of [Sampler, Detailer]) {
  const candidate = new Node(); candidate.onNodeCreated();
  const before = {steps:23,cfg:4,sampler_name:"dpmpp_2m",scheduler:"beta",denoise:.6,patch_strength:.7};
  for (const [name,value] of Object.entries(before)) w(candidate,name).value=value;
  choose(candidate,lightning4);
  for (const [name,value] of Object.entries(lightningPreset)) assert.equal(w(candidate,name).value,value);
  assert.equal(w(candidate,"steps").disabled,true);
  assert.equal(w(candidate,"steps").options.disabled,true);
  assert.equal(w(candidate,"steps").inputEl.readOnly,true);
  const reload = new Node();
  reload.properties=JSON.parse(JSON.stringify(candidate.properties));
  reload.widgets.forEach((widget,i)=>widget.value=candidate.widgets[i].value);
  reload.onConfigure();
  assert.equal(w(reload,"steps").value,4);
  assert.equal(w(reload,"steps").disabled,true);
  reload.inputs.push({name:"speed_patch_input",link:44}); reload.onConnectionsChange();
  assert.equal(w(reload,"steps").disabled,false);
  reload.inputs[0].link=null; reload.onConnectionsChange();
  assert.equal(w(reload,"steps").disabled,true);
  choose(reload,"None");
  for (const [name,value] of Object.entries(before)) assert.equal(w(reload,name).value,value);
  assert.equal(w(reload,"steps").disabled,false);
  assert.equal(w(reload,"steps").options.disabled,false);
  assert.equal(w(reload,"steps").inputEl.readOnly,false);
  const invalid = new Node();
  w(invalid,"speed_patch").value=lightning4; w(invalid,"steps").value=23;
  invalid.onConfigure();
  assert.equal(w(invalid,"steps").value,23); // backend, not graph loading, validates fixed steps
  assert.equal(w(invalid,"steps").disabled,true);
}
console.log("LightX2V Lightning UI: both direct nodes, fixed4 controls, reload, external override and full restore passed.");
w(node,"scheduler").value="beta";
choose(node,"Qwen Image 2.1 / Viggle v0.3 / 6-step");
assert.equal(w(node,"scheduler").value,"beta");
assert.equal(w(node,"steps").value,6);
assert.equal(w(node,"steps").disabled,true);
assert.equal(w(node,"steps").options.disabled,true);
assert.equal(w(node,"steps").inputEl.readOnly,true);
choose(node,"Qwen Image 2.1 / Pruna v0.1 / 8-step");
assert.equal(w(node,"steps").value,8);
assert.equal(w(node,"steps").disabled,true);
choose(node,"Qwen Image 2.1 / Viggle v0.3 / 9-step (7 Turbo + 2 base)");
assert.equal(w(node,"steps").value,9);
assert.equal(w(node,"cfg").value,1);
const restored = new Sampler();
restored.properties = JSON.parse(JSON.stringify(node.properties));
restored.widgets.forEach((widget, i) => widget.value = node.widgets[i].value);
restored.onConfigure();
assert.equal(w(restored,"steps").value,9); // configuration never overrides saved values
assert.equal(w(restored,"steps").disabled,true);
choose(restored,"Qwen Image 2.1 / Viggle v0.3 / standard");
assert.equal(w(restored,"steps").value,25);
assert.equal(w(restored,"steps").disabled,false);
assert.equal(w(restored,"steps").options.disabled,false);
assert.equal(w(restored,"steps").inputEl.readOnly,false);
w(restored,"steps").value=10;
choose(restored,"Qwen Image 2.1 / Viggle v0.3 / 6-step");
assert.equal(w(restored,"steps").value,6);
choose(restored,"Qwen Image 2.1 / Viggle v0.3 / standard");
assert.equal(w(restored,"steps").value,10);
choose(restored,"None");
assert.equal(w(restored,"steps").value,10);
assert.equal(restored.properties.sdmlx_qwen21_before_speed_patch,undefined);
choose(restored,"Lightning / 4-step");
assert.equal(w(restored,"steps").value,10); // no change to old-family UX
choose(node,"Qwen Image 2.1 / Viggle v0.3 / 6-step");
node.inputs.push({name:"speed_patch_input",link:12});
node.onConnectionsChange();
assert.equal(w(node,"steps").disabled,false); // input can override the dropdown
node.inputs[0].link=null;
node.onConnectionsChange();
assert.equal(w(node,"steps").disabled,true);
const invalidSaved = new Sampler();
w(invalidSaved,"speed_patch").value="Qwen Image 2.1 / Viggle v0.3 / 6-step";
w(invalidSaved,"steps").value=10;
invalidSaved.onConfigure();
assert.equal(w(invalidSaved,"steps").value,10); // backend rejects, UI never rewrites saved graphs
assert.equal(w(invalidSaved,"steps").disabled,true);
const standardSaved = new Sampler();
w(standardSaved,"speed_patch").value="Qwen Image 2.1 / Viggle v0.3 / standard";
w(standardSaved,"steps").value=10;
standardSaved.onConfigure();
assert.equal(w(standardSaved,"steps").value,10);
assert.equal(w(standardSaved,"steps").disabled,false);
const legacy = new Sampler(); legacy.comfyClass="SDMLX_HiresFix";
legacy.onNodeCreated();
assert.equal(w(legacy,"speed_patch").callback,undefined);
const pruna = new Sampler(); pruna.onNodeCreated();
for (const name of ["Qwen Image 2.1 / Pruna v0.2 / 6-step", "Qwen Image 2.1 / Pruna v0.2 upsampled / 6-step"]) {
  const candidate = new Sampler(); candidate.onNodeCreated();
  w(candidate,"steps").value=25;
  choose(candidate,name);
  assert.equal(w(candidate,"steps").value,6);
  assert.equal(w(candidate,"steps").disabled,true);
  const reloaded = new Sampler();
  reloaded.properties=JSON.parse(JSON.stringify(candidate.properties));
  reloaded.widgets.forEach((widget,i) => widget.value=candidate.widgets[i].value);
  reloaded.onConfigure();
  assert.equal(w(reloaded,"steps").disabled,true);
  choose(reloaded,"None");
  assert.equal(w(reloaded,"steps").value,25);
  assert.equal(w(reloaded,"steps").disabled,false);
}
choose(pruna,"Qwen Image 2.1 / Pruna v0.1 / standard");
w(pruna,"steps").value=10;
choose(pruna,"Qwen Image 2.1 / Pruna v0.1 / 8-step");
assert.equal(w(pruna,"steps").value,8);
assert.equal(w(pruna,"steps").disabled,true);
const prunaReload = new Sampler();
prunaReload.properties=JSON.parse(JSON.stringify(pruna.properties));
prunaReload.widgets.forEach((widget,i) => widget.value=pruna.widgets[i].value);
prunaReload.onConfigure();
assert.equal(w(prunaReload,"steps").disabled,true);
choose(prunaReload,"Qwen Image 2.1 / Pruna v0.1 / standard");
assert.equal(w(prunaReload,"steps").value,10);
assert.equal(w(prunaReload,"steps").disabled,false);
assert.equal(w(prunaReload,"steps").options.disabled,false);
console.log("Qwen21 Speed Patch UI: fixed locks, standard10, serialization, input override, None restore and old-family preservation passed.");

const qwen = new Sampler(); qwen.onNodeCreated();
const qwen8 = "Qwen Image 2.1 / Qwen Turbo r128 / 8-step";
const qwenStandard = "Qwen Image 2.1 / Qwen Turbo r128 / standard";
w(qwen, "steps").value = 10;
w(qwen, "cfg").value = 2;
choose(qwen, qwen8);
assert.equal(w(qwen, "steps").value, 8);
assert.equal(w(qwen, "steps").options.disabled, true);
assert.equal(w(qwen, "cfg").value, 1);
qwen.onConfigure();
assert.equal(w(qwen, "steps").value, 8);
choose(qwen, qwenStandard);
assert.equal(w(qwen, "steps").value, 10);
assert.equal(w(qwen, "steps").options.disabled, false);
assert.equal(w(qwen, "cfg").value, 2);

// Model the installed M5 Comfy 1.53 contract: host state is independent,
// projection options are getter-only, callback writes ONLY the host store.
// Nodes 2.0 reads host.widgets and calls that projection's callback.
let nativeProjection, nativeUpdate;
if (process.env.SDMLX_FRONTEND_MAP_DIR) {
  const loadFunction = (mapName, suffix, name) => {
    const map = JSON.parse(fs.readFileSync(`${process.env.SDMLX_FRONTEND_MAP_DIR}/${mapName}.js.map`, "utf8"));
    const i = map.sources.findIndex(path => path.endsWith(suffix));
    assert.ok(i >= 0, suffix);
    const js = stripTypeScriptTypes(map.sourcesContent[i]);
    const match = js.match(new RegExp(`(?:export )?function ${name}\\([\\s\\S]*?(?=\\n(?:export )?function |$)`));
    assert.ok(match, name);
    return match[0].replace(/^export /, "");
  };
  const projection = loadFunction("settingStore", "promotedWidgetStoreProjection.ts", "createPromotedWidgetStoreProjection");
  nativeProjection = new Function("store", "input", "id",
    `const useWidgetValueStore = () => store; ${projection}; return createPromotedWidgetStoreProjection(input,id);`);
  const normalize = loadFunction("GraphView", "processedWidgetRenderModel.ts", "normalizeWidgetValue");
  const update = loadFunction("GraphView", "processedWidgetRenderModel.ts", "createWidgetUpdateHandler");
  nativeUpdate = new Function("args", `const app = {canvas:{}}; ${normalize}; ${update}; return createWidgetUpdateHandler(args);`);
}
let nextId = 0;
function leaf(steps = 25) {
  const node = new Sampler(); node.id = String(++nextId);
  node.onNodeCreated(); w(node, "steps").value = steps;
  node.inputs = node.widgets.map(widget => ({ name: widget.name, widget: { name: widget.name } }));
  node.getWidgetFromSlot = input => w(node, input.widget.name);
  return node;
}
function host(nodes, promotions) {
  const links = new Map();
  const result = { id: String(++nextId), inputs: [], properties: {}, redraws: 0,
    isSubgraphNode: () => true, setDirtyCanvas() { this.redraws++; },
    subgraph: { getNodeById: id => nodes.find(n => String(n.id) === String(id)),
      getLink: id => links.get(id) },
    getWidgetFromSlot: input => input._widget,
  };
  for (const [index, [node, name, alias = name]] of promotions.entries()) {
    const input = node.inputs.find(input => input.name === name);
    const source = node.getWidgetFromSlot(input);
    const state = { value: source.value, options: { ...source.options } };
    const slot = { name: alias, widgetId: `${result.id}:${alias}`, link: null,
      _subgraphSlot: { linkIds: [index] }, state };
    const store = { getWidget: () => state, setValue: (_, value) => { state.value = value; } };
    slot.rebuild = () => slot._widget = nativeProjection ? nativeProjection(store, slot, slot.widgetId) : {
      name: alias, widgetId: slot.widgetId,
      get options() { return state.options; },
      get value() { return state.value; },
      set value(value) { state.value = value; },
      callback(value) { state.value = value; },
    };
    slot.rebuild(); result.inputs.push(slot);
    links.set(index, { resolve: () => ({ inputNode: node, input }) });
  }
  Object.defineProperty(result, "widgets", { configurable: true,
    get: () => result.inputs.map(input => input._widget) });
  extension.nodeCreated?.(result);
  return result;
}
const profile6 = "Qwen Image 2.1 / Viggle v0.3 / 6-step";
const profile8 = "Qwen Image 2.1 / Pruna v0.1 / 8-step";
const profile9 = "Qwen Image 2.1 / Viggle v0.3 / 9-step (7 Turbo + 2 base)";
const standard = "Qwen Image 2.1 / Pruna v0.1 / standard";
const fields = ["speed_patch", "steps", "cfg", "sampler_name", "scheduler", "denoise", "patch_strength"];
const detailer = new Detailer();
detailer.onNodeCreated();
w(detailer,"steps").value=12; w(detailer,"cfg").value=7; w(detailer,"denoise").value=.5;
for (const [profile, steps] of [[profile6,6],[profile8,8],[profile9,9],
    ["Qwen Image 2.1 / Pruna v0.2 / 6-step",6],
    ["Qwen Image 2.1 / Pruna v0.2 upsampled / 6-step",6],[lightning4,4],[qwen8,8]]) {
  choose(detailer,profile);
  assert.equal(w(detailer,"steps").value,steps);
  assert.equal(w(detailer,"steps").disabled,true);
  assert.equal(w(detailer,"cfg").value,1);
  assert.equal(w(detailer,"denoise").value,1);
}
const detailReload = new Detailer();
detailReload.properties=JSON.parse(JSON.stringify(detailer.properties));
detailReload.widgets.forEach((widget,i)=>widget.value=detailer.widgets[i].value);
detailReload.onConfigure();
assert.equal(w(detailReload,"steps").value,8);
assert.equal(w(detailReload,"steps").disabled,true);
detailReload.inputs.push({name:"speed_patch_input",link:23});
detailReload.onConnectionsChange();
assert.equal(w(detailReload,"steps").disabled,false);
detailReload.inputs[0].link=null; detailReload.onConnectionsChange();
assert.equal(w(detailReload,"steps").disabled,true);
choose(detailReload,"None");
assert.equal(w(detailReload,"steps").value,12);
assert.equal(w(detailReload,"cfg").value,7);
assert.equal(w(detailReload,"denoise").value,.5);
assert.equal(w(detailReload,"steps").disabled,false);
const detailInvalid = new Detailer();
w(detailInvalid,"speed_patch").value=profile6; w(detailInvalid,"steps").value=12;
detailInvalid.onConfigure();
assert.equal(w(detailInvalid,"steps").value,12);
assert.equal(w(detailInvalid,"steps").disabled,true);
const detailLeaf = new Detailer(); detailLeaf.id=String(++nextId);
detailLeaf.onNodeCreated(); w(detailLeaf,"steps").value=13;
detailLeaf.inputs=detailLeaf.widgets.map(widget=>({name:widget.name,widget:{name:widget.name}}));
detailLeaf.getWidgetFromSlot=input=>w(detailLeaf,input.widget.name);
const detailHost=host([detailLeaf],fields.map(name=>[detailLeaf,name,`D ${name}`]));
w(detailHost, "D sampler_name").value = "dpmpp_2m";
w(detailHost, "D scheduler").value = "beta";
chooseHost(detailHost,"D speed_patch",profile6);
assert.equal(w(detailHost,"D steps").value,6);
assert.equal(w(detailHost,"D steps").options.disabled,true);
assert.equal(w(detailLeaf,"steps").value,13);
chooseHost(detailHost,"D speed_patch",lightning4);
for (const [name,value] of Object.entries(lightningPreset)) assert.equal(w(detailHost,`D ${name}`).value,value);
assert.equal(w(detailHost,"D steps").options.disabled,true);
assert.equal(w(detailLeaf,"steps").value,13);
chooseHost(detailHost,"D speed_patch","None");
assert.equal(w(detailHost,"D steps").value,13);
assert.equal(w(detailHost,"D steps").options.disabled,false);
const partialDetail=host([detailLeaf],[[detailLeaf,"speed_patch","Turbo"]]);
chooseHost(partialDetail,"Turbo",profile8);
assert.equal(w(detailLeaf,"steps").value,8);
chooseHost(partialDetail,"Turbo","None");
assert.equal(w(detailLeaf,"steps").value,13);
const innerDetail=host([detailLeaf],fields.map(name=>[detailLeaf,name]));
const outerDetail=host([innerDetail],[[innerDetail,"speed_patch","Patch"],[innerDetail,"steps","Count"]]);
chooseHost(outerDetail,"Patch",profile9);
assert.equal(w(outerDetail,"Count").value,9);
assert.equal(w(outerDetail,"Count").options.disabled,true);
chooseHost(outerDetail,"Patch","None");
assert.equal(w(outerDetail,"Count").value,13);
assert.equal(w(outerDetail,"Count").options.disabled,false);
const classicDetail = new Detailer(); classicDetail.onNodeCreated();
choose(classicDetail,"Lightning / 4-step");
assert.equal(w(classicDetail,"steps").value,25);
console.log("Qwen21 Detailer UI: fixed presets, restore, saved values, external override and promoted controls passed.");
const a = leaf(10), b = leaf(12);
const grouped = host([a, b], [
  ...fields.map(name => [a, name, `A ${name}`]),
  ...fields.map(name => [b, name, `B ${name}`]),
]);
function chooseHost(n, name, value) {
  const widget = w(n, name);
  if (nativeUpdate) {
    nativeUpdate({ id: widget.widgetId, live: {node:n,widget}, widgetOptions: widget.options,
      widgetValueStore: { setValue: (_, value) => {widget.value = value;} },
      executionErrorStore: {clearWidgetRelatedErrors() {}} })(value);
  } else {
    widget.value = value; widget.callback(value, {}, n);
  }
}
const qwenLeaf = leaf(12);
const qwenGroup = host([qwenLeaf], fields.map(name => [qwenLeaf, name, `Q ${name}`]));
chooseHost(qwenGroup, "Q speed_patch", qwen8);
assert.equal(w(qwenGroup, "Q steps").value, 8);
assert.equal(w(qwenGroup, "Q steps").options.disabled, true);
assert.equal(w(qwenLeaf, "steps").value, 12);
chooseHost(qwenGroup, "Q speed_patch", qwenStandard);
assert.equal(w(qwenGroup, "Q steps").value, 12);
assert.equal(w(qwenGroup, "Q steps").options.disabled, false);
for (const [name,steps] of [["Qwen Image 2.1 / Pruna v0.2 / 6-step",6],
    ["Qwen Image 2.1 / Pruna v0.2 upsampled / 6-step",6],[lightning4,4]]) {
  chooseHost(qwenGroup, "Q speed_patch", name);
  assert.equal(w(qwenGroup, "Q steps").value, steps);
  assert.equal(w(qwenGroup, "Q steps").options.disabled, true);
  chooseHost(qwenGroup, "Q speed_patch", "None");
  assert.equal(w(qwenGroup, "Q steps").value, 12);
  assert.equal(w(qwenGroup, "Q steps").options.disabled, false);
}
console.log("Qwen Turbo r128 UI: fixed8/standard12, direct and host-owned subgraph controls passed.");
chooseHost(grouped, "A speed_patch", profile8);
assert.equal(w(grouped, "A steps").value, 8);
assert.equal(w(grouped, "A steps").options.disabled, true);
assert.equal(w(grouped, "B steps").value, 12);
assert.equal(w(a, "steps").value, 10); // host, NOT definition owns promoted values
chooseHost(grouped, "A speed_patch", profile6);
assert.equal(w(grouped, "A steps").value, 6);
chooseHost(grouped, "A speed_patch", profile9);
assert.equal(w(grouped, "A steps").value, 9);
chooseHost(grouped, "A speed_patch", standard);
assert.equal(w(grouped, "A steps").value, 10);
assert.equal(w(grouped, "A steps").options.disabled, false);
// Repeated rendering must not cause redraw loops or mutate serialized values.
const redraws = grouped.redraws;
const saved = JSON.stringify(grouped.properties);
for (let i = 0; i < 10; i++) void grouped.widgets;
assert.equal(grouped.redraws, redraws);
assert.equal(JSON.stringify(grouped.properties), saved);
// Projection replacement, save/reload, invalid saved/API values stay untouched.
chooseHost(grouped, "A speed_patch", profile8);
grouped.properties = JSON.parse(JSON.stringify(grouped.properties));
grouped.inputs.forEach(input => input.rebuild());
extension.loadedGraphNode(grouped);
w(grouped, "A steps").value = 6;
void grouped.widgets;
assert.equal(w(grouped, "A steps").value, 6);
chooseHost(grouped, "A speed_patch", standard);
assert.equal(w(grouped, "A steps").value, 10);
assert.equal(w(grouped, "A steps").options.disabled, false);
// Shared definition, separate host instances never receive each other's values.
const other = host([a], fields.map(name => [a, name]));
chooseHost(grouped, "A speed_patch", profile8);
assert.equal(w(other, "steps").value, 10);
const alreadyFixed = leaf(18);
choose(alreadyFixed, profile8);
const promotedLater = host([alreadyFixed], fields.map(name => [alreadyFixed, name]));
assert.equal(w(promotedLater, "steps").options.disabled, true);
assert.deepEqual(promotedLater.properties, {}); // opening/promotion changes no saved values
chooseHost(promotedLater, "speed_patch", standard);
assert.equal(w(promotedLater, "steps").value, 18);
assert.equal(w(promotedLater, "steps").options.disabled, false);
assert.ok(alreadyFixed.properties.sdmlx_qwen21_before_speed_patch); // independent copy
// Partial promotion: adjust unpromoted fields on the inner sampler as before.
const partialLeaf = leaf(11);
const partial = host([partialLeaf], [[partialLeaf, "speed_patch", "Turbo"]]);
chooseHost(partial, "Turbo", profile8);
assert.equal(w(partialLeaf, "steps").value, 8);
chooseHost(partial, "Turbo", standard);
assert.equal(w(partialLeaf, "steps").value, 11);
// Nested promotion, including fields remaining at the intermediate boundary.
const innerLeaf = leaf(14);
const inner = host([innerLeaf], fields.map(name => [innerLeaf, name]));
const outer = host([inner], [[inner, "speed_patch", "Patch"], [inner, "steps", "Count"]]);
chooseHost(outer, "Patch", profile8);
assert.equal(w(outer, "Count").value, 8);
assert.equal(w(outer, "Count").options.disabled, true);
assert.equal(w(inner, "steps").value, 14);
chooseHost(outer, "Patch", standard);
assert.equal(w(outer, "Count").value, 14);
assert.equal(w(outer, "Count").options.disabled, false);
// External connections retain authority; boundary promotion alone is not one.
grouped.inputs.find(input => input.name === "A speed_patch").link = 99;
assert.equal(w(grouped, "A steps").options.disabled, false);
grouped.inputs.find(input => input.name === "A speed_patch").link = null;
assert.equal(w(grouped, "A steps").options.disabled, true);
// Non-Qwen/other nodes receive no preset behavior.
const foreign = leaf(); foreign.comfyClass = "KSampler";
const foreignHost = host([foreign], fields.map(name => [foreign, name]));
chooseHost(foreignHost, "speed_patch", profile8);
assert.equal(w(foreignHost, "steps").value, 25);
console.log("Qwen21 subgraph UI: host-owned values, renamed fields, 6/8/9/standard, reload, projections, nested/partial promotion, instance isolation and connected-input authority passed.");
if (nativeProjection) console.log("Actual installed M5 Comfy projection + Nodes 2.0 update handler used for all subgraph cases.");
