import fs from "node:fs";
import vm from "node:vm";
import assert from "node:assert/strict";

const source = fs.readFileSync(new URL("../web/js/sdmlx_ksampler.js", import.meta.url), "utf8");
let extension;
vm.runInNewContext(source.replace(/^import .*\n/, ""), {
  app: {registerExtension: value => extension = value}, setTimeout: fn => fn(),
});
const label = "MOSS Image SFT / Lvladikov Distill (4-step)";
for (const name of ["SDMLX_KSampler", "SDMLX_InpaintDetailer"]) {
  class Node {
    constructor() {
      this.comfyClass = name;
      this.inputs = [];
      this.widgets = Object.entries({steps:23, cfg:3, sampler_name:"er_sde", scheduler:"simple",
        denoise:.6, patch_strength:.7, speed_patch:"None"}).map(([name,value]) => ({name,value,options:{}}));
    }
  }
  await extension.beforeRegisterNodeDef(Node,{name});
  const n = new Node();
  const w = key => n.widgets.find(w => w.name === key);
  n.onNodeCreated();
  const choose = value => {w("speed_patch").value=value; w("speed_patch").callback(value);};
  choose(label);
  assert.deepEqual(n.widgets.slice(0,6).map(w=>w.value), [4,1,"euler","moss",.6,1]);
  assert.equal(w("steps").disabled,false);
  w("steps").value=8;
  n.onConfigure();
  assert.equal(w("steps").value,8);
  choose("None");
  assert.deepEqual(n.widgets.slice(0,6).map(w=>w.value), [23,3,"er_sde","simple",.6,.7]);
}
console.log("MOSS preset, editable steps, restore and reload passed for sampler and detailer.");
