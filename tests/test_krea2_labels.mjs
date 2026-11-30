import { readFileSync } from "node:fs";
import vm from "node:vm";
import assert from "node:assert/strict";
import { test } from "node:test";

const source = readFileSync(new URL("../web/js/sdmlx_krea2_labels.js", import.meta.url), "utf8")
  .replace(/^import .*;\n/, "");
function extension() {
  let result;
  vm.runInNewContext(source, { app: { registerExtension(e) { result = e; } } });
  return result;
}

for (const [type, mapping] of Object.entries({
  SDMLXKrea2EditGroundedEncode: { image: "image 1", image_b: "image 2" },
  SDMLXKrea2EditModelPatch: { source_image: "image 1", source_image_b: "image 2",
    source_latent: "latent image 1", source_latent_b: "latent image 2" },
})) {
  test(`${type}: creation and reload label only, retaining hooks and links`, () => {
    class Node {
      onNodeCreated(value) { this.created = value; return 17; }
      onConfigure(value) { this.configured = value; return 23; }
    }
    extension().beforeRegisterNodeDef(Node, { name: type });
    const node = new Node();
    node.inputs = [...Object.keys(mapping), "target_latent"].map((name, i) =>
      ({ name, link: i + 100, type: name.includes("latent") ? "LATENT" : "IMAGE" }));
    const snapshot = () => node.inputs.map(({ name, link, type }) => ({ name, link, type })).sort((a,b) => a.name.localeCompare(b.name));
    const contract = snapshot();
    assert.equal(node.onNodeCreated("created"), 17);
    for (const input of node.inputs) if (mapping[input.name]) {
      assert.equal(input.label, mapping[input.name]);
      assert.equal(input.localized_name, mapping[input.name]);
      input.label = "old workflow label";
    }
    assert.equal(node.onConfigure("configured"), 23);
    for (const input of node.inputs) if (mapping[input.name]) assert.equal(input.label, mapping[input.name]);
    assert.equal(node.created, "created");
    assert.equal(node.configured, "configured");
    assert.deepEqual(snapshot(), contract);
    assert.equal(node.inputs.find(i => i.name === 'target_latent').label,
      type === 'SDMLXKrea2EditModelPatch' ? 'target latent' : undefined);
  });
}
test("other nodes remain untouched", () => {
  class Node { onConfigure() {} }
  const original = Node.prototype.onConfigure;
  extension().beforeRegisterNodeDef(Node, { name: "SDMLXTextEncodeKrea2OstrisEdit" });
  assert.equal(Node.prototype.onConfigure, original);
  assert.equal(Node.prototype.onNodeCreated, undefined);
});

function patchNode() {
  class Node {
    constructor() {
      this.type = "SDMLXKrea2EditModelPatch";
      this.widgets = ["ref_boost_a", "ref_boost", "fit_mode", "lora_name", "boost_by_image", "lora_strength"]
        .map(name => ({ name, value: null }));
      this.graph = { links: {} };
    }
    configure(info) {
      this.properties = info.properties;
      this.inputs = info.inputs;
      this.widgets.forEach((w,i) => { w.value = info.widgets_values[i]; });
      this.onConfigure(info);
    }
  }
  const ext = extension();
  ext.beforeRegisterNodeDef(Node, { name: "SDMLXKrea2EditModelPatch" });
  return { node: new Node(), ext };
}
for (const two of [false,true]) {
  test(`legacy ${two ? 'two' : 'one'} reference graph: values, links, external adapter survive migration and reload`, () => {
    const { node, ext } = patchNode();
    const names = ["model", "source_latent", "source_latent_b", "ref_boost", "ref_boost_a",
      "fit_mode", "ref_boost_mask", "vae", "source_image", "source_image_b", "target_latent"];
    const info = { properties: {}, widgets_values: [4, 0.5, "fit"],
      inputs: names.map((name,i) => ({ name,
        link: name === 'source_image_b' && !two ? null : i+1,
        ...(['ref_boost','ref_boost_a'].includes(name) ? { widget: { name } } : {}) })) };
    const oldJson = JSON.stringify(info);
    node.graph.links = Object.fromEntries(info.inputs.filter(i => i.link != null)
      .map((input,i) => [input.link,{target_slot:i}]));
    node.configure(info);
    ext.loadedGraphNode(node);
    assert.equal(JSON.stringify(info),oldJson, 'do not mutate saved source');
    assert.deepEqual(node.inputs.slice(0,7).map(i => i.name),
      ['model','vae','source_image','source_image_b','target_latent','source_latent','source_latent_b']);
    assert.deepEqual(node.widgets.map(w => w.value),
      [two ? 0.5 : 4, two ? 4 : 0.5,'fit','External loader (existing workflows)',true,1]);
    const boost = node.inputs.find(i => i.name === (two ? 'ref_boost' : 'ref_boost_a'));
    assert.equal(boost.link,4);
    assert.equal(boost.widget.name,boost.name);
    node.inputs.forEach((input,i) => {
      if (input.link != null) assert.equal(node.graph.links[input.link].target_slot,i);
    });
    assert.equal(node.widgets[4].hidden,true);
    assert.equal(node.widgets[0].label,'img_1_boost');
    assert.equal(node.widgets[1].label,'img_2_boost');
    const values = node.widgets.map(w => w.value);
    node.configure({ properties: node.properties, inputs: node.inputs, widgets_values: values });
    assert.deepEqual(node.widgets.map(w => w.value),values, 'migration is idempotent');
  });
}
test('new layout keeps the selected integrated LoRA across reload', () => {
  const { node } = patchNode();
  const values = [2,3,'fit','Krea2/adapter.safetensors',true];
  node.configure({properties:{sdmlx_identity_layout:1},inputs:[],widgets_values:values});
  assert.deepEqual(node.widgets.map(w => w.value),[...values,1]);
});
test('adjustable strength and image boost marker retain distinct positions', () => {
  const { node } = patchNode();
  const values = [2,3,'fit','Krea2/adapter.safetensors',true,0.65];
  node.configure({properties:{sdmlx_identity_layout:1},inputs:[],widgets_values:values});
  assert.deepEqual(node.widgets.map(w => w.value),values);
});
