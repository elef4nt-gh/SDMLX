import { readFileSync } from "node:fs";
import vm from "node:vm";
import assert from "node:assert/strict";
import { test } from "node:test";

const source = readFileSync(process.env.SDMLX_ENHANCED_UI_SOURCE ||
  new URL("../web/js/sdmlx_flux2_enhanced_edit.js", import.meta.url), "utf8")
  .replace(/^import .*;\n/, "");

// Nodes2 contract: connectivity belongs to (graph,node,index); moving an input
// object does NOT move the link. Registered endpoints must be unique. Legacy
// mode keeps the old slot-owned input.link mirror. No model execution needed.
function fixture(modern = true, subgraph = false) {
  let extension;
  const timers = [];
  class LinkMap extends Map {
    set(id, link) {
      if (modern) assert.ok(![...this.values()].some(other => other !== link &&
        other.target_slot === link.target_slot), "occupied target");
      super.set(id, link);
      link.registered = true;
      return this;
    }
    delete(id) {
      const link = this.get(id);
      if (link) link.registered = false;
      return super.delete(id);
    }
  }
  const linkMap = new LinkMap();
  // Comfy's MapProxyHandler also exposes the legacy links[id] view.
  const links = new Proxy(linkMap, {
    get(target, key) {
      if (key in target) {
        const value=Reflect.get(target,key,target);
        return typeof value === 'function' ? value.bind(target) : value;
      }
      return target.get(Number(key));
    },
    set(target,key,value) { target.set(Number(key),value); return true; },
    deleteProperty(target,key) { return target.delete(Number(key)); },
  });
  const graph = { links, floatingLinks: new Map(),
    id: subgraph ? "child" : "root" };
  class Node {
    constructor() { this.inputs = []; this.widgets = []; this.graph = graph; this.id = 126; }
    addInput(name, type) {
      const input = { name, type };
      if (modern) Object.defineProperty(input, "link", { enumerable: true,
        get: () => this.graph ? this.getInputLink(this.inputs.indexOf(input))?.id ?? null : null });
      else input.link = null;
      this.inputs.push(input);
    }
    getInputLink(index) {
      return [...graph.links.values()].find(l => l.target_slot === index) ?? null;
    }
    removeInput(index) {
      assert.equal(this.getInputLink(index), null);
      // Mirror native removeInput's batched endpoint reindexing.
      const moving = [...graph.links.values()].filter(l => l.target_slot > index);
      for (const l of moving) graph.links.delete(l.id);
      this.inputs.splice(index, 1);
      for (const l of moving) { l.target_slot--; graph.links.set(l.id, l); }
    }
    onConnectionsChange() { return "original-hook"; }
    configure(info) {
      // ComfyNode's merge preserves constructor input order, then appends
      // unknown saved inputs; this runs synchronously inside multiClone.
      const saved = new Map(info.inputs.map(i => [i.name,i]));
      const known = new Set(this.inputs.map(i => i.name));
      info.inputs = [...this.inputs.map(i => ({...saved.get(i.name),name:i.name,type:i.type})),
        ...info.inputs.filter(i => !known.has(i.name))];
      this.inputs=[];
      info.inputs.forEach(i => this.addInput(i.name,i.type));
      this.onConfigure(info);
      return "configured";
    }
  }
  vm.runInNewContext(source, { app: { registerExtension(e) { extension = e; } },
    setTimeout(fn) { timers.push(fn); } });
  extension.beforeRegisterNodeDef(Node, { name: "SDMLXFlux2KleinEnhancedEditSampler" });
  const node = new Node();
  function flush() { while (timers.length) timers.shift()(); }
  function connect(name, id) {
    const input = node.inputs.find(i => i.name === name);
    let target = node.inputs.indexOf(input);
    const link = { id, origin_id: subgraph ? -10 : id + 1000,
      origin_slot: id, target_id: node.id, type: input.type, parentId: id + 500,
      get target_slot() { return target; },
      set target_slot(value) {
        if (modern && this.registered) assert.ok(![...graph.links.values()]
          .some(other => other !== this && other.target_slot === value), "occupied target");
        target = value;
      } };
    graph.links.set(id, link);
    if (!modern) input.link = id;
    return link;
  }
  function mapping() {
    return [...graph.links.values()].map(l => [l.id, node.inputs[l.target_slot]?.name,
      l.origin_id, l.origin_slot, l.type, l.parentId]).sort((a,b) => a[0]-b[0]);
  }
  return { node, graph, flush, connect, mapping };
}

for (const modern of [false, true]) for (const subgraph of [false, true]) {
  test(`${modern ? "store" : "legacy"} ${subgraph ? "subgraph" : "root"}: masks, promoted preview and cyclic permutation`, () => {
    const f = fixture(modern, subgraph);
    for (const [name, type] of [["model","MODEL"], ["reference_image_1","IMAGE"],
      ["subject_mask_1","MASK"], ["reference_image_2","IMAGE"],
      ["subject_mask_2","MASK"], ["preview","BOOLEAN"]]) f.node.addInput(name,type);
    f.node.inputs.forEach((i,n) => f.connect(i.name,n+1));
    const expected = f.mapping();
    const identities = [...f.graph.links.values()];
    assert.equal(f.node.onConnectionsChange(), "original-hook");
    f.flush();
    assert.deepEqual(f.mapping(), expected);
    for (const link of identities) assert.equal(f.graph.links.get(link.id),link);
    assert.deepEqual(Array.from(f.node.inputs, i => i.name), ["model","preview",
      "reference_image_1","reference_image_2","reference_image_3",
      "subject_mask_1","subject_mask_2","subject_mask_3"]);
    assert.equal(f.node.inputs.find(i => i.name === 'subject_mask_2').label, 'mask 2');
    // Configure/reconfigure is the deferred path used by cloning/subgraphs.
    f.node.onConfigure(); f.flush(); f.node.onConfigure(); f.flush();
    assert.deepEqual(f.mapping(), expected);
    // JSON reload into a fresh graph, with the same link identities/endpoints.
    const saved = JSON.parse(JSON.stringify({ inputs:f.node.inputs, links:f.mapping() }));
    const restored = fixture(modern,subgraph);
    saved.inputs.forEach(i => restored.node.addInput(i.name,i.type));
    saved.links.forEach(([id,name]) => restored.connect(name,id));
    restored.node.onConfigure(); restored.flush();
    assert.deepEqual(restored.mapping(), expected);
  });
}
test("progressive growth, slot gaps and maximum eight pairs preserve links", () => {
  const f=fixture(); f.node.addInput('model','MODEL');
  f.node.onNodeCreated(); f.flush();
  for(let i=1;i<=8;i++) {
    f.connect(`reference_image_${i}`,i);
    const expected=f.mapping(); f.node.onConnectionsChange(); f.flush();
    assert.deepEqual(f.mapping(),expected);
  }
  assert.equal(f.node.inputs.filter(i=>i.type==='IMAGE').length,8);
  for(let i=1;i<8;i++) f.graph.links.delete(i);
  f.node.onConnectionsChange(); f.flush();
  assert.equal(f.mapping()[0][1],'reference_image_8');
  f.graph.links.delete(8); f.node.onConnectionsChange(); f.flush();
  assert.equal(f.node.inputs.length,3);
});
test("floating endpoint follows input without changing reroute metadata", () => {
  const f=fixture();
  f.node.addInput('reference_image_1','IMAGE'); f.node.addInput('preview','BOOLEAN');
  const link={id:44,target_id:126,target_slot:0,parentId:66};
  f.graph.floatingLinks.set(44,link);
  f.node.onConfigure(); f.flush();
  assert.equal(f.node.inputs[link.target_slot].name,'reference_image_1');
  assert.equal(link.parentId,66);
});

test("synchronous clone retains saved order before any deferred hook runs", () => {
  const f=fixture();
  const saved=[['model','MODEL'],['preview','BOOLEAN'],['reference_image_1','IMAGE'],
    ['reference_image_2','IMAGE'],['reference_image_3','IMAGE'],
    ['subject_mask_1','MASK'],['subject_mask_2','MASK'],['subject_mask_3','MASK']];
  f.node.addInput('model','MODEL');
  for(let i=1;i<=8;i++) f.node.addInput(`reference_image_${i}`,'IMAGE');
  for(let i=1;i<=8;i++) f.node.addInput(`subject_mask_${i}`,'MASK');
  f.node.addInput('preview','BOOLEAN');
  f.node.addInput('future_option','FLOAT');
  const info={inputs:saved.map(([name,type])=>({name,type,link:null}))};
  assert.equal(f.node.configure(info),'configured');
  assert.deepEqual(Array.from(f.node.inputs,i=>i.name),[...saved.map(i=>i[0]),'future_option']);
  // Boundary links are restored using ORIGINAL slot indices after the clone.
  f.connect('reference_image_1',1);f.connect('subject_mask_1',2);f.connect('preview',3);
  const expected=f.mapping();f.flush();assert.deepEqual(f.mapping(),expected);
});

test("deferred callbacks on detached clones never access graph connectivity", () => {
  const f=fixture();f.node.addInput('reference_image_1','IMAGE');
  f.node.addInput('preview','BOOLEAN');f.node.graph=null;
  f.node.getInputLink=()=>{throw new Error('NullGraphError');};
  f.node.onConfigure();assert.doesNotThrow(()=>f.flush());
});
