// Actual pinned frontend layout; deferred hooks must not inflate saved nodes.
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import { layoutReference } from './frontend_layout_reference.mjs';

const {Reference, hasRows} = layoutReference(process.argv[2]);
const pending = [];
let extension;
vm.runInNewContext(fs.readFileSync(new URL('../web/js/sdmlx_ltx2_sampler.js', import.meta.url), 'utf8')
  .replace(/^import .*\n/, ''), {
  app: {registerExtension: e => extension = e}, setTimeout: fn => pending.push(fn),
});
class FaceReference extends Reference {
  constructor() {
    super(); this.title = 'FaceID'; this.size = [420, 270];
    this.inputs = Array.from({length: 7}, (_, i) => ({name: `input${i}`, type: 'IMAGE'}));
    this.outputs = []; this.graph = {setDirtyCanvas(){}};
    this.widgets = Object.entries({profile:'Portrait (SDMLX Sampler)', distillation_lora:'dynamic',
      refine_seed:42, control_after_generate:'fixed', spatial_upscaler:'upscaler',
      identity_projector:'projector', id_strength:1.5, arcface_mode:'as_is'})
      .map(([name, value]) => ({name, value, type:'test', options:{},
        ...(hasRows ? {visibility: {surfaces:{canvas:'shown', vueNode:'shown', panel:'shown'},
          suppression:{byExtension:false, byConnection:false}}} : {})}));
  }
  get bodyHeight(){return this.size[1];}
  setSize(size){this.size = [...size];}
  getSlotFromWidget(w){return this.inputs.find(s => s.widget?.name === w.name);}
  getWidgetFromSlot(s){return this.widgets.find(w => w.name === s.widget?.name);}
  isInputConnected(i){return this.inputs[i]?.link != null;}
}
await extension.beforeRegisterNodeDef(FaceReference, {name:'SDMLXLTX2BestFaceIDReferenceLab'});
const face = new FaceReference();
const values = face.widgets.map(w => w.value);
face.onNodeCreated();
face.onConfigure({widgets_values: values});
// Comfy's load postpass runs before delayed widget synchronization callbacks.
assert.equal(face.getLayoutWidgets().length, 4, 'recipe fields hidden before deferred refresh');
for (const widget of face.widgets.slice(1, 5)) {
  if (hasRows) assert.equal(face.isWidgetRowVisible(widget), false, 'hidden control does not occupy a row');
}
const loadPass = () => {
  const min = face.computeSize();
  face.setSize([Math.max(face.size[0], min[0]), Math.max(face.size[1], min[1])]);
  face._arrangeWidgets(140);
};
for (const height of [270, 350, 500]) {
  face.size = [420, height];
  for (let i = 0; i < 5; i++) {
    face.onConfigure({widgets_values: values}); loadPass();
    while (pending.length) pending.shift()();
    loadPass(); assert.deepEqual(face.size, [420, height]);
  }
}
const profile = face.widgets[0];
profile.value = 'Character Sheet (experimental)';
profile.callback(); while (pending.length) pending.shift()();
assert.equal(face.getLayoutWidgets().length, 8);
if (hasRows) assert.equal(face.isWidgetRowVisible(face.widgets[1]), true);
profile.value = 'Portrait (SDMLX Sampler)';
profile.callback(); while (pending.length) pending.shift()();
assert.equal(face.getLayoutWidgets().length, 4);
assert.deepEqual(face.widgets.map(w => w.value), values, 'all recipe/projector values retained');
const unrelated = new Reference(); unrelated.widgets = [{name:'distillation_lora', type:'test', options:{}}];
assert.equal(unrelated.getLayoutWidgets().length, 1, 'no global prototype change');
class PublicReference extends Reference {
  constructor() {
    super();this.title='FaceID Conditioning';this.size=[420,270];
    this.inputs=Array.from({length:7},(_,i)=>({name:`input${i}`,type:'IMAGE'}));
    this.outputs=[];this.graph={setDirtyCanvas(){}};
    this.widgets=Object.entries({identity_projector:'projector',id_strength:1.5,arcface_mode:'as_is'})
      .map(([name,value])=>({name,value,type:'test',options:{},
        ...(hasRows?{visibility:{surfaces:{canvas:'shown',vueNode:'shown',panel:'shown'},
          suppression:{byExtension:false,byConnection:false}}}:{})}));
  }
  get bodyHeight(){return this.size[1];}
  setSize(size){this.size=[...size];}
  getSlotFromWidget(w){return this.inputs.find(s=>s.widget?.name===w.name);}
  getWidgetFromSlot(s){return this.widgets.find(w=>w.name===s.widget?.name);}
  isInputConnected(i){return this.inputs[i]?.link!=null;}
}
await extension.beforeRegisterNodeDef(PublicReference,{name:'SDMLXLTX2FaceIDConditioning'});
const publicRef=new PublicReference();publicRef.onNodeCreated();
const publicValues=publicRef.widgets.map(w=>w.value);
for(const height of [270,350,500]) {
  publicRef.size=[420,height];
  for(let i=0;i<5;i++) {
    publicRef.onConfigure({widgets_values:publicValues});
    while(pending.length)pending.shift()();
    const min=publicRef.computeSize();
    publicRef.setSize([Math.max(publicRef.size[0],min[0]),Math.max(publicRef.size[1],min[1])]);
    publicRef._arrangeWidgets(140);
    assert.deepEqual(publicRef.size,[420,height]);
    assert.equal(publicRef.getLayoutWidgets().length,3);
    assert.deepEqual(publicRef.widgets.map(w=>w.value),publicValues);
  }
}
console.log('PASS: public FaceID has only3 ArcFace widgets and retains saved size in actual frontend layout.');
console.log('PASS: Reference load-before-timers, row visibility, repeated saved heights, Sheet restoration and serialization.');
