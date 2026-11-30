// Run with a pinned Comfy frontend source checkout as the first argument.
// Uses its real sizing/arrange methods, not a guessed height formula.
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import { layoutReference } from './frontend_layout_reference.mjs';

const root=process.argv[2];
const {Reference, LiteGraph, hasRows}=layoutReference(root);
const fields=['stage1_steps','stage2_steps','stage1_sampler','stage2_sampler','sigma_schedule','stage1_distill_strength','stage2_distill_strength'];
class Sampler extends Reference {
  constructor(){super();this.title='LTX Sampler';this.inputs=[];this.outputs=[];this.size=[360,200];this.showAdvanced=false;
    this.widgets=['seed','sampling_mode','steps','cfg_scale','stg_scale',...fields].map(name=>({name,value:name==='sampling_mode'?'distilled custom':8,options:{advanced:fields.includes(name)}}));
    this.graph={setDirtyCanvas(){}};
  }
  get bodyHeight(){return this.size[1];}
  setSize(size){this.size=[...size];}
  getSlotFromWidget(w){return this.inputs.find(s=>s.widget?.name===w.name);}
  getWidgetFromSlot(s){return this.widgets.find(w=>w.name===s.widget?.name);}
  isInputConnected(i){return this.inputs[i]?.link!=null;}
}
const old=new Sampler(); const oldMin=old.computeSize()[1];
// Confirm reference defect: options-only Advanced is hidden by Vue but counted
// by canvas computeSize and arrange. A compact node is regrown at load/draw.
assert.equal(old.getLayoutWidgets().length,12);
old._arrangeWidgets(20);if(!LiteGraph.vueNodesMode) assert(old.size[1]>200);
let extension,always=false;
const source=fs.readFileSync(new URL('../web/js/sdmlx_ltx2_sampler.js',import.meta.url),'utf8');
vm.runInNewContext(source.replace(/^import .*\n/,''),{
  app:{registerExtension:e=>extension=e,ui:{settings:{getSettingValue:()=>always}}},setTimeout:fn=>fn(),
});
await extension.beforeRegisterNodeDef(Sampler,{name:'SDMLXLTX2Sampler'});
const n=new Sampler();n.onNodeCreated();
n.graph.incrementVersion=()=>{};
n.setDirtyCanvas=()=>{};
n.expandToFitContent=()=>{ n.computeSize(); };
assert(n.hasAdvancedWidgets());
n.toggleAdvanced();assert.equal(n.showAdvanced,true);assert.equal(n.getLayoutWidgets().length,11);
n.toggleAdvanced();assert.equal(n.showAdvanced,false);
n.onConfigure();n.toggleAdvanced();assert.equal(n.showAdvanced,true);n.toggleAdvanced();
assert.equal(n.getLayoutWidgets().length,5);
assert.equal(oldMin-n.computeSize()[1],7*24);
for(const height of [200,250,400]) {
  n.size=[420,height];
  for(let i=0;i<5;i++) {
    n.onConfigure();
    // Real app.ts workflow-load expansion idiom.
    const minimum=n.computeSize();n.setSize([Math.max(n.size[0],minimum[0]),Math.max(n.size[1],minimum[1])]);
    n._arrangeWidgets(20);
    assert.deepEqual(n.size,[420,height],'manual folded size survives configure/load/arrange');
  }
}
const values=n.widgets.map(w=>w.value);
n.showAdvanced=true; assert.equal(n.getLayoutWidgets().length,11);assert.equal(n.computeSize()[1],oldMin-24);
n.size=[420,500];n._arrangeWidgets(20);assert.deepEqual(n.size,[420,500]);
n.showAdvanced=false;n.size=[420,200];n._arrangeWidgets(20);assert.deepEqual(n.size,[420,200]);
always=true; assert.equal(n.getLayoutWidgets().length,11);assert.equal(n.computeSize()[1],oldMin-24);always=false;
const stage=n.widgets.find(w=>w.name==='stage1_steps');
n.inputs=[{widget:{name:stage.name},link:0}];assert.equal(n.isWidgetVisible(stage),true);
n.inputs[0].link=null;n.inputs[0].widgetId='promoted';assert.equal(n.isWidgetVisible(stage),true);
stage.options.hidden=true;assert.equal(n.isWidgetVisible(stage),false);delete stage.options.hidden;
stage.hidden=true;assert.equal(n.isWidgetVisible(stage),false);delete stage.hidden;
delete n.inputs[0].widgetId;assert.equal(n.isWidgetVisible(stage),false);
stage.advanced=true;delete stage.options.advanced;assert.equal(n.isWidgetVisible(stage),false);
stage.options.advanced=false;assert.equal(n.isWidgetVisible(stage),false); // delegates unchanged upstream predicate
stage.advanced=false;assert.equal(n.isWidgetVisible(stage),true);
assert.deepEqual(n.widgets.map(w=>w.value),values,'layout never changes sampler values');
const unrelated=new Reference();unrelated.widgets=[{name:'stage1_steps',options:{advanced:true}}];
assert.equal(unrelated.getLayoutWidgets().length,1,'no global prototype patch');
if(hasRows) {
  stage.options.advanced=true;stage.hidden=true;
  stage.visibility={surfaces:{canvas:'shown',vueNode:'advanced',panel:'advanced'},
    suppression:{byExtension:false,byConnection:true}};
  assert.equal(n.isWidgetVisible(stage),false,'connected control hidden');
  assert.equal(n.isWidgetRowVisible(stage),true,'connected socket keeps its row');
  assert(n.getLayoutWidgets().includes(stage));
  stage.visibility.suppression.byExtension=true;
  assert.equal(n.isWidgetRowVisible(stage),false,'explicit extension suppression wins');
}
console.log('PASS: pinned Comfy computeSize/arrange reproduces original regrowth; fixed folded size, expanded size, global setting, linked/promoted fields, hidden state, values and node-local scope.');

const compact=new Sampler();
compact.widgets.push({name:'resolution_mode',value:'Half → Full',options:{advanced:true}});
compact.onNodeCreated();
const resolution=compact.widgets.find(w=>w.name==='resolution_mode');
assert.equal(compact.isWidgetVisible(resolution),false,'resolution folds with native Advanced');
assert(!compact.getLayoutWidgets().includes(resolution));
compact.graph.incrementVersion=()=>{};compact.setDirtyCanvas=()=>{};compact.expandToFitContent=()=>{};
compact.toggleAdvanced();assert.equal(compact.isWidgetVisible(resolution),true);
compact.toggleAdvanced();compact.size=[420,200];
for(let i=0;i<5;i++) {
  compact.onConfigure({widgets_values:compact.widgets.map(w=>w.value),properties:{sdmlxLTXSamplerVersion:2}});
  const minimum=compact.computeSize();
  compact.setSize([Math.max(420,minimum[0]),Math.max(200,minimum[1])]);
  compact._arrangeWidgets(20);
  assert.deepEqual(compact.size,[420,200]);
}
compact.inputs=[{widget:{name:resolution.name},link:0}];
assert.equal(compact.isWidgetVisible(resolution),true,'linked resolution remains visible');
console.log('PASS: resolution Advanced toggle, saved folded size and linked socket visibility.');
compact.inputs=[];
for(const mode of ['distilled','dev','custom distilled','custom dev']) {
  const modeWidget=compact.widgets.find(w=>w.name==='sampling_mode');
  modeWidget.value=mode;modeWidget.callback();
  for(let i=0;i<5;i++) {
    compact.onConfigure({widgets_values:compact.widgets.map(w=>w.value),properties:{sdmlxLTXSamplerVersion:3}});
    const minimum=compact.computeSize();
    compact.setSize([Math.max(420,minimum[0]),Math.max(200,minimum[1])]);
    compact._arrangeWidgets(20);
    assert.deepEqual(compact.size,[420,200],`${mode}: folded manual size survives workflow switch`);
    assert.equal(modeWidget.value,mode);
  }
}
console.log('PASS: all four modes retain saved folded size across repeated workflow reloads.');

class FaceReference extends Sampler {
  constructor() {
    super();this.title='FaceID';this.size=[420,400];
    this.widgets=Object.entries({profile:'Character Sheet (experimental)',distillation_lora:'dynamic',
      refine_seed:42,control_after_generate:'fixed',spatial_upscaler:'upscaler',identity_projector:'projector',
      id_strength:1.5,arcface_mode:'as_is'}).map(([name,value])=>({name,value,type:'test',options:{}}));
  }
}
await extension.beforeRegisterNodeDef(FaceReference,{name:'SDMLXLTX2BestFaceIDReferenceLab'});
const face=new FaceReference();face.onNodeCreated();
const sheetHeight=face.computeSize()[1];const serialized=face.widgets.map(w=>w.value);
face.widgets[0].value='Portrait (SDMLX Sampler)';face.widgets[0].callback();
assert.equal(face.getLayoutWidgets().length,4);
assert.equal(sheetHeight-face.computeSize()[1],4*24);
assert.deepEqual(face.widgets.slice(1).map(w=>w.value),serialized.slice(1));
face.widgets[0].value='Character Sheet (experimental)';face.widgets[0].callback();
assert.equal(face.getLayoutWidgets().length,8);
assert.equal(face.computeSize()[1],sheetHeight);
assert.deepEqual(face.widgets.map(w=>w.value),serialized);
console.log('PASS: FaceID recipe controls hide without consuming layout height or shifting serialized ArcFace values.');
