import fs from "node:fs";
import vm from "node:vm";
import assert from "node:assert/strict";
let extension;
const source=fs.readFileSync(new URL("../web/js/sdmlx_ltx2_sampler.js",import.meta.url),"utf8");
vm.runInNewContext(source.replace(/^import .*\n/,""),{
  app:{registerExtension:x=>extension=x},setTimeout:fn=>fn()
});
class Sampler {
  constructor() {
    this.widgets=Object.entries({sampling_mode:"model standard",steps:30,cfg_scale:3,stg_scale:1,
      stage1_steps:8,stage2_steps:3,stage1_sampler:"euler",stage2_sampler:"euler",sigma_schedule:"distilled curve",
      stage1_distill_strength:-1,stage2_distill_strength:-1})
      .map(([name,value])=>({name,value,options:{},inputEl:{}}));
  }
}
await extension.beforeRegisterNodeDef(Sampler,{name:"SDMLXLTX2Sampler"});
const n=new Sampler();n.onNodeCreated();
const w=name=>n.widgets.find(x=>x.name===name);
const choose=value=>{w("sampling_mode").value=value;w("sampling_mode").callback(value);};
assert.equal(w("stage1_steps").disabled,true);
assert.equal(w("stage1_distill_strength").disabled,true);
choose("distilled custom");
assert.equal(w("stage1_steps").disabled,false);
assert.equal(w("stage1_distill_strength").disabled,false);
w("stage1_distill_strength").value=.7;w("stage2_distill_strength").value=.5;
assert.equal(w("stage1_steps").options.disabled,false);
assert.equal(w("stage1_steps").inputEl.readOnly,false);
assert.equal(w("steps").disabled,true);
w("stage1_steps").value=10;w("stage2_steps").value=2;
choose("model standard");choose("distilled custom");
assert.equal(w("stage1_steps").value,10);assert.equal(w("stage2_steps").value,2);
choose("distilled comfy");n.onConfigure();
assert.equal(w("sampling_mode").value,"distilled");
assert.equal(w("stage1_steps").disabled,true);
assert.equal(w("stage2_steps").disabled,true);
assert.equal(w("stage1_distill_strength").disabled,true);
choose("distilled custom");
assert.equal(w("stage1_steps").value,10);assert.equal(w("stage2_steps").value,2);
n.onConfigure();assert.equal(w("stage1_steps").value,10);
assert.equal(w('sigma_schedule').hidden,true);
// Old linear values survive in the same serialized slot, never selectable.
w('sigma_schedule').value='linear';n.onConfigure();
assert.equal(w('sigma_schedule').value,'linear');assert.equal(w('sigma_schedule').hidden,true);
w('stage2_steps').value=0;w('stage2_steps').callback();
assert.equal(w('stage2_sampler').disabled,true);assert.equal(w('stage2_distill_strength').disabled,true);
assert.equal(w('stage1_sampler').disabled,false);
w('stage2_steps').value=2;w('stage2_steps').callback();
assert.equal(w('stage2_sampler').disabled,false);assert.equal(w('stage2_distill_strength').disabled,false);
assert.equal(w("stage1_distill_strength").value,.7);assert.equal(w("stage2_distill_strength").value,.5);
choose("dev custom");assert.equal(w("steps").disabled,false);assert.equal(w("stage1_steps").disabled,true);
const legacy=new Sampler();legacy.widgets=legacy.widgets.slice(0,4);legacy.onConfigure();
assert.equal(legacy.widgets[0].value,"model standard");
console.log("LTX sampler UI contract passed");
const modern=new Sampler();
modern.widgets.push({name:'resolution_mode',value:'legacy',options:{}});
modern.onNodeCreated();
const uw=name=>modern.widgets.find(w=>w.name===name);
assert.equal(uw('sampling_mode').value,'distilled');
assert.equal(uw('resolution_mode').value,'Half → Full');
const publicModes=['distilled','dev','custom distilled','custom dev'];
assert.deepEqual(Array.from(uw('sampling_mode').options.values),publicModes);
assert.deepEqual(Array.from(uw('resolution_mode').options.values),['Half → Full','Full']);
uw('sampling_mode').value='distilled custom';uw('sampling_mode').callback();
assert.equal(uw('stage1_steps').disabled,false);
for (const resolution of ['Full','Half → Full','legacy']) {
  for (const mode of [...publicModes,'custom','model standard','dev custom','distilled custom']) {
    uw('sampling_mode').value=mode;uw('sampling_mode').callback();
    uw('resolution_mode').value=resolution;uw('resolution_mode').callback();
    assert.equal(uw('sampling_mode').value,mode,'resolution never changes sampling mode');
    const choices=[...publicModes];
    if(!choices.includes(mode)) choices.push(mode);
    assert.deepEqual(Array.from(uw('sampling_mode').options.values),choices);
    assert.equal(uw('resolution_mode').disabled,['dev','custom dev','dev custom'].includes(mode));
  }
}
uw('resolution_mode').value='Full';uw('resolution_mode').callback();
uw('sampling_mode').value='custom';modern.onConfigure({widgets_values:modern.widgets.map(w=>w.value)});
assert.equal(uw('sampling_mode').value,'distilled custom','saved short name is an alias');
uw('resolution_mode').value='Full';uw('resolution_mode').callback();
assert.equal(uw('stage2_steps').disabled,false);
assert.equal(uw('stage1_steps').disabled,false);
const stored=modern.widgets.map(w=>w.value);
modern.onConfigure({widgets_values:stored});assert.equal(uw('resolution_mode').value,'Full');
uw('sampling_mode').value='model standard';
modern.onConfigure({widgets_values:stored.slice(0,-1)});
assert.equal(uw('resolution_mode').value,'legacy');
assert.equal(uw('sampling_mode').value,'model standard');
console.log('Unified modes and legacy workflow migration passed');
// Version2 automatic custom remains a loaded-only recipe, never silently
// converted to either explicit mode when its model handle is unavailable.
uw('sampling_mode').value='custom';uw('sampling_mode').callback();
uw('steps').value=17;uw('stage1_steps').value=10;
modern.onConfigure({widgets_values:modern.widgets.map(w=>w.value),properties:{sdmlxLTXSamplerVersion:2}});
assert.equal(uw('sampling_mode').value,'custom');
assert.equal(uw('steps').value,17);assert.equal(uw('stage1_steps').value,10);
assert.equal(uw('steps').disabled,false);assert.equal(uw('stage1_steps').disabled,false);
modern.inputs=[{name:'sigmas',link:0},{name:'refine_sigmas',link:1}];
modern.onConnectionsChange();
assert.equal(uw('steps').disabled,true);assert.equal(uw('stage1_steps').disabled,true);
assert.equal(uw('stage2_steps').disabled,true);
modern.inputs=[];modern.onConnectionsChange();
assert.equal(uw('stage1_steps').disabled,false);
uw('sampling_mode').value='dev';uw('sampling_mode').callback();
assert.equal(uw('steps').disabled,true);
uw('sampling_mode').value='custom';uw('sampling_mode').callback();
assert.equal(uw('steps').value,17,'preset changes preserve stored free controls');
// Every public mode enables only its own controls. Presets and mode switches
// never erase manual values, stage strengths or disabled DOM states.
uw('stage2_steps').value=2;
const freeValues=['steps','cfg_scale','stg_scale','stage1_steps','stage2_steps',
  'stage1_sampler','stage2_sampler','stage1_distill_strength','stage2_distill_strength'];
const savedFree=freeValues.map(name=>uw(name).value);
for(const mode of publicModes) {
  uw('sampling_mode').value=mode;uw('sampling_mode').callback();
  assert.deepEqual(Array.from(uw('sampling_mode').options.values),publicModes);
  assert.equal(modern.properties.sdmlxLTXSamplerVersion,3);
  for(const name of ['steps','cfg_scale','stg_scale']) {
    assert.equal(uw(name).disabled,mode!=='custom dev',`${mode}/${name}`);
    assert.equal(uw(name).options.disabled,mode!=='custom dev');
    assert.equal(uw(name).inputEl.readOnly,mode!=='custom dev');
  }
  for(const name of ['stage1_steps','stage2_steps','stage1_sampler','stage2_sampler',
    'stage1_distill_strength','stage2_distill_strength']) {
    assert.equal(uw(name).disabled,mode!=='custom distilled',`${mode}/${name}`);
    assert.equal(uw(name).options.disabled,mode!=='custom distilled');
    assert.equal(uw(name).inputEl.disabled,mode!=='custom distilled');
  }
  assert.deepEqual(freeValues.map(name=>uw(name).value),savedFree);
  modern.onConfigure({widgets_values:modern.widgets.map(w=>w.value),properties:{sdmlxLTXSamplerVersion:3}});
  assert.equal(uw('sampling_mode').value,mode);
  assert.deepEqual(Array.from(uw('sampling_mode').options.values),publicModes);
}
for(const mode of ['custom distilled','custom dev']) {
  uw('sampling_mode').value=mode;uw('sampling_mode').callback();
  modern.inputs=[{name:'sigmas',link:0},{name:'refine_sigmas',link:1}];
  modern.onConnectionsChange();
  for(const name of ['steps','stage1_steps','stage2_steps']) assert.equal(uw(name).disabled,true);
  assert.equal(uw('cfg_scale').disabled,mode!=='custom dev');
  assert.equal(uw('stage1_sampler').disabled,mode!=='custom distilled');
  modern.inputs=[];modern.onConnectionsChange();
  assert.equal(uw('steps').disabled,mode!=='custom dev');
  assert.equal(uw('stage1_steps').disabled,mode!=='custom distilled');
}
uw('sampling_mode').value='custom distilled';uw('sampling_mode').callback();
uw('stage2_steps').value=0;uw('stage2_steps').callback();
assert.equal(uw('stage2_sampler').disabled,true);
assert.equal(uw('stage2_distill_strength').disabled,true);
assert.equal(uw('stage1_sampler').disabled,false);
uw('stage2_steps').value=2;uw('stage2_steps').callback();
assert.equal(uw('stage2_sampler').disabled,false);
assert.equal(uw('stage2_distill_strength').disabled,false);
// An old explicit distilled custom still retains its old hidden curve/API
// string and has only one extra compatibility entry while it is loaded.
uw('sampling_mode').value='distilled custom';uw('sigma_schedule').value='linear';
modern.onConfigure({widgets_values:modern.widgets.map(w=>w.value),properties:{sdmlxLTXSamplerVersion:2}});
assert.equal(uw('sampling_mode').value,'distilled custom');
assert.equal(uw('sigma_schedule').value,'linear');
assert.deepEqual(Array.from(uw('sampling_mode').options.values),[...publicModes,'distilled custom']);
console.log('Four explicit modes: matching controls, external curves, saved values and legacy recipes passed');
class Reference {
  constructor() {
    this.widgets=Object.entries({profile:"portrait",distillation_lora:"existing",refine_seed:42,spatial_upscaler:"existing",
      identity_projector:"None",id_strength:1,arcface_mode:"auto_adjust"})
      .map(([name,value])=>({name,value,options:{},inputEl:{}}));
  }
}
await extension.beforeRegisterNodeDef(Reference,{name:"SDMLXLTX2BestFaceIDReferenceLab"});
const ref=new Reference();ref.onNodeCreated();
assert.equal(ref.widgets[0].options.values.length,2);
assert.equal(ref.widgets[1].hidden,true);
ref.widgets[0].value="portrait conditioning (experimental)";ref.widgets[0].callback();
assert.equal(ref.widgets[1].disabled,true);assert.equal(ref.widgets[2].disabled,true);
ref.onConfigure();assert.equal(ref.widgets[3].disabled,true);
assert.equal(ref.widgets[3].hidden,true);
const referenceValues=ref.widgets.map(w=>w.value);
ref.onConfigure({widgets_values:['Legacy: Full Resolution',...referenceValues.slice(1)]});
assert.equal(ref.widgets[0].value,'Legacy: Full Resolution');
assert.match(ref.widgets[0].tooltip,/Removed/);
ref.widgets[0].value="Character Sheet (experimental)";ref.widgets[0].callback();
assert.equal(ref.widgets[1].disabled,false);assert.equal(ref.widgets[1].value,"existing");
assert.notEqual(ref.widgets[1].hidden,true);
assert.notEqual(ref.widgets[3].hidden,true);
ref.widgets[0].value="Portrait (SDMLX Sampler)";ref.widgets[0].callback();
assert.equal(ref.widgets[1].hidden,true);
console.log("FaceID reference-only UI contract passed");
const rw=name=>ref.widgets.find(x=>x.name===name);
assert.equal(rw("id_strength").disabled,true);
rw("identity_projector").value="projector.safetensors";rw("identity_projector").callback();
assert.equal(rw("id_strength").disabled,false);
rw("id_strength").value=2.5;rw("arcface_mode").value="disable";rw("arcface_mode").callback();
assert.equal(rw("id_strength").disabled,true);
rw("arcface_mode").value="as_is";rw("arcface_mode").callback();
assert.equal(rw("id_strength").disabled,false);assert.equal(rw("id_strength").value,2.5);
rw("profile").value="character sheet";rw("profile").callback();
assert.equal(rw("id_strength").disabled,true);
assert.notEqual(rw("identity_projector").disabled,true); // User must still be able to select None.
console.log("ArcFace optional UI contract passed");
// Public Portrait facade has no legacy profile/recipe widgets to serialize.
class PublicFaceID {
  constructor() {
    this.size=[420,290];
    this.widgets=Object.entries({identity_projector:'None',id_strength:1,arcface_mode:'auto_adjust'})
      .map(([name,value])=>({name,value,options:{},inputEl:{}}));
  }
}
await extension.beforeRegisterNodeDef(PublicFaceID,{name:'SDMLXLTX2FaceIDConditioning'});
const publicFace=new PublicFaceID();publicFace.onNodeCreated();
const pf=name=>publicFace.widgets.find(w=>w.name===name);
assert.equal(pf('id_strength').disabled,true);
pf('identity_projector').value='projector.safetensors';pf('identity_projector').callback();
assert.equal(pf('id_strength').disabled,false);
pf('id_strength').value=2.5;pf('arcface_mode').value='disable';pf('arcface_mode').callback();
assert.equal(pf('id_strength').disabled,true);
const publicValues=publicFace.widgets.map(w=>w.value);
for(let i=0;i<5;i++)publicFace.onConfigure({widgets_values:publicValues});
assert.deepEqual(publicFace.widgets.map(w=>w.value),publicValues);
assert.deepEqual(publicFace.size,[420,290]);
assert.equal(publicFace.widgets.length,3);
assert.ok(publicFace.widgets.every(w=>!w.hidden));
console.log('Public FaceID conditioning: no Lab controls; ArcFace and saved values preserved');
class MSRReference {
  constructor() {
    this.widgets=Object.entries({profile:"author recipe",identity_projector:"None",id_strength:1,arcface_mode:"auto_adjust"})
      .map(([name,value])=>({name,value,options:{},inputEl:{}}));
  }
}
await extension.beforeRegisterNodeDef(MSRReference,{name:"SDMLXLTX2MSRReferenceLab"});
const msr=new MSRReference();msr.onNodeCreated();
const mw=name=>msr.widgets.find(x=>x.name===name);
const set=(name,value)=>{mw(name).value=value;mw(name).callback?.();};
set("identity_projector","projector.safetensors");
assert.equal(mw("id_strength").disabled,true);
set("profile","MSR + FaceID single person (experimental)");
assert.equal(mw("id_strength").disabled,false);
mw("id_strength").value=2.;set("arcface_mode","disable");
assert.equal(mw("id_strength").disabled,true);
set("arcface_mode","as_is");assert.equal(mw("id_strength").disabled,false);
assert.equal(mw("id_strength").value,2.);
msr.onConfigure();assert.equal(mw("arcface_mode").value,"as_is");
set("profile","MSR conditioning (experimental)");
assert.equal(mw("id_strength").disabled,true);
assert.notEqual(mw("identity_projector").disabled,true);
console.log("MSR hybrid optional ArcFace UI contract passed");
