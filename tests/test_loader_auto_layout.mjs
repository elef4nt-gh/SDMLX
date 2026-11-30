// Execute real pinned frontend1.55.17 visibility, Advanced and sizing methods.
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import {layoutReference} from './frontend_layout_reference.mjs';

const {Reference,hasRows}=layoutReference(process.argv[2]);
let extension;
vm.runInNewContext(fs.readFileSync(new URL('../web/js/sdmlx_loader_auto.js',import.meta.url),'utf8')
  .replace(/^import .*\n/,''),{app:{registerExtension:e=>extension=e}});
class Loader extends Reference {
  constructor(value='auto') {
    super();this.title='Loader Universal';this.size=[420,220];this.inputs=[];
    this.outputs=Array.from({length:3},(_,i)=>({name:`output${i}`,type:'test'}));
    this.graph={setDirtyCanvas(){},incrementVersion(){}};
    this.widgets=Object.entries({ckpt_name:'package.sdmlx',memory_assist:'auto',source_contract:value})
      .map(([name,value])=>({name,value,type:'test',options:{},advanced:false,
        ...(hasRows?{visibility:{surfaces:{canvas:'shown',vueNode:'shown',panel:'shown'},
          suppression:{byExtension:false,byConnection:false}}}:{})}));
  }
  onNodeCreated(){
    this.created=(this.created??0)+1;
    this.widgets[0].callback=()=>{this.selected=(this.selected??0)+1;return 'selected';};
    return 'created';
  }
  onConfigure(){this.configured=(this.configured??0)+1;return 'configured';}
  get bodyHeight(){return this.size[1];}
  setSize(size){this.size=[...size];}
  getSlotFromWidget(widget){return this.inputs.find(i=>i.widget?.name===widget.name);}
  getWidgetFromSlot(slot){return this.widgets.find(w=>w.name===slot.widget?.name);}
  isInputConnected(i){return this.inputs[i]?.link!=null;}
  setDirtyCanvas(){}
  expandToFitContent(){this.computeSize();}
}
await extension.beforeRegisterNodeDef(Loader,{name:'SDMLX_CheckpointLoader'});
const hooked=Loader.prototype.onConfigure;
await extension.beforeRegisterNodeDef(Loader,{name:'SDMLX_CheckpointLoader'});
assert.equal(Loader.prototype.onConfigure,hooked,'idempotent registration');
for(const value of ['auto','LTX-2.5 Redgraft reference (Lab)','Krea 2 Raw','LTX-2 Base/Dev']) {
  const loader=new Loader(value);const values=loader.widgets.map(w=>w.value);
  assert.equal(loader.onNodeCreated(),'created');
  assert.equal(loader.created,1,'original callback retained');
  const source=loader.widgets[2];
  assert.equal(loader.hasAdvancedWidgets(),false,'no Advanced button');
  assert.equal(loader.isWidgetVisible(source),false);
  assert.equal(loader.getLayoutWidgets().length,2,'only checkpoint and memory controls');
  const minimum=loader.computeSize()[1];
  loader.toggleAdvanced();assert.equal(loader.showAdvanced,undefined,'native toggle is a no-op');
  for(const expanded of [false,true]) {
    loader.showAdvanced=expanded;
    assert.equal(loader.isWidgetVisible(source),false,'saved expanded state never exposes legacy selector');
    assert.equal(loader.computeSize()[1],minimum);
    if(hasRows)assert.equal(loader.isWidgetRowVisible(source),false);
  }
  assert.deepEqual(Object.values(source.options.surfaces),['never','never','never']);
  assert.notEqual(source.options.serialize,false,'legacy value still serialized');
  loader.inputs=[{name:'source_contract',widget:{name:'source_contract'},link:0}];
  assert.equal(loader.onConfigure(),'configured');
  assert.equal(loader.configured,1);
  assert.equal(loader.inputs[0].link,0,'old wired inputs are never deleted or rewired');
  assert.equal(loader.isWidgetVisible(source),false);
  for(const height of [220,300,500]) {
    loader.size=[420,height];
    for(let i=0;i<5;i++) {
      loader.onConfigure();
      const min=loader.computeSize();
      loader.setSize([Math.max(loader.size[0],min[0]),Math.max(loader.size[1],min[1])]);
      loader._arrangeWidgets(80);
      assert.deepEqual(loader.size,[420,height],'saved height stable across workflow changes');
    }
  }
  assert.deepEqual(loader.widgets.map(w=>w.value),values,'old explicit values/order retained, not forced to auto');
  assert.equal(loader.hasAdvancedWidgets(),false);
  const checkpoint=loader.widgets[0];
  assert.equal(checkpoint.callback(checkpoint.value),'selected');
  assert.equal(source.value,value,'same checkpoint retains saved recipe');
  checkpoint.value='another-checkpoint.safetensors';
  assert.equal(checkpoint.callback(checkpoint.value),'selected');
  assert.equal(source.value,'auto','new checkpoint cannot inherit an invisible legacy override');
  assert.equal(loader.selected,2,'checkpoint callbacks still execute exactly once');
}
class Unrelated extends Reference{}
const original=Unrelated.prototype.onConfigure;
await extension.beforeRegisterNodeDef(Unrelated,{name:'SDMLXFluxNativeLoader'});
assert.equal(Unrelated.prototype.onConfigure,original,'no unrelated node or global prototype changes');
console.log('PASS: automatic loader has two visible controls, no Advanced, legacy values/wires and saved heights preserved.');
