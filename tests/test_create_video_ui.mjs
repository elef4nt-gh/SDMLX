import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import { layoutReference } from './frontend_layout_reference.mjs';
const root=process.argv[2];
const {Reference,hasRows}=layoutReference(root);
let extension,always=false;
vm.runInNewContext(fs.readFileSync(new URL('../web/js/sdmlx_create_video.js',import.meta.url),'utf8').replace(/^import .*\n/,''),{
  app:{registerExtension:e=>extension=e,ui:{settings:{getSettingValue:()=>always}}},setTimeout:fn=>fn(),
});
class Video extends Reference {
  constructor(){super();this.title='Create Video';this.size=[360,200];this.inputs=[];this.outputs=[];this.graph={setDirtyCanvas(){}};
    this.widgets=Object.entries({fps:24,audio_enabled:true,upscale_enabled:false,upscale_by:1.5,upscale_method:'bicubic',bit_depth:'auto',color_space:'sRGB',codec:'none',upscale_model_name:'None'})
      .map(([name,value],i)=>({name,value,options:{advanced:i>=3}}));
  }
  get bodyHeight(){return this.size[1];}
  setSize(size){this.size=[...size];}
  isInputConnected(i){return this.inputs[i].link!=null;}
  getSlotFromWidget(w){return this.inputs.find(s=>s.widget?.name===w.name);}
  getWidgetFromSlot(s){return this.widgets.find(w=>w.name===s.widget?.name);}
  onConnectionsChange(){this.connections=(this.connections??0)+1;}
}
await extension.beforeRegisterNodeDef(Video,{name:'SDMLXCreateVideo'});
const n=new Video();n.onNodeCreated();
// Exercise native canvas admission and toggle, not direct showAdvanced writes.
n.graph.incrementVersion=()=>{};
n.setDirtyCanvas=()=>{};
n.expandToFitContent=()=>{ n.computeSize(); };
assert(n.hasAdvancedWidgets());
n.toggleAdvanced();assert.equal(n.showAdvanced,true);assert.equal(n.getLayoutWidgets().length,9);
n.toggleAdvanced();assert.equal(n.showAdvanced,false);assert.equal(n.getLayoutWidgets().length,3);
n.onConfigure();n.toggleAdvanced();assert.equal(n.showAdvanced,true);n.toggleAdvanced();
const widget=name=>n.widgets.find(w=>w.name===name);
assert(widget('upscale_by').disabled);assert(widget('upscale_method').disabled);
widget('upscale_enabled').value=true;widget('upscale_enabled').callback();assert(!widget('upscale_by').disabled);
widget('upscale_model_name').value='2x-fixture.pth';widget('upscale_model_name').callback();
assert(widget('upscale_by').disabled);assert(widget('upscale_method').options.disabled);
n.onConfigure();assert(widget('upscale_by').disabled);
widget('upscale_model_name').value='None';widget('upscale_model_name').callback();assert(!widget('upscale_by').disabled);
assert.equal(widget('upscale_by').value,1.5);assert.equal(widget('upscale_method').value,'bicubic');
widget('upscale_enabled').value=false;widget('upscale_enabled').callback();assert(widget('upscale_by').disabled);
assert.deepEqual(Array.from(n.getLayoutWidgets(),w=>w.name),['fps','audio_enabled','upscale_enabled']);
for(const height of [160,200,350]) {
  n.size=[420,height];
  for(let i=0;i<5;i++) {
    n.onConfigure();const minimum=n.computeSize();
    n.setSize([Math.max(n.size[0],minimum[0]),Math.max(n.size[1],minimum[1])]);
    n._arrangeWidgets(20);assert.deepEqual(n.size,[420,height]);
  }
}
n.showAdvanced=true;assert.equal(n.getLayoutWidgets().length,9);
n.showAdvanced=false;always=true;assert.equal(n.getLayoutWidgets().length,9);always=false;
n.inputs=[{widget:{name:'upscale_by'},link:0}];assert(n.isWidgetVisible(widget('upscale_by')));
n.inputs[0].link=null;n.inputs[0].widgetId='promoted';assert(n.isWidgetVisible(widget('upscale_by')));
widget('upscale_by').options.hidden=true;assert(!n.isWidgetVisible(widget('upscale_by')));
if(hasRows) {
  const w=widget('upscale_by');delete w.options.hidden;w.hidden=true;
  w.visibility={surfaces:{canvas:'shown',vueNode:'advanced',panel:'advanced'},
    suppression:{byExtension:false,byConnection:true}};
  assert(!n.isWidgetVisible(w));assert(n.isWidgetRowVisible(w));
  assert(n.getLayoutWidgets().includes(w));
  w.visibility.suppression.byExtension=true;assert(!n.isWidgetRowVisible(w));
}
n.onConnectionsChange();assert.equal(n.connections,1);
class Other {}
await extension.beforeRegisterNodeDef(Other,{name:'CreateVideo'});
assert.equal(Other.prototype.onNodeCreated,undefined);
console.log('PASS: dropdown/off precedence, saved values, three visible controls, real folded workflow-load sizing, Advanced/global/linked/promoted/hidden exceptions and node-local scope.');
