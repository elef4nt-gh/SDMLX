import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';

let extension;
const source=fs.readFileSync(new URL('../web/js/sdmlx_msr_prompt.js',import.meta.url),'utf8');
vm.runInNewContext(source.replace(/^import .*\n/,''),{
  app:{registerExtension:e=>extension=e},setTimeout:fn=>fn(),
});
class Reference {
  constructor(value='') {
    this.widgets=[{name:'local_prompt',type:'customtext',value,options:{},element:{hidden:false}},{name:'profile',value:'author recipe'}];
    this.inputs=[{name:'positive',type:'mlx_conditioning',link:1},{name:'local_prompt',type:'STRING',link:null,widget:{name:'local_prompt'}}];
    this.size=[400,300];
  }
  isInputConnected(i){return this.inputs[i].link!=null;}
  addInput(name,type){this.inputs.push({name,type,link:null});}
  onConfigure(){this.configures=(this.configures??0)+1;}
}
await extension.beforeRegisterNodeDef(Reference,{name:'SDMLXLTX2MSRReferenceLab'});
const n=new Reference();n.onNodeCreated();
const w=n.widgets[0],slot=n.inputs[1];
assert.equal(w.type,'hidden');assert(w.options.hidden);assert.equal(slot.widget,undefined);
assert.equal(n.inputs.length,2);assert.equal(n.inputs[0].link,1);
// Old positional values restore before onConfigure. Preserve text and profile.
w.value='old action';n.onConfigure();assert.equal(w.type,'customtext');assert(!w.hidden);assert.equal(slot.widget.name,'local_prompt');
slot.link=0;n.onConnectionsChange();assert(w.hidden);assert.equal(slot.widget,undefined);assert.equal(w.value,'old action');
for(let i=0;i<5;i++){n.onConfigure();assert(w.hidden);assert.equal(n.inputs.length,2);}
assert.equal(n.widgets[1].value,'author recipe');assert.deepEqual(n.size,[400,300]);
slot.link=null;n.onConnectionsChange();assert.equal(w.type,'customtext');assert.equal(w.value,'old action');
slot.widgetId='promoted';slot.link=0;n.onConnectionsChange();assert(!w.hidden);assert(slot.widget);
const oldCanvas=new Reference();oldCanvas.inputs.pop();oldCanvas.onNodeCreated();
assert.equal(oldCanvas.inputs.length,2);assert.equal(oldCanvas.inputs[1].name,'local_prompt');
const saved=JSON.parse(JSON.stringify({values:n.widgets.map(w=>w.value),inputs:n.inputs}));
assert.equal(saved.values[0],'old action');assert.equal(saved.values[1],'author recipe');
// Size hooks do not replace value accessors or force stored node dimensions.
class Prompt {
  constructor(){this.widgets=['global_prompt','local_prompt'].map(name=>({name,value:name,options:{},element:{setAttribute(){}}}));this.size=[480,500];}
}
await extension.beforeRegisterNodeDef(Prompt,{name:'SDMLXMSRPrompt'});
const p=new Prompt();p.onNodeCreated();
assert.equal(p.widgets[0].options.getMinHeight(),100);assert.equal(p.widgets[0].options.getMaxHeight(),100);
assert.equal(p.widgets[1].options.getMinHeight(),200);assert.equal(p.widgets[1].options.getMaxHeight(),undefined);
p.onConfigure();assert.deepEqual(p.size,[480,500]);assert.equal(p.widgets[0].value,'global_prompt');
assert(source.includes('grid-template-rows: 100px minmax(200px, 1fr)'));
class Other {}
await extension.beforeRegisterNodeDef(Other,{name:'SDMLX_CLIPTextEncode'});
assert.equal(Other.prototype.onNodeCreated,undefined);
console.log('PASS: small/global + large/local, new compact socket, legacy text, link0/disconnect/reconfigure/promoted state, serialization and node-local scope.');
