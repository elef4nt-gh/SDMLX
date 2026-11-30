import { withFileMenu, markCanvasFileMenu } from "../web/js/lib/selected_file.js";
import { fitWidgetText } from "../web/js/lib/path_label.js";
// DOM event/lifecycle contract: same menu entrypoint for existing rows and Add.
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';

class Element {
  constructor(tag) { this.tagName=tag; this.listeners={}; this.children=[]; this.dataset={}; this.isConnected=true; }
  addEventListener(type, fn) { (this.listeners[type]??=[]).push(fn); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children=children; }
  setAttribute(name,value) { this[name]=value; }
  focus() {}
  getBoundingClientRect() { return {left:42,bottom:84}; }
  fire(type, properties={}) {
    const event={type,button:0,detail:1,preventDefault(){this.prevented=true;},stopPropagation(){},...properties};
    for(const fn of this.listeners[type]??=[]) fn(event);
    return event;
  }
}
let extension, menu, calls=0, unblock;
// Match the actual backend schema: MULTI_LORA_NONE is the empty string.
const files=['','folder/first.safetensors','folder/second.safetensors'];
assert.match(fs.readFileSync(new URL('../nodes.py',import.meta.url),'utf8'), /^MULTI_LORA_NONE = ""$/m);
const graph={};
const app={registerExtension:e=>extension=e,canvas:{graph,ds:{scale:1}}};
const document={querySelectorAll:()=>[],createElement:tag=>new Element(tag),getElementById:()=>true};
const LiteGraph={ContextMenu:class {constructor(values,options){menu={values,...options,marked:[]};
  this.root={querySelectorAll:()=>values.map(value=>({value,classList:{add(){menu.marked.push(value);}}}))};
  calls++;}}};
const context=vm.createContext({withFileMenu,markCanvasFileMenu,app,fitWidgetText,document,LiteGraph,console,window:{},
  MouseEvent:class {constructor(type,options){Object.assign(this,{type},options);}},
  setTimeout:fn=>fn(),api:{fetchApi:async()=>{
    if(unblock) await new Promise(resolve=>unblock.push(resolve));
    return {json:async()=>({SDMLX_MultiLoraLoader:{input:{required:{lora_1:[files]}}}})};
  }},
});
const source=fs.readFileSync(new URL('../web/js/sdmlx_multi_lora.js',import.meta.url),'utf8');
vm.runInContext(source.replace(/^import .*\n/gm,''),context);
class Multi {
  constructor() {
    this.graph=graph; this.inputs=[]; this.size=[360,200];
    this.widgets=[{name:'slot_count',value:1,type:'number'},{name:'enabled',value:true,type:'toggle'}];
    for(let i=1;i<=12;i++) this.widgets.push(
      {name:`enabled_${i}`,value:true,type:'toggle'},
      {name:`lora_${i}`,value:i===1?files[1]:'',type:'combo',options:{values:files}},
      {name:`strength_${i}`,value:.73,type:'number'});
  }
  addDOMWidget(name,type,element,options) { const w={name,type,element,options};this.widgets.push(w);return w; }
  setDirtyCanvas() {}
}
await extension.beforeRegisterNodeDef(Multi,{name:'SDMLX_MultiLoraLoader'});
const flush=()=>new Promise(resolve=>setImmediate(resolve));
const widget=(n,name)=>n.widgets.find(w=>w.name===name);
const select=n=>widget(n,'sdmlx_lora_row_1').element.children[1].children[0];
const n=new Multi();n.onNodeCreated();await flush();
const names=n.widgets.map(w=>w.name);
const pick=select(n);
assert(pick.fire('pointerdown').prevented);
assert(pick.fire('mousedown').prevented);
assert.equal(calls,0,'pointer/mouse down only suppress native popup');
assert(pick.fire('click').prevented);await flush();
assert.equal(calls,1);
assert.deepEqual(Array.from(menu.values),files);
assert.deepEqual(menu.marked,[files[1]]);
menu.callback(files[2]);await flush();
assert.equal(widget(n,'lora_1').value,files[2],'preserve full path');
assert.equal(widget(n,'strength_1').value,.73);
assert(pick.title.startsWith(files[2]));
assert.equal(widget(n,'sdmlx_lora_row_1').element.children[1].children[1].children[0].textContent,files[2]);
assert.deepEqual(n.widgets.map(w=>w.name),names);
for(const key of ['Enter',' ','ArrowDown','ArrowUp']) {
  const before=calls; assert(pick.fire('keydown',{key}).prevented);await flush();
  assert.equal(calls,before+1);assert.equal(menu.event.clientX,42);assert.equal(menu.event.clientY,84);
}
assert(!pick.fire('keydown',{key:'Tab'}).prevented);
assert(!pick.fire('pointerdown',{button:2}).prevented,'right-click removal unaffected');
assert(!pick.fire('click',{ctrlKey:true}).prevented,'control-click removal unaffected');
let before=calls;pick.fire('keydown',{key:'Enter',repeat:true});await flush();assert.equal(calls,before);
// Renderer/configure refresh must not lose listeners or duplicate menus.
n.onConfigure({size:[480,400]});await flush();
pick.fire('click');await flush();assert.equal(calls,before+1);
assert.equal(select(n),pick);
// Do not cache a pre-extension constructor: rgthree may wrap it later.
const previous=LiteGraph.ContextMenu;let lateCalls=0;
LiteGraph.ContextMenu=class extends previous {constructor(...args){super(...args);lateCalls++;}};
pick.fire('click');await flush();assert.equal(lateCalls,1);
widget(n,'sdmlx_add_lora').element.children[0].fire('click');await flush();assert.equal(lateCalls,2);
// Stale menus cannot mutate after disable or workflow change.
widget(n,'enabled').value=false;menu.callback(files[2]);
assert.equal(widget(n,'lora_2').value,'');
before=calls;assert(!pick.fire('click').prevented);await flush();assert.equal(calls,before);
widget(n,'enabled').value=true;
pick.fire('click');await flush();const old=widget(n,'lora_1').value;
app.canvas.graph={};menu.callback(files[1]);assert.equal(widget(n,'lora_1').value,old);
app.canvas.graph=graph;
unblock=[];before=calls;pick.fire('click');await flush();app.canvas.graph={};
for(const resolve of unblock)resolve();unblock=null;await flush();assert.equal(calls,before,'ignore delayed menu on old workflow');
app.canvas.graph=graph;
pick.isConnected=false;pick.fire('click');await flush();assert.equal(calls,before);
pick.isConnected=true;
// Remove a middle slot, then serialize/queue repeatedly: every submitted value
// must belong to the backend combo, including hidden slots beyond slot_count.
const removed=new Multi();removed.onNodeCreated();await flush();
widget(removed,'slot_count').value=8;
for(let i=1;i<=8;i++) widget(removed,`lora_${i}`).value=files[1];
removed.onConfigure({size:[480,500]});await flush();
const beforeRemoval=removed.widgets.filter(w=>w.serialize!==false).map(w=>[w.name,w.value]);
widget(removed,'sdmlx_lora_row_7').element.fire('contextmenu');
assert.equal(menu.values[0].content,'Remove LoRA');menu.values[0].callback();
assert.equal(widget(removed,'lora_7').value,'','right-click must emit the backend empty sentinel');
assert(widget(removed,'sdmlx_lora_row_7').element.hidden);
for(const [name,value] of beforeRemoval) if(name!=='lora_7') assert.equal(widget(removed,name).value,value);
const submit=n=>{
  const values=Object.fromEntries(n.widgets.filter(w=>w.serialize!==false).map(w=>[w.name,w.value]));
  for(let i=1;i<=12;i++) assert(files.includes(values[`lora_${i}`]),`invalid submitted lora_${i}`);
  return values;
};
for(let run=0;run<3;run++) assert.equal(submit(removed).lora_7,'');
const saved=submit(removed), restored=new Multi();
for(const w of restored.widgets) if(w.name in saved) w.value=saved[w.name];
restored.onConfigure({size:[480,500]});await flush();assert.equal(submit(restored).lora_7,'');
widget(restored,'sdmlx_add_lora').element.children[0].fire('click');await flush();
menu.callback(files[2]);await flush();assert.equal(submit(restored).lora_7,files[2]);
// Repair already-saved invalid None aliases even before an async refresh returns.
for(const legacy of ['None','none',null,undefined]) {
  const old=new Multi();widget(old,'lora_7').value=legacy;
  unblock=[];old.onConfigure({size:[480,500]});
  assert.equal(submit(old).lora_7,'','configure must repair legacy empty values synchronously');
  for(const resolve of unblock)resolve();unblock=null;await flush();
  assert(!widget(old,'lora_7').options.values.includes('None'),'refresh must not preserve invalid None as a missing file');
}
const missing=new Multi();widget(missing,'lora_7').value='missing/real-file.safetensors';
missing.onConfigure({size:[480,500]});await flush();
assert.equal(widget(missing,'lora_7').value,'missing/real-file.safetensors','do not silently drop real unavailable files');
assert(widget(missing,'lora_7').options.values.includes('missing/real-file.safetensors'));
// Native selector remains a fallback if ContextMenu is unavailable.
LiteGraph.ContextMenu=null;assert(!pick.fire('pointerdown').prevented);assert(!pick.fire('click').prevented);
pick.value=files[1];pick.fire('change');assert.equal(widget(n,'lora_1').value,files[1]);
console.log('PASS: Multi LoRA menus — pointer/keyboard, full paths, refresh/configure, late extension, Add, disabled/stale graphs and native fallback');
