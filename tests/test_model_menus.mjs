import { withFileMenu, markCanvasFileMenu } from "../web/js/lib/selected_file.js";
import { fitWidgetText } from "../web/js/lib/path_label.js";
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import { test } from 'node:test';

const source = readFileSync(new URL('../web/js/sdmlx_model_menus.js', import.meta.url), 'utf8')
  .replace(/^import .*;\n/gm, '');
function fixture({ type = 'SDMLX_LoraLoader', name = 'lora_name', values = ['A/shared.safetensors','B/shared.safetensors'] } = {}) {
  let extension, menu;
  const marked = new Set();
  const handlers = {};
  const widget = { name, type:'combo', value:values[0], options:{ values }, callback(v) { this.called=v; } };
  const graph = { getNodeById(id) { return id === '4' ? node : null; }, incrementVersion() {} };
  const node = { type, id:4, graph, widgets:[widget], inputs:[] };
  const app = { canvas:{ graph, ds:{scale:.7} }, registerExtension(e) { extension=e; } };
  const context = { withFileMenu, markCanvasFileMenu, app, fitWidgetText, MutationObserver: class {observe(){}}, document:{ head:{append(){}}, createElement(){return {};}, querySelectorAll(){return [];}, addEventListener(t,cb) {handlers[t]=cb;} },
    LiteGraph:{ ContextMenu:function(values,options) { this.root={querySelectorAll:()=>values.map(value=>({value,classList:{add(){marked.add(value);}}}))};
      menu={values,options}; } },
    window:{}, MouseEvent:class {constructor(type,opts){Object.assign(this,{type},opts);}} };
  vm.runInNewContext(source+'\nglobalThis.testAPI={markNode,valuesFor,resolveTarget};',context);
  extension.nodeCreated(node); extension.setup();
  const host = { getAttribute(){return 'graph:4';}, closest(){return null;} };
  const parent = {};
  const button = { disabled:false, parentElement:parent,
    getAttribute(n){ return n==='aria-label' ? widget.label||widget.name : null; },
    contains(t){return t===button;}, getBoundingClientRect(){return {left:10,bottom:30};},
    closest(selector){return selector==='button'?button:row;} };
  const row = {querySelector(){return button;},closest(){return host;}};
  function fire(type='click',extra={}) {
    const event={type,button:0,target:button,preventDefault(){this.prevented=true;},stopImmediatePropagation(){this.stopped=true;},...extra};
    handlers[type](event); return event;
  }
  return { marked, context, app, node, widget, button, parent, fire, extension, get menu(){return menu;} };
}
test('native click, arrow and keyboard open current ContextMenu; full paths/callback retained',()=>{
  const f=fixture();
  assert.equal(f.fire('pointerdown').prevented,true); assert.equal(f.menu,undefined);
  assert.equal(f.fire().prevented,true); assert.deepEqual(f.menu.values,f.widget.options.values);
  f.menu.options.callback('B/shared.safetensors');
  assert.equal(f.widget.value,'B/shared.safetensors'); assert.equal(f.widget.called,f.widget.value);
  assert.equal(f.menu.options.scale,1);
  const arrow={parentElement:f.parent,closest(s){return s==='button'?this:f.button.closest(s);}};
  assert.equal(f.fire('click',{target:arrow}).prevented,true);
  assert.equal(f.fire('keydown',{key:'Enter'}).prevented,true);
  assert.equal(f.menu.options.event.clientY,30);
});
test('BaseWidget.setValue is used rather than double-calling callbacks',()=>{
  const f=fixture(); let calls=0;
  f.widget.setValue=(v,o)=>{calls++; assert.equal(o.node,f.node); f.widget.value=v;};
  f.fire(); f.menu.options.callback('B/shared.safetensors');
  assert.equal(calls,1);assert.equal(f.widget.called,undefined);
});
test('dynamic options refresh on open and reject stale/deleted choices',()=>{
  const f=fixture();let values=['new/model.gguf'];f.widget.options.values=()=>values;
  f.fire();assert.deepEqual(f.menu.values,values);
  values=[];f.menu.options.callback('new/model.gguf');assert.equal(f.widget.called,undefined);
});
test('unrelated nodes and ordinary settings keep native menus',()=>{
  for(const opts of [{type:'Other_LoraLoader'}, {name:'sampler_name',values:['euler','heun']}, {name:'source_contract',values:['auto','dev']}]) {
    const f=fixture(opts);assert.equal(f.fire().prevented,undefined);
  }
});
test('disabled, linked, ambiguous and unavailable widgets are not intercepted',()=>{
  const f=fixture(); f.button.disabled=true;assert.equal(f.fire().prevented,undefined);
  f.button.disabled=false;f.widget.disabled=true;assert.equal(f.fire().prevented,undefined);
  f.widget.disabled=false;f.node.inputs=[{widget:{name:'lora_name'},link:7}];assert.equal(f.fire().prevented,undefined);
  f.node.inputs=[];f.node.widgets.push({...f.widget});assert.equal(f.fire().prevented,undefined);
  f.node.widgets.pop();f.widget.options.values=[];assert.equal(f.fire().prevented,undefined);
});
test('modifier/right-click/non-opening keys retain native behavior',()=>{
  const f=fixture();for(const extra of [{button:2},{ctrlKey:true},{metaKey:true},{shiftKey:true}]) assert.equal(f.fire('click',extra).prevented,undefined);
  assert.equal(f.fire('keydown',{key:'Tab'}).prevented,undefined);
});
test('model folders without suffix, unknown file-selector names and promoted metadata',()=>{
  const f=fixture({name:'text_encoder_name',values:['models/package']});assert.equal(f.fire().prevented,true);
  const g=fixture({name:'adapter_choice',values:['folder/file.safetensors']});assert.equal(g.fire().prevented,true);
  g.node.type='subgraph-id';g.widget.label='My adapter';assert.equal(g.fire().prevented,true);
});
test('menu does not write after switching workflows',()=>{
  const f=fixture();f.fire();f.app.canvas.graph={};f.menu.options.callback('B/shared.safetensors');assert.equal(f.widget.called,undefined);
});
test('canvas uses available pixels and exposes the current path on hover for all width policies',()=>{
  for(const policy of ['truncateWidgetTextEvenly','truncateWidgetValuesFirst','valueFirst']) {
    const f=fixture({name:'package_name',values:['archive/nested/shared/01-test.sdmlx','other/nested/shared/01-test.sdmlx']});
    f.context.LiteGraph[policy]=true;
    Object.assign(f.widget,{
      constructor:{margin:15,labelValueGap:5}, displayName:'Package', tooltip:'Select a file'
    });
    let shown;
    f.widget.drawTruncatingText=function(){shown=this._displayValue;};
    Object.defineProperty(f.widget,'_displayValue',{get(){return this.value;}});
    f.extension.loadedGraphNode(f.node);
    const ctx={measureText:s=>({width:Array.from(s).length*5})};
    for(const path of f.widget.options.values) {
      f.widget.value=path;
      f.widget.drawTruncatingText({ctx,width:205});
      assert(shown.startsWith('…') && shown.endsWith('test.sdmlx'),shown);
      assert.equal(f.widget.tooltip,path+'\nSelect a file');
      assert.equal(f.widget.value,path);
      f.widget.drawTruncatingText({ctx,width:500});assert.equal(shown,path);
    }
  }
});

test('the open checkpoint menu marks the exact path, including after a change',()=>{
  const f = fixture({type:'SDMLX_CheckpointLoader', name:'ckpt_name'});
  f.fire(); assert.deepEqual([...f.marked], ['A/shared.safetensors']);
  f.menu.options.callback('B/shared.safetensors');
  f.marked.clear(); f.fire(); assert.deepEqual([...f.marked], ['B/shared.safetensors']);
});
test('rgthree may return an empty wrapper and create new folder rows on each open', async()=>{
  const item = path => ({content:'same.safetensors', rgthree_originalValue:path});
  const a = item('A/deep/same.safetensors'), b = item('B/deep/same.safetensors');
  const row = value => ({value,classList:new Set()});
  const menu = rows => ({querySelectorAll:()=>rows});
  const oldRow = row(b), roots = [menu([oldRow])];
  const calls=[];
  const folder = child => row({submenu:{options:[child]}, callback(...args){calls.push(args);return true;}});
  const top=[folder(a),folder(b)];
  const result=withFileMenu({querySelectorAll:()=>roots}, b.rgthree_originalValue, ()=>{
    roots.push(menu(top));return {};
  });
  assert.deepEqual(result,{});
  assert.equal(oldRow.classList.size,0);assert.equal(top[0].classList.size,0);
  assert(top[1].classList.has('sdmlx-selected-folder'));
  const deep=folder(b), leaf=row(b);
  async function open(parentRow, child) {
    const parent={};
    assert.equal(parentRow.value.callback(null,null,null,parent),true);
    parent.current_submenu={root:menu([child])};
    await Promise.resolve();
    assert.equal(calls.at(-1)[3],parent);
  }
  await open(top[1],deep);assert(deep.classList.has('sdmlx-selected-folder'));
  await open(deep,leaf);assert(leaf.classList.has('sdmlx-selected-file'));
  assert.equal(b.content,'same.safetensors');
});

function patchFixture() {
  const values = ['None', 'SFT / four steps', 'Portrait', 'Turbo 2.1'];
  const f = fixture({type: 'SDMLX_KSampler', name: 'speed_patch', values});
  function register(name, field, values, metadata) {
    f.extension.beforeRegisterNodeDef(null, {name, input: {required: {[field]: [values, metadata]}}});
  }
  register(f.node.type, 'speed_patch', values, {
    sdmlxPatchFamilies: {'SFT / four steps': 'moss-image', Portrait: 'sdxl', 'Turbo 2.1': 'qwen21'},
  });
  const options = {'sdmlx/a/model.sdmlx': 'moss-image', 'sdmlx/b/model.sdmlx': 'qwen21'};
  const checkpoint = {name: 'ckpt_name', value: Object.keys(options)[0]};
  const loader = {type:'SDMLX_CheckpointLoader', widgets:[checkpoint]};
  register(loader.type, checkpoint.name, Object.keys(options), {sdmlxPackageFamilies: options});
  const rack = {type:'SDMLX_MultiLoraLoader', inputs:[{type:'sdmlx_model'}], getInputNode:()=>loader};
  const reroute = {type:'Reroute', inputs:[{type:'*'}], getInputNode:()=>rack};
  f.node.inputs = [{type:'sdmlx_model'}, {type:'mlx_clip'}];
  f.node.getInputNode = index => index === 0 ? reroute : undefined;
  return {f, checkpoint, loader, rack};
}

test('family follows the live loader through Multi-LoRA and reroute, before any run', () => {
  const {f, checkpoint, loader} = patchFixture();
  function open() { assert.equal(f.fire().prevented, true); return f.menu.values; }
  let rows = open();
  assert.deepEqual(Array.from(rows, r=>r.title), ['✓ None','MOSS Image','SFT / four steps','SDXL','Qwen Image 2.1']);
  rows.at(-1).submenu.options[0].callback();
  assert.equal(f.widget.called,'Turbo 2.1');
  checkpoint.value='sdmlx/b/model.sdmlx';
  assert.equal(open()[2].title,'✓ Turbo 2.1');
  f.node.getInputNode=()=>loader;
  assert.equal(open()[1].title,'Qwen Image 2.1');
  for (const fallback of [
    ()=>{checkpoint.value='raw_moss-image.safetensors';},
    ()=>{checkpoint.value='sdmlx/b/model.sdmlx';loader.inputs=[{widget:{name:'ckpt_name'},link:1}];},
    ()=>{f.node.getInputNode=()=>f.node;},
    ()=>{f.node.getInputNode=()=>null;},
  ]) {
    fallback(); rows=open();
    assert.equal(rows.filter(r=>r.submenu).length,3);
    assert.equal(rows.flatMap(r=>r.submenu?.options ?? [r]).length,4);
  }
});

test('canvas opens the same grouped menu and keeps the native arrows', () => {
  const {f}=patchFixture(); let arrows=0;
  Object.assign(f.node, {pos:[0,0],size:[300,120]});
  Object.assign(f.widget, {width:220,onClick:()=>{arrows++;}});
  f.extension.loadedGraphNode(f.node);
  const click=canvasX=>f.widget.onClick({node:f.node,e:{canvasX},canvas:f.app.canvas});
  click(20);click(205);assert.equal(arrows,2);
  click(100);assert.equal(f.menu.values[1].title,'MOSS Image');
  f.node.inputs.push({widget:{name:'speed_patch'}, link:42});
  f.menu.values[2].callback();assert.equal(f.widget.called,undefined);
});
