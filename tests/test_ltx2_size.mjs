import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
const code = readFileSync(new URL('../web/js/sdmlx_ltx2_size.js',import.meta.url),'utf8');
let ext, menu, menuOptions, selector, before=0, after=0;
const rect = {left:470, width:180, bottom:315};
vm.runInNewContext(code.replace(/^import .*;$/gm,'').replaceAll('export function','function'),{
  app:{registerExtension:e=>ext=e}, LiteGraph:{ContextMenu:class{constructor(values,options){menu=values;menuOptions=options;}}},
  CSS:{escape:String}, document:{querySelector(value){selector=value;return {getBoundingClientRect:()=>rect};}},
  MouseEvent:class{constructor(type,properties){Object.assign(this,properties);}}
});
const node={id:7,type:'SDMLX_LTX2Conditioning',widgets:[{name:'width',value:704},{name:'height',value:448}],
  graph:{beforeChange(){before++},afterChange(){after++}},
  addWidget(type,name,value,callback,options){const w={type,name,value,callback,options};this.widgets.push(w);return w;}};
ext.nodeCreated(node);ext.loadedGraphNode(node);
assert.equal(node.widgets.length,3);
const [w,h,b]=node.widgets;
assert.equal(b.serialize,false);assert.ok(!b.options.canvasOnly);b.callback();
assert.equal(selector,'[data-node-id="7"] [data-widget-name="Video size presets"] button');
assert.deepEqual([menuOptions.event.clientX,menuOptions.event.clientY],[560,315]);
const pointer={clientX:690,clientY:410};
b.callback(null,null,node,null,pointer);assert.equal(menuOptions.event,pointer);
assert.deepEqual(Array.from(menu,m=>m.content),['720p','1080p','1440p']);
for(const resolution of menu) for(const ratio of resolution.submenu.options){
  ratio.callback();assert.equal(w.value%64,0);assert.equal(h.value%64,0);
}
menu[1].submenu.options[0].callback();assert.deepEqual([w.value,h.value],[1920,1088]);
menu[1].submenu.options[1].callback();assert.deepEqual([w.value,h.value],[1088,1920]);
w.value=704; h.value=448;b.callback();assert(menu.every(r=>r.submenu.options.every(v=>!v.content.startsWith('✓'))));
node.inputs=[{widget:{name:'width'},link:0}];b.callback();assert.equal(menu[0].disabled,true);
assert.deepEqual([w.value,h.value],[704,448]);assert.equal(before,after);
