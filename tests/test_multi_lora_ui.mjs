import { withFileMenu, markCanvasFileMenu } from "../web/js/lib/selected_file.js";
import { fitWidgetText } from "../web/js/lib/path_label.js";
// Reproduce Nodes 2.0 WidgetLegacy's separate canvases, without model loading.
import fs from "node:fs";
import vm from "node:vm";
import assert from "node:assert/strict";
let extension, promptValue, chooser;
const app = {
  registerExtension: value => extension = value,
  canvas: {editor_alpha:1, prompt:(_label,_value,callback) => callback(promptValue)},
};
const source = fs.readFileSync(new URL("../web/js/sdmlx_multi_lora.js", import.meta.url), "utf8");
vm.runInNewContext(source.replace(/^import .*\n/gm,""), {
  document:{querySelectorAll:()=>[]}, withFileMenu, markCanvasFileMenu, app, fitWidgetText, api:{fetchApi:async()=>({json:async()=>({SDMLX_MultiLoraLoader:{
    input:{required:{lora_1:[["","fixture.safetensors","other.safetensors"]]}}
  }})})}, console, setTimeout:fn=>fn(),
  LiteGraph:{NODE_WIDGET_HEIGHT:20,ContextMenu:class {constructor(_values,options){chooser=options;}}},
});
class Multi {
  constructor() {
    this.inputs=[]; this.size=[300,100];
    this.widgets=[{name:"slot_count",value:1,type:"number"},{name:"enabled",value:true,type:"toggle"}];
    for(let i=1;i<=12;i++) this.widgets.push(
      {name:`enabled_${i}`,value:true,type:"toggle"},
      {name:`lora_${i}`,value:i===1?"fixture.safetensors":"",type:"combo",options:{}},
      {name:`strength_${i}`,value:1,type:"number"});
  }
  addCustomWidget(widget){this.widgets.push(widget);}
  setDirtyCanvas(){this.canvasDirties=(this.canvasDirties||0)+1;}
}
await extension.beforeRegisterNodeDef(Multi,{name:"SDMLX_MultiLoraLoader"});
const w=(node,name)=>node.widgets.find(widget=>widget.name===name);
const mount=(row,node,y=1)=>{
  const paint={text:[],count:0};
  const ctx=new Proxy({measureText:s=>({width:s.length*5}),
    fillText:s=>paint.text.push(String(s))}, {
    get:(target,key)=>key in target?target[key]:()=>{},
    set:(target,key,value)=>(target[key]=value,true),
  });
  // v1.53.10 WidgetLegacy.vue binds this callback to its private canvas.
  row.triggerDraw=()=>{paint.count++;paint.text=[];row.draw(ctx,node,300,y,24);};
  row.triggerDraw();
  return paint;
};
const click=(row,node,region)=>{
  const [x,y,width,height]=row.sdmlxBounds[region];
  row.mouse({type:"pointerdown"},[x+width/2,y+height/2],node);
};
const n=new Multi();n.onNodeCreated();
// WidgetLegacy uses zoomed getBoundingClientRect width for drawing, but
// processWidgetClick forwards unscaled offsetX/Y. Reproduce that mismatch.
for (const zoom of [.5,.75,1,1.5,2]) {
  const zoomNode=new Multi();zoomNode.onNodeCreated();
  const zoomRow=w(zoomNode,'sdmlx_lora_row_1');
  const rect={left:100,top:80,width:300*zoom,height:26*zoom};
  const surface={width:rect.width*2,height:52,getBoundingClientRect:()=>rect};
  const ctx=new Proxy({canvas:surface,getTransform:()=>({a:2,b:0,c:0,d:2,e:0,f:0}),
    measureText:s=>({width:s.length*5})},{get:(o,k)=>k in o?o[k]:()=>{},set:(o,k,v)=>(o[k]=v,true)});
  zoomRow.triggerDraw=()=>zoomRow.draw(ctx,zoomNode,rect.width,1,24);
  zoomRow.triggerDraw();
  const nativeClick=(region,type='pointerdown')=>{
    const [x,y,width,height]=zoomRow.sdmlxBounds[region];
    const drawnX=x+width/2, drawnY=y+height/2;
    const clientX=rect.left+drawnX, clientY=rect.top+drawnY*zoom;
    zoomRow.mouse({type,target:surface,clientX,clientY},[drawnX/zoom,drawnY],zoomNode);
  };
  nativeClick('strengthInc');
  assert.equal(w(zoomNode,'strength_1').value,1.05,`Nodes2 arrow hit fails at zoom ${zoom}`);
  nativeClick('strengthInc','pointerup');
  assert.equal(w(zoomNode,'strength_1').value,1.05); // no double increment
  nativeClick('strengthDec');
  assert.equal(w(zoomNode,'strength_1').value,1);
  promptValue='0.73'; nativeClick('strengthValue');
  assert.equal(w(zoomNode,'strength_1').value,.73);
  nativeClick('strengthInc');
  assert.equal(w(zoomNode,'strength_1').value,.78); // no snapping to .05 grid
}
const row=w(n,"sdmlx_lora_row_1"), paint=mount(row,n);
const order=n.widgets.map(widget=>widget.name);
click(row,n,"strengthInc");
assert.equal(w(n,"strength_1").value,1.05);
assert(paint.text.includes("1.05"));
click(row,n,"strengthDec");
assert.equal(w(n,"strength_1").value,1);
assert(paint.text.includes("1"));
promptValue="0.7";click(row,n,"strengthValue");
assert.equal(w(n,"strength_1").value,.7);
assert(paint.text.includes("0.7"));
promptValue="invalid";click(row,n,"strengthValue");
assert.equal(w(n,"strength_1").value,.7);
promptValue="99";click(row,n,"strengthValue");
assert.equal(w(n,"strength_1").value,4);
assert(paint.text.includes("4"));
promptValue="-99";click(row,n,"strengthValue");
assert.equal(w(n,"strength_1").value,-4);
const beforeToggle=paint.count;
click(row,n,"toggle");
assert.equal(w(n,"enabled_1").value,false);
assert(paint.count>beforeToggle);
const beforeGlobal=paint.count;
w(n,"enabled").value=false;w(n,"enabled").callback(false);
assert(paint.count>beforeGlobal);
click(row,n,"strengthInc");
assert.equal(w(n,"strength_1").value,-4);
w(n,"enabled").value=true;w(n,"enabled").callback(true);
click(row,n,"lora");
await new Promise(resolve=>setImmediate(resolve));
chooser.callback("other.safetensors");
assert(paint.text.includes("other.safetensors"));
assert.deepEqual(n.widgets.map(widget=>widget.name),order);
// Same original backing fields/order serialize; custom canvases do not.
const persisted=n.widgets.filter(widget=>widget.serialize!==false).map(widget=>widget.value);
const restored=new Multi();
restored.widgets.forEach((widget,i)=>widget.value=persisted[i]);
restored.onConfigure({size:[300,150]});
const restoredPaint=mount(w(restored,"sdmlx_lora_row_1"),restored);
assert.equal(w(restored,"strength_1").value,-4);
assert.equal(w(restored,"enabled_1").value,false);
assert(restoredPaint.text.includes("other.safetensors"));
assert.equal(w(restored,"strength_1").type,"hidden");
// Classic Canvas has no triggerDraw: original node-relative hit areas still work.
const classic=new Multi();classic.onNodeCreated();
const classicRow=w(classic,"sdmlx_lora_row_1");mount(classicRow,classic,80);
delete classicRow.triggerDraw;
click(classicRow,classic,"strengthInc");
assert.equal(w(classic,"strength_1").value,1.05);
console.log("Multi LoRA: Nodes2 repaint, numeric entry/clamps, toggles, selection, serialization and classic Canvas passed.");

const fullPath="archive/deeply/nested/duplicates/final-12step.safetensors";
w(classic,"lora_1").value=fullPath;
const narrowPaint=mount(classicRow,classic);
assert(narrowPaint.text.some(text=>text.startsWith("…") && text.endsWith("12step.safetensors")));
assert.equal(classicRow.tooltip,fullPath);
assert.equal(w(classic,"lora_1").value,fullPath);
