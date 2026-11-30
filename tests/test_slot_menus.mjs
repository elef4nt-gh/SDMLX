import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import {test} from 'node:test';
const source=fs.readFileSync(new URL('../web/js/sdmlx_slot_menus.js',import.meta.url),'utf8')
 .replace(/^import .*;\n/gm,'').replace(/^export /gm,'');
function fixture({type='SDMLX_LoadImageScale',input=false,id='7'}={}) {
 const slot={name:'image'},handlers={},menus=[];
 const node={type,inputs:[slot],outputs:[slot],getInputPos:()=>[10,20],getOutputPos:()=>[30,40],
  getSlotInPosition:()=>({slot:0,[input?'input':'output']:slot})};
 const host={getAttribute:()=>id,closest:()=>null};
 const dot={getAttribute:()=>`${id}-${input?'in':'out'}-0`};
 const el={querySelector:()=>dot,closest:()=>host};
 const target={closest:()=>el};
 const canvas={graph:{getNodeById:x=>x===id.split(':').at(-1)?node:null},
  processContextMenu:(...args)=>menus.push(args)};
 const context={app:{canvas,registerExtension(){}},Number};
 vm.createContext(context);vm.runInContext(source,context);
 context.installSlotMenus({addEventListener:(type,handler)=>handlers[type]=handler});
 const send=(type,extra={})=>{
  const event={type,target,button:type==='contextmenu'?2:0,timeStamp:1000,
   preventDefault(){this.prevented=true},stopImmediatePropagation(){this.stopped=true},...extra};
  handlers[type](event);return event;
 };
 return {context,node,slot,canvas,host,dot,target,send,menus};
}
test('input and output use native menu with exact graph position',()=>{
 for(const input of [true,false]){const f=fixture({input});const e=f.send('contextmenu');
 assert.equal(f.menus[0][0],f.node);assert.equal(e.stopped,true);
 assert.equal(e.canvasX,input?10:30);assert.equal(e.canvasY,input?20:40);}
});
test('core nodes and normal/alt link gestures remain untouched',()=>{
 const core=fixture({type:'PreviewImage'});assert.equal(core.send('contextmenu').stopped,undefined);
 const f=fixture();for(const e of [{},{ctrlKey:true,altKey:true}])
 assert.equal(f.send('pointerdown',e).stopped,undefined);
 assert.equal(f.menus.length,0);
});
test('control click suppresses drag, opens once even with native contextmenu',()=>{
 const f=fixture();assert.equal(f.send('pointerdown',{ctrlKey:true}).stopped,true);
 assert.equal(f.menus.length,0);f.send('contextmenu',{ctrlKey:true});
 f.send('click',{ctrlKey:true,timeStamp:1100});assert.equal(f.menus.length,1);
 f.send('click',{ctrlKey:true,timeStamp:2000});assert.equal(f.menus.length,2);
});
test('active subgraph supported; ambiguous, ghost and stale slots fail closed',()=>{
 const f=fixture({id:'graph:7'});f.send('contextmenu');assert.equal(f.menus.length,1);
 f.host.closest=()=>({});assert.equal(f.send('contextmenu').stopped,undefined);f.host.closest=()=>null;
 f.node.getSlotInPosition=()=>({slot:1,output:f.slot});assert.equal(f.send('contextmenu').stopped,undefined);
 f.dot.getAttribute=()=> 'other-out-0';assert.equal(f.context.resolveSlotTarget(f.target),undefined);
});
