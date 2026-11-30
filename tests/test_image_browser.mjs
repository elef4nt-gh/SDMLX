import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import {test} from 'node:test';
const source=fs.readFileSync(new URL('../web/js/sdmlx_image_browser.js',import.meta.url),'utf8')
 .replace(/^import .*;\n/gm,'').replace(/^export /gm,'');
class Element {
  constructor(tag){ this.tag=tag;this.children=[];this.handlers={};this.value='';this.open=false;this.textContent=''; }
  append(...children){for(const child of children){this.children.push(child);child.parent=this;}}
  get parentNode(){return this.parent;}
  replaceChildren(){this.children=[];}
  setAttribute(k,v){this[k]=v;}
  removeAttribute(k){delete this[k];}
  addEventListener(k,f){(this.handlers[k]??=[]).push(f);}
  removeEventListener(k,f){this.handlers[k]=(this.handlers[k]||[]).filter(fn=>fn!==f);}
  emit(k){return Promise.all((this.handlers[k]||[]).map(f=>f({})));}
  showModal(){this.open=true;}
  close(){this.open=false;this.emit('close');}
  remove(){if(this.parent)this.parent.children=this.parent.children.filter(c=>c!==this);this.parent=null;}
  focus(){}
}
function fixture(fetchApi=async()=>({ok:true,json:async()=>({directories:[],images:[],total:0,warnings:[]})})){
 const document={body:new Element('body'),createElement:tag=>new Element(tag)};
 const calls=[],storage={};
 const context={document,localStorage:{getItem:k=>storage[k]??null,setItem:(k,v)=>{storage[k]=String(v);}},app:{registerExtension(e){context.extension=e;}},
  api:{fetchApi:(...args)=>{calls.push(args);return fetchApi(...args);},apiURL:p=>`/prefix${p}`},
  Symbol,URLSearchParams,AbortController,setTimeout,clearTimeout,console,
  LiteGraph:{ContextMenu:function(values,options){context.menu={values,options};}},
  MouseEvent:class {constructor(type,options){Object.assign(this,{type},options);}},window:{}};
 vm.createContext(context); vm.runInContext(source,context);return {...context,calls,storage,get menu(){return context.menu;}};
}
function node(kind='plain',type='SDMLX_LoadImageAdvanced'){
 const state={value:'old.png'},calls=[];
 let widget;
 if(kind==='inherited'){
  class Widget{get value(){return state.value;} set value(v){state.value=v;}}
  widget=new Widget();
 }else if(kind==='own'){
  widget={};Object.defineProperty(widget,'value',{get:()=>state.value,set:v=>{state.value=v;}});
 }else widget={value:state.value};
 Object.assign(widget,{name:'image',options:{values:['old.png']},callback(v){calls.push(['callback',v,this===widget]);}});
 return {comfyClass:type,widgets:[widget,{name:'scale_mode',value:'original'}],properties:{image:'old.png'},
  widgets_values:['old.png','original'],inputs:[],state,calls,graph:{setDirtyCanvas(){}},
  onWidgetChanged(...args){calls.push(['changed',...args]);},
  addWidget(type,name,value,callback,options){const w={type,name,value,callback,options};this.widgets.push(w);return w;}};
}
const output={filename:'same & # 子.png',subfolder:'run/ä',type:'output'};
const flush=()=>new Promise(resolve=>setImmediate(resolve));
function all(el){return [el,...el.children.flatMap(all)];}
function named(el,label){return all(el).find(x=>x.textContent===label);}
function grid(el){return all(el).find(x=>x.className==='sdmlx-grid');}
function cards(el){return all(el).filter(x=>/^sdmlx-card /.test(x.className||''));}
function response(images=[],directories=[],total=images.length){return {ok:true,json:async()=>({images,directories,total,warnings:[]})};}

test('canonical paths and encoded preview metadata',()=>{
 const f=fixture();assert.equal(f.imageReference(output),'run/ä/same & # 子.png [output]');
 assert.equal(f.imageReference({...output,type:'input'}),'run/ä/same & # 子.png');
 const url=new URL(f.imageViewURL(output,true),'http://fixture');
 assert.equal(url.searchParams.get('filename'),output.filename);
 assert.equal(url.searchParams.get('subfolder'),output.subfolder);
 assert.equal(url.searchParams.get('type'),'output');
 assert.equal(url.pathname,'/sdmlx/image-browser/thumbnail');
 assert.equal(url.searchParams.has('preview'),false);
 assert.equal(new URL(f.imageViewURL(output),'http://fixture').pathname,'/view');
 for(const bad of [{...output,type:'temp'},{...output,subfolder:'../escape'},{...output,filename:'a/b.png'}])
  assert.throws(()=>f.imageReference(bad));
});
for(const kind of ['plain','own','inherited'])test(`${kind} setter, callbacks, serialization and scale stay intact`,()=>{
 const f=fixture(),n=node(kind),w=n.widgets[0],descriptor=Object.getOwnPropertyDescriptor(w,'value');
 f.selectImage(n,output);
 const expected='run/ä/same & # 子.png [output]';
 assert.equal(w.value,expected);if(kind!=='plain')assert.equal(n.state.value,expected);
 assert.equal(n.properties.image,expected);assert.equal(n.widgets_values[0],expected);
 assert.equal(n.widgets_values[1],'original');assert.equal(n.widgets[1].value,'original');
 assert.deepEqual(n.calls[0],['callback',expected,true]);assert.equal(n.calls[1][0],'changed');
 assert.equal(Object.getOwnPropertyDescriptor(w,'value')?.set,descriptor?.set);
 assert.equal(w.options.values.filter(x=>x===expected).length,1);
 f.selectImage(n,output);assert.equal(w.options.values.filter(x=>x===expected).length,1);
});
test('existing nodes only, idempotent nonserialized button at end',()=>{
 const f=fixture();
 for(const type of ['SDMLX_LoadImageScale','SDMLX_LoadImageAdvanced']){
  const n=node('plain',type);f.extension.nodeCreated(n);f.extension.nodeCreated(n);
  assert.equal(n.widgets.length,3);assert.equal(n.widgets[2].name,'Browse images');
  assert.equal(n.widgets[2].options.serialize,false);assert.equal(n.widgets[2].serialize,false);
  assert.equal(n.widgets[2].options.canvasOnly,true);
 }
 const core=node('plain','LoadImage');f.extension.nodeCreated(core);assert.equal(core.widgets.length,2);
});
test('dialog upload invokes original Comfy upload callback, after closing', async()=>{
 const f=fixture(),n=node();let invoked=0,dialog;
 n.widgets.push({type:'button',value:'image',options:{canvasOnly:true},callback(){
  invoked++;assert.equal(dialog.open,false);assert.equal(this,n.widgets.at(-1));
 }});
 dialog=f.openImageBrowser(n);await named(dialog,'Upload image…').emit('click');
 assert.equal(invoked,1);assert.equal(n.widgets[0].value,'old.png');
 dialog=f.openImageBrowser(n);n.inputs=[{name:'image',link:0}];
 await named(dialog,'Upload image…').emit('click');assert.equal(invoked,1);dialog.close();
});
test('folder bridge resolves only one enabled Suite upload in active graph',()=>{
 const f=fixture(),n=node(),file={disabled:false};
 const host={getAttribute:()=> 'sub:12',closest:()=>null,
  querySelectorAll:()=>[file]};
 const row={closest:()=>host};
 const label={querySelector:s=>s.startsWith('input')?file:{},closest:()=>row};
 const target={closest:()=>label};
 f.app.canvas={graph:{getNodeById:id=>id==='12'?n:null}};
 assert.equal(f.resolveImageFolder(target).node,n);
 for(const type of ['LoadImage','SDMLX_Other']){n.comfyClass=type;assert.equal(f.resolveImageFolder(target),undefined);}
 n.comfyClass='SDMLX_LoadImageScale';n.inputs=[{name:'image',link:0}];
 assert.equal(f.resolveImageFolder(target),undefined);n.inputs=[];
 file.disabled=true;assert.equal(f.resolveImageFolder(target),undefined);file.disabled=false;
 host.querySelectorAll=()=>[file,{}];assert.equal(f.resolveImageFolder(target),undefined);
 host.querySelectorAll=()=>[file];let stopped=0;
 f.handleImageFolderEvent({target,type:'pointerdown',button:0,preventDefault(){stopped++},stopImmediatePropagation(){stopped++}});
 assert.equal(stopped,2);assert.equal(f.document.body.children.length,0);
 f.handleImageFolderEvent({target,type:'click',button:0,preventDefault(){},stopImmediatePropagation(){}});
 assert.equal(f.document.body.children[0].className,'sdmlx-image-browser');
 f.document.body.children[0].close();
});
test('connected input never overwritten',()=>{
 const f=fixture(),n=node();n.inputs=[{name:'image',link:0}];
 assert.throws(()=>f.selectImage(n,output),/Disconnect/);assert.equal(n.widgets[0].value,'old.png');
});
test('dialog uses actual file record and revalidates before selecting',async()=>{
 const f=fixture(async(url,options)=>options?.method==='HEAD'?{ok:true}:response([output]));
 const n=node(),dialog=f.openImageBrowser(n);await flush();
 const card=cards(dialog)[0];
 assert.match(card.children[0].children[0].src,new RegExp('^'+('/prefix'+f.imageViewURL(output,true)).replace(/[?.*+^$()[\]{}|\\]/g,'\\$&')+'&v=\\d+$'));
 await card.emit('click');await flush();
 assert.equal(n.widgets[0].value,f.imageReference(output));assert.equal(dialog.open,false);
 assert.equal(f.calls.at(-1)[1].method,'HEAD');
});
test('deleted image and network errors preserve node selection',async()=>{
 for(const head of [async()=>({ok:false,status:404}),async()=>{throw Error('Network unavailable');}]){
  const f=fixture((url,options)=>options?.method==='HEAD'?head():Promise.resolve(response([output])));
  const n=node(),dialog=f.openImageBrowser(n);await flush();await cards(dialog)[0].emit('click');await flush();
  assert.equal(n.widgets[0].value,'old.png');assert.equal(dialog.open,true);
  assert.match(all(dialog).find(x=>x.className==='sdmlx-status').textContent,/no longer exists|Network/);
  dialog.close();
 }
});
test('stale listing cannot replace a newer source selection',async()=>{
 let complete;let count=0;
 const f=fixture(()=>++count===1?new Promise(resolve=>{complete=resolve;}):Promise.resolve(response([output])));
 const dialog=f.openImageBrowser(node());
 await named(dialog,'Output').emit('click');await flush();
 assert.equal(cards(dialog).length,1);
 complete(response([]));await flush();assert.equal(cards(dialog).length,1);dialog.close();
});
test('node change while HEAD is pending cannot be overwritten',async()=>{
 let complete;
 const f=fixture((url,opts)=>opts?.method==='HEAD'?new Promise(resolve=>{complete=resolve;}):Promise.resolve(response([output])));
 const n=node(),dialog=f.openImageBrowser(n);await flush();cards(dialog)[0].emit('click');
 n.widgets[0].value='new-user-selection.png';complete({ok:true});await flush();
 assert.equal(n.widgets[0].value,'new-user-selection.png');assert.equal(dialog.open,true);dialog.close();
});
test('a newer gallery click supersedes an earlier pending selection', async () => {
  const other = {...output, filename:'second.png'};
  const requests = [];
  const f = fixture((url, opts) => opts?.method === 'HEAD'
    ? new Promise(resolve => requests.push({resolve, signal:opts.signal}))
    : response([output, other]));
  const n = node(), dialog = f.openImageBrowser(n);
  await flush();
  await cards(dialog)[0].emit('click');
  await cards(dialog)[1].emit('click');
  assert.equal(requests.length, 2);
  assert.equal(requests[0].signal.aborted, true);
  requests[0].resolve({ok:true});
  await flush();
  assert.equal(dialog.open, true);
  assert.equal(n.widgets[0].value, 'old.png');
  requests[1].resolve({ok:true});
  await flush();
  assert.equal(n.widgets[0].value, f.imageReference(other));
  assert.equal(dialog.open, false);
});
test('folder navigation, breadcrumbs and appended pages preserve scope',async()=>{
 const f=fixture(async()=>response([output],['portraits'],60));
 const n=node(),dialog=f.openImageBrowser(n);await flush();
 await named(dialog,'portraits').parent.emit('click');await flush();
 assert.equal(new URL(f.calls.at(-1)[0],'http://fixture').searchParams.get('subfolder'),'portraits');
 assert.equal(named(dialog,'portraits').disabled,true);
 await named(dialog,'Load more').emit('click');await flush();
 assert.equal(new URL(f.calls.at(-1)[0],'http://fixture').searchParams.get('offset'),'1');
 assert.equal(cards(dialog).length,2);
 // A card from the first page still selects after more pages were appended.
 const first=cards(dialog)[0];
 await first.emit('click');await flush();assert.equal(n.widgets[0].value,f.imageReference(output));
});

test('breadcrumb root returns to library root and marks the current image',async()=>{
 const current={type:'input',subfolder:'people',filename:'a.png'},other={...current,filename:'b.png'};
 const f=fixture(async()=>response([current,other])),n=node();n.widgets[0].value='people/a.png';
 const dialog=f.openImageBrowser(n);await flush();
 const list=cards(dialog);
 assert.equal(list[0].className,'sdmlx-card sdmlx-current');assert.equal(list[0]['aria-current'],'true');
 assert.equal(list[1].className,'sdmlx-card sdmlx-image');
 const input=all(dialog).find(x=>x.textContent==='Input'&&x.parent?.className==='sdmlx-crumbs');
 assert.equal(input.disabled,false);await input.emit('click');await flush();
 const query=new URL(f.calls.at(-1)[0],'http://fixture').searchParams;
 assert.equal(query.get('subfolder'),'');assert.equal(query.get('offset'),'0');
 assert.equal(named(dialog,'Input')['aria-pressed'],'true');dialog.close();
});

test('preview size slider is clamped, applied and remembered per browser',async()=>{
 const f=fixture(),store=f.storage;
 let d=f.openImageBrowser(node());const size=all(d).find(x=>x.type==='range');
 assert.equal(size.value,'150');size.value='260';await size.emit('input');d.close();
 assert.equal(store['sdmlx.imageBrowser.thumbSize'],'260');
 d=f.openImageBrowser(node());assert.equal(all(d).find(x=>x.type==='range').value,'260');d.close();
 store['sdmlx.imageBrowser.thumbSize']='9999';
 d=f.openImageBrowser(node());assert.equal(all(d).find(x=>x.type==='range').value,'150');d.close();
});

test('Refresh bypasses list cache only; normal navigation does not force scans',async()=>{
 const f=fixture(async()=>response([output],[],60));
 const dialog=f.openImageBrowser(node());await flush();
 assert.equal(new URL(f.calls.at(-1)[0],'http://fixture').searchParams.has('refresh'),false);
 await all(dialog).find(x=>x['aria-label']==='Refresh').emit('click');await flush();
 assert.equal(new URL(f.calls.at(-1)[0],'http://fixture').searchParams.get('refresh'),'1');
 assert.equal(new URL(f.calls.at(-1)[0],'http://fixture').searchParams.get('offset'),'0');
 assert.equal(cards(dialog)[0].children[0].children[0].decoding,'async');
 await named(dialog,'Load more').emit('click');await flush();
 assert.equal(new URL(f.calls.at(-1)[0],'http://fixture').searchParams.has('refresh'),false);
 dialog.close();
});

test('last folder is per-node, serializable, safe and derived for old workflows',()=>{
 const f=fixture(),a=node(),b=node();a.widgets[0].value='portraits/ä/test.png';
 assert.equal(f.imageFolder(a).subfolder,'portraits/ä');assert.equal(f.imageFolder(b).subfolder,'');
 f.rememberImageFolder(a,{type:'input',subfolder:'subjects'});
 f.rememberImageFolder(a,{type:'output',subfolder:'run/1'});
 f.rememberImageFolder(a,{type:'input',subfolder:'subjects'});
 const restored=node();restored.properties=JSON.parse(JSON.stringify(a.properties));
 assert.equal(f.imageFolder(restored).subfolder,'subjects');assert.equal(f.imageFolder(b).subfolder,'');
 f.rememberImageFolder(restored,{type:'input',subfolder:'../escape'});
 assert.equal(f.imageFolder(restored).subfolder,'subjects');
 for(const value of ['../a.png','a/../x.png','file:///x.png','foo.png [temp]'])assert.equal(f.referenceLocation(value),undefined);
});

test('classic combo is folder-scoped without replacing value setter or shared arrays',()=>{
 const f=fixture(),n=node('inherited'),w=n.widgets[0];
 const original=['old.png','people/a.png','people/b.png','people/deeper/c.png','run/out.png [output]'];
 w.options.values=original;f.installImageBrowser(n);
 assert.deepEqual([...w.options.values],['old.png']);
 f.selectImage(n,{type:'input',subfolder:'people',filename:'a.png'});
 assert.deepEqual([...w.options.values],['people/a.png','people/b.png']);
 w.callback('people/b.png');assert.equal(f.imageFolder(n).subfolder,'people');
 f.selectImage(n,{type:'output',subfolder:'run',filename:'out.png'});
 assert.deepEqual([...w.options.values],['run/out.png [output]']);
 assert.equal(original.length,5);assert.equal(n.widgets_values[1],'original');
 f.selectImage(n,{type:'input',subfolder:'new',filename:'uploaded.png'});
 assert.deepEqual([...w.options.values],['new/uploaded.png']);
 w.options.values=['new/fresh.png','people/other.png'];
 assert.deepEqual([...w.options.values],['new/fresh.png']);
});

test('browser remembers navigation on close and restores it across source switches',async()=>{
 const f=fixture(async()=>response([],['people'])),n=node();
 let d=f.openImageBrowser(n);await flush();await named(d,'people').parent.emit('click');await flush();d.close();
 d=f.openImageBrowser(n);await flush();
 assert.equal(new URL(f.calls.at(-1)[0],'http://fixture').searchParams.get('subfolder'),'people');
 await named(d,'Output').emit('click');await flush();
 await named(d,'Input').emit('click');await flush();
 assert.equal(new URL(f.calls.at(-1)[0],'http://fixture').searchParams.get('subfolder'),'people');d.close();
});

test('missing remembered directory safely falls back to root without changing image',async()=>{
 const f=fixture(async url=>new URL(url,'http://fixture').searchParams.get('subfolder')
  ?{ok:false,status:404}:response()),n=node();
 f.rememberImageFolder(n,{type:'input',subfolder:'gone'});
 const d=f.openImageBrowser(n);await flush();await flush();
 assert.equal(f.imageFolder(n).subfolder,'');assert.equal(n.widgets[0].value,'old.png');d.close();
});

test('Nodes2 menu lists all pages from one folder and uses HEAD/native selection',async()=>{
 const a={filename:'a.png',subfolder:'people',type:'input'},b={...a,filename:'b.png'};
 const f=fixture(async(url,opts)=>opts?.method==='HEAD'?{ok:true}
  :new URL(url,'http://fixture').searchParams.get('offset')==='0'?response([a],[],2):response([b],[],2));
 const n=node();f.rememberImageFolder(n,{type:'input',subfolder:'people'});
 await f.openImageDropdown(n,{type:'click'},{getBoundingClientRect(){return {left:0,bottom:20};}});
 const menu=f.menu;assert.deepEqual([...menu.values].filter(v=>typeof v==='string'),['people/a.png','people/b.png']);
 assert.equal(menu.options.title,'input/people');assert.equal(f.calls.length,2);
 await menu.options.callback('people/b.png');assert.equal(n.widgets[0].value,'people/b.png');
 assert.equal(f.calls.at(-1)[1].method,'HEAD');
});

test('Nodes2 async dropdown cannot write after workflow switch or changed image',async()=>{
 for(const change of [n=>{n.graph={};},n=>{n.widgets[0].value='new.png';}]){
  let resolve;const f=fixture(()=>new Promise(r=>{resolve=r;})),n=node();
  const pending=f.openImageDropdown(n,{type:'click'},{getBoundingClientRect(){return {left:0,bottom:20};}});
  change(n);resolve(response([{type:'input',subfolder:'',filename:'old.png'}]));await pending;
  assert.equal(f.menu,undefined);
 }
});

test('Nodes2 dropdown bridge only captures Suite image button, not upload or modifiers',()=>{
 const f=fixture(),n=node(),file={disabled:false};
 const host={getAttribute:()=> 'sub:12',closest:()=>null,querySelectorAll:()=>[file]};
 const row={closest:()=>host,querySelector:s=>s==='button'?button:file};
 const label={querySelector:s=>s.startsWith('input')?file:{},closest:()=>row};
 file.closest=()=>label;
 const button={disabled:false,closest:s=>s==='button'?button:row};
 f.app.canvas={graph:{getNodeById:()=>n}};
 assert.equal(f.resolveImageDropdown(button).node,n);
 const target={closest:s=>s==='button'?null:row};assert.equal(f.resolveImageDropdown(target),undefined);
 for(const extra of [{ctrlKey:true},{button:2},{type:'keydown',key:'Tab'}]){
  let stopped=false;f.handleImageDropdownEvent({target:button,type:'click',button:0,
   preventDefault(){stopped=true;},stopImmediatePropagation(){},...extra});assert.equal(stopped,false);
 }
 n.comfyClass='LoadImage';assert.equal(f.resolveImageDropdown(button),undefined);
});

test('old node graph remaining alive cannot accept dropdown choice after active workflow switch',async()=>{
 const item={type:'input',subfolder:'',filename:'old.png'},f=fixture(async()=>response([item])),n=node();
 f.app.canvas={graph:n.graph};
 await f.openImageDropdown(n,{type:'click'},{getBoundingClientRect(){return {left:0,bottom:20};}});
 f.app.canvas.graph={};await f.menu.options.callback('old.png');
 assert.equal(n.calls.length,0);
});

test('trash asks first, posts the exact record, removes only that card and never the current image',async()=>{
 const current={type:'input',subfolder:'people',filename:'a.png'},other={...current,filename:'b.png'};
 const f=fixture(async(url,opts)=>opts?.method==='POST'?{ok:true}:response([current,other])),n=node();
 n.widgets[0].value='people/a.png';
 const dialog=f.openImageBrowser(n);await flush();
 const trashButtons=all(dialog).filter(x=>x.className==='sdmlx-trash');
 assert.equal(trashButtons.length,1);assert.equal(trashButtons[0]['aria-label'],'Move b.png to Trash');
 await trashButtons[0].emit('click');
 assert.equal(f.calls.filter(c=>c[1]?.method==='POST').length,0);
 await named(dialog,'Keep').emit('click');assert.equal(named(dialog,'Keep'),undefined);
 await trashButtons[0].emit('click');await named(dialog,'Move to Trash').emit('click');await flush();
 const post=f.calls.find(c=>c[1]?.method==='POST');
 assert.equal(post[0],'/sdmlx/image-browser/trash');
 assert.deepEqual(JSON.parse(post[1].body),{type:'input',subfolder:'people',filename:'b.png'});
 assert.deepEqual(cards(dialog).map(c=>c.sdmlxReference),['people/a.png']);
 assert.equal(n.widgets[0].value,'people/a.png');
 for(const c of cards(dialog)){assert.equal(c.title,undefined);assert.equal(c['aria-label'],undefined);}
 dialog.close();
});

test('failed trash keeps the card and shows the server message',async()=>{
 const item={type:'output',subfolder:'',filename:'b.png'};
 const f=fixture(async(url,opts)=>opts?.method==='POST'?{ok:false,status:403,text:async()=>'Only on macOS.'}:response([item]));
 const dialog=f.openImageBrowser(node());await flush();
 await all(dialog).find(x=>x.className==='sdmlx-trash').emit('click');
 await named(dialog,'Move to Trash').emit('click');await flush();
 assert.equal(cards(dialog).length,1);
 assert.equal(all(dialog).find(x=>x.className==='sdmlx-status').textContent,'Only on macOS.');dialog.close();
});

test('clicking the backdrop closes; clicks or drags inside the window do not',async()=>{
 const f=fixture(),d=f.openImageBrowser(node());
 d.getBoundingClientRect=()=>({left:100,right:900,top:100,bottom:700});
 const fire=(type,event)=>Promise.all(d.handlers[type].map(h=>h(event)));
 await fire('pointerdown',{target:d,clientX:500,clientY:400});await fire('click',{target:d,clientX:20,clientY:20});
 assert.equal(d.open,true);
 const inner={};await fire('pointerdown',{target:inner,clientX:500,clientY:400});await fire('click',{target:inner,clientX:500,clientY:400});
 assert.equal(d.open,true);
 await fire('pointerdown',{target:d,clientX:20,clientY:20});await fire('click',{target:d,clientX:20,clientY:20});
 assert.equal(d.open,false);
});

test('menu thumbnails decorate only image entries of the Suite node menu',()=>{
 const f=fixture();
 const entry=value=>{const e=new Element('div');e.dataset={value};e.classList={add(c){e.className=c;}};
  e.prepend=c=>e.children.unshift(c);e.querySelector=()=>e.children.find(c=>c.className==='sdmlx-menu-thumb');return e;};
 const entries=[entry('people/a.png'),entry('run/b.png [output]'),entry('[object Object]'),entry('../x.png')];
 const root={querySelectorAll:()=>entries};
 assert.equal(f.decorateImageMenu(root,['people/a.png','run/b.png [output]','[object Object]'].slice(0,2)),2);
 const src=new URL(entries[1].children[0].src.replace('/prefix',''),'http://fixture');
 assert.equal(src.pathname,'/sdmlx/image-browser/thumbnail');
 assert.equal(src.searchParams.get('subfolder'),'run');assert.equal(src.searchParams.get('type'),'output');
 assert.equal(src.searchParams.get('filename'),'b.png');
 assert.equal(entries[2].children.length,0);assert.equal(f.decorateImageMenu(root,['people/a.png']),0);
 const n=node();n.widgets[0].options.values=['people/c.png'];
 const other=[entry('people/c.png'),entry('people/d.png')];
 f.app.canvas={current_node:n};assert.equal(f.decorateClassicImageMenu({querySelectorAll:()=>other}),1);
 assert.equal(other[1].children.length,0);
 f.app.canvas={current_node:node('plain','LoadImage')};
 assert.equal(f.decorateClassicImageMenu({querySelectorAll:()=>[entry('people/c.png')]}),0);
});

function promptGallery(f) {
  const promptSource = fs.readFileSync(new URL('../web/js/sdmlx_prompt_browser.js', import.meta.url), 'utf8')
    .replace(/^import .*;\n/gm, '').replace(/^export /gm, '');
  return vm.runInNewContext(promptSource + '\nopenPromptBrowser', f);
}

test('another image replaces the open prompt preview before its read finishes', async () => {
  const files = ['a.png', 'b.png'].map(filename => ({type:'input', subfolder:'prompts', filename, path:filename}));
  let finishB;
  const choices = text => ({ok:true, json:async () => ({choices:[
    {label:'Positive', text}, {label:'Other', text:'other'},
  ]})});
  const f = fixture(url => {
    const file = new URL(url, 'http://fixture').searchParams.get('file');
    if (file === 'b.png') return new Promise(resolve => { finishB = () => resolve(choices('second')); });
    return file ? choices('first') : response(files);
  });
  const makeElement = f.document.createElement;
  f.document.createElement = tag => {
    const el = makeElement(tag);
    if (tag === 'img') el.style = {};
    if (tag === 'dialog') {
      const classes = new Set();
      el.classList = {add:name => classes.add(name), remove:name => classes.delete(name)};
    }
    return el;
  };
  const editor = {name:'prompt_1', value:'saved'};
  const n = {widgets:[{name:'prompt',value:'1'}, editor]};
  const dialog = promptGallery(f)(n);
  await flush();
  const [a,b] = cards(dialog);
  await a.emit('click'); await flush();
  const oldChoice = named(dialog, 'first').parent;
  await b.emit('click');
  assert.equal(b['aria-pressed'], 'true');
  assert.equal(a['aria-pressed'], undefined);
  assert.equal(named(dialog, 'first'), undefined);
  oldChoice.onclick();
  assert.equal(editor.value, 'saved');
  await a.emit('click'); await flush();
  finishB(); await flush();
  assert.equal(named(dialog, 'second'), undefined);
  assert.equal(a['aria-pressed'], 'true');
  named(dialog, 'first').parent.onclick(); await flush();
  assert.equal(editor.value, 'first');
  assert.equal(dialog.open, false);
  assert.equal(n.properties.sdmlx_prompt_browser_selection['1'], 'prompts/a.png');
});

test('Load Prompt uses the image gallery controls and imports the chosen text into its slot', async () => {
  const file = {type:'input', subfolder:'prompts/Scenes', filename:'a.txt', path:'Scenes/a.txt', preview:'First line'};
  const f = fixture(url => {
    const q = new URL(url, 'http://fixture').searchParams;
    if (q.has('file')) return {ok:true, json:async () => ({text:'First line\nSecond line'})};
    assert.equal(q.get('view'), 'gallery');
    return q.get('folder') ? response([file]) : response([], ['Scenes']);
  });
  const openPrompt = promptGallery(f);
  const n = {widgets:[{name:'prompt',value:'2'},{name:'prompt_1',value:'one'},{name:'prompt_2',value:'two'}]};
  const dialog = openPrompt(n);
  await flush();
  assert.equal(dialog.className, 'sdmlx-image-browser');
  for (const label of ['Preview size', 'Refresh', 'Search files', 'Close']) {
    assert.ok(all(dialog).some(el => el['aria-label'] === label), label);
  }
  await named(dialog, 'Scenes').parent.emit('click');
  await flush();
  assert.ok(named(dialog, 'First line'));
  await cards(dialog)[0].emit('click');
  await flush();
  assert.equal(dialog.open, false);
  assert.equal(n.widgets[1].value, 'one');
  assert.equal(n.widgets[2].value, 'First line\nSecond line');
  const reopened = openPrompt(n);
  await flush();
  assert.equal(cards(reopened)[0]['aria-current'], 'true');
  reopened.close();
});
