// Source-derived v1.48.7 and v1.53.10 save orders, without model execution.
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';

const source = fs.readFileSync(process.env.SDMLX_MASK_HOOK || new URL('../web/js/sdmlx_mask_editor_clipspace.js', import.meta.url), 'utf8')
  .replace(/^import .*\n/gm, '').replace(/^export /gm, '');
const flush = () => new Promise(resolve => setImmediate(resolve));
const filename = 'clipspace-painted-masked-1791584810648.png';
const bare = `${filename} [input]`;
const canonical = `clipspace/${bare}`;
const reference = {filename, subfolder:'clipspace', type:'input'};

function fixture(fetch = async () => new Response(JSON.stringify({name:filename, subfolder:'clipspace', type:'input'}))) {
  let extension;
  const calls=[];
  const api={fetchApi:(...args)=>{calls.push(args); return fetch(...args);}};
  vm.runInNewContext(source, {
    app:{registerExtension:e=>extension=e}, api, FormData, URLSearchParams,
    Symbol, Map, queueMicrotask, console,
  });
  extension.init();
  return {extension,api,calls};
}
function node(kind='plain') {
  const state={value:'original.png'};
  let widget;
  if(kind==='inherited') {
    class BaseWidget {
      get value() {return state.value;}
      set value(v) {state.value=v;}
    }
    widget=new BaseWidget();
  } else if(kind==='own') {
    widget={};
    Object.defineProperty(widget,'value',{configurable:true,get:()=>state.value,set:v=>state.value=v});
  } else widget={value:state.value};
  widget.name='image';
  return {widgets:[widget], state, properties:{image:'original.png'}, widgets_values:['original.png'], images:[], graph:{setDirtyCanvas(){}}};
}
async function upload(f, name=filename, subfolder) {
  const body=new FormData(); body.append('image',new Blob(['fixture']),name); body.append('type','input');
  if(subfolder!==undefined) body.append('subfolder',subfolder);
  return {body,response:await f.api.fetchApi('/upload/image',{method:'POST',body})};
}

for(const kind of ['plain','own','inherited']) {
  for(const oldOrder of [false,true]) {
    const f=fixture(); const n=node(kind); f.extension.nodeCreated(n);
    const descriptorBefore=Object.getOwnPropertyDescriptor(n.widgets[0],'value');
    f.extension.nodeCreated(n);
    assert.equal(Object.getOwnPropertyDescriptor(n.widgets[0],'value').set,descriptorBefore.set,'idempotent guard');
    const {body,response}=await upload(f);
    assert.equal(body.get('subfolder'),'clipspace');
    assert.deepEqual(await response.json(),{name:filename,subfolder:'clipspace',type:'input'},'response unmodified/readable');
    if(oldOrder) n.images=[reference];
    // v1.53.10 setNodeWidgetValue: store first, then widget accessor.
    if(kind!=='plain') n.state.value=bare;
    n.widgets[0].value=bare;
    n.properties.image=bare; n.widgets_values[0]=bare;
    if(!oldOrder) n.images=[reference];
    await flush();
    assert.equal(n.widgets[0].value,canonical,`${kind}/${oldOrder}: widget`);
    if(kind!=='plain') assert.equal(n.state.value,canonical,'Nodes2 reactive store must not stay bare');
    assert.equal(n.properties.image,canonical);
    assert.equal(n.widgets_values[0],canonical);
  }
}
// Historical node.images-before-widget support, without any new upload.
{
  const f=fixture(),n=node(); f.extension.nodeCreated(n); n.images=[reference];
  n.widgets[0].value=bare; assert.equal(n.widgets[0].value,canonical);
}
// Keep ordinary uploads, preexisting explicit subfolders, and errors untouched.
for(const [name,folder] of [['portrait.png',undefined],[filename,'custom'],[filename,'']]) {
  const f=fixture(); const {body}=await upload(f,name,folder);
  assert.equal(body.get('subfolder'),folder??null);
}
for(const response of [new Response('bad',{status:500}),new Response('invalid json'),new Response(JSON.stringify({name:filename,subfolder:'elsewhere',type:'input'}))]) {
  const f=fixture(async()=>response); const n=node(); f.extension.nodeCreated(n);
  const uploaded=await upload(f); assert.equal(uploaded.response,response);
  n.widgets[0].value=bare; assert.equal(n.widgets[0].value,bare,'no invented upload ref');
}
// Server collision filename, not the submitted name, owns the path.
{
  const renamed=filename.replace('.png',' (1).png');
  const f=fixture(async()=>new Response(JSON.stringify({name:renamed,subfolder:'clipspace',type:'input'})));
  const n=node('inherited'); f.extension.nodeCreated(n); await upload(f);
  n.widgets[0].value=`${renamed} [input]`;
  assert.equal(n.state.value,`clipspace/${renamed} [input]`);
  n.widgets[0].value=bare; assert.equal(n.state.value,bare);
  n.widgets[0].value=`${renamed} [output]`; assert.equal(n.state.value,`${renamed} [output]`);
}
// Loaded reference repair: root precedence, no guessing on network errors,
// no overwrite when user selection changes during asynchronous HEAD requests.
for(const [rootStatus,subStatus,expected] of [[404,200,canonical],[200,200,bare],[404,404,bare],[500,200,bare]]) {
  const f=fixture(async route=>new Response(null,{status:route.includes('subfolder=')?subStatus:rootStatus}));
  const n=node('inherited'); n.state.value=bare; n.properties.image=bare; n.widgets_values=[bare]; n.images=[reference];
  f.extension.loadedGraphNode(n); await flush();
  assert.equal(n.widgets[0].value,expected,`loaded root=${rootStatus} nested=${subStatus}`);
  assert.equal(n.state.value,expected);
}
{
  let finish;
  const f=fixture(route=>route.includes('subfolder=') ? Promise.resolve(new Response(null,{status:200})) : new Promise(r=>finish=r));
  const n=node(); n.widgets[0].value=bare;
  f.extension.loadedGraphNode(n); n.widgets[0].value='new-choice.png'; finish(new Response(null,{status:404}));
  await flush(); assert.equal(n.widgets[0].value,'new-choice.png');
}
console.log('Mask editor: old/new save order, plain/own/inherited widgets, Nodes2 store, upload response, collisions, error paths, root precedence and stale repair PASS.');
