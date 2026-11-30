import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import {test} from 'node:test';
const source = fs.readFileSync(new URL('../web/js/sdmlx_load_prompt.js', import.meta.url),'utf8')
  .replace(/^import .*;\n/gm,'').replace(/^export /gm,'');
function fixture() {
  let extension;
  vm.runInNewContext(source,{app:{registerExtension(e){extension=e;}}});
  class Node {
    constructor(){
      this.widgets=[{name:'prompt',type:'combo',value:'1'},...Array.from({length:10},(_,i)=>({
        name:`prompt_${i+1}`,type:'customtext',value:`  ${i+1} 子\n`,options:{},element:{},computeSize:()=>[300,200]
      }))];
      this.size=[360,280];this.onNodeCreated();
    }
    isWidgetVisible(){return true;}
    getLayoutWidgets(){return this.widgets;}
    choose(value){this.widgets[0].value=value;this.widgets[0].callback(value);}
    restore(data){this.widgets.forEach((w,i)=>w.value=data.values[i]);this.size=data.size;this.onConfigure();}
    save(){return JSON.parse(JSON.stringify({values:this.widgets.map(w=>w.value),size:this.size}));}
  }
  extension.beforeRegisterNodeDef(Node,{name:'SDMLX_LoadPrompt'});
  return Node;
}
test('ten independent native editors, exactly one visible, all serialize',()=>{
 const Node=fixture(),n=new Node();
 for(let i=1;i<=10;i++){
  n.choose(String(i));assert.equal(n.getLayoutWidgets().length,2);
  assert.equal(n.getLayoutWidgets()[1].name,`prompt_${i}`);
  n.widgets[i].value=`edited ${i}`;
  assert.equal(n.widgets.filter(w=>n.isWidgetVisible(w)).length,2);
 }
 for(let i=1;i<=10;i++){assert.equal(n.widgets[i].value,`edited ${i}`);assert.equal(n.widgets[i].serialize,true);}
});
test('save reload clone preserve ten texts, selected slot and user dimensions',()=>{
 const Node=fixture(),a=new Node();a.choose('7');a.widgets[7].value='  exact\ntext 子  ';a.size=[501,419];
 const b=new Node();b.restore(a.save());assert.deepEqual(b.save(),a.save());
 assert.equal(b.getLayoutWidgets()[1].name,'prompt_7');
 b.choose('1');assert.equal(b.widgets[1].element.hidden,false);assert.equal(b.widgets[7].element.hidden,true);
 assert.equal(b.widgets[7].value,a.widgets[7].value);
});

test('gallery location survives workflow serialization and is private to each node', () => {
  const browser = fs.readFileSync(new URL('../web/js/sdmlx_prompt_browser.js', import.meta.url), 'utf8')
    .replace(/^import .*;\n/gm, '').replace(/^export /gm, '');
  const {savedFolder, rememberFolder} = vm.runInNewContext(browser + '\n;({savedFolder, rememberFolder})');
  const first = {}, second = {};
  rememberFolder(first, 'input', 'References/Take 2');
  rememberFolder(first, 'output', 'Gallery/Night');
  const restored = JSON.parse(JSON.stringify(first));
  assert.equal(restored.properties.sdmlx_prompt_browser_folder.library, 'output');
  assert.equal(savedFolder(restored, 'output'), 'Gallery/Night');
  assert.equal(savedFolder(restored, 'input'), 'References/Take 2');
  assert.equal(savedFolder(second, 'input'), '');
  restored.properties.sdmlx_prompt_browser_folder.input = '../outside';
  assert.equal(savedFolder(restored, 'input'), '');
});
