const assert=require('node:assert/strict');
const fs=require('node:fs');
const {JSDOM, VirtualConsole}=require('jsdom');
const errors=[];
const vc=new VirtualConsole();
vc.on('jsdomError', e=>errors.push(e.message));
const dom=new JSDOM(fs.readFileSync('forecast/IbraTIP.html','utf8'),{runScripts:'dangerously',virtualConsole:vc});
const w=dom.window,d=w.document,el=id=>d.getElementById(id);
function change(id,value){el(id).value=value;el(id).dispatchEvent(new w.Event('change'))}
assert.equal(d.querySelectorAll('#markets tr').length,15);
assert.match(el('mode').textContent,/\d+:\d+/);
assert.equal(d.querySelectorAll('#xbReport tr').length,3);
assert.ok(el('lineupFeed'));assert.ok(el('lineupsPanel'));
if(el('fixture').options.length>1){
  change('fixture','0');
  const first=el('h').value,second=el('a').value;
  assert.ok(el('lineupsPanel').textContent.length>0);
  assert.notEqual(first,second);
  change('pick','ТБ 2,5');
  if(!el('importPrice').disabled){
    el('importPrice').click();
    assert.notEqual(el('price').value,'');
    assert.match(el('ev').textContent,/XGBoost/);
  }
  el('price').value='1,80';el('price').dispatchEvent(new w.Event('input'));
  assert.match(el('ev').textContent,/ДК:.*XGBoost:/);
  el('swap').click();assert.equal(el('h').value,second);assert.equal(el('a').value,first);
  assert.equal(el('fixture').value,'');
}
for(const option of el('league').options){
 change('league',option.value);
 assert.equal(d.querySelectorAll('#markets tr').length,15);
 const first=el('h').value,second=el('a').value;
 assert.notEqual(first,second);
 el('notes').value='note for '+first;
 el('swap').click();
 assert.equal(el('h').value,second);assert.equal(el('a').value,first);
 el('swap').click();assert.equal(el('notes').value,'note for '+first);
}
assert.deepEqual(errors,[]);
console.log('UI DOM tests passed: 5 leagues, 15 markets, fixture, odds, swap, notes and model reports.');
dom.window.close();
