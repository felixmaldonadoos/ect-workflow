/* Exercise the report's actual event handlers and rendered inventory offline.
 * This small DOM adapter is deliberately limited to APIs used by the template;
 * result filtering/aggregation always comes from the production JavaScript.
 */
'use strict';

const assert = require('assert/strict');
const fs = require('fs');
const vm = require('vm');

const template = fs.readFileSync(process.argv[2], 'utf8');
const decode = value => String(value).replace(/&quot;/g, '"').replace(/&#39;/g, "'")
  .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
const strip = value => decode(String(value).replace(/<[^>]*>/g, '')).trim();

function fixture() {
  const base = {roi_level:'parcel', asf:'asf_5', normalization_method:'none', normalization_column:'',
    dataset_root:'all_datasets', field_name:'magnE_mean', outcome:'cgi_change', n:35, n_people:26,
    model_type_dir:'skin_single', step:'step_0', threshold:'80', source_table:'/saved/results.csv', source_row:2};
  const variants = [
    {atlas:'atlas_A', roi_statistic:'mean', roi:'lh.A', roi_name:'Region A'},
    {atlas:'atlas_A', roi_statistic:'mean', roi:'rh.B', roi_name:'Region B', model_type_dir:'skin_double', step:'step_9', threshold:'90'},
    {atlas:'atlas_A', roi_statistic:'trimmean_5', roi:'lh.A', roi_name:'Region A', model_type_dir:'skin_double', step:'step_9', threshold:'90'},
    {atlas:'atlas_B', roi_statistic:'mean', roi:'lh.X', roi_name:'Region X'},
  ];
  const make = (index, extra) => ({...base, ...variants[index], analysis:variants[index].atlas+'_'+variants[index].roi_statistic, ...extra});
  const spearman = [
    make(0, {value_type:'raw', rho:.4, p_value:.01, p_permutation:.2, q_value:null, q_permutation:null}),
    make(1, {value_type:'scaled', rho:-.2, p_value:.2, p_permutation:.01, q_value:null, q_permutation:null}),
    make(2, {value_type:'raw', rho:.3, p_value:.04, p_permutation:.2, q_value:null, q_permutation:null}),
    make(3, {value_type:'raw', rho:-.1, p_value:.03, p_permutation:.03, q_value:null, q_permutation:null}),
  ];
  const coefficient = (estimate, p) => ({estimate, p_value:p, q_value:null, std_error:.1, ci_low:estimate-.2, ci_high:estimate+.2});
  const fit = (index, sex, status, p, interactionP) => make(index, {
    sex_effect_choice:sex, status, converged:true, fit_backend:sex==='fixed'?'ols':'mixedlm',
    terms:status==='ok'?{'E':coefficient(.2,p),'E:ef_sf':coefficient(.001,interactionP)}:{},
    error:status==='ok'?'':'Invalid fixed-effect covariance', warnings:'', aic_eligible:true,
    aic_provisional:sex==='random', aic_comparison_available:true, delta_aic_vs_null:-1,
  });
  const lmm = [fit(0,'fixed','ok',.01,.2), fit(1,'random','ok',.2,.01),
    fit(2,'fixed','failed',null,null), fit(3,'fixed','ok',.03,.04),
    {...fit(3,'random','ok',.04,.2), roi:'rh.Y', roi_name:'Region Y'}];
  const grouped = new Map();
  for(const [kind, rows] of [['spearman',spearman], ['lmm',lmm]]) {
    for(const row of rows) {
      const key=JSON.stringify([kind,row.analysis,row.sex_effect_choice||'']);
      if(!grouped.has(key))grouped.set(key,[]);
      grouped.get(key).push(row);
    }
  }
  const overview = [...grouped.entries()].map(([key,rows])=>{
    const [kind,analysis,sex]=JSON.parse(key);
    return {kind,analysis,atlas:rows[0].atlas,roi_statistic:rows[0].roi_statistic,sex_effect_choice:sex,
      n_results:rows.length,n_valid:rows.filter(r=>kind==='spearman'||r.status==='ok').length,
      n_failed:rows.filter(r=>kind==='lmm'&&r.status!=='ok').length,significance_term:kind==='spearman'?'rho':'E',
      n_significant:rows.filter(r=>kind==='spearman'?r.p_value<=.05:r.terms.E&&r.terms.E.p_value<=.05).length,
      n_interaction_significant:kind==='lmm'?rows.filter(r=>r.terms['E:ef_sf']&&r.terms['E:ef_sf'].p_value<=.05).length:null,
      n_permutation_significant:kind==='spearman'?rows.filter(r=>r.p_permutation<=.05).length:null,
      aic_provisional_count:rows.filter(r=>r.aic_provisional).length,n:35,n_people:26,source_master_match:'matched'};
  });
  const provenance=overview.map(r=>({kind:r.kind,analysis:r.analysis,source_master_match:'matched'}));
  return {summary:{title:'Filter regression fixture',generated_at:'2026-12-09',alpha:.05,fdr_method:'none',warnings:[]},
    overview,provenance,spearman,lmm};
}

function boot(data=fixture()) {
  const html=template.replaceAll('__REPORT_TITLE__','Filter fixture').replace('__REPORT_DATA__',JSON.stringify(data));
  const elements=new Map(), downloads=[], urls=new Map();
  const camel=value=>value.replace(/-([a-z])/g,(_,c)=>c.toUpperCase());
  class Element {
    constructor(id, tagName='div') {Object.assign(this,{id,tagName:tagName.toUpperCase(),dataset:{},value:'',checked:false,
      disabled:false,options:[],children:[],listeners:{},textContent:'',hidden:false});}
    set innerHTML(value) {
      this.html=value;
      this.options=[...value.matchAll(/<option\b([^>]*)>([\s\S]*?)<\/option>/g)].map(match=>({
        value:decode((match[1].match(/\bvalue="([^"]*)"/)||[])[1]||''), textContent:strip(match[2]),disabled:/\bdisabled\b/.test(match[1])}));
      if(this.options.length)this.value=this.options[0].value;
      for(const match of value.matchAll(/<([a-z][\w-]*)\b[^>]*\bid="([^"]+)"[^>]*>/gi))elements.set(match[2],new Element(match[2],match[1]));
      this.children=[...value.matchAll(/<button\b([^>]*)>/g)].map(match=>{
        const child=new Element('','button');
        for(const attribute of match[1].matchAll(/data-([a-z-]+)="([^"]*)"/g))child.dataset[camel(attribute[1])]=decode(attribute[2]);
        child.disabled=/\bdisabled\b/.test(match[1]);
        return child;
      });
    }
    get innerHTML(){return this.html||'';}
    get selectedOptions(){return this.options.filter(option=>option.value===this.value);}
    addEventListener(name,callback){(this.listeners[name]||=[]).push(callback);}
    dispatchEvent(event){for(const callback of this.listeners[event.type]||[])callback(event);if(this['on'+event.type])this['on'+event.type](event);return true;}
    setAttribute(name,value){this[name]=value;}
    removeAttribute(name){delete this[name];}
    querySelectorAll(selector){const match=selector.match(/^\[data-(.*?)\]$/);return match?this.children.filter(child=>camel(match[1]) in child.dataset):[];}
    showModal(){this.open=true;}
    close(){this.open=false;}
    click(){if(this.onclick)this.onclick({target:this});}
  }
  for(const match of html.matchAll(/<([a-z][\w-]*)\b[^>]*\bid="([^"]+)"[^>]*>/gi))if(!elements.has(match[2]))elements.set(match[2],new Element(match[2],match[1]));
  for(const match of html.matchAll(/<button[^>]*id="(tab-[^"]+)"[^>]*data-view="([^"]+)"/g))elements.get(match[1]).dataset.view=match[2];
  for(const id of ['spearman-p','lmm-p','matrix-kind'])elements.get(id).innerHTML=html.match(new RegExp('<select id="'+id+'">([\\s\\S]*?)<\\/select>'))[1];
  elements.get('report-data').textContent=JSON.stringify(data);
  const controls=[...elements.values()].filter(element=>element.tagName==='SELECT'||element.tagName==='INPUT');
  const sidebar=controls.filter(element=>element.id!=='matrix-kind');
  const document={title:'Filter fixture',getElementById:id=>elements.get(id)||null,
    querySelectorAll(selector){
      if(selector==='[data-view]')return [...elements.values()].filter(element=>element.dataset.view);
      if(selector==='.view')return [...elements.values()].filter(element=>element.id.startsWith('view-'));
      if(selector.replace(/\s/g,'')==='.filtersselect,.filtersinput')return sidebar;
      if(selector.replace(/\s/g,'')==='.filtersinput,.filtersselect')return sidebar;
      throw Error('DOM adapter needs selector: '+selector);
    },
    createElement(){return{click(){downloads.push({name:this.download,csv:urls.get(this.href)});}};}};
  const Blob=class{constructor(parts){this.text=parts.join('');}};
  const URL={createObjectURL(blob){const key='blob:'+urls.size;urls.set(key,blob.text);return key;},revokeObjectURL(){}};
  const script=html.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
  vm.runInNewContext(script,{document,Blob,URL,console,setTimeout:callback=>{callback();return 1;},clearTimeout(){},requestAnimationFrame:callback=>callback()});
  const get=id=>{const value=elements.get(id);assert.ok(value,'Missing element '+id);return value;};
  const set=(id,value,event='change')=>{if(typeof value==='boolean')get(id).checked=value;else get(id).value=value;get(id).dispatchEvent({type:event,target:get(id)});};
  const click=id=>get(id).click();
  function inventory(){
    const table=get('view-overview').innerHTML.match(/<table[^>]*>([\s\S]*?)<\/table>/);
    if(!table)return [];
    return [...table[1].matchAll(/<tbody>([\s\S]*?)<\/tbody>/g)].flatMap(body=>[...body[1].matchAll(/<tr>([\s\S]*?)<\/tr>/g)]
      .map(row=>[...row[1].matchAll(/<td\b[^>]*>([\s\S]*?)<\/td>/g)].map(cell=>strip(cell[1]))))
      .map(cells=>({analysis:cells[0],kind:cells[1],sex:cells[2],results:Number(cells[3].replaceAll(',','')),
        valid:Number(cells[4].replaceAll(',','')),failed:Number(cells[5].replaceAll(',','')),term:cells[6],
        significant:Number(cells[7].replaceAll(',','')),cells}));
  }
  return {get,set,click,inventory,downloads,controls:sidebar,data};
}

function sum(rows,key='results'){return rows.reduce((total,row)=>total+row[key],0);}
function kind(rows,name){return rows.filter(row=>row.kind===name);}
const tests=[];
const test=(name,callback)=>tests.push([name,callback]);

test('overview inventory applies atlas, method, step, model and threshold changes',()=>{
  const app=boot();
  assert.equal(sum(kind(app.inventory(),'spearman')),4);
  assert.equal(sum(kind(app.inventory(),'lmm')),5);
  app.set('filter-atlas','atlas_A');
  assert.equal(sum(kind(app.inventory(),'spearman')),3);
  assert.equal(sum(kind(app.inventory(),'lmm')),3);
  assert.ok(app.inventory().every(row=>row.analysis.startsWith('atlas_A_')));
  app.set('filter-statistic','trimmean_5');
  assert.equal(sum(kind(app.inventory(),'spearman')),1);
  assert.equal(sum(kind(app.inventory(),'lmm')),1);
  assert.equal(sum(kind(app.inventory(),'lmm'),'failed'),1);
  app.set('filter-step','step_0');
  assert.equal(sum(app.inventory()),0);
  app.click('reset-filters');
  assert.equal(sum(app.inventory()),9);
  app.set('filter-model','skin_double');
  assert.equal(sum(kind(app.inventory(),'spearman')),2);
  assert.equal(sum(kind(app.inventory(),'lmm')),2);
  app.set('filter-threshold','80');
  assert.equal(sum(app.inventory()),0);
});

test('overview sex treatment affects regression inventory only and filtered export matches',()=>{
  const app=boot();
  app.set('filter-sex','random');
  assert.equal(sum(kind(app.inventory(),'spearman')),4);
  assert.equal(sum(kind(app.inventory(),'lmm')),2);
  assert.ok(kind(app.inventory(),'lmm').every(row=>row.sex==='random'));
  app.click('export-overview');
  assert.equal(app.downloads.length,1);
  const csv=app.downloads[0].csv;
  assert.match(csv,/sex_effect_choice/);
  assert.match(csv,/random/);
  assert.doesNotMatch(csv,/fixed/);
});

test('typing significance cutoff updates counts immediately without hiding rows',()=>{
  const app=boot();
  assert.equal(sum(kind(app.inventory(),'spearman'),'significant'),3);
  assert.equal(sum(kind(app.inventory(),'lmm'),'significant'),3);
  app.set('alpha','0.02','input');
  assert.equal(sum(kind(app.inventory(),'spearman'),'significant'),1);
  assert.equal(sum(kind(app.inventory(),'lmm'),'significant'),1);
  assert.equal(sum(app.inventory()),9);
  app.set('significant-only',true);
  assert.equal(sum(kind(app.inventory(),'spearman')),1);
  assert.equal(sum(kind(app.inventory(),'lmm')),1);
});

test('overview uses selected Spearman significance measure and regression coefficient',()=>{
  const app=boot();
  app.set('spearman-p','p_permutation');
  assert.equal(sum(kind(app.inventory(),'spearman'),'significant'),2);
  app.set('lmm-term','E:ef_sf');
  assert.equal(sum(kind(app.inventory(),'lmm'),'significant'),2);
  assert.ok(kind(app.inventory(),'lmm').every(row=>row.term==='E:ef_sf'));
  assert.equal(sum(app.inventory()),9);
});

test('overview respects raw/scaled and valid-only selectors',()=>{
  const app=boot();
  app.set('filter-values','scaled');
  assert.equal(sum(kind(app.inventory(),'spearman')),1);
  assert.equal(sum(kind(app.inventory(),'lmm')),5);
  app.set('valid-only',true);
  assert.equal(sum(kind(app.inventory(),'lmm')),4);
  assert.equal(sum(kind(app.inventory(),'lmm'),'failed'),0);
});

test('table views update after changes and reset preserves filtered overview behavior',()=>{
  const app=boot();
  app.click('tab-lmm');
  app.set('filter-sex','random');
  assert.match(app.get('lmm-results').innerHTML,/2 rows/);
  app.click('tab-overview');
  assert.equal(sum(kind(app.inventory(),'lmm')),2);
  app.click('tab-spearman');
  app.set('filter-values','scaled');
  assert.match(app.get('spearman-results').innerHTML,/1 rows/);
  app.click('tab-overview');
  assert.equal(sum(kind(app.inventory(),'spearman')),1);
  app.click('reset-filters');
  assert.equal(sum(app.inventory()),9);
});

test('provenance disables inapplicable controls and returning to overview reenables them',()=>{
  const app=boot();
  assert.ok(app.get('filter-scope').textContent||app.get('filter-scope').innerHTML);
  app.click('tab-provenance');
  assert.ok(app.controls.every(control=>control.disabled),'Every sidebar input/select should be disabled on provenance');
  assert.match(app.get('filter-scope').textContent+' '+app.get('filter-scope').innerHTML,/provenance|complete run|unfiltered/i);
  app.click('tab-overview');
  for(const id of ['filter-atlas','filter-sex','alpha','lmm-term','spearman-p'])assert.equal(app.get(id).disabled,false,id);
});

for(const [name,callback] of tests){callback();console.log('PASS '+name);}
console.log(`${tests.length} filter interaction cases passed`);
