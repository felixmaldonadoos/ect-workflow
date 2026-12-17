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
  spearman.forEach(row=>row.r_squared=row.rho*row.rho);
  const coefficient = (estimate, p) => ({estimate, p_value:p, q_value:null, std_error:.1, ci_low:estimate-.2, ci_high:estimate+.2});
  const fit = (index, sex, status, p, interactionP) => make(index, {
    sex_effect_choice:sex, status, converged:true, fit_backend:sex==='fixed'?'ols':'mixedlm',
    link_function:'identity', distribution_family:'gaussian', coefficient_scale:'cgi_change', backend_version:'legacy',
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
      link_function:kind==='lmm'?'identity':'',distribution_family:kind==='lmm'?'gaussian':'',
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

function boot(data=fixture(), renderedHtml) {
  const html=renderedHtml || template.replaceAll('__REPORT_TITLE__','Filter fixture').replace(
    '__REPORT_SCRIPTS__','<script id="report-data" type="application/json">'+JSON.stringify(data)+'</script>');
  const elements=new Map(), downloads=[], urls=new Map(), blobSizes=[];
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
  elements.get('report-data').textContent=html.match(/<script id="report-data" type="application\/json">([\s\S]*?)<\/script>/)[1];
  const chunks=[...html.matchAll(/<script class="report-chunk" type="text\/plain">([\s\S]*?)<\/script>/g)]
    .map(match=>({textContent:match[1]}));
  const controls=[...elements.values()].filter(element=>element.tagName==='SELECT'||element.tagName==='INPUT');
  const sidebar=controls.filter(element=>element.id!=='matrix-kind');
  const document={title:'Filter fixture',getElementById:id=>elements.get(id)||null,
    querySelectorAll(selector){
      if(selector==='script.report-chunk')return chunks;
      if(selector==='[data-view]')return [...elements.values()].filter(element=>element.dataset.view);
      if(selector==='.view')return [...elements.values()].filter(element=>element.id.startsWith('view-'));
      if(selector.replace(/\s/g,'')==='.filtersselect,.filtersinput')return sidebar;
      if(selector.replace(/\s/g,'')==='.filtersinput,.filtersselect')return sidebar;
      throw Error('DOM adapter needs selector: '+selector);
    },
    createElement(){return{click(){downloads.push({name:this.download,csv:urls.get(this.href)});}};}};
  const Blob=class{constructor(parts){blobSizes.push(parts.map(part=>part.length));this.text=parts.join('');}};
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
        significant:Number(cells[7].replaceAll(',','')),link:cells[15],family:cells[16],
        convergedWithoutWald:Number(cells[17].replaceAll(',','')),notConverged:Number(cells[18].replaceAll(',','')),
        convergenceUnknown:Number(cells[19].replaceAll(',','')),cells}));
  }
  return {get,set,click,inventory,downloads,controls:sidebar,data,blobSizes};
}

if(process.argv[3]){
  const app=boot(null,fs.readFileSync(process.argv[3],'utf8'));
  for(const kind of ['spearman','lmm']){
    app.click('tab-'+kind);
    app.click('export-'+kind);
  }
  console.log(JSON.stringify(app.downloads));
  return;
}

function sum(rows,key='results'){return rows.reduce((total,row)=>total+row[key],0);}
function kind(rows,name){return rows.filter(row=>row.kind===name);}
const tests=[];
const test=(name,callback)=>tests.push([name,callback]);

test('large filtered CSV creates multiple Blob parts and includes late columns',()=>{
  const data=fixture();
  data.spearman[0].extra='x'.repeat(600000);
  data.spearman[1].extra='y'.repeat(600000);
  data.spearman[3].late_column='last';
  const app=boot(data);
  app.click('tab-spearman');
  app.click('export-spearman');
  assert.ok(app.blobSizes[0].length>2);
  assert.match(app.downloads[0].csv,/\blate_column\b/);
  assert.ok(app.downloads[0].csv.includes(data.spearman[0].extra));
  assert.ok(app.downloads[0].csv.includes(data.spearman[1].extra));
  assert.ok(app.downloads[0].csv.includes('last'));
});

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
  for(const id of ['filter-atlas','filter-sex','filter-link','alpha','lmm-term','spearman-p'])assert.equal(app.get(id).disabled,false,id);
});

function linkFixture(){
  const data=fixture();
  data.lmm.push(...data.lmm.map(row=>({...row,analysis:row.analysis+'_log',link_function:'log',fit_backend:'scipy_gaussian_log_ml',
    backend_version:'1',coefficient_scale:'log_mean_cgi_change',
    terms:Object.fromEntries(Object.entries(row.terms).map(([term,value])=>[term,{...value,estimate:.002,ci_low:.001,ci_high:.003}]))})));
  data.overview.push(...data.overview.filter(row=>row.kind==='lmm').map(row=>({...row,analysis:row.analysis+'_log',link_function:'log'})));
  return data;
}

test('link and sex selectors update inventory and exports without filtering Spearman',()=>{
  const app=boot(linkFixture());
  assert.equal(sum(kind(app.inventory(),'lmm')),10);
  app.set('filter-link','log');
  assert.equal(sum(kind(app.inventory(),'spearman')),4);
  assert.equal(sum(kind(app.inventory(),'lmm')),5);
  assert.ok(kind(app.inventory(),'lmm').every(row=>row.link==='log'&&row.family==='gaussian'));
  app.set('filter-sex','random');
  assert.equal(sum(kind(app.inventory(),'lmm')),2);
  app.set('lmm-term','E:ef_sf');
  app.set('alpha','0.02','input');
  app.set('significant-only',true);
  assert.equal(sum(kind(app.inventory(),'lmm')),1);
  app.click('export-overview');
  assert.match(app.downloads[0].csv,/link_function/);
  assert.match(app.downloads[0].csv,/log/);
  assert.doesNotMatch(app.downloads[0].csv,/identity/);
  app.click('tab-lmm');
  assert.match(app.get('lmm-results').innerHTML,/1 rows/);
  app.click('export-lmm');
  assert.match(app.downloads[1].csv,/log_mean_cgi_change/);
  app.click('reset-filters');
  assert.equal(app.get('filter-link').value,'');
  app.click('tab-overview');
  assert.equal(sum(kind(app.inventory(),'lmm')),10);
});

test('regression matrices retain separate family/link scales and export descriptors',()=>{
  const app=boot(linkFixture());
  app.set('filter-atlas','atlas_A');
  app.click('tab-matrix');
  assert.equal(app.get('filter-link').disabled,true);
  app.set('matrix-kind','lmm');
  assert.equal(app.get('filter-link').disabled,false);
  const html=app.get('matrix-results').innerHTML;
  assert.equal((html.match(/class="matrix-facet"/g)||[]).length,2);
  assert.match(html,/data-link="identity"/);
  assert.match(html,/data-link="log"/);
  assert.match(html,/log-mean CGI change/);
  assert.match(html,/0\.2<\/span>/);
  assert.match(html,/0\.002<\/span>/);
  assert.doesNotMatch(html,/duplicate cells/);
  app.click('export-matrix');
  assert.match(app.downloads[0].csv,/link_function/);
  assert.match(app.downloads[0].csv,/identity/);
  assert.match(app.downloads[0].csv,/log/);
  app.set('filter-link','log');
  assert.equal((app.get('matrix-results').innerHTML.match(/class="matrix-facet"/g)||[]).length,1);
  app.click('export-matrix');
  assert.doesNotMatch(app.downloads[1].csv,/identity/);
  app.set('matrix-kind','spearman');
  assert.equal(app.get('filter-link').disabled,true);
  assert.match(app.get('matrix-count').textContent,/3 configurations/);
  app.click('tab-spearman');
  assert.equal(app.get('filter-link').disabled,true);
  app.click('tab-provenance');
  assert.equal(app.get('filter-link').disabled,true);
});

test('ROI dialogs keep all link configurations and use separate forest axes',()=>{
  const app=boot(linkFixture());
  app.set('filter-link','log');
  app.click('tab-lmm');
  const inspect=app.get('lmm-results').querySelectorAll('[data-detail-index]')[0];
  assert.ok(inspect);
  inspect.click();
  const html=app.get('roi-dialog-body').innerHTML;
  assert.equal((html.match(/class="svg-forest"/g)||[]).length,2);
  assert.match(html,/gaussian \/ identity link/);
  assert.match(html,/gaussian \/ log link/);
  assert.match(html,/log_mean_cgi_change/);
  app.click('export-roi-lmm');
  assert.match(app.downloads[0].csv,/identity/);
  assert.match(app.downloads[0].csv,/log/);
});

function flatCsv(csv){
  const [header,...lines]=csv.replace(/^\ufeff/,'').trimEnd().split('\r\n');
  const keys=header.split(',');
  return lines.map(line=>Object.fromEntries(line.split(',').map((value,index)=>[keys[index],value])));
}

test('Spearman r_squared is visible and survives filtered ROI and matrix exports',()=>{
  const app=boot();
  app.click('tab-spearman');
  app.set('filter-values','scaled');
  assert.match(app.get('spearman-results').innerHTML,/r_squared/);
  assert.match(app.get('spearman-results').innerHTML,/>0\.04<\/td>/);
  app.click('export-spearman');
  let rows=flatCsv(app.downloads[0].csv);
  assert.equal(rows.length,1);
  assert.equal(Number(rows[0].rho),-.2);
  assert.equal(Number(rows[0].r_squared),-.2*-.2);
  app.get('spearman-results').querySelectorAll('[data-detail-index]')[0].click();
  assert.match(app.get('roi-dialog-body').innerHTML,/r_squared/);
  app.click('export-roi-spearman');
  rows=flatCsv(app.downloads[1].csv);
  assert.equal(Number(rows[0].r_squared),-.2*-.2);
  app.set('filter-atlas','atlas_A');
  app.click('tab-matrix');
  // Colors and the exported effect retain signed rho, not its square.
  assert.match(app.get('matrix-results').innerHTML,/background:rgb\(212,227,237\)/);
  app.click('export-matrix');
  rows=flatCsv(app.downloads[2].csv);
  assert.equal(rows.length,1);
  assert.equal(Number(rows[0].effect),-.2);
  assert.equal(Number(rows[0].r_squared),-.2*-.2);
});

test('Spearman r_squared exports zero and leaves unavailable associations blank',()=>{
  const data=fixture();
  Object.assign(data.spearman[0],{rho:0,r_squared:0});
  Object.assign(data.spearman[1],{rho:null,r_squared:null});
  const app=boot(data);
  app.click('tab-spearman');
  app.click('export-spearman');
  const rows=flatCsv(app.downloads[0].csv);
  const zero=rows.find(row=>row.roi==='lh.A'&&row.roi_statistic==='mean');
  const unavailable=rows.find(row=>row.roi==='rh.B');
  assert.equal(zero.rho,'0');
  assert.equal(zero.r_squared,'0');
  assert.equal(unavailable.rho,'');
  assert.equal(unavailable.r_squared,'');
});

test('named regression formulas stay distinct and labeled in tables matrices forests and exports',()=>{
  const data=fixture();
  data.lmm.forEach(row=>Object.assign(row,{formula_name:'baseline',full_formula:'cgi_change ~ E + age',null_formula:'cgi_change ~ age'}));
  data.lmm.push(...data.lmm.map(row=>({...row,analysis:row.analysis+'_adjusted',formula_name:'adjusted',
    full_formula:'cgi_change ~ E + age + cgi_start',null_formula:'cgi_change ~ age + cgi_start'})));
  const app=boot(data);
  app.click('tab-lmm');
  assert.match(app.get('lmm-results').innerHTML,/Formula/);
  assert.match(app.get('lmm-results').innerHTML,/>baseline<\/td>/);
  assert.match(app.get('lmm-results').innerHTML,/>adjusted<\/td>/);
  app.click('export-lmm');
  assert.match(app.downloads[0].csv,/formula_name/);
  assert.match(app.downloads[0].csv,/full_formula/);
  assert.match(app.downloads[0].csv,/baseline/);
  assert.match(app.downloads[0].csv,/adjusted/);
  app.get('lmm-results').querySelectorAll('[data-detail-index]')[0].click();
  const forest=app.get('roi-dialog-body').innerHTML;
  assert.match(forest,/baseline · mean/);
  assert.match(forest,/adjusted · mean/);
  app.set('filter-atlas','atlas_A');
  app.click('tab-matrix');
  app.set('matrix-kind','lmm');
  const matrix=app.get('matrix-results').innerHTML;
  assert.match(matrix,/formula baseline/);
  assert.match(matrix,/formula adjusted/);
  assert.doesNotMatch(matrix,/duplicate cells/);
  app.click('export-matrix');
  const rows=flatCsv(app.downloads[1].csv);
  assert.equal(rows.length,6);
  assert.deepEqual([...new Set(rows.map(row=>row.formula_name))].sort(),['adjusted','baseline']);
  assert.ok(rows.filter(row=>row.formula_name==='adjusted').every(row=>row.full_formula==='cgi_change ~ E + age + cgi_start'));
  assert.ok(rows.filter(row=>row.formula_name==='baseline').every(row=>row.null_formula==='cgi_change ~ age'));
});

test('unavailable Wald counts distinguish convergence and update with regression filters',()=>{
  const data=linkFixture();
  Object.assign(data.lmm[5],{status:'failed',converged:true,likelihood_valid:true,inference_valid:false,
    sex_variance_boundary:true,validated_convergence:true,terms:{},error:'Variance boundary'});
  Object.assign(data.lmm[6],{status:'failed',converged:false,likelihood_valid:false,inference_valid:false,
    sex_variance_boundary:true,optimizer_success:true,terms:{},error:'Score tolerance not met'});
  Object.assign(data.lmm[7],{status:'failed',converged:null,inference_valid:null,terms:{},error:'Legacy convergence unavailable'});
  const app=boot(data);
  const counts=()=>{const rows=kind(app.inventory(),'lmm');return [sum(rows,'convergedWithoutWald'),sum(rows,'notConverged'),sum(rows,'convergenceUnknown')];};
  assert.deepEqual(counts(),[2,1,1]);
  assert.match(app.get('view-overview').innerHTML,/2 converged; 1 did not converge; 1 have unknown convergence/);
  app.set('filter-sex','random');
  assert.deepEqual(counts(),[0,1,0]);
  app.set('filter-link','log');
  assert.deepEqual(counts(),[0,1,0]);
  app.set('filter-sex','fixed');
  assert.deepEqual(counts(),[1,0,1]);
  app.click('export-overview');
  const exported=flatCsv(app.downloads[0].csv).filter(row=>row.kind==='lmm');
  assert.equal(exported.reduce((sum,row)=>sum+Number(row.n_converged_without_wald),0),1);
  assert.equal(exported.reduce((sum,row)=>sum+Number(row.n_not_converged),0),0);
  assert.equal(exported.reduce((sum,row)=>sum+Number(row.n_convergence_unknown),0),1);
  app.set('significant-only',true);
  assert.deepEqual(counts(),[0,0,0]);
  app.click('reset-filters');
  assert.deepEqual(counts(),[2,1,1]);
  app.click('tab-lmm');
  assert.match(app.get('lmm-results').innerHTML,/Wald inference/);
  assert.match(app.get('lmm-results').innerHTML,/Converged/);
  assert.match(app.get('lmm-results').innerHTML,/Sex variance boundary/);
});

test('global normalization variants remain visible in inventories details matrices and CSV exports',()=>{
  const data=fixture();
  for(const kind of ['spearman','lmm']){
    data[kind].forEach(row=>row.normed_global_field=false);
    data[kind].push(...data[kind].map(row=>({...row,analysis:row.analysis+'_normalized',
      normalization_method:'divide',normalization_column:'magnE_mean_brain_mean',normed_global_field:true})));
  }
  const app=boot(data);
  assert.match(app.get('view-overview').innerHTML,/normed_global_field/);
  app.click('export-overview');
  let rows=flatCsv(app.downloads[0].csv);
  assert.deepEqual([...new Set(rows.map(row=>row.normed_global_field))].sort(),['false','true']);
  app.set('filter-normalization','divide');
  app.click('export-overview');
  assert.ok(flatCsv(app.downloads[1].csv).every(row=>row.normed_global_field==='true'));
  for(const kind of ['spearman','lmm']){
    app.click('tab-'+kind);
    assert.match(app.get(kind+'-results').innerHTML,/normed_global_field/);
    app.click('export-'+kind);
    rows=flatCsv(app.downloads.at(-1).csv);
    assert.ok(rows.length>0&&rows.every(row=>row.normed_global_field==='true'));
  }
  app.get('lmm-results').querySelectorAll('[data-detail-index]')[0].click();
  const details=app.get('roi-dialog-body').innerHTML;
  assert.match(details,/normed_global_field/);
  assert.match(details,/normed_global_field true/);
  assert.match(details,/normed_global_field false/);
  assert.equal((details.match(/class="svg-forest"/g)||[]).length,2);
  app.click('export-roi-lmm');
  rows=flatCsv(app.downloads.at(-1).csv);
  assert.deepEqual([...new Set(rows.map(row=>row.normed_global_field))].sort(),['false','true']);
  app.click('reset-filters');
  app.set('filter-atlas','atlas_A');
  app.click('tab-matrix');
  app.set('matrix-kind','lmm');
  const matrix=app.get('matrix-results').innerHTML;
  assert.equal((matrix.match(/class="matrix-facet"/g)||[]).length,2);
  assert.match(matrix,/normed_global_field true/);
  assert.match(matrix,/normed_global_field false/);
  assert.doesNotMatch(matrix,/duplicate cells/);
  app.click('export-matrix');
  rows=flatCsv(app.downloads.at(-1).csv);
  assert.deepEqual([...new Set(rows.map(row=>row.normed_global_field))].sort(),['false','true']);
});

for(const [name,callback] of tests){callback();console.log('PASS '+name);}
console.log(`${tests.length} filter interaction cases passed`);
