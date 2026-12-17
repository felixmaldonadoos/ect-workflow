"""Offline report controls filter saved q-values and render untrusted labels as text."""

import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest


TEMPLATE = Path(__file__).resolve().parents[1] / "src/simnibs_parcel_analysis/fscore_report_template.html"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is needed to exercise browser interactions")
def test_report_controls_keep_global_q_values_and_unavailable_rows():
    source = TEMPLATE.read_text()
    script = re.search(r"<script>\s*([\s\S]*?)</script>", source).group(1)
    syntax = subprocess.run(["node", "--check"], input=script, text=True, capture_output=True, timeout=30)
    assert syntax.returncode == 0, syntax.stderr
    assert not re.search(r"(?:src|href)=[\"']https?://", source)
    records = []
    for index in range(51):
        available = index != 50
        records.append({
            "feature_id": f"lh.roi_{index}", "roi_name": "Needle <img src=x onerror=alert(1)>" if index == 0 else f"ROI {index}",
            "comparison_block": "efield" if index < 25 else "dosage",
            "comparison_age_view": "standard" if index < 30 else "binned",
            "atlas": "hcp_parcel", "roi_statistic": "mean", "global_field_normalization": "raw",
            "model_type_dir": "skin_double", "step": "step_0", "threshold": 80,
            "asf": "asf_5", "dataset_root": "all_datasets", "field_name": "magnE_mean" if available else "other_field",
            "comparison_available": available, "comparison_status": "ok" if available else "unavailable",
            "comparison_reason": "" if available else "no_roi_support",
            "comparison_f_statistic": (12.0 if index == 0 else 1.0) if available else None,
            "comparison_f_p_value": (.001 if index == 0 else .4) if available else None,
            "comparison_q_value": (.01 if index == 0 else .8) if available else None,
            "comparison_f_df_num": 2 if available else None, "comparison_f_df_den": 27 if available else None,
            "comparison_partial_r_squared": .2 if available else None,
            "comparison_cohens_f_squared": (.5 if index == 0 else 0 if index == 1 else None if index == 2 else .25) if available else None,
            "n_observations": 35 if available else 0, "n_people": 26 if available else 0,
            "n_input": 35, "n_missing": 0 if available else 35, "n_dropped": 0 if available else 35,
            "comparison_full_formula": "cgi_change ~ E * ef_sf + age",
            "comparison_null_formula": "cgi_change ~ ef_sf + age",
            "full_fit_error": "" if available else "<svg onload=alert(2)> unavailable",
            "null_fit_error": "" if available else "No observed courses",
        })
    columns = list(records[0])
    payload = {
        "columns": columns, "rows": [[row[name] for name in columns] for row in records],
        "alpha": .05, "generated_at": "2026-12-17", "fdr_description": "Global pooled BH",
        "counts": {"experiments": 12, "analyses": 24, "f_test_rows": 51, "available": 50,
                   "unavailable": 1, "nominal_significant": 1, "bh_significant": 1},
        "caveats": ["Saved q-values do not change with filtering."],
        "provenance": [{"block": "efield", "age_view": "standard", "master_family": "standard",
                        "analysis": "example", "global_field_normalization": "raw",
                        "result_directory": "<img src=x>", "source_master_sha256": "abc"}],
    }
    harness = r'''
const assert=require('node:assert/strict'),vm=require('node:vm');
const input=JSON.parse(require('node:fs').readFileSync(0,'utf8')),tags=[];
class Element{
 constructor(tag='div'){this.tag=tag;this.children=[];this.listeners={};this.value='';this._text='';this.hidden=false;}
 appendChild(child){this.children.push(child);return child;}
 replaceChildren(...children){this.children=children;this._text='';}
 set textContent(value){this._text=String(value);this.children=[];}
 get textContent(){return this._text+this.children.map(child=>child.textContent).join('');}
 set innerHTML(value){throw new Error('Data must be rendered through textContent');}
 setAttribute(name,value){this[name]=String(value);}
 addEventListener(event,handler){this.listeners[event]=handler;}
 scrollIntoView(){}
}
const nodes=Object.fromEntries(input.ids.map(id=>[id,new Element()]));
nodes['fscore-data'].textContent=JSON.stringify(input.payload);
const document={getElementById(id){assert.ok(nodes[id],'Missing template element '+id);return nodes[id];},
 createElement(tag){tags.push(tag);return new Element(tag);}};
vm.runInNewContext(input.script,{document,console,setTimeout(fn){fn();return 1;},clearTimeout(){}});
const fire=(id,event)=>{assert.ok(nodes[id].listeners[event],id+' '+event);nodes[id].listeners[event]();};
const body=nodes['result-body'];
const configLabels=nodes['config-filter'].children.map(option=>option.textContent);
assert.equal(configLabels.length,3);assert.equal(new Set(configLabels).size,3);
assert.ok(configLabels.some(label=>label.includes('magnE_mean')));
assert.ok(configLabels.some(label=>label.includes('other_field')));
assert.equal(body.children.length,50);
assert.match(nodes['selection-count'].textContent,/51 of 51/);
const savedQ=body.children[0].children[6].textContent;
assert.equal(body.children[0].children[9].textContent,'0.500');
nodes.sort.value='f2';fire('sort','change');
assert.equal(body.children[0].children[9].textContent,'0.500');
assert.equal(body.children[49].children[9].textContent,'—');
nodes.search.value='ROI 1';fire('search','input');
assert.ok(body.children.some(row=>row.children[9].textContent==='0'));
nodes.search.value='ROI 2';fire('search','input');
const missingEffect=body.children.find(row=>row.children[0].textContent==='ROI 2lh.roi_2');
assert.ok(missingEffect);assert.equal(missingEffect.children[9].textContent,'—');
assert.match(missingEffect.children[11].textContent,/Available/);
missingEffect.children[12].children[0].listeners.click();
assert.match(nodes['detail-values'].textContent,/Cohen’s f²—/);
fire('reset','click');
nodes['block-filter'].value='efield';fire('block-filter','change');
assert.equal(body.children.length,25);assert.equal(body.children[0].children[6].textContent,savedQ);
nodes['significance-filter'].value='q';fire('significance-filter','change');
assert.equal(body.children.length,1);assert.equal(body.children[0].children[6].textContent,savedQ);
nodes.search.value='<img';fire('search','input');assert.equal(body.children.length,1);
assert.match(body.children[0].textContent,/<img src=x onerror=alert\(1\)>/);
fire('reset','click');assert.equal(body.children.length,50);fire('next','click');
assert.equal(body.children.length,1);assert.match(body.children[0].textContent,/Unavailable/);
assert.equal(body.children[0].children[4].textContent,'—');assert.equal(body.children[0].children[6].textContent,'—');
assert.equal(body.children[0].children[9].textContent,'—');
nodes['status-filter'].value='unavailable';fire('status-filter','change');
assert.equal(body.children.length,1);assert.match(body.children[0].textContent,/no_roi_support/);
body.children[0].children[12].children[0].listeners.click();
assert.equal(nodes['row-details'].hidden,false);
assert.match(nodes['detail-values'].textContent,/<svg onload=alert\(2\)> unavailable/);
assert.match(nodes['detail-values'].textContent,/No observed courses/);
nodes['source-details'].open=true;fire('source-details','toggle');
assert.match(nodes['source-values'].textContent,/<img src=x>/);
assert.ok(!tags.some(tag=>['img','script','svg'].includes(tag)));
assert.equal(nodes['bh-count'].textContent,'1');
console.log('Offline filters, pagination, unavailable rows, safe text and fixed pooled q passed');
'''
    completed = subprocess.run(["node", "-e", harness],
                               input=json.dumps({"script": script, "payload": payload,
                                                 "ids": re.findall(r'\bid="([^"]+)"', source)}),
                               text=True, capture_output=True, timeout=30)
    assert completed.returncode == 0, completed.stdout + completed.stderr
