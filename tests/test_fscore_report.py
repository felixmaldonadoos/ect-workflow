"""Final aggregate integrity, pooled BH and offline F-report contracts."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
from scipy.stats import f, false_discovery_control

from simnibs_parcel_analysis.fscore_report import build_fscore_report

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "cli/postprocessing/report_fscore.py"
FULL = "cgi_change ~ cgi_start + age + C(sex) + C(electrode_placement) + E + ef_sf + E:ef_sf"
NULLS = {
    "efield":"cgi_change ~ cgi_start + age + C(sex) + C(electrode_placement) + ef_sf",
    "dosage":"cgi_change ~ cgi_start + age + C(sex) + C(electrode_placement) + E",
    "electrode_placement":"cgi_change ~ cgi_start + age + C(sex) + E + ef_sf + E:ef_sf",
    "interaction":"cgi_change ~ cgi_start + age + C(sex) + C(electrode_placement) + E + ef_sf",
}


def write_csv(path, rows, delimiter=","):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),delimiter=delimiter)
        writer.writeheader();writer.writerows(rows)


def read_csv(path):
    with path.open(newline="") as stream:return list(csv.DictReader(stream))


def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data))


def update_rows(folder,change):
    rows=read_csv(folder/"f_tests.csv");change(rows);write_csv(folder/"f_tests.csv",rows)
    summary=json.loads((folder/"summary.json").read_text())
    summary["artifacts_sha256"]["f_tests.csv"]=sha256((folder/"f_tests.csv").read_bytes()).hexdigest()
    write_json(folder/"summary.json",summary)


@pytest.fixture
def saved(tmp_path):
    root=tmp_path/"controller";experiments=[];folders=[]
    for bi,block in enumerate(("efield","dosage","electrode_placement")):
      for age in ("standard","binned"):
       for family in ("standard","cabnp"):
        parent=root/block/f"{age}_{family}";batch=parent/"lmm_saved"
        experiments.append(dict(block=block,age_view=age,master_family=family,results_root=str(parent),job_id="123"))
        atlas="surface" if family=="standard" else "cabnp_volume";base=f"{atlas}_mean"
        source=f"/unavailable/{age}/{family}/master.csv";source_hash=sha256(source.encode()).hexdigest()
        write_csv(batch/"masters.tsv",[dict(analysis=base,atlas=atlas,roi_statistic="mean",master_path=source)],"\t")
        registrations=[]
        for mode in ("raw","normalized"):
          name=f"{base}_{mode}_fscore_{block}_{age}";folder=batch/"lmm"/name;folders.append(folder)
          registrations.append(dict(analysis=name,atlas=atlas,roi_statistic="mean",master_path=source,
              global_field_normalization=mode,link_function="identity",comparison_block=block,comparison_age_view=age))
          norm=dict(normalization_method="divide" if mode=="normalized" else "none",
                    normalization_column="magnE_mean_brain_mean" if mode=="normalized" else "",
                    normed_global_field=mode=="normalized")
          config=dict(configuration_id="config1",asf="asf_5",dataset_root="all_datasets",model_type_dir="skin_double",
                      step="step_0",threshold=80,field_name="magnE_mean",**norm)
          features={"lh.one":"magnE_mean_lh.one","rh.two":"magnE_mean_rh.two"}
          if family=="cabnp":features["rh.missing"]="magnE_mean_rh.missing"
          blocks=[block,"interaction"] if block=="efield" else [block]
          refs={};mapping={};rows=[];fullid=f"full-{block}-{mode}"
          for fi,feature in enumerate(features):
            missing=feature=="rh.missing";n=0 if missing else 35;cohort="empty" if missing else "complete"
            mapping[feature]={}
            for contrast in blocks:
              kind="interaction" if contrast=="interaction" else "primary"
              ref=f"ref-{feature}-{contrast}";nullid=f"null-{contrast}"
              mapping[feature][kind]=ref
              refs[ref]=dict(null_reference_id=ref,cohort_id=cohort,cohort_sha256=cohort,n_observations=n,
                             null_model_id=nullid,null_formula=NULLS[contrast],normalization=norm)
              dfn=2 if contrast in ("efield","dosage") else 1;dfd=27;stat=20/(1+fi+bi)
              row=dict(**config,analysis=name,atlas=atlas,roi_statistic="mean",feature_id=feature,roi_name=feature,
                comparison_block=contrast,comparison_age_view=age,cohort_id=cohort,cohort_sha256=cohort,null_reference_id=ref,
                n_observations=n,n_people=0 if missing else 26,n_input=35,n_missing=35-n,n_dropped=35-n,
                comparison_requested_method="partial_f",comparison_status="unavailable" if missing else "ok",
                comparison_method="partial_f",comparison_relation="undetermined" if missing else "null_nested_in_full",
                comparison_reason="no_observations" if missing else "",comparison_full_model_id=fullid,
                comparison_n_observations="NaN" if missing else n,
                comparison_null_model_id=nullid,comparison_full_formula=FULL,comparison_null_formula=NULLS[contrast],
                comparison_full_rank="NaN" if missing else 8,comparison_null_rank="NaN" if missing else 8-dfn,
                comparison_full_rss="NaN" if missing else 10,comparison_null_rss="NaN" if missing else 10*(1+stat*dfn/dfd),
                comparison_f_statistic="NaN" if missing else stat,comparison_f_p_value="NaN" if missing else f.sf(stat,dfn,dfd),
                comparison_f_df_num="NaN" if missing else dfn,comparison_f_df_den="NaN" if missing else dfd,
                comparison_partial_r_squared="NaN" if missing else stat*dfn/(stat*dfn+dfd),
                full_fit_status="failed",full_fit_error="Wald inference unavailable; F remains eligible")
              rows.append(row)
          planned=len(features)*len(blocks)
          common=dict(comparison_block=block,comparison_age_view=age,f_test_blocks=blocks,planned_f_tests=planned,
                      comparison_settings=dict(method="partial_f"))
          run=dict(**common,analysis_name=name,atlas=atlas,roi_statistic="mean",global_field_normalization=mode,
            link_function="identity",sex_effects=["fixed"],planned_feature_fits=len(features),features=features,
            configurations=[dict(config,sha256="a"*64)],inputs=dict(master_path=dict(path=source,sha256=source_hash)),
            feature_null_references=dict(config1=dict(fixed=mapping)),null_references=refs,
            models=dict(fixed=dict(full=dict(model_id=fullid,fixed_formula=FULL))))
          write_json(folder/"run.json",run);write_csv(folder/"f_tests.csv",rows)
          write_json(folder/"summary.json",dict(**common,status="complete",f_test_rows=planned,
              artifacts_sha256={"f_tests.csv":sha256((folder/"f_tests.csv").read_bytes()).hexdigest()}))
        write_csv(batch/"analyses.tsv",registrations,"\t")
    write_csv(root/"experiments.tsv",experiments,"\t")
    return root,folders


def payload(output):
    text=(output/"index.html").read_text()
    match=re.search(r'<script[^>]*id=["\']fscore-data["\'][^>]*>(.*?)</script>',text,re.S)
    assert match
    return json.loads(match.group(1))


def test_complete_report_pools_bh_without_wald_filtering_and_preserves_sources(saved):
    root,folders=saved
    before={str(p):sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    result=build_fscore_report(root)
    assert result['status']=='complete'
    assert result['counts']['experiments']==12
    assert result['counts']['analyses']==24
    assert result['counts']['f_test_rows']==80
    assert result['counts']['available']==64
    assert result['counts']['unavailable']==16
    rows=read_csv(root/'report_fscore/f_scores.csv')
    valid=[r for r in rows if r['comparison_available']=='True']
    expected=false_discovery_control(np.array([float(r['comparison_f_p_value']) for r in valid]),method='bh')
    np.testing.assert_allclose([float(r['comparison_q_value']) for r in valid],expected)
    np.testing.assert_allclose([float(r['comparison_cohens_f_squared']) for r in valid],
        [(float(r['comparison_null_rss'])-float(r['comparison_full_rss']))/float(r['comparison_full_rss']) for r in valid])
    first=valid[0]
    interaction=next(r for r in valid if r['analysis']==first['analysis']
                     and r['feature_id']==first['feature_id'] and r['comparison_block']=='interaction')
    assert float(first['comparison_cohens_f_squared']) != float(interaction['comparison_cohens_f_squared'])
    assert all(r['full_fit_status']=='failed' for r in valid)
    skipped=[r for r in rows if r['comparison_available']=='False']
    assert all(r['comparison_q_value']=='NaN' and r['comparison_f_statistic']=='NaN' for r in skipped)
    assert all(r['comparison_reason']=='no_observations' and r['n_observations']=='0' for r in skipped)
    assert all(r['comparison_cohens_f_squared']=='NaN' for r in skipped)
    data=payload(root/'report_fscore');idx={k:i for i,k in enumerate(data['columns'])}
    assert len(data['rows'])==80
    assert len(data['columns'])==len(idx)
    assert {'asf','dataset_root','model_type_dir','step','threshold','field_name','source_table','source_row'}.issubset(idx)
    assert data['rows'][0][idx['asf']]=='asf_5'
    assert data['rows'][0][idx['field_name']]=='magnE_mean'
    embedded=[r[idx['comparison_q_value']] for r in data['rows'] if r[idx['comparison_available']]]
    np.testing.assert_allclose(embedded,expected)
    np.testing.assert_allclose([r[idx['comparison_cohens_f_squared']] for r in data['rows'] if r[idx['comparison_available']]],
                               [float(r['comparison_cohens_f_squared']) for r in valid])
    assert all(r[idx['comparison_cohens_f_squared']] is None for r in data['rows'] if not r[idx['comparison_available']])
    assert data['counts']==result['counts']
    assert 'before browser filtering' in result['fdr_family_definition']
    # Subsets retain their global q, rather than adjusting a smaller family.
    subset=[r for r in data['rows'] if r[idx['comparison_block']]=='interaction' and r[idx['comparison_available']]]
    for r in subset:
        same=next(s for s in rows if s['analysis']==r[idx['analysis']] and s['feature_id']==r[idx['feature_id']]
                  and s['comparison_block']=='interaction')
        assert r[idx['comparison_q_value']]==float(same['comparison_q_value'])
    for p,digest in before.items():assert sha256(Path(p).read_bytes()).hexdigest()==digest
    assert {str(p/'f_tests.csv') for p in folders}.issubset({r['path'] for r in result['inputs']})
    assert not any('/fits/' in r['path'] for r in result['inputs'])
    assert {'index.html','f_scores.csv','overview.csv','provenance.csv'}.issubset(result['artifacts'])


def test_supplied_cohens_f_squared_matches_saved_rss_and_zero_is_retained(saved):
    root,folders=saved
    def supply(rows):
        for row in rows:
            row['comparison_cohens_f_squared']=((float(row['comparison_null_rss'])-float(row['comparison_full_rss']))
                                                /float(row['comparison_full_rss']))
        row=rows[0]
        row.update(comparison_null_rss=row['comparison_full_rss'],comparison_f_statistic=0,
                   comparison_f_p_value=1,comparison_partial_r_squared=0,comparison_cohens_f_squared=0)
    update_rows(folders[0],supply)
    build_fscore_report(root)
    rows=read_csv(root/'report_fscore/f_scores.csv')
    assert rows[0]['comparison_cohens_f_squared']=='0.0'
    assert rows[0]['comparison_available']=='True'
    assert rows[0]['comparison_f_p_value']=='1.0'
    data=payload(root/'report_fscore')
    assert data['rows'][0][data['columns'].index('comparison_cohens_f_squared')]==0


@pytest.mark.parametrize('value',['-0.1','0.99','inf'])
def test_inconsistent_supplied_cohens_f_squared_is_rejected(saved,value):
    root,folders=saved
    update_rows(folders[0],lambda rows:rows[0].__setitem__('comparison_cohens_f_squared',value))
    with pytest.raises(ValueError,match="[Cc]ohen|Non-finite"):
        build_fscore_report(root)
    assert not (root/'report_fscore').exists()


@pytest.mark.parametrize('supplied',['NaN','0'])
def test_unavailable_comparisons_keep_cohens_f_squared_missing_even_with_rss(saved,supplied):
    root,folders=saved
    def unavailable(rows):
        rows[0].update(comparison_status='unavailable',comparison_relation='nonnested',
                       comparison_reason='not_nested',comparison_cohens_f_squared=supplied)
    update_rows(folders[0],unavailable)
    if supplied=='0':
        with pytest.raises(ValueError,match="Cohen"):
            build_fscore_report(root)
        return
    result=build_fscore_report(root)
    row=read_csv(root/'report_fscore/f_scores.csv')[0]
    assert row['comparison_full_rss']=='10.0'
    assert row['comparison_cohens_f_squared']=='NaN'
    assert row['comparison_q_value']=='NaN'
    assert row['comparison_reason']=='not_nested'
    assert result['counts']['available']==63


@pytest.mark.parametrize('null_rss,expected',[(1e100,1e300),(2e108,None)])
def test_extreme_cohens_f_squared_preserves_available_f_test(saved,null_rss,expected):
    from simnibs_parcel_analysis.fscore_report import _Reader, _load_analysis, _bh

    _,folders=saved;folder=folders[0]
    def extreme(rows):
        for row in rows:
            stat=float(row['comparison_f_statistic']);dfn=float(row['comparison_f_df_num'])
            row.update(n_observations=9,n_people=9,n_missing=26,n_dropped=26,comparison_n_observations=9,
                       comparison_f_df_den=1,comparison_full_rss=1e-200,
                       comparison_null_rss=1e-200*(1+stat*dfn),
                       comparison_f_p_value=f.sf(stat,dfn,1),comparison_partial_r_squared=stat/(stat+1/dfn))
        stat=null_rss/2/1e-200
        rows[0].update(comparison_null_rss=null_rss,comparison_f_statistic=stat,
                       comparison_f_p_value=f.sf(stat,2,1),comparison_partial_r_squared=1,
                       comparison_cohens_f_squared='NaN' if expected is None else expected)
    update_rows(folder,extreme)
    run=json.loads((folder/'run.json').read_text())
    for reference in run['null_references'].values():reference['n_observations']=9
    write_json(folder/'run.json',run)
    experiment=dict(batch_directory=folder.parent.parent,block='efield',age_view='standard',master_family='standard',job_id='123')
    registry=dict(analysis=folder.name,atlas='surface',roi_statistic='mean',global_field_normalization='raw',
                  master_path='/unavailable/standard/standard/master.csv')
    rows,_=_load_analysis(_Reader(),experiment,registry)
    row=rows[0]
    assert row['comparison_available'] is True
    assert row['comparison_partial_r_squared']==1
    if expected is None:assert row['comparison_cohens_f_squared'] is None
    else:assert row['comparison_cohens_f_squared']==pytest.approx(expected)
    _bh(rows)
    assert row['comparison_q_value'] is not None


@pytest.mark.parametrize('problem',['missing_experiment','duplicate_experiment','duplicate_source','missing_analysis','incomplete','missing_contrast','duplicate_row','hash'])
def test_incomplete_or_duplicate_inputs_fail_before_creating_output(saved,problem):
    root,folders=saved;folder=folders[0]
    if problem in ('missing_experiment','duplicate_experiment','duplicate_source'):
        with (root/'experiments.tsv').open() as stream:rows=list(csv.DictReader(stream,delimiter='\t'))
        if problem=='missing_experiment':rows.pop()
        elif problem=='duplicate_experiment':rows.append(dict(rows[0]))
        else:rows[1]['results_root']=rows[0]['results_root']
        write_csv(root/'experiments.tsv',rows,'\t')
    elif problem=='missing_analysis':
        path=folder.parent.parent/'analyses.tsv'
        with path.open() as stream:rows=list(csv.DictReader(stream,delimiter='\t'))
        # One normalization remains declared; a later complete batch exposes
        # that the matrix is inconsistent even if this registry is truncated.
        write_csv(path,rows[:-1],'\t')
    elif problem=='incomplete':
        data=json.loads((folder/'summary.json').read_text());data['status']='prepared';write_json(folder/'summary.json',data)
    elif problem=='missing_contrast':update_rows(folder,lambda rows:rows.pop())
    elif problem=='duplicate_row':update_rows(folder,lambda rows:rows.__setitem__(1,dict(rows[0])))
    else:
        with (folder/'f_tests.csv').open('a') as stream:stream.write('\n')
    with pytest.raises((ValueError,FileNotFoundError)):
        build_fscore_report(root)
    assert not (root/'report_fscore').exists()


@pytest.mark.parametrize('field,value',[
    ('null_reference_id','wrong'),('cohort_sha256','wrong'),('comparison_null_model_id','wrong'),
    ('comparison_full_model_id','wrong'),('comparison_null_formula','cgi_change ~ 1'),
    ('model_type_dir','skin_other'),('comparison_requested_method','auto'),
    ('comparison_partial_r_squared','0.99'),('comparison_f_p_value','1.5'),
    ('comparison_full_rank','NaN'),('comparison_null_rss','NaN'),('comparison_n_observations','34'),
    ('comparison_full_rank','7'),('comparison_f_df_num','1.5'),
])
def test_rows_must_match_frozen_design_reference_and_valid_numeric_results(saved,field,value):
    root,folders=saved
    update_rows(folders[0],lambda rows:rows[0].__setitem__(field,value))
    with pytest.raises(ValueError):build_fscore_report(root)
    assert not (root/'report_fscore').exists()


@pytest.mark.parametrize('problem',['method','source_hash','full_formula','full_rss','configuration_hash','missing_configuration_hash'])
def test_cross_block_common_full_design_and_method_are_enforced(saved,problem):
    root,folders=saved;folder=next(p for p in folders if '_dosage_standard' in p.name and p.name.startswith('surface'))
    if problem=='full_rss':
        update_rows(folder,lambda rows:[r.__setitem__('comparison_full_rss','12') for r in rows])
    else:
        data=json.loads((folder/'run.json').read_text())
        if problem=='method':data['comparison_settings']['method']='auto'
        elif problem=='source_hash':data['inputs']['master_path']['sha256']='other'
        elif problem=='configuration_hash':data['configurations'][0]['sha256']='b'*64
        elif problem=='missing_configuration_hash':data['configurations'][0].pop('sha256')
        else:
            altered=FULL+' + cgi_start:age';data['models']['fixed']['full']['fixed_formula']=altered
            update_rows(folder,lambda rows:[r.__setitem__('comparison_full_formula',altered) for r in rows])
        write_json(folder/'run.json',data)
    with pytest.raises(ValueError):build_fscore_report(root)
    assert not (root/'report_fscore').exists()


def test_cli_runs_elsewhere_and_existing_outputs_are_preserved(saved,tmp_path):
    root,_=saved;out=tmp_path/'review with spaces'
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'}
    completed=subprocess.run([sys.executable,'-B',str(CLI),'--run-dir',str(root),'--output-dir',str(out)],
        cwd=tmp_path,env=env,text=True,capture_output=True,timeout=60)
    assert completed.returncode==0,completed.stdout+completed.stderr
    digest=sha256((out/'f_scores.csv').read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):build_fscore_report(root,out)
    assert sha256((out/'f_scores.csv').read_bytes()).hexdigest()==digest


def test_html_escapes_title_and_roi_script_terminators(saved):
    root,folders=saved;attack='</script><script>window.bad=1</script>'
    update_rows(folders[0],lambda rows:[r.__setitem__('roi_name',attack) for r in rows])
    result=build_fscore_report(root,title=attack)
    output=Path(result['output_directory']);text=(output/'index.html').read_text()
    assert attack not in text
    data=payload(output);index=data['columns'].index('roi_name')
    assert attack in [r[index] for r in data['rows']]
