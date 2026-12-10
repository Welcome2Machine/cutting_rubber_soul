import numpy as np
import pandas as pd
import pytest

from src.analysis.objective_boundary_velocity import fit_objective_velocity
from src.workflows.slip_review import address_updates, at_depth, near_quality, read_evidence, review


def test_missing_frame_breaks_depth_bracket_and_zero_is_preserved():
    d=np.array([0,.01,.02,.06])
    values=np.array([0,np.nan,5,8])
    valid=np.isfinite(values)
    assert at_depth(d,values,valid,0)==(0,0,0)
    for t in (.005,.015,.035,.07):
        assert np.isnan(at_depth(d,values,valid,t)[0])


def test_fixed_cohort_uses_native_frames_and_distinguishes_unloading():
    rows=pd.DataFrame(dict(source_frame_zero_based=np.arange(7),fixed_contact_near_ids=[20]*7,
                           fixed_contact_near_measured=[20,20,7,8,7,6,3]))
    q=near_quality(rows,1,4,.35)
    assert q['quarantine'] and q['first_bad_loading_frame'] is None
    assert near_quality(rows,1,5,.35)['first_bad_loading_frame']==5
    with pytest.raises(ValueError):near_quality(rows.drop(3),1,4,.35)


def test_address_change_requires_two_observed_rates_and_an_absolute_update():
    f=np.arange(4)
    assert address_updates(f,f,np.array([0,10,20,30]),np.ones(4,bool),
            np.array([10,10,10,10]),np.ones(4,bool),np.ones(4,bool))==[]
    rates=np.array([True,True,False,True])
    events=address_updates(f,f,np.array([0,10,21,33]),np.ones(4,bool),
                           np.zeros(4),rates,np.array([False,True,True,True]))
    assert len(events)==1 and events[0]['right_frame']==1 and events[0]['address_resumed']


def test_objective_diagnostics_distinguish_condition_and_unobservable_rotation():
    x=np.linspace(-1,1,30)
    X=np.column_stack([np.ones(len(x)),x])
    pos=np.column_stack([x,0*x])
    t=np.tile([1.,0.],(len(x),1));n=t[:,::-1]
    args=(X,pos,t,n,pos,np.ones(len(x)),np.array([1.,0.]))
    def fit(contact,limit):
        reason={}
        value=fit_objective_velocity(*args,np.array(contact),t[0],n[0],
                     floor=.1,maximum_condition=limit,diagnostics=reason)
        return value,reason['reason']
    assert fit([0,0],1e7)[1]=='estimated'
    assert fit([5,3],1e7)==(None,'contact_nullspace')
    assert fit([0,0],1.01)==(None,'condition_limit')


def test_force_only_is_not_paired_and_dc_never_reenters_after_first_crossing(tmp_path):
    evidence=tmp_path/'external.csv'
    force=tmp_path/'force.csv'
    force.write_text('source evidence')
    pd.DataFrame([dict(trial='vid',force_file='',force_zero_note='',onset_file='force.csv',dc_lower_mm=.4,
                       onset_zero_note='independent same-trial travel from first contact'),
                  dict(trial='force_only',force_file='force.csv',force_zero_note='',onset_file='',
                       dc_lower_mm='',onset_zero_note='')]).to_csv(evidence,index=False)
    stamp=read_evidence(evidence)
    assert stamp['force_only']['force_file_sha256']
    batch=tmp_path/'batch';case=batch/'cases'/'vid';dst=case/'loading_replay'/'vid';dst.mkdir(parents=True)
    frames=np.arange(5);d=np.array([0.,.2,.5,.3,.36]);v=np.array([np.nan,2.,3.,4.,5.])
    valid=np.isfinite(v)
    pd.DataFrame([dict(trial='vid',angle_deg=33,group='n',contact_frame=0,turn_frame=4,
                 input_sha256='hash',near_min_fraction=1.,scale_um_px=1.)]).to_csv(batch/'trial_summary.csv',index=False)
    pd.DataFrame(dict(source_frame_zero_based=frames,camera_time_s=frames,fixed_contact_near_ids=10,
                      fixed_contact_near_measured=10)).to_csv(case/'retention_by_frame.csv',index=False)
    sample=[]
    for method in ('mmt','obt'):
        sample.append(pd.DataFrame(dict(trial='vid',method=method,source_frame=frames,depth_mm=d,
                    camera_time_s=frames,qualified=valid.astype(int),sliding_amount_um=v)))
        np.savez(dst/(method+'.npz'),frames=frames,times_s=frames,um_per_px=1.,offset_um=v,
             transport_fused_flux=np.ones(5),transport_velocity_used=valid,transport_absolute_used=valid)
    pd.concat(sample).to_csv(batch/'slip_all.csv',index=False)
    out=tmp_path/'review'
    review(batch,out,evidence_path=evidence,targets=(.2,.3))
    table=pd.read_csv(out/'checkpoints.csv')
    assert set(table.loc[table.anchor=='dc_minus','depth_mm'])=={.2}
    assert not table.loc[table.anchor=='0.30','prefracture_confirmed'].any()
    assert not pd.read_csv(out/'evidence_ledger.csv').same_id_force_and_video.any()
