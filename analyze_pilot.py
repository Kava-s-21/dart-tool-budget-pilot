"""Reproduce audited aggregate statistics from the DART Colab pilot exports.

IMPORTANT: all_predictions.csv has ORIGINAL, uncorrected accuracy_score values.
Two parsing corrections are recorded in audit_corrections.json and verified
against the submitted audited_summary.csv. These corrections originate from
output cells of the submitted Colab notebook, not fresh GPU inference.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ORDER=['no_tools','full','top2','top1','random1']

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--raw',required=True)
    p.add_argument('--corrections',required=True)
    p.add_argument('--audit-summary',required=True)
    p.add_argument('--outdir',required=True)
    args=p.parse_args()
    dest=Path(args.outdir);dest.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.raw)
    must={'qid','condition','accuracy_score','tool_calls','tool_seconds','total_est_seconds'}
    assert must<=set(df.columns),f'Missing fields: {must-set(df.columns)}'
    assert not df.duplicated(['qid','condition']).any(),'Duplicate question-condition row'
    assert df.qid.nunique()==20 and len(df)==100,'Unexpected total: inspect manifest'
    corr=json.loads(Path(args.corrections).read_text())
    df['audited_score']=df['accuracy_score'].copy()
    df['audit_status']='no score adjustment'
    for c in corr:
        mask=(df.qid==c['qid'])&(df.condition==c['condition'])
        assert mask.sum()==1, f"Override missing: {c}"
        original=float(df.loc[mask,'accuracy_score'].iloc[0]); assert np.isclose(original,c['original_score'])
        df.loc[mask,'audited_score']=float(c['audited_score'])
        df.loc[mask,'audit_status']=c['note']
    df.to_csv(dest/'reconstructed_audited_predictions.csv',index=False)
    s=df.groupby('condition').agg(n=('qid','nunique'),mean_score=('audited_score','mean'),
      mean_tool_calls=('tool_calls','mean'),total_tool_calls=('tool_calls','sum'),
      mean_est_seconds=('total_est_seconds','mean')).reindex(ORDER)
    s['score_pct']=s.mean_score*100
    s.to_csv(dest/'verified_summary.csv')
    given=pd.read_csv(args.audit_summary).set_index('condition').loc[ORDER]
    assert np.allclose(s.score_pct.values,given.score_pct.values,atol=1e-5),'Scores disagree with submitted audited summary'
    assert np.allclose(s.mean_tool_calls.values,given.avg_tools.values,atol=1e-5),'Tool calls disagree with submitted audit'
    x=df.pivot(index='qid',columns='condition',values='audited_score')
    assert x.notna().all().all(), 'Incomplete paired data'
    delta=x['full']-x['no_tools']
    rng=np.random.default_rng(2026)
    means=rng.choice(delta.to_numpy(),size=(5000,len(delta)),replace=True).mean(axis=1)*100
    report={
      'n_questions':int(len(x)),
      'n_with_any_tools':int((df.query("condition=='full'").tool_calls>0).sum()),
      'n_without_tools':int((df.query("condition=='full'").tool_calls==0).sum()),
      'full_vs_no_tools':{
       'improved':int((delta>1e-9).sum()),'worsened':int((delta< -1e-9).sum()),
       'unchanged':int(np.isclose(delta,0).sum()),
       'mean_difference_pp':float(delta.mean()*100),
       'bootstrap_95_ci_pp':list(np.percentile(means,[2.5,97.5]).round(4))},
      'note':'Average VQA-style score, not binary accuracy; estimator includes recruiter work for no_tools; no original DART run.'}
    (dest/'verified_statistics.json').write_text(json.dumps(report,indent=2))
    # column-width scatter (ACL two-column paper); no title, the caption carries it
    plt.rcParams.update({'font.size':8,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5})
    fig,ax=plt.subplots(figsize=(3.2,2.4))
    xs=s.mean_tool_calls.values;ys=s.score_pct.values
    ax.scatter(xs,ys,s=36,color='#1f5f8b',zorder=3)
    labels={'no_tools':('No Tools',0.02,1.5,'center'),'full':('Full',0,1.5,'center'),
            'top2':('Top-2',0,1.5,'center'),'top1':('Top-1 &\nRandom-1',0,-3.6,'center'),'random1':None}
    for name,xx,yy in zip(s.index,xs,ys):
        lab=labels[name]
        if lab: ax.text(xx+lab[1],yy+lab[2],lab[0],ha=lab[3],fontsize=7.5)
    ax.set_xlim(-0.15,1.2);ax.set_ylim(43,57)
    ax.set_xlabel('Mean expert-tool calls per question');ax.set_ylabel('Mean VQA-style score (%)')
    ax.grid(alpha=.2,zorder=0);fig.tight_layout()
    fig.savefig(dest/'score_vs_calls.pdf',bbox_inches='tight')
    fig.savefig(dest/'score_vs_calls.png',dpi=300,bbox_inches='tight')
    plt.close(fig); plt.rcdefaults()
    fig,ax=plt.subplots(figsize=(7.2,3.7))
    ax.bar(s.index,s.score_pct)
    ax.set_ylim(0,65)
    for k,v in enumerate(s.score_pct):ax.text(k,v+1.5,f'{v:.1f}%',ha='center',fontsize=9)
    ax.set_ylabel('Audited mean VQA-style score (%)')
    ax.set_title('Measured pilot scores (n = 20)')
    ax.tick_params(axis='x',labelrotation=15)
    fig.tight_layout();fig.savefig(dest/'audited_scores.pdf',bbox_inches='tight')
    fig.savefig(dest/'audited_scores.png',dpi=180,bbox_inches='tight');plt.close(fig)
    print(s.round(3).to_string())
    print('\nPaired comparison:',json.dumps(report['full_vs_no_tools'],indent=2))
    print('Verified against audited_summary.csv. Files saved to',dest)

if __name__=='__main__':main()
