"""Freeze user-confirmed three-test family before any new C03 outcomes."""
import argparse,json,csv,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t,nct,chi2,norm
from scipy.integrate import quad
p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();P=a.project.resolve();O=a.output.resolve();S=P/'supplementary_data';per=pd.read_csv(S/'session_final_delivery_20261205_v1/tables/main_per_seed.csv');alpha=.05/3;power=.8
pair=lambda df,arm,role:df[(df.arm==arm)&(df.role==role)].sort_values('seed').pooled_f1_percent.to_numpy()
diff=pair(per[per.dataset=='CIC_IDS'],'M0','budget_final')-pair(per[per.dataset=='CIC_IDS'],'FedCLASS','budget_final');sdadv=float(diff.std(ddof=1))
alloc=pd.read_csv(S/'v62_B_record_answers_20261208_v1/B21_ALLOCATION_PER_SEED.csv');v=lambda schedule:alloc[alloc.schedule==schedule].sort_values('seed').pooled_f1_percent.to_numpy();ediff=v('9/5/5')-v('5/7/7');sdeq=float(ediff.std(ddof=1))
def tpower(n,effect,sd):
 crit=t.ppf(1-alpha/2,n-1);delta=effect*np.sqrt(n)/sd;return float(nct.sf(crit,n-1,delta)+nct.cdf(-crit,n-1,delta))
def epower(n,sd):
 # Exact integration under planning mean difference 0, variance pilot-fixed.
 nu=n-1;se=sd/np.sqrt(n);crit=t.ppf(1-alpha,nu)
 def f(v):
  bound=1/se-crit*np.sqrt(v/nu)
  return max(0.,2*norm.cdf(bound)-1)*chi2.pdf(v,nu)
 return float(quad(f,chi2.ppf(1e-9,nu),chi2.ppf(1-1e-9,nu),epsabs=1e-7)[0])
search=lambda f:next(n for n in range(3,2001) if f(n)>=power)
ns=dict(advantage=search(lambda n:tpower(n,1,sdadv)),equivalence=search(lambda n:epower(n,sdeq)),interaction=search(lambda n:tpower(n,3,6.67)))
plan=dict(status='FROZEN_BEFORE_NEW_C03_RESULTS',user_confirmed_effects=True,family_alpha=.05,per_test_alpha=alpha,multiplicity='Bonferroni three co-primary claims',power_target=.8,superiority=dict(comparison='M0-FedCLASS selected5/5/10',planning_effect_pp=1,pilot_SD_pp=sdadv,n_pairs=ns['advantage'],alternative='mean paired difference differs from zero; advantage requires positive sign',CI_level=1-alpha),equivalence=dict(comparison='9/5/5 minus5/7/7',margin_pp=[-1,1],planning_true_difference_pp=0,pilot_mean_pp=float(ediff.mean()),pilot_SD_pp=sdeq,n_pairs=ns['equivalence'],method='paired TOST, each one-sided alpha=.05/3',CI_level=1-2*alpha),interaction=dict(comparison='(M0-M1)-(M2-M3), terminal pooled F1',planning_effect_pp=3,pilot_SD_pp=6.67,n_pairs=ns['interaction'],CI_level=1-alpha,scope='mean positive interaction on fixed population; does not establish across-capture stability'),fresh_seeds={k:list(range(base,base+ns[k])) for k,base in [('advantage',6101),('equivalence',6201),('interaction',6301)]},no_optional_stopping=True,no_test_tuning=True,old_42_43_123_not_in_confirmatory_sample=True,variance_caution='pilot SD based on3seeds; actual achieved power uncertain; no adaptive expansion using observed new effects')
f=O/'C03_FROZEN_CONFIRMATORY_PLAN.json'
if f.exists():assert json.loads(f.read_text())==plan
else:f.write_text(json.dumps(plan,indent=2))
print(json.dumps(plan,indent=2));print('Total jobs',2*ns['advantage']+2*ns['equivalence']+4*ns['interaction'])
