"""Collect the saved 25d results into the case report (report/: data.json, cases.csv, source_manifest.json,
data_validation.json). No model assembly or optimization is performed. Batches are read from the views (make_views.py),
analysis tables from the analysis root, and the report files are written to the report directory."""
from pathlib import Path
import csv, json, hashlib, math, datetime, collections, argparse
import yaml
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--complete',action='store_true',help='record buildStatus complete instead of creating in data.json')
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from layout import ROOT, VIEWS, ANALYSIS, REPORT, STUDY
parser.add_argument('--base',type=Path,default=VIEWS,help='batch views (make_views.py)')
parser.add_argument('--analysis',type=Path,default=ANALYSIS,help='analysis root (outputs of the analysis scripts)')
parser.add_argument('--out',type=Path,default=REPORT)
ARGS=parser.parse_args()
R=ARGS.base; A=ARGS.analysis; OUT=ARGS.out; OUT.mkdir(parents=True,exist_ok=True)
FILES={}
def rel(p):
 p=Path(p)
 return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
def track(p):
 p=Path(p); FILES[rel(p)]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size};return p
def val(v):
 if v is None or v=='':return None
 if not isinstance(v,str):return v
 if v in ('True','true'):return True
 if v in ('False','false'):return False
 try:
  n=float(v)
  return (int(n) if n.is_integer() else n) if math.isfinite(n) else None
 except ValueError:return v
def rows(p):
 with track(p).open() as f:return [{k:val(v) for k,v in x.items()} for x in csv.DictReader(f)]
def js(p):return json.loads(track(p).read_text())
def yy(p):return yaml.safe_load(track(p).read_text())
def flat(d,p=''):
 out={}
 for k,v in d.items():
  key=f'{p}.{k}' if p else str(k)
  if isinstance(v,dict):out.update(flat(v,key))
  else:out[key]=v
 return out
# Per-experiment narrative: scope, exact design, purpose, interpretation boundary.
META={
'null_table':('01 No extra price','Zero-premium policy overview','Market / platform x low, mid, high cost x 8 policies; component base learning, extra premium 0.','Whether deployment starts on its own under present costs and policies.','Tests whether the base starts on its own; zero deployment here does not mean zero deployment under every assumption.'),
'basis_mid':('01 No extra price','Reference price basis','2 decision lenses x 3 reference prices x P0 / P4b; mid cost.','Whether the revenue basis changes the zero-deployment finding.','The retail price includes value that a generator cannot fully capture; it is an optimistic bound.'),
'value':('01 No extra price','Clean preference and speed-to-power value','At the base clean value 15: substitute clean premium 10 / 25 / 50 x speed value 0 / 50; clean preference 0 / 30 / 50 each crossed with the same six cells, 24 cells in all.','Separates clean preference, like-for-like substitutes and the speed premium.','Speed value is an analysis condition; it is not shown that buyers pay it or that substitutes cannot provide the same service.'),
'value_substitute':('01 No extra price','Whether a clean substitute exists','Clean value 15 / 50 x substitute price cap on / off.','Tests how competition from substitutes limits a technology-neutral clean preference.','Switching the substitute cap off is an upper-bound analysis, not a forecast.'),
'carbon':('01 No extra price','Carbon price pass-through and substitute cap','Low / mid cost x clean substitute cap on / off; P4b.','Explains how carbon revenue depends on the emissions and price of the displaced supply.','Sensitive to the carbon pass-through rule; switching the cap off is an upper-bound analysis.'),
'value_carbon':('01 No extra price','Carbon price combined with added value','P4b; substitute clean premium 10 / 25 / 50 x speed value 0 / 50, 6 cells.','Checks value and policy changing together.','Combined parameters are not calibrated real contracts.'),
'frontier_platform_deploy':('02 Cost, learning and entry thresholds','Platform deployment thresholds','3 cost tiers x 6 learning forms x P0 / P1, 36 cells.','The extra contract price at which the forward-looking platform deploys with positive value.','A learning form changes coverage, clock or floor at once; differences across forms are not pure learning-rate effects.'),
'frontier_market_deploy':('02 Cost, learning and entry thresholds','Annual market entry thresholds','Low, mid, high cost x P0 / P1; component base learning, 6 cells.','The first-entry condition of the annual market.','The market first-entry criterion differs from the platform criterion of an NPV above 20 million USD.'),
'frontier_market_basis':('02 Cost, learning and entry thresholds','Market reference price sensitivity','Low / mid cost x wholesale equivalent / as built / full retail, 6 cells.','Effect of the revenue basis on the stand-alone entry threshold.','Full retail is an optimistic revenue bound and should not be used directly as a national central case.'),
'frontier_policy':('03 Policy and key conditions','Policies and decision lenses','B1 / B2 x market / platform x 7 policies, 28 cells; complete plan saved at the threshold.','Compares how policies change the threshold and the deployment at the threshold.','Each scenario sits at its own threshold; its public spending cannot rank the efficiency of policies with one target.'),
'frontier_oat':('03 Policy and key conditions','One-factor sensitivity','B1 / B2, each 1 baseline plus 36 variants, 74 cells.','Changes price, finance, demand, space and timing factors one at a time and observes the threshold shift.','One setting changes at a time; the shifts cannot be added into a decomposition and do not show joint effects.'),
'frontier_oat_learning':('03 Policy and key conditions','Onsite sharing and contingency','B1 baseline, no onsite experience transfer, contingency following cost, 3 cells.','Effect of learning-structure assumptions on first entry.','A small threshold change does not mean a small cost change at scale.'),
'frontier_components':('02 Cost, learning and entry thresholds','Component and cost-structure interventions','11 single-component / joint learning and frozen-cost interventions on B1.','Separates stronger component learning from changed cost coverage.','First-plant cost is fixed; structural switches can change learning channels, so intervention gains cannot be summed mechanically.'),
'frontier_manufacturing':('04 Timing and manufacturing','Manufacturing capacity and entry thresholds','B1 / B2 x annual growth 20 / 30 / 40% x national cap at original value / doubled, 12 cells.','Whether the manufacturing cap limits first entry.','Only exogenous capacity changes; expansion investment is not deducted. Complete plans and threshold proof status are reported separately.'),
'frontier_windows':('04 Timing and manufacturing','Waiting and re-procurement windows','B1 / B2 x wait 1 / 2 / 3 years, 6 cells.','How procurement opportunities match construction time.','The wait also shifts the cyclic procurement dates, so it is not a monotone relaxation throughout.'),
'frontier_substitute_timing':('04 Timing and manufacturing','Arrival of substitute clean supply','B1 / B2 x P0 / P4b x substitute available in 2034 / 2040 / 2045, 12 cells.','Joint effect of the timing of competing supply and policy.','Exogenous competition scenario; policy conditions must be kept apart, as P0 and P4b change differently.'),
'anchor_platform':('06 Regression anchors','Platform anchor without support','B1 / B2 under P1, 2 cells.','Checks representative thresholds under the unified inputs and cyclic re-contracting.','The repeated computation is a regression check, not an additional independent sample.'),
'anchor_market':('06 Regression anchors','Market anchor without support','P1, mid cost, component learning, 1 cell.','Checks the market base entry price.','First-entry threshold only, not a full long-run continuation test of the market.'),
'anchor_l3':('06 Regression anchors','L3 low-cost anchor','Low cost, system learning 20%, sunset 2035, 1 cell.','Checks the L3 feasibility threshold.','A five-year order window differs from permanent self-sustainment; the extra price still applies to later contracts.'),
'frontier_l3':('05 Sustainability and public support','L3 sustained-order feasibility thresholds','3 cost tiers x 6 learning forms x support sunset 2035 / 2040, 36 cells.','The extra price needed for a qualifying order window after support ends.','Classified as closed, above the search limit or precision not met (see the result summary); not closed does not mean infeasible.'),
'l3_min_support':('05 Sustainability and public support','Four minimum-support paths','Low cost 20% / 2035, low cost 20% / 2040, low cost 15% / 2035, high cost 20% / 2035; extra price = upper end of the cell\'s L3 threshold on 25d + 5.','Public support needed under the given procurement conditions and order requirement, and the path afterwards.','Minimum public support at a given extra price; time-limited solves are reported as bound intervals.'),
'fixed_manufacturing':('07 Supplementary experiments','Manufacturing capacity at fixed prices','B1 / B2 x own P0 threshold upper end + 20 or a uniform 150 x 3 growth rates x 2 national caps, 24 cells.','Effect of relaxed capacity on value, speed and scale with revenue fixed.','Value improvements are judged by solver bounds; the saved quantities of time-limited plans are not unique optimal quantities.'),
'floor_sensitivity':('07 Supplementary experiments','Absolute cost floor','System learning 20%; low, mid, high cost x platform / L3, 6 cells, with the relative floor replaced by one absolute floor.','Whether cost-tier comparisons depend on the floor scaling with FOAK cost.','Cells whose precision is not met cannot be drawn as exact points.'),
'new_a_window_open':('08 New mechanism controls','Re-contracting window open (upper bound)','B1, P0, platform; fixed extra price T1 + 20 and 150; re-contracting rule open, 2 cells.','Whether the width of procurement windows keeps the same demand from turning into orders.','open is the nested upper bound of any window relaxation; paired with the same-price base (fixed-price manufacturing cell 0000).'),
'new_b_siting_s8':('08 New mechanism controls','Strictest siting scenario S8','B1, P0, platform; T1 + 20 and 150; siting scenario S8, 2 cells.','Whether tighter site resources change deployment.','S8 changes the site set, the earliest order years and the lead times together, not only the number of sites.'),
'new_c_learning':('08 New mechanism controls','Faster learning and broader learning scope','B1, P0, platform; T1 + 20 and 150; factory x2 + onsite x3, or indirect 3% + contingency following learning, 4 cells.','Compares learning faster with learning on more of the cost at real market scale.','First-plant cost unchanged; the high price band is already close to the demand limit, so read with NPV and order timing.'),
'new_e_policy_equal_delta':('08 New mechanism controls','Policies at the same price','B1, platform; T1 + 20 and 150; P1 / P4 / P4b (P0 is the same-price base), 6 cells.','Effect of policy on deployment and sustainability at the same private premium.','A carbon price is not fiscal spending; compare by deployment and sustainability, not by budget.'),
'new_f_delta_curve_b1':('08 New mechanism controls','B1 price-deployment curve','B1, P0, platform; extra price T1 + 10 / 30 / 40 / 50, 4 cells; combined with the threshold plan, T1 + 20 and 150 into a curve.','Response of contracted load and orders to the extra contract price.','Discrete price points, not interpolated into a continuous demand curve.'),
'new_f_delta_curve_b2':('08 New mechanism controls','B2 price-deployment curve','B2, P0, platform; extra price 75 / 100, 2 cells.','Response of contracted load and orders to the extra price under deep learning.','Discrete price points, not interpolated into a continuous demand curve.'),
'new_a2_window_extend':('08 New mechanism controls','Procurement windows close 2 years later','B1, P0, platform; T1 + 20 and 150; every greenfield and re-contracting window closes 2 years later, opening years and re-contracting cycle unchanged, 2 cells.','Whether the same demand fails to become orders because procurement opportunities are too short.','Unlike the one-factor wait, the next window does not open later; paired with the same-price base.'),
'new_b2_slots_relaxed':('08 New mechanism controls','Plant-slot caps fully relaxed','B1, P0, platform; T1 + 20 and 150; cumulative plant-slot caps of regions and private-wire pools x100, site set and earliest order years unchanged, 2 cells.','Whether more buildable space improves deployment.','Only spatial capacity is relaxed; access and timing are unchanged.'),
'new_b3_slots_halved':('08 New mechanism controls','Plant-slot caps halved','B1, P0, platform; T1 + 20 and 150; cumulative plant-slot caps x0.5, site set and earliest order years unchanged, 2 cells.','The margin of spatial supply.','Read together with the relaxed control: only when neither side changes is spatial capacity not binding.'),
'diag_p4_no_colo':('09 Diagnostic controls','P4 without private wire','B1 / B2 annual market, P4 carbon price only; co-location share multiplier 0 (no private-wire supply), deployment threshold re-solved, 2 cells.','Diagnoses how much of the P4 market threshold comes from private-wire supply.','A diagnostic control, not a policy scenario; read together with the 25d threshold of the same cell.'),
'new_d_l3_ten_year':('08 New mechanism controls','Ten-year sustained-order criterion','Low cost, system learning 20% / 15%, sunset 2035, at the extra price of the matching minimum-support cell; the requirement of 12 modules a year runs 10 instead of 5 consecutive years, 2 cells.','Public support needed to keep a longer order chain.','Compares 5 and 10 years only within each cell, not across cells.'),
}
LABEL={'market':'annual market','platform':'forward-looking platform','public_min_support':'minimum public support'}
COST={'low':'low cost','mid':'mid cost','high':'high cost','very_low':'0.6 cost check tier'}
POLICY={'P0_48e':'P0 · reference investment tax credit','P1_no_support':'P1 · no policy support','P2_itc_extended':'P2 · extended investment tax credit','P3_ptc':'P3 · production tax credit','P4_carbon190':'P4 · carbon price only','P4b_48e_plus_carbon190':'P4b · investment tax credit + carbon price','P5_clean_firm_premium':'P5 · mandated buyer premium','P6_loan_guarantee':'P6 · lower financing cost'}
PARAM={'wtp.window.lock_years':'lock period (years)','wtp.window.wait_years':'wait period (years)','wtp.window.recontract':'re-procurement rule','finance.wacc':'cost of capital (WACC)','finance.contract_years':'revenue contract term (years)','finance.max_merchant_share':'cap on merchant sales of surplus energy','cost.tier':'first-plant cost tier','demand.reference_price_basis':'reference price basis','demand.unannounced_share':'contractable share of unannounced demand','demand.existing_turnover_per_year':'annual turnover of existing load','siting.earliest_order_year_shift':'shift of earliest order year','delivery.colo.pooling':'private-wire pooling','delivery.colo.bypass_value_usd_per_mwh':'behind-the-meter added value','wtp.speed_value_usd_per_mwh':'speed-to-power value','wtp.clean_value_usd_per_mwh.clean_buyer':'clean-preference value','wtp.cfe.premium_usd_per_mwh':'substitute clean supply premium','wtp.cfe.available_year':'substitute available year','wtp.cfe.enabled':'substitute price cap','cost.learning.background_multiplier':'outside same-design experience factor','cost.learning.onsite_transfer':'share of onsite experience transferred','cost.learning.contingency_follows_learning':'contingency follows cost','demand.eligibility':'demand eligibility','demand.unknown_ba':'unknown balancing authority handling','demand.capacity_value_mode':'capacity value basis','delivery.grid.noniso_pooling':'non-ISO pooling','delivery.grid.adder_usd_per_mwh':'grid delivery adder','delivery.grid.haircut':'delivered energy share','delivery.grid.upgrade_usd_per_kw':'interconnection upgrade cost','plant.min_fill':'minimum sales share','cost.learning.indirect_learning_rate':'indirect cost learning rate','cost.learning.noak_premium_learning_rate':'FOAK premium learning rate','cost.learning.factory_lr_multiplier':'factory learning rate multiplier','cost.learning.onsite_lr_multiplier':'onsite learning rate multiplier','manufacturing.growth':'annual growth of manufacturing capacity','manufacturing.national_cap_mwe_per_yr':'national manufacturing cap','public_support.sunset_year':'end year of dedicated support','policy.case':'policy','cost.learning.form':'learning form','cost.learning.case':'component learning case','cost.learning.system_lr.learning_rate':'system learning rate','cost.learning.component_rates':'component learning rate overrides','wtp.uplift_usd_per_mwh':'extra contract premium'}
def learn_en(cfg):
 """English learning label for the case description (learn() gives the label of the learning column)."""
 l=cfg['cost']['learning']
 if l['form']=='system_lr':return f"system learning {l['system_lr']['learning_rate']*100:g}%"
 if l['form']=='two_bucket':return 'factory / onsite two buckets'
 s='component '+{'base':'base','high':'high','low':'low','none':'no learning'}.get(l['case'],l['case'])
 if l.get('noak_premium_learning_rate',0):s+=f" + FOAK premium {l['noak_premium_learning_rate']*100:g}%"
 return s
# learn(): the learning label of cases.csv; figures/data_build matches these labels (figdata.HEAT_LEARNING_LABEL)
def learn(cfg):
 l=cfg['cost']['learning']
 if l['form']=='system_lr':return f"System learning {l['system_lr']['learning_rate']*100:g}%"
 if l['form']=='two_bucket':return 'Two buckets (factory / onsite)'
 s='Component '+{'base':'base','high':'high','low':'low','none':'no learning'}.get(l['case'],l['case'])
 if l.get('noak_premium_learning_rate',0):s+=f" + FOAK premium {l['noak_premium_learning_rate']*100:g}%"
 return s
ver=js(A/'final_verification.json')
main={x['run_id']:x for x in rows(A/'main_analysis/runs.csv')}
l3={x['run_id']:x for x in rows(A/'l3_analysis/l3_thresholds_with_refinement.csv')}
anchors={x['run_id']:x for x in rows(A/'l3_analysis/anchors_classified.csv')}
floor={x['run_id']:x for x in rows(A/'l3_analysis/floor_sensitivity_classified.csv')}
mfg={x['run_id']:x for x in rows(A/'fixed_manufacturing/manufacturing_summary.csv')}
support=rows(A/'min_support_analysis/four_support_cases.csv')
supportmap={x['run_relative_path']:x for x in support}
plans=rows(A/'min_support_analysis/all_sustained_plans.csv')
planmap={x['run_relative_path']:x for x in plans}
# the new cases (22 in stages 2-3, 8 in stage 4): metrics from analyze_new_cases.py; their plan diagnostics, when collected, join like the others
NEW_VIEWS=('new_fixed','new_l3','new_fixed4')                # new_fixed4: stage 4, groups A and B
newmap={x['run_id']:x for x in rows(A/'new_cases/runs.csv') if x.get('view') in NEW_VIEWS}
diagmap={x['run_id']:dict(x,frontier=True) for x in rows(R/'diag4'/'summary.csv')} if (R/'diag4'/'summary.csv').exists() else {}
# minimum support with 1800 s solves (stage 4): same model as stage 3 apart from the time limit, so either run's bounds hold
longmap={}
if (R/'min_support_long'/'summary.csv').exists():
 lplan={x['run_id']:json.loads(x['overrides']) for x in rows(R/'min_support_long'/'plan.csv')}
 for x in rows(R/'min_support_long'/'summary.csv'):
  o=lplan[x['run_id']];longmap[(o['cost']['tier'],o['cost']['learning'].get('system_lr',{}).get('learning_rate'),o['public_support']['sunset_year'],(o.get('criterion') or {}).get('consecutive_years',5))]=x
NEWPLANS=A/'diagnostics_new_cases/sustained_summary.csv'
if NEWPLANS.exists():
 for x in rows(NEWPLANS):
  run=Path(str(x.get('run_dir','')))
  for view in NEW_VIEWS:
   if (R/view/run.name).exists() and x.get('whole_plan') is not False:planmap.setdefault(f'{view}/{run.name}',x)
if (A/'diagnostics_stage4'/'sustained_summary.csv').exists():
 for x in rows(A/'diagnostics_stage4'/'sustained_summary.csv'):
  run=Path(str(x.get('run_dir','')))
  if (R/'new_fixed4'/run.name).exists() and x.get('whole_plan') is not False:planmap.setdefault(f'new_fixed4/{run.name}',x)
entries=[(k,v['batch'],v['saved_run_id'],'official') for k,v in ver['official_case_mapping'].items()]
entries += [(k,'fixed_manufacturing',k,'supplementary') for k in mfg]
entries += [(k,'floor_sensitivity',k,'supplementary') for k in floor]
for view in NEW_VIEWS+('diag4',):
 if (R/view/'plan.csv').exists():entries += [(x['run_id'],view,x['run_id'],'new') for x in rows(R/view/'plan.csv')]
planfiles={}
for b in {e[1] for e in entries}:
 p=R/b/'plan.csv'
 if p.exists():planfiles[b]={x['run_id']:x for x in rows(p)}
def _cell_key(o):
 return (o['cost']['tier'],o['cost']['learning'].get('system_lr',{}).get('learning_rate'),o['public_support']['sunset_year'],
         (o.get('criterion') or {}).get('consecutive_years',5))
def _summaries(views):
 out={}
 for v in views:
  if (R/v/'summary.csv').exists():
   ov={x['run_id']:json.loads(x['overrides']) for x in rows(R/v/'plan.csv')}
   for x in rows(R/v/'summary.csv'):out[_cell_key(ov[x['run_id']])]=x
 return out
STAGE3_SUPPORT=_summaries([f'min_support_{c}' for c in ('low20_s2035','s2040','low15_s2035','high20_s2035')]+['new_l3'])
def long_support(family,f):
 """Both support objectives of a minimum-support cell (net support: support_lower_bound / support_at_incumbent; no
 recovery: min_support_lower_bound / min_support_no_recovery), from stage 3 (300 s) and stage 4 (1800 s, same model), and
 the effective interval of each: the larger proven lower bound and the smaller support at a saved plan. Empty for other
 families; stage-4 fields stay empty until stage 4 has finished."""
 if family not in ('l3_min_support','new_d_l3_ten_year'):return {}
 key=(f['cost.tier'],f.get('cost.learning.system_lr.learning_rate'),f['public_support.sunset_year'],f.get('criterion.consecutive_years',5))
 a,b=STAGE3_SUPPORT.get(key),longmap.get(key)
 g=lambda r,k:None if r is None or r.get(k) is None else r[k]/1e9  # noqa: E731
 out={'support_long_run_id':None if b is None else b['run_id'],'support_long_status':None if b is None else b.get('min_support_status'),
      'mip_gap_stage3':None if a is None else a.get('mip_gap'),'mip_gap_long':None if b is None else b.get('mip_gap')}
 for tag,lo_k,up_k in (('net','support_lower_bound_usd','support_at_incumbent_usd'),('norecovery','min_support_lower_bound_usd','min_support_no_recovery_usd')):
  lows=[v for v in (g(a,lo_k),g(b,lo_k)) if v is not None];ups=[v for v in (g(a,up_k),g(b,up_k)) if v is not None]
  out.update({f'support_{tag}_lower_stage3':g(a,lo_k),f'support_{tag}_upper_stage3':g(a,up_k),f'support_{tag}_lower_long':g(b,lo_k),
              f'support_{tag}_upper_long':g(b,up_k),f'support_{tag}_lower_effective':max(lows) if lows else None,
              f'support_{tag}_upper_effective':min(ups) if ups else None})
 return out
cases=[];configrows=[];annual=[];cash=[]
for cid,b,sid,scope in entries:
 d=R/b/sid; cfg=yy(d/'config.yaml'); f=flat(cfg)
 family=cid.rsplit('-',1)[0] if scope in ('official','new') else b
 meta=META[family]; pp=planfiles.get(b,{}).get(sid,{})
 orig=main.get(cid) if b=='main' else l3.get(cid) if b=='l3_frontiers' else anchors.get(cid) if b=='anchors' else floor.get(cid) if b=='floor_sensitivity' else mfg.get(cid) if b=='fixed_manufacturing' else diagmap.get(cid) if b=='diag4' else newmap.get(cid) if scope=='new' else supportmap[f'{b}/{sid}']
 assert orig is not None,cid
 frontier=b in ['l3_frontiers','anchors','floor_sensitivity','diag4'] or (b=='main' and orig['frontier'])
 lo=orig.get('uplift_below',orig.get('uplift_below_usd_per_mwh')); hi=orig.get('required_uplift',orig.get('required_uplift_usd_per_mwh'))
 proven=orig.get('bracket_proven',False) if frontier else None
 if frontier:
  outcome='feasible at zero uplift' if proven and hi==0 else 'threshold bracket closed' if proven and hi is not None else 'above search limit' if lo==150 and hi is None else 'threshold precision not met'
 elif family=='new_d_l3_ten_year':outcome='feasible minimum-support plan' if orig.get('min_support_status') in ('optimal','time_limit') else 'minimum support not found'
 else:outcome='feasible minimum-support plan' if family=='l3_min_support' else 'zero deployment' if orig.get('total_modules',orig.get('total_modules_original'))==0 else 'deployment'
 runrel=f'{b}/{sid}'; planrel=runrel+'/threshold_plan' if (d/'threshold_plan/summary.json').exists() else runrel
 dg=planmap.get(planrel)
 summary=js(R/planrel/'summary.json') if dg else {}
 model_fp=orig.get('model_fingerprint',orig.get('source_model_fingerprint',summary.get('model_fingerprint')))
 ov=json.loads(pp.get('overrides') or '{}'); of=flat(ov)
 changes=[{'key':k,'label':PARAM.get(k,k),'value':v} for k,v in of.items() if not k.startswith('solver.')]
 pd=POLICY.get(f['policy.case'],f['policy.case'])
 modules=summary.get('total_modules') if dg else None
 record={'id':cid,'scope':scope,'batch':b,'saved_id':sid,'family':family,'group':meta[0],'family_title':meta[1],'lens':f['lens'],'lens_label':LABEL.get(f['lens'],f['lens']),'cost_tier':f['cost.tier'],'cost_label':COST[f['cost.tier']],'learning':learn(cfg),'learning_form':f['cost.learning.form'],'policy':f['policy.case'],'policy_label':pd,'basis':orig.get('family',orig.get('base')),'frontier':frontier,'outcome':outcome,'lower':lo,'upper':hi,'bracket_proven':proven,'delta':f['wtp.uplift_usd_per_mwh'],'status':orig.get('status',orig.get('status_original',orig.get('original_status',orig.get('original_batch_status')))),'plan_status':summary.get('status'),'mip_gap':summary.get('mip_gap'),'modules':modules,'ordered_gw':modules*cfg['plant']['module_mwe']/1000 if modules is not None else None,'npv_billion':summary.get('objective_usd',0)/1e9 if dg else None,'first_order_year':summary.get('first_order_year') if dg else None,'peak_funding_billion':dg.get('peak_funding_need_usd',0)/1e9 if dg else None,'peak_funding_year':dg.get('peak_deficit_year_original') if dg else None,'joint_passed':dg.get('joint_criterion_passed') if dg else None,'joint_start':dg.get('joint_first_window_start') if dg else None,'joint_end':dg.get('joint_first_window_end') if dg else None,'first_later_failure':dg.get('joint_first_failure_after_first_window') if dg else None,'observation_years':dg.get('observation_years_after_first_joint_window') if dg else None,'continues_to_end':dg.get('joint_continues_through_order_horizon') if dg else None,'has_plan':bool(dg),'plan_kind':'complete plan at the threshold' if dg and frontier else 'complete plan at fixed conditions' if dg else 'threshold probes only','support_sunset':f['public_support.sunset_year'],'wacc':f['finance.wacc'],'contract_years':f['finance.contract_years'],'reference_price_basis':f['demand.reference_price_basis'],'manufacturing_growth':f['manufacturing.growth'],'oat_key':orig.get('oat_key'),'oat_level':orig.get('oat_level'),'source_dir':str(d.relative_to(ROOT)),'plan_dir':str((R/planrel).relative_to(ROOT)) if dg else None,'model_fingerprint':model_fp,'effective_refinement':orig.get('independent_refinement_overlay',False),'support_lower_billion':orig.get('support_lower_bound_usd',0)/1e9 if family=='l3_min_support' else None,'support_upper_billion':orig.get('support_at_incumbent_usd',0)/1e9 if family=='l3_min_support' else None,**long_support(family,f),'overrides_json':json.dumps(changes,ensure_ascii=False),'description':f"{LABEL.get(f['lens'],f['lens'])}; {COST[f['cost.tier']]}; {learn_en(cfg)}; {pd}."}
 cases.append(record)
 configrows.append({'id':cid,'config_json':json.dumps(cfg,ensure_ascii=False),'overrides_json':json.dumps(ov,ensure_ascii=False),'source':str((d/'config.yaml').relative_to(ROOT)),'summary_json':json.dumps(summary,ensure_ascii=False),'result_json':json.dumps(orig,ensure_ascii=False)})
 if dg:
  plants=rows(R/planrel/'plants.csv');cohorts={x['year']:x for x in rows(R/planrel/'cohorts.csv')}
  by=collections.Counter()
  for x in plants:by[x['year']]+=x['n_plants']*cfg['plant']['modules_per_plant']
  for year in range(cfg['horizon']['first_order_year'],cfg['horizon']['last_order_year']+1):
   annual.append({'id':cid,'year':year,'modules':by[year],'ordered_gw':by[year]*.077,'cohort_npv_billion':cohorts.get(year,{}).get('npv_pv_usd',0)/1e9,'basis':record['basis'],'source':str((R/planrel/'cohorts.csv').relative_to(ROOT))})
  for x in rows(R/planrel/'cash_flows.csv'):
   cash.append({'id':cid,'year':x['year'],'cumulative_billion':x['cumulative']/1e9,'net_billion':x['net']/1e9})
assert len({x['id'] for x in cases})==len(cases)
assert sum(x['scope']=='official' for x in cases)==336 and sum(x['scope']=='supplementary' for x in cases)==30
N_NEW=sum(x['scope']=='new' for x in cases)
if N_NEW!=30:print(f'WARNING: {N_NEW} of 30 new cases present (22 in stages 2-3, 8 in stage 4)')
fam=[]
for k,m in META.items():
 cc=[c for c in cases if c['family']==k]
 if not cc:print('WARNING: no cases for family',k);continue
 counts=collections.Counter(x['outcome'] for x in cc)
 highs=[x['upper'] for x in cc if x['upper'] is not None]
 fam.append({'id':k,'group':m[0],'title':m[1],'n':len(cc),'scope':cc[0]['scope'],'design':m[2],'question':m[3],'interpretation':m[4],'result_summary':'; '.join(f'{k}: {v} cells' for k,v in counts.items()),'min_upper':min(highs) if highs else None,'max_upper':max(highs) if highs else None,'case_ids':','.join(x['id'] for x in cc)})
LEARN={'L0_component_base':'component base','L1_rates_low':'component low learning','L1_rates_high':'component high learning','L2a_contingency_follows':'contingency follows cost','L2b_contingency_and_indirects':'contingency + indirects learn','L3_noak_premium_learns':'FOAK premium learns','L4_two_bucket_fleet':'two buckets: fleet-wide','L4_two_bucket_per_site':'two buckets: onsite per site','L5_system_10pct':'system learning 10%','L5_system_15pct':'system learning 15%','S_no_onsite_transfer':'onsite experience not shared','S_onsite_module_clock':'onsite experience per module'}
Q={}
def query(name,rr,files,description,metric=None):
 Q[name]={'rows':rr,'source':{'label':name,'type':'local model results','files':files,'description':description,'metricDefinitions':metric or [],'evidenceFlow':[{'title':'source','detail':'; '.join(files)},{'title':'processing','detail':description+'; conversion script: '+rel(Path(__file__).resolve())}]}}
query('cases',cases,[rel(A/'final_verification.json'),rel(A/'main_analysis/runs.csv'),rel(A/'l3_analysis/l3_thresholds_with_refinement.csv'),rel(A/'min_support_analysis/all_sustained_plans.csv'),rel(A/'new_cases/runs.csv')],'Rebuilt from the verified case mapping: 336 official + 30 supplementary + 22 new cases. Empty values mean no complete plan was saved or the metric does not apply. Prices in 2024 USD/MWh; amounts in billion USD. Threshold brackets are open on the left and closed on the right; feasibility at zero is classified separately.')
Q['cases']['payloadColumns']=['overrides_json']
query('case_configs',configrows,[x['source'] for x in configrows],'The config.yaml saved by each run and the plan.csv overrides; the mapping of official to saved IDs is checked.')
Q['case_configs']['payloadColumns']=['config_json','overrides_json','summary_json','result_json']
query('families',fam,['config/commercialization/scenarios.yaml',rel(A/'final_verification.json'),rel(STUDY/'run_all.py')],f'21 official experiment families, 2 supplementary batches and {sum(1 for x in fam if x["scope"]=="new")} new and diagnostic control families; design notes come from the saved configurations.')
query('annual_orders',annual,[rel(A/'min_support_analysis/all_sustained_plans.csv')],f'plants.csv of {len({x["id"] for x in annual})} complete plans summed by order year; 6 modules per plant, 77 MW per module; the NPV of cohorts.csv is the full-life present value of that year\'s orders.')
query('cash_flows',cash,[rel(A/'min_support_analysis/all_sustained_plans.csv')],'cash_flows.csv of each complete plan read directly; cumulative cash is undiscounted, in billion USD. L3 has no schedule of flexible support injections.')
for x in annual:
 x['year_date']=f"{x['year']}-01-01"
 x['qualifying_modules']=12
for x in cash:x['year_date']=f"{x['year']}-01-01"
for name,path in [('decomposition','learning/decomposition.csv'),('components','learning/component_audit.csv'),('learning_rates','learning/effective_learning_rates.csv'),('learning_sensitivities','learning/learning_sensitivities.csv'),('prices_at_scale','learning/prices_at_scale.csv'),('required_learning_rates','learning/required_learning_rates.csv'),('l3','l3_analysis/l3_thresholds_with_refinement.csv'),('support','min_support_analysis/four_support_cases.csv'),('manufacturing','fixed_manufacturing/manufacturing_summary.csv'),('manufacturing_timing','fixed_manufacturing/timing_comparison.csv'),('manufacturing_comparisons','fixed_manufacturing/objective_comparisons.csv'),('floor','l3_analysis/floor_sensitivity_classified.csv'),('oat','main_analysis/oat.csv'),('policy_frontiers','main_analysis/policy_frontiers.csv'),('windows','main_analysis/windows.csv'),('substitute_timing','main_analysis/substitute_timing.csv'),('constraint_runs','diagnostics_complete_plans/analysis_runs.csv'),('new_pairs','new_cases/new_pairs.csv'),('delta_curve','new_cases/delta_curve.csv'),('l3_five_vs_ten','new_cases/l3_five_vs_ten.csv'),('diag_p4','new_cases/diag_p4.csv'),('l3_refinements','l3_analysis/l3_independent_results.csv')]:
 rr=rows(A/path)
 for x in rr:
  if x.get('case') in LEARN:x['case_label']=LEARN[x['case']]
 query(name,rr,[rel(A/path)],'Saved analysis table read as is; empty values, units, solver status and evidence limits kept; nothing re-solved.')
 Q[name]['payloadColumns']=[k for k in (rr[0] if rr else []) if k.endswith('_json') or k=='overrides']
curve=rows(A/'learning/price_curves.csv')
curve=[dict(x,case_label=LEARN[x['case']]) for x in curve if x['basis']=='plant_bus' and x['variant']=='wacc7_20y_tail']
query('learning_curves',curve,[rel(A/'learning/price_curves.csv')],'Overnight cost in 2024 USD/kW; break-even price at the plant bus in 2024 USD/MWh with 7% WACC, a 20-year contract and tail sales. Stand-alone curves at a fixed mid first-plant cost, not paths realized by the national model.')
pol=yy(ROOT/'config/integrated/policy_cases.yaml')['cases']
used={c['policy'] for c in cases}
query('policies',[{'id':p,'label':POLICY.get(p,p),'settings_json':json.dumps(v,ensure_ascii=False)} for p,v in pol.items() if p in used],['config/integrated/policy_cases.yaml'],'The policy assumptions of the experiments with their original dollar years; not a legal review as of the report date.')
Q['policies']['payloadColumns']=['settings_json']
# Friendly chart datasets retain IDs for exact drill-down.
keyids=['frontier_oat-0000','frontier_oat-0001','frontier_oat-0005','frontier_oat-0008','frontier_oat-0011','frontier_oat-0012','frontier_oat-0013','frontier_oat-0014','frontier_oat-0019','frontier_oat-0031','frontier_oat-0033']
short=['baseline','lock 5 years','re-contracting open','all unannounced load','WACC 5% (low)','WACC 9% (high)','contract 10 years','contract 30 years','retail price basis','clean value 0','speed value 50']
byid={x['id']:x for x in cases}
query('oat_chart',[{'id':cid,'condition':label,'threshold_upper':byid[cid]['upper'],'threshold_lower':byid[cid]['lower']} for cid,label in zip(keyids,short)],Q['oat']['source']['files'],'B1 / P0 one-factor controls; the upper end of the threshold bracket is drawn, and changes are not read as causal contributions. Full brackets are in the case table.')
query('policy_chart',[{'id':c['id'],'policy':c['policy'].split('_')[0],'series':str(c['basis'])+' · '+c['lens_label'],'threshold_upper':c['upper'],'threshold_lower':c['lower']} for c in cases if c['family']=='frontier_policy'],Q['policy_frontiers']['source']['files'],'Upper ends of the platform / market thresholds of B1 and B2 under the same policy; the entry criteria differ and cost and learning change together, so this is not a pure coordination value.')
# figures/data_build reads the two cost columns by these names
query('learning_cost_points',[{'scenario':LEARN[x['case']],'case':x['case'],'new_plant_cost_100gw_usd_per_kw':x['plant_cost_usd_per_kw'],'cost_floor_usd_per_kw':x['infinite_volume_limit_usd_per_kw']} for x in Q['learning_rates']['rows'] if x['point']=='100_gwe'],Q['learning_rates']['source']['files'],'About 100 GW corresponds to the cumulative scale of whole plants; finite-scale cost and the conditional infinite-volume limit (columns: new-plant cost at about 100 GW, infinite-volume cost floor).')
curve_cases=['L0_component_base','L1_rates_high','L3_noak_premium_learns','L5_system_10pct','L5_system_15pct']
query('learning_chart',[{'cumulative_orders_gw':x['cum_gwe'],'new_plant_cost':x['plant_cost_usd_per_kw'],'learning_form':x['case_label']} for x in curve if x['case'] in curve_cases],Q['learning_curves']['source']['files'],'Common mid first-plant cost; 2024 USD/kW. Changing the learning form changes cost coverage and floor together.')
query('substitute_chart',[{'id':c['id'],'available_year':json.loads(next(x['config_json'] for x in configrows if x['id']==c['id']))['wtp']['cfe']['available_year'],'series':str(c['basis'])+' · '+c['policy'].split('_')[0],'threshold_upper':c['upper']} for c in cases if c['family']=='frontier_substitute_timing'],Q['substitute_timing']['source']['files'],'Only the year the substitute clean supply becomes available changes, within one cost-learning base and policy; USD/MWh.')
ACCOUNT_LABEL={int(x['gn']):x['account'] for x in Q['components']['rows']}   # the workbook's account names
CHANNEL_LABEL={'site_labor':'Site labor','site_material':'Site material','factory_manufacturing':'Factory manufacturing','account':'Whole account'}
for x in Q['components']['rows']:
 x['account_label']=ACCOUNT_LABEL.get(x['gn'],x['account'])
 x['channel_label']=CHANNEL_LABEL.get(x['name'].split('.')[-1],x['channel'])
top_components=sorted([x for x in Q['learning_sensitivities']['rows'] if x['target_gwe']==100 and x['intervention_type']=='component_to_high'],key=lambda x:-x['saving_usd_per_kw'])[:6]
query('component_priorities',[dict(x,cost_item=ACCOUNT_LABEL[int(x['component'].split('.')[0])]+' · '+CHANNEL_LABEL.get(x['component'].split('.')[-1],x['component']),plant_cost_saving=x['saving_usd_per_kw']) for x in top_components],Q['learning_sensitivities']['source']['files'],'Each cost item alone at its high learning rate; common first-plant cost; difference in whole-plant cost from component base at about 100 GW. The high increments differ, so this is not a ranking of returns on one R&D budget; the six savings cannot be added.')
for x in Q['component_priorities']['rows']:
 x['cost_item_short']=x['cost_item'].replace('Structures and Improvements','Structures').replace('Reactor System','Reactor').replace('Energy Conversion System','Energy conversion').replace(' · ',' / ')
for x in Q['learning_cost_points']['rows']:
 x['scenario_short']={'L0_component_base':'component base','L1_rates_high':'component high','L2b_contingency_and_indirects':'contingency + indirects','L3_noak_premium_learns':'premium learns','L5_system_10pct':'system 10%','L5_system_15pct':'system 15%'}.get(x['case'],x['scenario'])
for x in Q['substitute_chart']['rows']:x['year_date']=f"{x['available_year']}-01-01"
required=[x for x in Q['required_learning_rates']['rows'] if x['basis']=='plant_bus' and x['variant']=='wacc7_20y_tail']
query('required_lr_table',[{'target_price':p,**{f'lr_{int(x["cumulative_gwe"])}':x['required_lr'] for x in required if x['target_price']==p}} for p in sorted({x['target_price'] for x in required})],Q['required_learning_rates']['source']['files'],'Inverted from the system curve: mid first-plant cost, 20% cost floor, plant bus, 7% WACC, 20-year contract and tail sales. The target is the total break-even price, not the extra Δ. 60 USD/MWh is below the floor price of 60.479 on this basis and cannot be reached.')
main_fixed=[x for x in cases if x['batch']=='main' and not x['frontier']]
summary={'cases':len(cases),'formal':336,'supplemental':30,'new':N_NEW,'formal_experiments':21,'fixed_main':len(main_fixed),'fixed_main_zero':sum(x['outcome']=='zero deployment' for x in main_fixed),'fixed_main_positive':sum(x['outcome']=='deployment' for x in main_fixed),'main_frontiers':sum(1 for x in cases if x['batch']=='main' and x['frontier']),'complete_plans':sum(c['has_plan'] for c in cases),'positive_plans':sum((c['modules'] or 0)>0 for c in cases),'joint_passed':sum(c['joint_passed'] is True for c in cases),'max_funding_billion':max(c['peak_funding_billion'] or 0 for c in cases),'l3_counts':dict(collections.Counter(c['outcome'] for c in cases if c['family']=='frontier_l3')),'case_scope':f"25d paper batch of 2026-10-22 (stages 1-3 from commit {ver['frozen_snapshot'].get('git_commit','')[:7]}; stage 4 from a later commit whose models are unchanged, by model fingerprint): 366 cases of the paper design + {N_NEW} new and diagnostic controls; L3 thresholds include {sum(1 for x in cases if x.get('effective_refinement'))} cells refined with longer time limits.","refined_cells":sum(1 for x in cases if x.get('effective_refinement')),'snapshot_identity':ver['frozen_snapshot']['snapshot_identity_sha256']}
assert summary['fixed_main']==98 and summary['main_frontiers']==194
data={'id':'smr-dc-commercialization-cases-25d','surface':'report','title':'Can data centers drive SMR commercialization?','generatedAt':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'reviewed','buildStatus':'complete' if ARGS.complete else 'creating','report':{'asOf':'2026-10-22','subtitle':f"Design, results and mechanisms of {len(cases)} cases (25d inputs)"},'filters':[],'queries':Q,'summary':summary,'parameterLabels':PARAM,'learningLabels':LEARN}
(OUT/'data.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))
(OUT/'source_manifest.json').write_text(json.dumps({'scope':summary['case_scope'],'files':FILES},ensure_ascii=False,indent=2))
(OUT/'data_validation.json').write_text(json.dumps({'case_count':len(cases),'unique_case_ids':len(byid),'formal_count':336,'supplemental_count':30,'new_count':N_NEW,'families':len(fam),'full_plans':summary['complete_plans'],'annual_rows':len(annual),'cashflow_rows':len(cash),'source_files':len(FILES),'summary':summary,'checks':['336 official IDs match final_verification mapping','24 manufacturing and 6 floor cases present',f"{N_NEW} of 30 new and diagnostic cases present (22 in stages 2-3, 8 in stage 4)",f"{summary['complete_plans']} complete plans joined",f"98 ordinary main cases: {summary['fixed_main_zero']} zero and {summary['fixed_main_positive']} positive",'no optimization invoked']},ensure_ascii=False,indent=2))
# Flat exact-lookup CSV.
with (OUT/'cases.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for c in cases for k in c)));w.writeheader();w.writerows(cases)
print(json.dumps(summary,ensure_ascii=False,indent=2));print('data.json bytes', (OUT/'data.json').stat().st_size)
