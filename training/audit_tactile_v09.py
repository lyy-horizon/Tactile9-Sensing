"""Read-only audit of historical data/models; outputs only to a new audit directory."""
from pathlib import Path
from datetime import datetime
import sys,json,hashlib
import numpy as np,pandas as pd,torch,sklearn,joblib
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
import train_multitask_v02 as old
import analyze_errors_v08 as a8
R=Path(__file__).resolve().parent
O=R/('audit_v09_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); O.mkdir(exist_ok=False)
F=old.FEATURES; Y=old.TARGETS; XY=old.XY
P=['pred_x_mm','pred_y_mm','pred_depth_mm']; K=['source_file','source_row']
D={i:pd.read_csv(R/'data'/f'points{i}.csv') for i in range(1,8)}
checks={};stats=[]
for i,d in D.items():
 d['source_file']=f'points{i}.csv'; d['source_row']=np.arange(len(d))
 stats.append(dict(file=i,n=len(d),positions=len(d[XY].drop_duplicates()),zero=int((d.depth_mm==0).sum()),duplicate_xy_depth=int(d.duplicated(Y).sum()),duplicate_signal=int(d.duplicated(F).sum()),nonfinite=int((~np.isfinite(d[F+Y])).sum().sum()),frames_min=int(d.frames.min()),frames_max=int(d.frames.max()),frames_median=float(d.frames.median()),seq_mismatch=int((d.last_seq-d.first_seq+1!=d.frames).sum()),seq_missing_total=int((d.last_seq-d.first_seq+1-d.frames).sum()),seq_resets=int((d.first_seq.diff()<0).sum()),seq_window_overlap=int((d.first_seq.iloc[1:].to_numpy()<=d.last_seq.iloc[:-1].to_numpy()).sum()),x_origins=sorted((d.x_mm-d.dx_mm).round(6).unique().tolist()),y_origins=sorted((d.y_mm-d.dy_mm).round(6).unique().tolist()),surface=sorted(d.surface_z_mm.unique().tolist()),depth_z_max_error=float(abs(d.surface_z_mm-d.z_mm-d.depth_mm).max()),depth_min=float(d.depth_mm.min()),depth_max=float(d.depth_mm.max()),quality=d.quality.value_counts().to_dict()))
reg=pd.concat([D[i] for i in range(1,6)],ignore_index=True)
v01=torch.load(R/'outputs/tactile_mlp_v01.pt',weights_only=True,map_location='cpu')
spl=old.get_splits(reg,D[6],v01)
zero=reg.loc[reg.depth_mm==0,F]; b=zero.mean().to_numpy(); th=np.maximum(6*zero.std(ddof=1).to_numpy(),1)
def keep(d): return ((d[F].to_numpy()-b)>th).any(axis=1)&(d.depth_mm.to_numpy()>0)
base=reg.loc[keep(reg)].copy(); extra=D[7].loc[keep(D[7])].copy(); tr=pd.concat([base,extra],ignore_index=True); val=spl['validation'].loc[keep(spl['validation'])].copy(); te=spl['test'].loc[keep(spl['test'])].copy()
sx=StandardScaler().fit(base[F].to_numpy()-b);sy=StandardScaler().fit(base[Y].to_numpy())
checks['counts']={k:len(v) for k,v in [('base',base),('added',extra),('train',tr),('val',val),('test',te)]}
checks['baseline']=b.tolist();checks['threshold']=th.tolist();checks['target_scale']=sy.scale_.tolist()
checks['cross_duplicates']={};checks['nearest_xy']={}
for n1,d1,n2,d2 in [('train',tr,'val',val),('train',tr,'test',te),('val',val,'test',te)]:
 checks['cross_duplicates'][n1+'_'+n2]={'xy':len(old.position_set(d1)&old.position_set(d2)),'signal':len(d1[F].merge(d2[F],on=F))}
 dis=cdist(d2[XY].drop_duplicates(),d1[XY].drop_duplicates()).min(axis=1)
 checks['nearest_xy'][n2+'_to_'+n1]={'min':float(dis.min()),'median':float(np.median(dis)),'under_0.5':int((dis<.5).sum()),'under_1':int((dis<1).sum()),'n':len(dis)}
for name,d in [('train',reg),('pool',D[6]),('extra',D[7]),('test',spl['test'])]:
 g=d.copy();g['accepted']=keep(g);g['bin']=pd.cut(g.depth_mm,[-.001,1,2,3,4,5.500001],right=False)
 g.groupby('bin',observed=True).accepted.agg(['size','sum','mean']).to_csv(O/f'{name}_retention.csv')
 checks[name+'_zero_signal_positive']=int((((d[F].to_numpy()-b)>th).any(axis=1)&(d.depth_mm==0)).sum())
E=next((R/'outputs/evaluation_v07').glob('run_*'));M=next((R/'outputs/multitask_v03').glob('run_*'));A=next((R/'outputs/error_analysis_v08').glob('run_*'))
hashes={f'points{i}.csv':hashlib.sha256((R/'data'/f'points{i}.csv').read_bytes()).hexdigest() for i in D}
checks['v07_data_hash_matches']=json.loads((E/'config.json').read_text())['data_sha256']==hashes
preds={};rep=[];torch.set_num_threads(1)
summary=pd.read_csv(E/'test_metrics_summary.csv').set_index('model')
for name in ['KNN','RBF-KRR','RBF-SVR','MLP_seed42','MLP_seed43','MLP_seed44']:
 p=pd.read_csv(E/'predictions'/f'{name}_test.csv').sort_values('source_row').reset_index(drop=True);t=te.sort_values('source_row').reset_index(drop=True)
 assert p[K].equals(t[K]);np.testing.assert_allclose(p[Y],t[Y],atol=1e-9)
 if name.startswith('MLP'):
  seed=int(name[-2:]);ck,model=old.load_predictor(E/'models'/f'augmented_seed{seed}.pt');pred,mask=old.predict_raw(ck,model,t[F].to_numpy());assert mask.all()
  for k,v in [('baseline',b),('signal_threshold',th),('input_mean',sx.mean_),('input_scale',sx.scale_),('target_mean',sy.mean_),('target_scale',sy.scale_)]:np.testing.assert_allclose(ck[k],v)
 else:
  fn={'KNN':'knn','RBF-KRR':'rbf_krr','RBF-SVR':'rbf_svr'}[name]+'_model.joblib';bu=joblib.load(E/'models'/fn);pred=bu['target_scaler'].inverse_transform(bu['model'].predict(bu['input_scaler'].transform(t[F].to_numpy()-bu['baseline'])))
  np.testing.assert_allclose(bu['input_scaler'].mean_,sx.mean_);np.testing.assert_allclose(bu['target_scaler'].scale_,sy.scale_)
  checks[name+'_actual_params']={k:v for k,v in bu['model'].get_params().items() if k in ['n_neighbors','weights','metric','alpha','gamma','kernel','estimator__C','estimator__gamma','estimator__epsilon']}
 err=np.linalg.norm(pred[:,:2]-t[Y].to_numpy()[:,:2],axis=1);de=abs(pred[:,2]-t.depth_mm.to_numpy());metrics=old.physical_metrics(t[Y].to_numpy(),pred)
 rep.append(dict(model=name,max_saved_prediction_difference=float(abs(pred-p[P].to_numpy()).max()),max_saved_metric_difference=max(abs(metrics[k]-summary.loc[name,k]) for k in metrics),**metrics))
 p['xy_error_mm']=err;p['depth_abs_error_mm']=de;preds[name]=p
checks['prediction_verification']=rep
checks['mlp_missing_hashes']='data_sha256' not in torch.load(M/'augmented_seed42.pt',weights_only=True)
vv=[]
for name in ['baseline','augmented']:
 for seed in [42,43,44]:
  ck,model=old.load_predictor(M/f'{name}_seed{seed}.pt');p=pd.read_csv(M/f'{name}_seed{seed}_validation.csv');d=D[6].iloc[p.source_row].copy();v,mask=old.predict_raw(ck,model,d[F].to_numpy());h=pd.read_csv(M/f'{name}_seed{seed}_history.csv');row=h.loc[h.validation_joint_loss.idxmin()]
  vv.append(dict(group=name,seed=seed,best_epoch=ck['best_epoch'],history_argmin_epoch=int(row.epoch),epochs_run=len(h),train_steps=ck['best_epoch']*int(np.ceil((len(base) if name=='baseline' else len(tr))/32)),max_prediction_diff=float(abs(v-p[P].to_numpy()).max()),history_loss=float(row.validation_joint_loss)))
checks['mlp_validation_checks']=vv
pp=preds['MLP_seed42'][XY].copy();pp['mlp']=np.mean([preds[n].xy_error_mm.to_numpy() for n in preds if n.startswith('MLP')],axis=0);pp['krr']=preds['RBF-KRR'].xy_error_mm.to_numpy();gp=pp.groupby(XY).agg(mlp=('mlp','mean'),krr=('krr','mean'),n=('mlp','size'));gp['difference']=gp.mlp-gp.krr
rng=np.random.default_rng(20261117);ind=rng.integers(0,len(gp),(20000,len(gp)));boot=gp.difference.to_numpy()[ind].mean(axis=1);w=gp.n.to_numpy()[ind];bootw=(gp.difference.to_numpy()[ind]*w).sum(axis=1)/w.sum(axis=1)
checks['paired_bootstrap']={'estimand':'MLP minus KRR; fixed three seed error mean; resample XY clusters','position_equal_difference':float(gp.difference.mean()),'ci95_position_equal':np.quantile(boot,[.025,.975]).tolist(),'record_weighted_difference':float((pp.mlp-pp.krr).mean()),'ci95_record_weighted':np.quantile(bootw,[.025,.975]).tolist(),'mlp_better_positions':int((gp.difference<0).sum()),'n_positions':len(gp),'draws':20000,'seed':20261117};gp.to_csv(O/'paired_positions.csv')
# Sensitivity to the small number of trained seeds; exploratory, not a precise
# population confidence interval. Resample seeds globally, not once per row.
temp=preds['MLP_seed42'][XY].copy()
for j,seed in enumerate([42,43,44]):
 temp[f'd{j}']=preds[f'MLP_seed{seed}'].xy_error_mm.to_numpy()-preds['RBF-KRR'].xy_error_mm.to_numpy()
g=temp.groupby(XY).mean().to_numpy();rng2=np.random.default_rng(19)
idx=rng2.integers(0,len(g),(20000,len(g)));res=g[idx].mean(axis=1)
sidx=rng2.integers(0,3,(20000,3));hier=res[np.arange(20000)[:,None],sidx].mean(axis=1)
checks['seed_sensitivity']={'seed':19,'draws':20000,'position_equal_per_seed':[{'seed':seed,'difference':float(g[:,j].mean()),'ci95':np.quantile(res[:,j],[.025,.975]).tolist()} for j,seed in enumerate([42,43,44])],'resample_positions_and_seeds_ci95':np.quantile(hier,[.025,.975]).tolist(),'limitation':'Only three seeds; exploratory sensitivity, not a robust seed-population CI.'}
frames={n:a8.add_error_columns(p) for n,p in preds.items()};dm=a8.build_depth_metrics(frames);saved=pd.read_csv(A/'depth_bin_metrics.csv');joined=dm.merge(saved,on=['model','depth_bin'],suffixes=('_new','_saved'));cols=['xy_mean_mm','xy_p95_mm','depth_mae_mm','within_2mm_pct'];checks['v08_depth_max_difference']=max(float(abs(joined[c+'_new']-joined[c+'_saved']).max()) for c in cols)
co=a8.sensor_correlations(preds,D[6],b);sc=pd.read_csv(A/'sensor_error_correlations.csv');cc=co.merge(sc,on=['model','channel','association_target'],suffixes=('_new','_saved'));checks['v08_correlation_max_difference']=max(float(abs(cc[c+'_new']-cc[c+'_saved']).max()) for c in ['pearson_r','spearman_r'])
checks['test_accepted_and_le2_total_fraction']=float(np.mean([(p.xy_error_mm<=2).sum()/1500 for n,p in preds.items() if n.startswith('MLP')]))
checks['environment']={'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'torch':torch.__version__,'sklearn':sklearn.__version__}
checks['data_stats']=stats
(O/'audit_evidence.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(checks,ensure_ascii=False,indent=2))
