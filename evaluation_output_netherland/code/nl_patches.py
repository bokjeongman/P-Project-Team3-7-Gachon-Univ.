# 한국 preprocess_errors.ipynb 7단계(make_patches)와 같은 방식: 64x64, stride 32, 무시 50% 넘으면 버림,
# (오류 넣은 고도 - 패치 평균) / training std
import json, numpy as np
from pathlib import Path
PATCH, STRIDE, MAX_IGNORE = 64, 32, 0.5
def starts(n):
    s=list(range(0,n-PATCH+1,STRIDE))
    if s[-1]!=n-PATCH: s.append(n-PATCH)
    return s
err=Path('2_합성오류_errors'); out=Path('3_학습패치_patches'); out.mkdir(exist_ok=True)
files=sorted(err.glob('*.npz')); pos={}; split={}
for f in files:
    with np.load(f) as d:
        l=d['label']; split[f.stem]=str(d['split'])
        pos[f.stem]=[(r,c) for r in starts(l.shape[0]) for c in starts(l.shape[1]) if (l[r:r+PATCH,c:c+PATCH]==255).mean()<=MAX_IGNORE]
A={}
for s in ['training','validation','test']:
    n=sum(len(pos[b]) for b in pos if split[b]==s)
    A[s]=dict(dem=np.zeros((n,1,PATCH,PATCH),np.float32),label=np.zeros((n,PATCH,PATCH),np.uint8),
              meta=np.zeros(n,dtype=[('block','U16'),('row','i4'),('col','i4')]),i=0)
s1=s2=cnt=0.0
for f in files:
    with np.load(f) as d: z,lab=d['dem_err'],d['label']
    a=A[split[f.stem]]
    for r,c in pos[f.stem]:
        l=lab[r:r+PATCH,c:c+PATCH]; ign=l==255; p=z[r:r+PATCH,c:c+PATCH]
        p=np.where(ign,0.0,p-p[~ign].mean()).astype(np.float32)
        i=a['i']; a['dem'][i,0]=p; a['label'][i]=l; a['meta'][i]=(f.stem,r,c); a['i']+=1
        if split[f.stem]=='training':
            v=p[~ign].astype(np.float64); s1+=v.sum(); s2+=(v**2).sum(); cnt+=v.size
mean=s1/cnt; std=float(np.sqrt(s2/cnt-mean**2))
json.dump({"dataset":"AHN Veluwe 5m","patch_mean_subtracted":True,"std":std,"ignore_input_value":0.0,
           "patch":PATCH,"stride":STRIDE,"max_ignore":MAX_IGNORE,"height_scale_vs_korea":0.116},open(out/'norm_stats.json','w'),indent=2)
for s,a in A.items():
    a['dem']/=std
    np.savez(out/f'{s}.npz',dem=a['dem'],label=a['label'],meta=a['meta'])
    L=a['label']; v=L!=255
    pct=[round(100*float(((L==k)&v).sum()/v.sum()),2) for k in range(5)]
    print(s,'patches',len(L),'정상/단차/돌출/보간/형상 %',pct,'오류있는패치%',round(100*float(((L>0)&(L<255)).any((1,2)).mean()),1))
print('training std (m)',round(std,3))
# 되돌려 보기 검사
d=np.load(out/'validation.npz'); rng=np.random.default_rng(0)
for i in rng.choice(len(d['meta']),50,replace=False):
    b,r,c=d['meta'][i]; e=np.load(err/f'{b}.npz')
    zz,ll=e['dem_err'][r:r+PATCH,c:c+PATCH],e['label'][r:r+PATCH,c:c+PATCH]; m=ll!=255
    assert (ll==d['label'][i]).all() and np.allclose(d['dem'][i,0][m]*std,zz[m]-zz[m].mean(),atol=1e-3)
print('검사 통과 (validation 50개)')
