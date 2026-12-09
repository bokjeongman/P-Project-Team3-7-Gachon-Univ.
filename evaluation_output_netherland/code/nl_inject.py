import numpy as np
from scipy import ndimage as ndi

STEP, BUMP, INTERP, WARP, IGNORE = 1, 2, 3, 4, 255

N8 = np.ones((3, 3), bool)


def _u(rng, lo_hi):
    return rng.uniform(*lo_hi)


def _line(rng, r0, c0, length):
    th = rng.uniform(0, np.pi)
    t = np.arange(-length / 2, length / 2 + 0.5, 0.5)
    rr = np.round(r0 + t * np.sin(th)).astype(int)
    cc = np.round(c0 + t * np.cos(th)).astype(int)
    return rr, cc


def _harmonic_fill(z, region, iters=400):
    """region 안을 바깥 경계값으로 만든 매끈한 면(라플라스 해)으로 채움"""
    out = z.copy()
    ring = ndi.binary_dilation(region, N8) & ~region
    out[region] = z[ring].mean()
    for _ in range(iters):
        avg = 0.25 * (np.roll(out, 1, 0) + np.roll(out, -1, 0) + np.roll(out, 1, 1) + np.roll(out, -1, 1))
        out[region] = avg[region]
    return out


class _Canvas:
    """오류 위치 고르기·겹침 방지·라벨 기록"""

    def __init__(self, dem, valid_mask, params):
        self.base = dem
        self.z = dem.copy()
        self.free = valid_mask.copy()            # 아직 오류 넣을 수 있는 곳
        self.label = np.where(np.isfinite(dem), 0, IGNORE).astype(np.uint8)
        self.p = params
        H, W = dem.shape
        self.H, self.W = H, W

    def fits(self, mask):
        return mask.any() and self.free[mask].all()

    def commit(self, z_new, foot, cls):
        """foot 안에서만 z 변경, 차이 tau 이상만 라벨"""
        self.z[foot] = z_new[foot]
        lab = foot & (np.abs(self.z - self.base) >= self.p["tau"])
        self.label[lab] = cls
        self.free &= ~ndi.binary_dilation(foot, N8, iterations=self.p["gap"])
        return int(lab.sum())

    def pick_center(self, rng, margin, prefer=None):
        cand = ndi.binary_erosion(self.free, N8, iterations=margin)
        if prefer is not None and (cand & prefer).sum() > 50:
            cand &= prefer
        idx = np.flatnonzero(cand)
        if idx.size == 0:
            return None
        return np.unravel_index(rng.choice(idx), cand.shape)


# ---------- 유형별 ----------

def _step(cv, rng, region):
    """단차: region(도엽) 전체를 dz만큼 이동, 경계선 양쪽 step_band px만 라벨"""
    p = cv.p
    other = np.isfinite(cv.base) & ~region
    edge_in = region & ndi.binary_dilation(other, N8)
    if edge_in.sum() < 20:          # 이웃 도엽과 맞닿은 경계가 거의 없으면 단차가 안 보임
        return 0, 0.0
    dz = _u(rng, p["step_dz"]) * rng.choice([-1, 1])
    cv.z[region] += dz
    cv.base = cv.base.copy()
    cv.base[region] += dz           # 이후 국소 오류는 이동된 고도 기준으로 차이 계산
    band_in = region & ndi.binary_dilation(other, N8, iterations=p["step_band"])
    band_out = other & ndi.binary_dilation(region, N8, iterations=p["step_band"])
    band = (band_in | band_out) & (cv.label == 0)
    cv.label[band] = STEP
    cv.free &= ~ndi.binary_dilation(band, N8, iterations=p["gap"])
    return int(band.sum()), float(dz)


def _bump(cv, rng, slope):
    p = cv.p
    kind = rng.choice(["building", "bridge", "spike", "trench"])
    for _ in range(30):
        c = cv.pick_center(rng, 3, prefer=(slope < 8) if kind == "building" else None)
        if c is None:
            return kind, 0, None
        r0, c0 = c
        dz = np.zeros_like(cv.z)
        if kind == "building":
            h, w = rng.integers(p["building_px"][0], p["building_px"][1] + 1, size=2)
            dz[r0:r0 + h, c0:c0 + w] = _u(rng, p["building_dz"])
            dz = ndi.gaussian_filter(dz, 0.5)
        elif kind == "trench":
            rr, cc = _line(rng, r0, c0, _u(rng, p["trench_len"]))
            ok = (rr >= 0) & (rr < cv.H) & (cc >= 0) & (cc < cv.W)
            dz[rr[ok], cc[ok]] = -_u(rng, p["trench_dz"])
            if rng.random() < 0.5:
                dz = np.minimum(dz, ndi.grey_erosion(dz, size=(2, 2)))
            dz = ndi.gaussian_filter(dz, 0.5)
        elif kind == "spike":
            n = rng.integers(p["spike_n"][0], p["spike_n"][1] + 1)
            rr = r0 + rng.integers(-6, 7, n); cc = c0 + rng.integers(-6, 7, n)
            ok = (rr >= 0) & (rr < cv.H) & (cc >= 0) & (cc < cv.W)
            dz[rr[ok], cc[ok]] = [_u(rng, p["spike_dz"]) for _ in range(ok.sum())]   # 뾰족하게, 섞지 않음
        else:  # bridge: 양 끝 높이를 잇는 상판, 아래가 낮은 곳만 올라감
            rr, cc = _line(rng, r0, c0, _u(rng, p["bridge_len"]))
            ok = (rr >= 0) & (rr < cv.H) & (cc >= 0) & (cc < cv.W)
            rr, cc = rr[ok], cc[ok]
            zz = cv.z[rr, cc]
            if not np.isfinite(zz).all() or len(zz) < 4:
                continue
            deck = np.linspace(zz[0], zz[-1], len(zz)) + rng.uniform(0, 3)
            dz[rr, cc] = np.maximum(deck - zz, 0)
            if dz.max() < BRIDGE_MIN:                  # 계곡을 안 건너면 다시 뽑기
                continue
        foot = np.abs(dz) > 0.05
        if not cv.fits(foot):
            continue
        return kind, cv.commit(cv.z + dz, foot, BUMP), (int(r0), int(c0))
    return kind, 0, None


def _interp(cv, rng):
    p = cv.p
    for _ in range(30):
        r = _u(rng, p["interp_r"])
        c = cv.pick_center(rng, int(r) + 3)
        if c is None:
            return 0, None
        yy, xx = np.ogrid[:cv.H, :cv.W]
        reg = np.zeros((cv.H, cv.W), bool)
        for _k in range(rng.integers(1, 4)):          # 원 1~3개를 합친 불규칙한 영역
            dr, dc = rng.normal(0, r / 3, 2)
            rk = r * rng.uniform(0.5, 1.0)
            reg |= (yy - c[0] - dr) ** 2 + (xx - c[1] - dc) ** 2 <= rk ** 2
        foot = ndi.binary_dilation(reg, N8)
        if not cv.fits(foot):
            continue
        r0, r1 = max(0, np.nonzero(foot.any(1))[0].min() - 2), min(cv.H, np.nonzero(foot.any(1))[0].max() + 3)
        c0, c1 = max(0, np.nonzero(foot.any(0))[0].min() - 2), min(cv.W, np.nonzero(foot.any(0))[0].max() + 3)
        sub = cv.z[r0:r1, c0:c1]
        filled = _harmonic_fill(sub, reg[r0:r1, c0:c1])
        w = np.clip(ndi.distance_transform_edt(reg[r0:r1, c0:c1]) / 2.0, 0, 1)   # 가장자리 2px 섞기
        z_new = cv.z.copy()
        z_new[r0:r1, c0:c1] = w * filled + (1 - w) * sub
        return cv.commit(z_new, foot, INTERP), (int(c[0]), int(c[1]))
    return 0, None


def _warp(cv, rng):
    p = cv.p
    for _ in range(30):
        r = _u(rng, p["warp_r"])
        c = cv.pick_center(rng, int(r) + 3)
        if c is None:
            return None, 0, None
        r0, r1, c0, c1 = c[0] - int(r) - 3, c[0] + int(r) + 4, c[1] - int(r) - 3, c[1] + int(r) + 4
        if r0 < 0 or c0 < 0 or r1 > cv.H or c1 > cv.W:
            continue
        sub = cv.z[r0:r1, c0:c1]
        if not np.isfinite(sub).all():
            continue
        yy, xx = np.mgrid[r0:r1, c0:c1].astype(float)
        dy, dx = yy - c[0], xx - c[1]
        d = np.hypot(dy, dx)
        w = np.clip(1 - (d / r) ** 2, 0, 1) ** 2          # 가운데 1 → 가장자리 0 (부드럽게)
        if rng.random() < 0.5:
            kind = "twist"
            th = np.radians(_u(rng, p["twist_deg"])) * rng.choice([-1, 1]) * w
            sy = c[0] + dy * np.cos(th) - dx * np.sin(th)
            sx = c[1] + dy * np.sin(th) + dx * np.cos(th)
        else:
            kind = "stretch"
            a = rng.uniform(0, np.pi)
            s = _u(rng, p["stretch_px"])
            proj = dy * np.sin(a) + dx * np.cos(a)        # 한 방향으로 늘리기
            sy = yy - s * w * np.sign(proj) * np.sin(a) * np.minimum(np.abs(proj) / r * 2, 1)
            sx = xx - s * w * np.sign(proj) * np.cos(a) * np.minimum(np.abs(proj) / r * 2, 1)
        warped = ndi.map_coordinates(sub, [sy - r0, sx - c0], order=1, mode="nearest")
        foot = np.zeros((cv.H, cv.W), bool)
        foot[r0:r1, c0:c1] = d <= r
        if not cv.fits(foot):
            continue
        z_new = cv.z.copy()
        z_new[r0:r1, c0:c1] = np.where(d <= r, warped, sub)
        return kind, cv.commit(z_new, foot, WARP), (int(c[0]), int(c[1]))
    return None, 0, None


def _slope_deg(z):
    gy, gx = np.gradient(np.nan_to_num(z, nan=np.nanmean(z)), CELL)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def inject_errors(dem, valid_mask, params, seed, allow_step=True, log=None):
    """CONVENTIONS 6절. dem은 실제 고도(m), 무시 영역 NaN.
    단차는 valid_mask 전체(= 도엽 하나)를 이동. allow_step=False면 단차 생략."""
    rng = np.random.default_rng(seed)
    cv = _Canvas(dem.astype(np.float32), valid_mask.astype(bool), params)
    region = valid_mask.astype(bool).copy()
    slope = _slope_deg(dem)
    log = log if log is not None else []
    if allow_step and rng.random() < params["p_step"]:
        n, dz = _step(cv, rng, region); log.append(dict(kind="step", px=n, rc=None, dz=dz))
    for _ in range(rng.integers(params["n_bump"][0], params["n_bump"][1] + 1)):
        k, n, rc = _bump(cv, rng, slope); log.append(dict(kind=str(k), px=n, rc=rc))
    for _ in range(rng.integers(params["n_interp"][0], params["n_interp"][1] + 1)):
        n, rc = _interp(cv, rng); log.append(dict(kind="interp", px=n, rc=rc))
    for _ in range(rng.integers(params["n_warp"][0], params["n_warp"][1] + 1)):
        k, n, rc = _warp(cv, rng); log.append(dict(kind=str(k) if k else "warp", px=n, rc=rc))
    return cv.z.astype(np.float32), cv.label
CELL=5.0; K=0.116; BRIDGE_MIN=5*K
base=dict(tau=1.0*K, gap=3, step_band=2, p_step=0.25, step_dz=(3*K,30*K),
  n_bump=(1,3), building_dz=(5*K,30*K), building_px=(1,3), bridge_len=(5,15),
  spike_dz=(30*K,80*K), spike_n=(1,3), trench_dz=(5*K,25*K), trench_len=(8,30),
  n_interp=(1,1), interp_r=(5,14), n_warp=(1,1), warp_r=(8,15), twist_deg=(30,90), stretch_px=(2,5))
PARAMS={"validation":dict(base),
 "test":dict(base, step_dz=(2*K,40*K), building_dz=(4*K,40*K), spike_dz=(25*K,100*K), trench_dz=(4*K,30*K),
             interp_r=(4,18), warp_r=(6,18), twist_deg=(20,120), stretch_px=(1.5,6)),
 "training":dict(base, p_step=0.5, n_bump=(8,24), n_interp=(4,8), n_warp=(4,8))}

import csv, rasterio, json, os
from collections import defaultdict
rows=list(csv.DictReader(open('0_분할_split/_ahn_split.csv')))
blocks=defaultdict(list)
for r in rows: blocks[r['block']].append(r)
os.makedirs('2_합성오류_errors',exist_ok=True)
summary=[]; idx=0
for b in sorted(blocks):
    R=sorted(blocks[b],key=lambda r:(int(r['x']),int(r['y'])))
    if os.path.exists(f'2_합성오류_errors/{b}.npz'):
        idx+=len(R); continue
    x0=min(int(r['x']) for r in R); y1=max(int(r['y']) for r in R)+1000
    dem=np.full((1000,1000),np.nan,np.float32); owner=np.full((1000,1000),-1,np.int16)
    for t,r in enumerate(R):
        a=rasterio.open('1_원본_AHN6_tif/'+r['file']).read(1).astype(np.float32); a[a<=-9000]=np.nan
        c=(int(r['x'])-x0)//5; rr=(y1-(int(r['y'])+1000))//5
        if r['use']=='1':
            dem[rr:rr+200,c:c+200]=a; owner[rr:rr+200,c:c+200]=t
    split=R[0]['split']; p=PARAMS[split]
    z=dem.copy(); label=np.where(np.isfinite(dem),0,IGNORE).astype(np.uint8)
    rng=np.random.default_rng(42+idx)
    for t,r in enumerate(R):
        idx+=1
        if r['use']!='1': continue
        if rng.random()<0.2:  # 20% 도엽은 오류 없음
            continue
        m=(owner==t)&np.isfinite(z)
        log=[]
        z2,lab=inject_errors(z,m,p,seed=42+idx,allow_step=True,log=log)
        new=(lab!=0)&(lab!=IGNORE)
        label[new]=lab[new]; z=z2.copy(); z[~np.isfinite(dem)]=np.nan
    np.savez_compressed(f'2_합성오류_errors/{b}.npz',dem=dem,dem_err=z,label=label,owner=owner,split=split)
    v=label!=IGNORE
    cnt={c:int((label==c).sum()) for c in (1,2,3,4)}
    summary.append((b,split,int(v.sum()),cnt))
    print(b,split,'valid',int(v.sum()),'err%',round(100*sum(cnt.values())/max(v.sum(),1),2),cnt,flush=True)
