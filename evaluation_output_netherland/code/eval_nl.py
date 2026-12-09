"""네덜란드 AHN6 5m validation 평가 — evaluation.ipynb(한국)과 같은 계산 방식.

바뀐 점은 네덜란드에 맞춘 것만:
  - 해상도 5m (MSA, 경사도 계산)
  - 도엽 = AHN 1km 타일, owner는 블록 안 타일 순서(nl_inject.py와 같은 정렬)
  - 정규화 = 네덜란드 norm_stats.json (std 2.293)

한국 모델 교차 평가(--ckpt_kr를 주면 같이 실행):
  - krA: 한국 std(103.7) 기준으로 다시 정규화 = 5m를 그대로 웹에 넣은 상황
  - krB: 네덜란드 std(2.293) 그대로 = 높이 스케일만 맞춰 준 상황
  임계값은 모든 모델 똑같이 네덜란드 validation에서 정함.

사용: python eval_nl.py --root <P-Project-Team3-7> --ckpt <네덜란드 .pt 폴더> [--ckpt_kr <한국 .pt 폴더>] --out <결과 폴더>
"""
import argparse, ast, csv, json, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (f1_score, jaccard_score, precision_recall_curve,
                             precision_score, recall_score)

p = argparse.ArgumentParser()
p.add_argument('--root', required=True)
p.add_argument('--ckpt', required=True)
p.add_argument('--ckpt_kr', default=None)
p.add_argument('--models', default='unet,deeplabv3plus,segformer')
p.add_argument('--out', required=True)
p.add_argument('--baseline', default=None, help='baseline.ipynb 경로 (기본: root/notebooks)')
p.add_argument('--pipeline', default=None, help='dem_pipeline.py 경로 (기본: root)')
p.add_argument('--nl_data', default=None, help='네덜란드 data 폴더 (기본: root/data/nl)')
p.add_argument('--mode', default='validation')
args = p.parse_args()

ROOT, CKPT, OUT = Path(args.root), Path(args.ckpt), Path(args.out)
NL = Path(args.nl_data) if args.nl_data else ROOT / 'data/nl'
BASELINE = Path(args.baseline) if args.baseline else ROOT / 'notebooks/baseline.ipynb'
PIPELINE = Path(args.pipeline) if args.pipeline else ROOT / 'dem_pipeline.py'
OUT.mkdir(parents=True, exist_ok=True)
RUN_MODE = args.mode
assert RUN_MODE == 'validation', 'test는 최종 평가 때만'

SEED, PATCH_SIZE, STRIDE, IGNORE = 42, 64, 32, 255
STEEP_DEG, TARGET_RECALL, BATCH_SIZE = 30, 0.90, 16
CELL = 5.0
MODEL_NAMES = args.models.split(',')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(max(1, torch.get_num_threads()))

# ---- 분할·도엽 정보 (nl_inject.py와 같은 순서)
rows = list(csv.DictReader(open(NL / 'split.csv')))
by_block = defaultdict(list)
for r in rows:
    by_block[r['block']].append(r)
for b in by_block:
    by_block[b].sort(key=lambda r: (int(r['x']), int(r['y'])))
blocks = sorted(b for b, R in by_block.items() if R[0]['split'] == RUN_MODE)

with np.load(NL / f'patches/{RUN_MODE}.npz', allow_pickle=False) as d:
    X, Y, META = d['dem'], d['label'], d['meta']
stats_json = json.load(open(NL / 'patches/norm_stats.json'))
assert set(META['block']) <= set(blocks)

block_data = {}
for b in blocks:
    with np.load(NL / f'errors/{b}.npz', allow_pickle=False) as d:
        block_data[b] = {k: d[k] for k in d.files}
    assert str(block_data[b]['split'].item()) == RUN_MODE
print('device', DEVICE, '| blocks', blocks, '| patches', X.shape)

# ---- MSA (baseline.ipynb 함수 그대로)
nb = json.load(open(BASELINE, encoding='utf-8'))
import rasterio  # noqa: F401  (baseline 함수가 참조할 수 있음)
ns = {'np': np, 'rasterio': rasterio}
for c in nb['cells']:
    if c['cell_type'] != 'code':
        continue
    try:
        tree = ast.parse(''.join(c['source']))
    except SyntaxError:
        continue
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom)):
            exec(compile(ast.Module(body=[node], type_ignores=[]), '<baseline>', 'exec'), ns)
baseline_predict = ns['baseline_predict']

# ---- 딥러닝 모델
import importlib.util
spec = importlib.util.spec_from_file_location('dem_pipeline', PIPELINE)
dem_pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dem_pipeline)
stats = dem_pipeline.read_stats(NL / 'patches/norm_stats.json')


def load_model(name, ckpt_dir, expect_std=None):
    ck = torch.load(Path(ckpt_dir) / f'{name}_seed42_real.pt', map_location='cpu', weights_only=True)
    assert not ck['smoke'] and ck['seed'] == SEED and ck['model_name'] == name
    assert ck['patch_size'] == PATCH_SIZE and ck['stride'] == STRIDE
    if expect_std is not None:
        assert np.isclose(ck['stats']['std'], expect_std), (ck['stats'], expect_std)
    m = dem_pipeline.build_model(name, pretrained=False)
    m.load_state_dict(ck['state_dict'])
    print(name, '| epoch', ck['epoch'], '| train std', ck['stats']['std'])
    return m.to(DEVICE).eval(), float(ck['stats']['std'])


@torch.inference_mode()
def infer_model(model, scale=1.0):
    out = []
    if DEVICE == 'cuda':
        torch.cuda.synchronize()
    t = time.perf_counter()
    for i in range(0, len(X), BATCH_SIZE):
        x = torch.from_numpy(X[i:i + BATCH_SIZE] * np.float32(scale)).to(DEVICE)
        out.append(torch.softmax(model(x), 1).cpu().numpy())
    if DEVICE == 'cuda':
        torch.cuda.synchronize()
    return np.concatenate(out), time.perf_counter() - t


def restore_block(prob, b):
    label = block_data[b]['label']
    h, w = label.shape
    s = np.zeros((5, h, w), np.float32)
    n = np.zeros((h, w), np.uint16)
    for i in np.where(META['block'] == b)[0]:
        r, c = int(META['row'][i]), int(META['col'][i])
        rr, cc = slice(r, r + PATCH_SIZE), slice(c, c + PATCH_SIZE)
        assert np.array_equal(Y[i], label[rr, cc])
        v = Y[i] != IGNORE
        s[:, rr, cc] += prob[i] * v[None]
        n[rr, cc] += v
    cov = n > 0
    merged = np.zeros_like(s)
    merged[:, cov] = s[:, cov] / n[cov]
    pred = np.full((h, w), IGNORE, np.uint8)
    pred[cov] = merged[:, cov].argmax(0)
    score = np.full((h, w), np.nan, np.float32)
    score[cov] = 1 - merged[0, cov]
    return pred, score, cov


def evaluate(pred, label, score, multiclass=False):
    v = (label != IGNORE) & (pred != IGNORE) & np.isfinite(score)
    yt, yp = (label[v] > 0).astype(int), (pred[v] > 0).astype(int)
    r = dict(precision=precision_score(yt, yp, zero_division=0), recall=recall_score(yt, yp, zero_division=0),
             f1=f1_score(yt, yp, zero_division=0), iou=jaccard_score(yt, yp, zero_division=0),
             review_area_ratio=yp.mean(), valid_pixels=int(v.sum()))
    if multiclass:
        for i, val in enumerate(f1_score(label[v], pred[v], labels=[1, 2, 3, 4], average=None, zero_division=0), 1):
            r[f'class_{i}_f1'] = val
    return r


def calibrate(label, score):
    v = (label != IGNORE) & np.isfinite(score)
    y, s = (label[v] > 0).astype(int), score[v]
    pr, rc, th = precision_recall_curve(y, s)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    idx = np.where(rc[:-1] >= TARGET_RECALL)[0]
    return {'f1_threshold': float(th[np.argmax(f1)]), 'recall90_threshold': float(th[idx[-1]])}


def slope_deg(dem):
    dy, dx = np.gradient(dem, CELL, CELL)
    return np.degrees(np.arctan(np.sqrt(dx ** 2 + dy ** 2)))


def steep_false_positive(pred, dem, mask):
    sl = slope_deg(dem)
    sm = mask & np.isfinite(sl) & (sl >= STEEP_DEG)
    return int((((pred > 0) & sm)).sum()), int(sm.sum())


# ---- 추론
predictions = {'MSA': {}}
runtime = {'MSA': 0.0}
for b, blk in block_data.items():
    v = (blk['label'] != IGNORE) & np.isfinite(blk['dem_err'])
    t = time.perf_counter()
    score, pred = baseline_predict(blk['dem_err'], v, {'threshold': 0.5, 'resolution': (CELL, CELL)})
    runtime['MSA'] += time.perf_counter() - t
    predictions['MSA'][b] = (pred, score, np.isfinite(score))
print('MSA done', round(runtime['MSA'], 1), 's')


def run(key, model, scale):
    prob, el = infer_model(model, scale)
    predictions[key] = {b: restore_block(prob, b) for b in blocks}
    runtime[key] = el
    print(key, 'inference', round(el, 2), 's | input scale', scale)


for name in MODEL_NAMES:
    model, _ = load_model(name, CKPT, expect_std=stats['std'])
    run(f'{name}_nl', model, 1.0)
    del model
    if args.ckpt_kr:
        model, kr_std = load_model(name, args.ckpt_kr)
        run(f'{name}_krA', model, stats['std'] / kr_std)  # 한국 std로 다시 나눈 입력
        run(f'{name}_krB', model, 1.0)                    # 네덜란드 std 그대로
        del model
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()

common = {}
for b in blocks:
    blk = block_data[b]
    m = (blk['label'] != IGNORE) & (blk['owner'] >= 0)
    n0 = m.sum()
    for name in predictions:
        _, s, cov = predictions[name][b]
        m &= cov & np.isfinite(s)
    common[b] = m
    print(b, 'coverage', round(m.sum() / max(n0, 1), 4))

thresholds = {}
for name, rec in predictions.items():
    thresholds[name] = calibrate(np.concatenate([block_data[b]['label'][common[b]] for b in blocks]),
                                 np.concatenate([rec[b][1][common[b]] for b in blocks]))
json.dump(thresholds, open(OUT / 'thresholds.json', 'w'), indent=2)

sheet_rows, model_rows = [], []
for name, rec in predictions.items():
    T, P, S, TP_ = [], [], [], []
    rv_n = rv_tp = tot = tot_err = sfp = scnt = 0
    for b in blocks:
        blk = block_data[b]
        cls_pred, score, _ = rec[b]
        v = common[b]
        pred = (score >= thresholds[name]['f1_threshold']).astype(np.uint8)
        review = score >= thresholds[name]['recall90_threshold']
        for k in np.unique(blk['owner'][v]):
            sm = v & (blk['owner'] == k)
            y, pp, s = blk['label'][sm], pred[sm], score[sm]
            r = evaluate(pp, y, s)
            r.update(model=name, sheet_id=by_block[b][k]['file'].replace('.TIF', ''), block=b, seed=SEED)
            sheet_rows.append(r)
            T.append(y); P.append(pp); S.append(s); TP_.append(cls_pred[sm])
            mk = review[sm]
            rv_n += int(mk.sum()); rv_tp += int((mk & (y > 0)).sum()); tot += len(y); tot_err += int((y > 0).sum())
            full = (blk['owner'] == k) & (blk['label'] != IGNORE)
            if np.all(blk['label'][full] == 0):
                a, c = steep_false_positive(pred, blk['dem'], sm)
                sfp += a; scnt += c
    t_, p_, s_ = np.concatenate(T), np.concatenate(P), np.concatenate(S)
    r = evaluate(p_, t_, s_)
    r.update(model=name, seed=SEED, steep_fpr=sfp / scnt if scnt else np.nan, steep_pixels=scnt,
             recall90_review_area=rv_n / tot, recall90_actual_recall=rv_tp / tot_err if tot_err else np.nan,
             runtime_total_sec=runtime[name],
             seconds_per_sheet=runtime[name] / sum(x['model'] == name for x in sheet_rows))
    if name != 'MSA':
        cr = evaluate(np.concatenate(TP_), t_, s_, multiclass=True)
        for i in range(1, 5):
            r[f'class_{i}_f1'] = cr[f'class_{i}_f1']
    model_rows.append(r)

sheet_df, model_df = pd.DataFrame(sheet_rows), pd.DataFrame(model_rows)
sheet_df.to_csv(OUT / f'nl_{RUN_MODE}_sheet_metrics.csv', index=False)
model_df.to_csv(OUT / f'nl_{RUN_MODE}_model_metrics.csv', index=False)
pd.set_option('display.width', 250)
print(model_df[['model', 'precision', 'recall', 'f1', 'iou', 'steep_fpr', 'recall90_review_area',
                'seconds_per_sheet', 'class_1_f1', 'class_2_f1', 'class_3_f1', 'class_4_f1']].round(4))
print('sheets per model:', sheet_df.groupby('model').size().to_dict())
