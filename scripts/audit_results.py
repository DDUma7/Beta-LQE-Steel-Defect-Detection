"""Recompute the reported results from the saved experiment archive.

Usage:  python audit_results.py <folder with NEU_DET/ and GC10_DET/> [output.json]
Needs:  numpy, pandas, scipy, pycocotools

Detection metrics are recomputed from saved predictions and ground truth and compared with the
stored metric files. Quality metrics use the saved arrays with columns (IoU, mu, alpha, beta).
Bootstrap intervals resample test images (NEU-DET) or filename groups (GC10-DET) and treat the
trained weights as fixed; they do not describe variation between training runs.
"""
import contextlib, hashlib, io, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.special import betaln
from scipy.stats import beta as B, spearmanr

Z = Path(sys.argv[1]); N = Z/'NEU_DET/experiments'; G = Z/'GC10_DET'; EPS = 1e-4; R = 2000
KEYS = ["AP50_95", "AP50", "AP75", "APS640", "APM640", "APL640", "AR1", "AR10", "AR100", "ARS640", "ARM640", "ARL640"]
neu = dict(baseline='baseline_seed42_6e8c091242', gmp='gmp_seed42_c312dc861b', dra='dra_seed42_1993ba546b',
           features='features_seed42_f370994269', beta='beta_seed42_67e9b8d0e0', full='full_seed42_6c28038c99')
RUNS = {f'NEU/{v}/{s}': (N/f, s) for v, f in neu.items() for s in ('val', 'test')}
RUNS |= {f'NEU/{v}/val/eta0': (N/neu[v]/'eta0', 'val') for v in ('beta', 'full')}
gb, gf, gt = G/'experiments/baseline_seed42_f8570ba292', G/'experiments/full_seed42_25acc1d8ad', G/'final_test_evaluation'
RUNS |= {'GC10/baseline/val': (gb, 'val'), 'GC10/full/val': (gf, 'val'), 'GC10/full/val/eta0': (gf/'eta0', 'val'),
         'GC10/baseline/test': (gt/'baseline', 'test'), 'GC10/full/test': (gt/'full', 'test'),
         'GC10/full/test/eta0': (gt/'diagnostics/full_eta0', 'test')}
out = dict(detection={}, classwise={}, difference_from_stored={}, bootstrap={}, quality={}, splits={})
EV = {}
for name, (folder, split) in RUNS.items():
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO(str(folder/f'{split}_groundtruth.json')); d = g.loadRes(str(folder/f'{split}_predictions.json'))
        e = COCOeval(g, d, 'bbox'); e.evaluate(); e.accumulate(); e.summarize()
    m = {k: (float(v)*100 if v >= 0 else None) for k, v in zip(KEYS, e.stats)}
    stored = json.loads((folder/f'{split}_metrics.json').read_text())
    out['difference_from_stored'][name] = max(0. if m[k] is None and stored[k] is None else abs(m[k]-stored[k]) for k in KEYS)
    out['detection'][name] = m; EV[name] = (g, d, e); p = e.eval['precision']
    ap = lambda a: float(a[a > -1].mean()*100)
    out['classwise'][name] = {g.cats[c]['name']: dict(n=len(g.getAnnIds(catIds=[c])), AP50_95=ap(p[:, :, k, 0, -1]),
        AP50=ap(p[0, :, k, 0, -1]), AP75=ap(p[5, :, k, 0, -1])) for k, c in enumerate(e.params.catIds)}

def prep(name):
    e = EV[name][2]; I, K = e.params.imgIds, e.params.catIds; nI, nA = len(I), len(e.params.areaRng); res = []
    for k in range(len(K)):
        rows = [e.evalImgs[k*nA*nI+i] for i in range(nI)]
        s = np.concatenate([np.array(r['dtScores']) if r else np.zeros(0) for r in rows])
        m = np.concatenate([np.array(r['dtMatches']).reshape(10, -1) > 0 if r else np.zeros((10, 0), bool) for r in rows], 1)
        ii = np.concatenate([np.full(len(r['dtScores']) if r else 0, i) for i, r in enumerate(rows)]).astype(int)
        ng = np.array([int((~np.array(r['gtIgnore']).astype(bool)).sum()) if r else 0 for r in rows])
        o = np.argsort(-s, kind='mergesort'); res.append((m[:, o], ii[o], ng))
    return I, res

def ap3(pre, w):
    A = np.full((len(pre), 10), np.nan); rec = np.linspace(0, 1, 101)
    for k, (m, ii, ng) in enumerate(pre):
        n = (ng*w).sum()
        if n == 0: continue
        c = w[ii]; tp = np.cumsum(m*c, 1); fp = np.cumsum(~m*c, 1); rc = tp/n
        pr = np.maximum.accumulate((tp/np.maximum(tp+fp, 1e-12))[:, ::-1], 1)[:, ::-1]
        for t in range(10):
            j = np.searchsorted(rc[t], rec-1e-12); ok = j < rc.shape[1]
            A[k, t] = np.where(ok, pr[t][np.minimum(j, rc.shape[1]-1)], 0).mean() if rc.shape[1] else 0
    return np.array([np.nanmean(A), np.nanmean(A[:, 0]), np.nanmean(A[:, 5])])*100

def boot(base, others, group=None):
    rng = np.random.default_rng(0); I, pb = prep(base); P = {o: prep(o)[1] for o in others}; n = len(I); D = {o: [] for o in others}
    if group: u, inv = np.unique([group[i] for i in I], return_inverse=True)
    for _ in range(R):
        w = (np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] if group else np.bincount(rng.integers(0, n, n), minlength=n))
        b = ap3(pb, w)
        for o in others: D[o].append(ap3(P[o], w)-b)
    for o in others:
        lo, hi = np.percentile(D[o], [2.5, 97.5], axis=0)
        out['bootstrap'][f'{o} minus {base}'] = {k: dict(difference=out['detection'][o][k]-out['detection'][base][k], low=lo[j], high=hi[j])
                                                for j, k in enumerate(KEYS[:3])}
mg = json.loads((G/'split_manifest.json').read_text()); mn = json.loads((Z/'NEU_DET/split_manifest.json').read_text())
boot('NEU/baseline/test', [f'NEU/{v}/test' for v in ('gmp', 'dra', 'features', 'beta', 'full')]); boot('NEU/beta/test', ['NEU/full/test'])
boot('GC10/baseline/test', ['GC10/full/test', 'GC10/full/test/eta0'], {r['id']: r['group'] for r in mg['splits']['test']})

nll = lambda q, a, b: float(np.mean(betaln(a, b)-(a-1)*np.log(q)-(b-1)*np.log1p(-q)))
for name, v, t in (('NEU/full', N/neu['full'], N/neu['full']), ('NEU/beta', N/neu['beta'], N/neu['beta']), ('GC10/full', gf, gt/'full')):
    qv, mv, av, bv = np.load(v/'val_quality.npy').astype(float).T; q, mu, a, b = np.load(t/'test_quality.npy').astype(float).T
    qc, qvc = np.clip(q, EPS, 1-EPS), np.clip(qv, EPS, 1-EPS); sd = np.sqrt(mu*(1-mu)/(a+b+1)); bias = (mv-qv).mean()
    x = B.fit(qvc, floc=0, fscale=1); r = dict(n=len(q), mean_iou=q.mean(), mean_mu=mu.mean(), bias=(mu-q).mean(), MAE=abs(mu-q).mean(),
        RMSE=((mu-q)**2).mean()**.5, spearman=spearmanr(mu, q)[0], spearman_sd_error=spearmanr(sd, abs(mu-q))[0], NLL=nll(qc, a, b),
        const_MAE=abs(q-qv.mean()).mean(), const_RMSE=((q-qv.mean())**2).mean()**.5, const_NLL=nll(qc, x[0], x[1]),
        RMSE_bias_corrected=((mu-bias-q)**2).mean()**.5, mu_percentiles_5_95=np.percentile(mu, [5, 95]).tolist())
    for c in (.5, .8, .9, .95):
        lo, hi = B.ppf((1-c)/2, a, b), B.ppf((1+c)/2, a, b); r[f'coverage_{c}'] = ((q >= lo) & (q <= hi)).mean(); r[f'width_{c}'] = (hi-lo).mean()
        if c == .9: r['below_90'], r['above_90'] = (q < lo).mean(), (q > hi).mean()
    lo, hi = B.ppf(.05, *x[:2]), B.ppf(.95, *x[:2]); r['const_coverage_0.9'], r['const_width_0.9'] = ((q >= lo) & (q <= hi)).mean(), hi-lo
    s = np.maximum(B.ppf(.05, av, bv)-qv, qv-B.ppf(.95, av, bv)); m = np.quantile(s, np.ceil((len(s)+1)*.9)/len(s))
    lo, hi = np.clip(B.ppf(.05, a, b)-m, 0, 1), np.clip(B.ppf(.95, a, b)+m, 0, 1)
    r |= dict(conformal_margin=m, conformal_coverage=((q >= lo) & (q <= hi)).mean(), conformal_width=(hi-lo).mean())
    out['quality'][name] = {k: (float(z) if np.isscalar(z) else z) for k, z in r.items()}
for nm, m, p in (('NEU', mn, Z/'NEU_DET'), ('GC10', mg, G)):
    s = m['splits']; h = {k: {r['sha'] for r in v} for k, v in s.items()}
    out['splits'][nm] = dict(manifest_sha256=hashlib.sha256((p/'split_manifest.json').read_text().encode()).hexdigest(),
        images={k: len(v) for k, v in s.items()}, objects={k: sum(len(r['boxes']) for r in v) for k, v in s.items()},
        shared_images=len(h['train'] & h['test'])+len(h['train'] & h['val'])+len(h['val'] & h['test']))
Path(sys.argv[2] if len(sys.argv) > 2 else 'audited_metrics.json').write_text(json.dumps(out, indent=1, default=float))
print('largest difference from stored metrics:', max(out['difference_from_stored'].values()))
print(json.dumps(out['bootstrap'], indent=1, default=lambda v: round(float(v), 3))[:900])
