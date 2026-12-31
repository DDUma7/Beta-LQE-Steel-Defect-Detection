"""Independent architecture check. Extracts the module classes from the executed notebook,
rebuilds every variant on CPU, counts parameters, checks tensor shapes, compares each
module with a from-the-equations reference implementation, and counts operations."""
import json, math, re, sys, os, warnings
warnings.filterwarnings("ignore")
from types import SimpleNamespace
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss
nb = json.load(open(sys.argv[1]))
src = [''.join(c['source']) for c in nb['cells']]
NC = 6; NAMES = list(range(6)); PIN = None; LAMBDA_BETA = .5; IMGSZ = 640
for marker in ("class GMP(nn.Module)", "class QualityHead(nn.Module)", "SPECS={"):
    matches = [s for s in src if marker in s]
    assert len(matches) == 1, f"Expected one source cell for {marker}"
    exec(matches[0])
torch.manual_seed(0)
out = {}
# ---- equations 1-5 (GMP) loop reference, no padding case and padded case
def gmp_ref(m, x):
    Z = m.reduce(x); q, k, v = m.qkv(Z).chunk(3, 1); b, d, H, W = q.shape; s, h = 8, 4; dh = d // h
    A = torch.zeros_like(q)
    for bi in range(b):
        for y in range(0, H, s):
            for xx in range(0, W, s):
                sl = (bi, slice(None), slice(y, min(y+s, H)), slice(xx, min(xx+s, W)))
                Q, K, V = [t[sl] for t in (q, k, v)]; hh, ww = Q.shape[1:]
                f = lambda t: t.reshape(h, dh, hh*ww).transpose(1, 2)
                a = torch.softmax(f(Q) @ f(K).transpose(1, 2) / math.sqrt(dh), -1) @ f(V)
                A[sl] = a.transpose(1, 2).reshape(d, hh, ww)
    FQK = m.qk(torch.cat([q, k], 1)); FL = m.qkv_local(torch.cat([FQK, v], 1))
    F_ = m.proj(A + FL); return x + m.gamma * (F_ + m.ffn(F_))
def dra_ref(m, x):
    Z = m.reduce(x); q, k, v = m.qkv(Z).chunk(3, 1); b, d, H, W = q.shape; r = 8
    p = lambda t: t.reshape(b, d, H//r, r, W//r, r).mean((3, 5)).flatten(2).transpose(1, 2)
    Q, K, V = p(q), p(k), p(v); S = Q @ K.transpose(1, 2) / math.sqrt(64); R = torch.zeros_like(q)
    for bi in range(b):
        for mm in range(S.shape[1]):
            idx = torch.argsort(S[bi, mm], descending=True)[:5]
            w = torch.exp(S[bi, mm, idx]); w = w / w.sum(); rv = (w[:, None] * V[bi, idx]).sum(0)
            y, xx = divmod(mm, W//r); R[bi, :, y*r:y*r+r, xx*r:xx*r+r] = rv[:, None, None]
    return x + m.gamma * m.out(m.fuse(torch.cat([R, m.local(v)], 1)))
with torch.no_grad():
    g = GMP().double(); d = DRA().double()
    for H, W in ((16, 24), (17, 19)):
        x = torch.randn(2, 256, H, W).double(); out[f'GMP eq1-5 max|diff| {H}x{W}'] = float((g(x)-gmp_ref(g, x)).abs().max())
    x = torch.randn(2, 128, 48, 56).double(); out['DRA eq6-9 max|diff|'] = float((d(x)-dra_ref(d, x)).abs().max())
    a, b, q = torch.rand(500)*9+.1, torch.rand(500)*9+.1, torch.rand(500)
    ref = -torch.distributions.Beta(a.double(), b.double()).log_prob(q.double().clamp(1e-4, 1-1e-4))
    out['Beta NLL max|diff| vs torch.distributions'] = float((beta_nll(a, b, q).double()-ref).abs().max())
    out['initial alpha,beta'] = beta_params(torch.full((2,), math.log(math.expm1(2-1e-4)))).tolist()
    out['NLL(8,2,.75)'] = float(beta_nll(torch.tensor(8.), torch.tensor(2.), torch.tensor(.75)))
print(json.dumps(out, indent=1))
from thop import profile
import copy
def attn_macs(): return dict(gmp=2*6400*64*64/1e9, dra=(100*100*64+100*5*64)/1e9)
for nc in (6, 10):
    NC = nc
    for v in ("baseline", "gmp", "dra", "features", "beta", "full"):
        m = MaterialsDetector(v, pretrained=False).eval(); x = torch.zeros(1, 3, 640, 640)
        with torch.no_grad():
            (dec, _), raw = m(x); macs = 0.
            hooks = []; tot = [0]
            def h(mod, i, o):
                tot[0] += o.numel() * (mod.weight.numel() // mod.weight.shape[0])
            for mod in m.modules():
                if isinstance(mod, nn.Conv2d): hooks.append(mod.register_forward_hook(h))
            m(x); [k.remove() for k in hooks]
        e = attn_macs(); extra = (e['gmp'] if m.gmp is not None else 0) + (e['dra'] if m.dra is not None else 0)
        print(nc, v, 'params', sum(p.numel() for p in m.parameters()), 'conv GMACs %.4f' % (tot[0]/1e9), 'attn GMACs %.4f' % extra, 'GFLOPs(2xMAC) %.2f' % (2*(tot[0]/1e9+extra)), tuple(dec.shape), None if raw is None else tuple(raw.shape))
# where detection head / loss defaults come from
import inspect
s = inspect.getsource(v8DetectionLoss); print(re.findall(r'TaskAlignedAssigner\(.*\)', s)); print(m.core.stride.tolist(), [type(m.core.model[i]).__name__ for i in range(24)], m.core.model[15].f, m.core.model[-1].f)
