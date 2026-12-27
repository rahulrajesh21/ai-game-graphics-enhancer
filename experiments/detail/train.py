# One model for light, reflections, shadows and detail: sees the frame, answers with the photograph. Learns from close-up repaints (pictures/*_in.png -> *_t.png).
# python3 experiments/detail/train.py SECONDS [view held back ...]
import sys, os, glob, time, random, torch, torch.nn as nn, torch.nn.functional as F
from torchvision.io import read_image, write_jpeg
S = os.path.dirname(os.path.abspath(__file__)) + '/'; D = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'; os.makedirs(S + 'out', exist_ok=True); torch.manual_seed(3); random.seed(3)
SEC = float(sys.argv[1]); HELD = sys.argv[2:] or ['v8', 'v10']
lum = lambda x: (x * x.new_tensor([.3, .59, .11])[None, :, None, None]).sum(1, True)

def blur(x, s):
    r = int(s * 2.5); k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * s * s)); k = k / k.sum(); c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), 'reflect'), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), 'reflect'), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)

def lesson(x, t):
    # light, reflections and shadows: always the photograph's. Shapes: the photograph's wherever it kept things in their place
    a, b = lum(blur(x, 3)), lum(blur(t, 3)); ma, mb = blur(a, 12), blur(b, 12); va, vb = blur(a * a, 12) - ma * ma, blur(b * b, 12) - mb * mb
    c = ((blur(a * b, 12) - ma * mb) + 1e-4) / ((va.clamp(0) + 1e-4) * (vb.clamp(0) + 1e-4)).sqrt(); trust = ((c - .5) / .3).clamp(0, 1)
    # lettering and lit screens stay the game's own: a repaint garbles them
    mx, mn = x.amax(1, True), x.amin(1, True); sign = blur((((mx - .55) / .25).clamp(0, 1) * ((mx - mn) / (mx + .02) / .45).clamp(0, 1)), 5).clamp(0, 1)
    w = trust * (1 - sign); soft = x + (blur(t, 14) - blur(x, 14)) * (1 - sign)
    return (soft + (t - soft) * w).clamp(0, 1), w

class Detail(nn.Module):
    def __init__(s, a=16, b=32, c=48, d=64, e=96):
        super().__init__(); C = lambda i, o, st=1: nn.Conv2d(i, o, 3, st, 1, padding_mode='replicate'); P = lambda i, o: nn.Conv2d(i, o, 1)
        s.a0 = C(12, a); s.d1 = C(a, b, 2); s.b1 = C(b, b); s.b2 = C(b, b); s.d2 = C(b, c, 2); s.c1 = C(c, c); s.c2 = C(c, c); s.d3 = C(c, d, 2); s.e1 = C(d, d); s.e2 = C(d, d); s.d4 = C(d, e, 2); s.f1 = C(e, e); s.f2 = C(e, e)
        s.u4 = P(e, d); s.e3 = C(d, d); s.u3 = P(d, c); s.c3 = C(c, c); s.u1 = P(c, b); s.b3 = C(b, b); s.u2 = P(b, a); s.a1 = C(a, a); s.out = C(a, 12)
        nn.init.zeros_(s.out.bias); s.out.weight.data *= .05
    def forward(s, x):
        r = F.relu; up = lambda t: F.interpolate(t, scale_factor=2, mode='nearest'); a = r(s.a0(F.pixel_unshuffle(x, 2) * 2 - 1))
        b = r(s.d1(a)); b = r(b + s.b2(r(s.b1(b)))); c = r(s.d2(b)); c = r(c + s.c2(r(s.c1(c)))); d = r(s.d3(c)); d = r(d + s.e2(r(s.e1(d)))); e = r(s.d4(d)); e = r(e + s.f2(r(s.f1(e))))
        d = r(s.e3(r(d + up(s.u4(e))))); c = r(s.c3(r(c + up(s.u3(d))))); b = r(s.b3(r(b + up(s.u1(c))))); a = r(s.a1(r(a + up(s.u2(b))))); return F.pixel_shuffle(s.out(a), 2)

class Judge(nn.Module):
    def __init__(s, n=48):
        super().__init__(); N = nn.utils.spectral_norm; L = lambda i, o, st: N(nn.Conv2d(i, o, 4, st, 1))
        s.l = nn.ModuleList([L(6, n, 2), L(n, n * 2, 2), L(n * 2, n * 4, 2), L(n * 4, n * 4, 1), L(n * 4, 1, 1)])
    def forward(s, x, y):
        h = torch.cat([x, (y - x) * 3], 1); f = []
        for i, l in enumerate(s.l):
            h = l(h)
            if i < 4: h = F.leaky_relu(h, .2); f.append(h)
        return h, f

load = lambda p: read_image(p)[:3].float().div(255)[None]
X, Y, W, N, HX = [], [], [], [], []
for f in sorted(glob.glob(S + 'pictures/*_t.png')):
    n = f.split('/')[-1][:-6]; x = load(f.replace('_t.png', '_in.png')).to(D); y, w = lesson(x, load(f).to(D))
    if n.split('_')[0] in HELD: HX.append((n, x, y, load(f).to(D)))
    else: X.append(x); Y.append(y); W.append(w); N.append(n)
X, Y, W = torch.cat(X), torch.cat(Y), torch.cat(W); print(len(N), 'lessons,', len(HX), 'held back, trusted', round(W.mean().item(), 2), flush=True)
net, jud = Detail().to(D), Judge().to(D); print('numbers in the model', sum(p.numel() for p in net.parameters()))
og, od = torch.optim.Adam(net.parameters(), 1e-3, (.5, .99)), torch.optim.Adam(jud.parameters(), 4e-4, (.0, .99))
avg = {k: v.clone() for k, v in net.state_dict().items()}
def batch(n=6, s=320):
    x, y, w = [], [], []
    for _ in range(n):
        for _ in range(6):
            i = random.randrange(len(X)); a, b = random.randrange(0, 720 - s), random.randrange(0, 960 - s)
            if W[i, :, a:a + s:8, b:b + s:8].mean() > .35 and X[i, :, a:a + s:8, b:b + s:8].mean() > .04: break
        q = [t[i, :, a:a + s, b:b + s] for t in (X, Y, W)]
        if random.random() < .5: q = [t.flip(-1) for t in q]
        g = random.uniform(.8, 1.2); x.append(q[0] * g); y.append(q[1] * g); w.append(q[2])
    return torch.stack(x).clamp(0, 1), torch.stack(y).clamp(0, 1), torch.stack(w)
T0 = time.time(); k = 0
while time.time() - T0 < SEC:
    p = (time.time() - T0) / SEC; x0, y, w = batch(); a, b = random.randrange(0, 33), random.randrange(0, 33); y, w = [t[:, :, a:a + 256, b:b + 256] for t in (y, w)]; x = x0[:, :, a:a + 256, b:b + 256]; r = net(x); z = x + r
    for o, l in ((og, 1e-3), (od, 4e-4)): o.param_groups[0]['lr'] = l * min(1, k / 100 + .1) * (1 if p < .6 else (1 - p) / .4 + .02)
    gan = p > .12
    if gan:
        dr, _ = jud(x, x + (y - x)); df, _ = jud(x, z.detach()); ld = F.relu(1 - dr).mean() + F.relu(1 + df).mean(); od.zero_grad(); ld.backward(); od.step()
    lg = ((z - y).abs() * (.25 + w)).mean() * 8 + ((lum(z) - blur(lum(z), 2)) - (lum(y) - blur(lum(y), 2))).abs().mean() * 6
    # the same place, moved by a few pixels, must get the same detail: otherwise it crawls when the car moves
    da, db = random.randrange(1, 9), random.randrange(1, 9); r2 = net(x0[:, :, a + da:a + da + 256, b + db:b + db + 256]); lg = lg + (r2[:, :, 32:216, 32:216] - r[:, :, 32 + da:216 + da, 32 + db:216 + db]).abs().mean() * 10
    lg = lg + (blur(z, 8) - blur(y, 8)).abs().mean() * 12
    if gan:
        df, ff = jud(x, z); _, fr = jud(x, y); lg = lg - df.mean() * .35 + sum((i - j.detach()).abs().mean() for i, j in zip(ff, fr)) * 1.5
    og.zero_grad(); lg.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); og.step(); k += 1
    for n, v in net.state_dict().items(): avg[n].lerp_(v, .01 if k > 200 else .2)
    if k % 800 == 0: print(k, round(time.time() - T0), 's loss', round(lg.item(), 3), 'judge', round(ld.item(), 2) if gan else '-', flush=True)
net.load_state_dict(avg); torch.save(avg, S + 'out/detail.pt'); print('steps', k); net.eval()
with torch.no_grad():
    for n, x, y, t in HX:
        x, y, t = [F.interpolate(v, (704, 960), mode='bilinear') if v.shape[2] % 64 else v for v in (x[:, :, :704], y[:, :, :704], t[:, :, :704])]; r = net(x); z = (x + r).clamp(0, 1); hf = lambda v: (lum(v) - blur(lum(v), 2)).std().item() * 255
        r1 = net(x.roll((1, 1), (2, 3))).roll((-1, -1), (2, 3)); m = (slice(None), slice(None), slice(64, -64), slice(64, -64))
        print(n, 'fine detail: game', round(hf(x), 1), 'ours', round(hf(z), 1), 'photo', round(hf(y), 1), '| far from the photo: game', round((blur(x, 4) - blur(y, 4)).abs().mean().item() * 255, 2), 'ours', round((blur(z, 4) - blur(y, 4)).abs().mean().item() * 255, 2), '| changed', round(r.abs().mean().item() * 255, 2), 'moves by', round((r1 - r)[m].abs().mean().item() * 255, 2))
        write_jpeg((torch.cat([x, z, t], 3)[0].clamp(0, 1) * 255).byte().cpu(), S + f'out/{n}.jpg', 93)
