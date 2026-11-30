"""Brand-supervised metric learning on train brands; select on val (unseen brands); final eval on test.
Usage: python train.py <run_name> <model_key> [--blocks N] [--epochs E] [--res H W] [--bs B] [--lr LR]
  --blocks 0 => frozen backbone, train projection head only.
Supervision: brand identity (ArcFace + SupCon over PK batches); logo invariance by sampling with_logo/no_logo
versions of the same item at random. No price is used anywhere."""
import sys, os, json, time, math, random, argparse, collections
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
import torchvision.transforms as T
sys.path.insert(0, os.path.dirname(__file__)); from common import *
import evaluate as EV

ap = argparse.ArgumentParser()
ap.add_argument('run'); ap.add_argument('model')
ap.add_argument('--blocks', type=int, default=4); ap.add_argument('--epochs', type=int, default=8)
ap.add_argument('--res', type=int, nargs=2, default=None); ap.add_argument('--bs', type=int, default=64)
ap.add_argument('--P', type=int, default=16); ap.add_argument('--lr', type=float, default=2e-5)
ap.add_argument('--head_lr', type=float, default=1e-3); ap.add_argument('--dim', type=int, default=512)
ap.add_argument('--margin', type=float, default=0.25); ap.add_argument('--scale', type=float, default=30.)
ap.add_argument('--supcon', type=float, default=1.0); ap.add_argument('--max_steps', type=int, default=0); ap.add_argument('--eval_only', action='store_true'); ap.add_argument('--hard_type', type=float, default=0.0); ap.add_argument('--tta', action='store_true'); ap.add_argument('--brand_frac', type=float, default=1.0); ap.add_argument('--skip_final', action='store_true'); ap.add_argument('--tag', default=''); ap.add_argument('--init', default=''); ap.add_argument('--workers', type=int, default=20)
args = ap.parse_args()
torch.manual_seed(0); random.seed(0); np.random.seed(0)
OUT = f'{ROOT}/runs/{args.run}'; os.makedirs(OUT, exist_ok=True)
log = open(f'{OUT}/log.txt', 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
P('ARGS', vars(args))

# ---------------- model ----------------
backbone, eval_tf, fwd, info = build(args.model, tuple(args.res) if args.res else None)
kind, size = info['kind'], info['size']
norm = [t for t in (eval_tf.transforms if kind == 'timm' else eval_tf.transforms[1].transforms) if isinstance(t, T.Normalize)][0]
if kind == 'timm':
    blocks = backbone.blocks; extra = [backbone.norm]
    train_tf = T.Compose([T.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.68, 0.82), interpolation=T.InterpolationMode.BICUBIC),
                          T.RandomHorizontalFlip(), T.ColorJitter(0.1, 0.1, 0.05, 0.0), T.ToTensor(), norm])
else:
    v = backbone.visual
    if hasattr(v, 'trunk'): blocks = v.trunk.blocks; extra = [v.trunk.norm] + ([v.trunk.attn_pool] if getattr(v.trunk, 'attn_pool', None) is not None else []) + ([v.head] if hasattr(v, 'head') else [])
    else: blocks = v.transformer.resblocks; extra = [v.ln_post] + ([v.proj] if isinstance(v.proj, nn.Parameter) else [])
    train_tf = T.Compose([PadSquare(), T.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.9, 1.1), interpolation=T.InterpolationMode.BICUBIC),
                          T.RandomHorizontalFlip(), T.ColorJitter(0.1, 0.1, 0.05, 0.0), T.ToTensor(), norm])
for p in backbone.parameters(): p.requires_grad = False
if args.blocks > 0:
    for b in list(blocks)[-args.blocks:]:
        for p in b.parameters(): p.requires_grad = True
    for e in extra:
        for p in (e.parameters() if isinstance(e, nn.Module) else [e]): p.requires_grad = True
    try: backbone.set_grad_checkpointing(True)
    except Exception as e: P('no grad ckpt', e)

with torch.no_grad():
    d_in = fwd(backbone.eval(), torch.zeros(1, 3, *size)).shape[-1]
head = nn.Sequential(nn.Linear(d_in, 1024), nn.GELU(), nn.Linear(1024, args.dim))

# ---------------- data ----------------
rows = load_rows('train')
if args.brand_frac < 1:
    _bs = sorted({r['brand_norm'] for r in rows}); random.Random(123).shuffle(_bs)
    _keep = set(_bs[:int(len(_bs) * args.brand_frac)]); rows = [r for r in rows if r['brand_norm'] in _keep]
brands = sorted({r['brand_norm'] for r in rows}); bid = {b: i for i, b in enumerate(brands)}
items_ = [([cache_path(r[v]) for v in ('with_logo', 'no_logo') if r[v]], bid[r['brand_norm']]) for r in rows]
by_brand = collections.defaultdict(list)
for i, (_, y) in enumerate(items_): by_brand[y].append(i)
by_bt = collections.defaultdict(list)
for i, r in enumerate(rows): by_bt[(bid[r['brand_norm']], r['type'])].append(i)
TYPES = sorted({r['type'] for r in rows})
BT = {t: [b for (b, tt) in by_bt if tt == t] for t in TYPES}
K = args.bs // args.P
steps_per_epoch = args.max_steps or len(items_) // args.bs
class TrainDS(torch.utils.data.Dataset):
    def __init__(self, n): self.n = n
    def __len__(self): return self.n
    def __getitem__(self, j):
        rng = random.Random(j * 7919 + EPOCH[0] * 104729)
        batch_id = j // args.P
        brng = random.Random(batch_id * 31 + EPOCH[0] * 1000003)
        if brng.random() < args.hard_type:
            # type-homogeneous batch: every brand in this batch contributes items of the same garment type
            t = brng.choices(TYPES, weights=[len(BT[t]) for t in TYPES])[0]
            cands = BT[t]; w = [math.sqrt(len(by_bt[(b, t)])) for b in cands]
            yb = rng.choices(cands, weights=w)[0]; idxs = by_bt[(yb, t)]
        else:
            # PK sampling: brand chosen with prob ~ sqrt(size) (balances head vs tail brands); K items per brand
            yb = rng.choices(BR, weights=BW)[0]; idxs = by_brand[yb]
        pick = rng.sample(idxs, K) if len(idxs) >= K else [rng.choice(idxs) for _ in range(K)]
        xs = [train_tf(Image.open(rng.choice(items_[i][0])).convert('RGB')) for i in pick]
        return torch.stack(xs), torch.full((K,), yb)
BR = list(by_brand); BW = [math.sqrt(len(by_brand[b])) for b in BR]; EPOCH = [0]

# ---------------- losses ----------------
class ArcFace(nn.Module):
    def __init__(s, d, n, m, sc):
        super().__init__(); s.W = nn.Parameter(torch.randn(n, d) * 0.01); s.m, s.s = m, sc
    def forward(s, z, y):
        cos = z @ Fn.normalize(s.W, dim=1).T
        th = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
        logits = torch.where(Fn.one_hot(y, cos.shape[1]).bool(), torch.cos(th + s.m), cos) * s.s
        return Fn.cross_entropy(logits, y)
def supcon(z, y, t=0.07):
    S = z @ z.T / t; n = len(y); eye = torch.eye(n, device=z.device, dtype=torch.bool)
    S = S.masked_fill(eye, -1e4); pos = (y[:, None] == y[None]) & ~eye
    logp = S - torch.logsumexp(S, 1, keepdim=True)
    return -(logp * pos).sum(1).div(pos.sum(1).clamp(min=1)).mean()
arc = ArcFace(args.dim, len(brands), args.margin, args.scale)

if args.init:
    ck0 = torch.load(args.init, map_location='cpu'); head.load_state_dict(ck0['head'])
    if ck0['bb'] is not None: backbone.load_state_dict(ck0['bb'])
    P('init from', args.init)
backbone, head, arc = backbone.cuda(), head.cuda(), arc.cuda()
bb_params = [p for p in backbone.parameters() if p.requires_grad]
opt = torch.optim.AdamW([{'params': bb_params, 'lr': args.lr}, {'params': list(head.parameters()) + list(arc.parameters()), 'lr': args.head_lr}], weight_decay=0.05)
total = steps_per_epoch * args.epochs; warm = steps_per_epoch // 2
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
scaler = torch.amp.GradScaler()
P(f'train items {len(items_)} brands {len(brands)} | trainable backbone params {sum(p.numel() for p in bb_params)/1e6:.1f}M | steps/epoch {steps_per_epoch}')

class DSTTA(torch.utils.data.Dataset):
    # full garment + top 60% + bottom 60% crops (detail at ~1.6x effective resolution)
    def __init__(s, paths): s.p = paths
    def __len__(s): return len(s.p)
    def __getitem__(s, i):
        im = Image.open(s.p[i]).convert('RGB'); w, h = im.size
        return torch.stack([eval_tf(im), eval_tf(im.crop((0, 0, w, int(h * .6)))), eval_tf(im.crop((0, int(h * .4), w, h)))])
def embed_split(split, fdir):
    backbone.eval(); head.eval(); os.makedirs(fdir, exist_ok=True)
    for variant in ('no_logo', 'with_logo'):
        it = items(split, variant)
        dl = torch.utils.data.DataLoader(DSTTA([r['path'] for r in it]) if args.tta else DS([r['path'] for r in it], eval_tf),
                                         batch_size=32 if args.tta else 128, num_workers=args.workers)
        fs = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for x in dl:
                if args.tta:
                    B = x.shape[0]; z = Fn.normalize(head(fwd(backbone, x.flatten(0, 1).cuda()).float()), dim=-1).view(B, 3, -1)
                    fs.append(Fn.normalize(z[:, 0] * 2 + z[:, 1] + z[:, 2], dim=-1).float().cpu())
                else: fs.append(Fn.normalize(head(fwd(backbone, x.cuda()).float()), dim=-1).float().cpu())
        np.save(f'{fdir}/{split}_{variant}.npy', torch.cat(fs).numpy().astype(np.float16))
        json.dump({'skus': [r['source'] + '_' + r['sku'] for r in it]}, open(f'{fdir}/{split}_{variant}.json', 'w'))

best, t0 = -1, time.time()
for ep in range(0 if args.eval_only else args.epochs):
    EPOCH[0] = ep; backbone.train() if args.blocks > 0 else backbone.eval(); head.train()
    dl = torch.utils.data.DataLoader(TrainDS(steps_per_epoch * args.P), batch_size=args.P, num_workers=args.workers, shuffle=False, persistent_workers=False, prefetch_factor=4)
    la = ls = n = 0; te = time.time()
    for x, y in dl:
        x = x.flatten(0, 1).cuda(non_blocking=True); y = y.flatten().cuda()
        with torch.autocast('cuda', dtype=torch.float16):
            if args.blocks > 0: f = fwd(backbone, x)
            else:
                with torch.no_grad(): f = fwd(backbone, x)
            z = Fn.normalize(head(f.float()), dim=-1)
        l_arc = arc(z.float(), y); l_sc = supcon(z.float(), y); loss = l_arc + args.supcon * l_sc
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(bb_params + list(head.parameters()), 1.0); scaler.step(opt); scaler.update(); sched.step()
        la += l_arc.item(); ls += l_sc.item(); n += 1
        if n % 100 == 0: P(f'ep {ep} step {n}/{steps_per_epoch} arc {la/n:.3f} supcon {ls/n:.3f} {n*args.bs/(time.time()-te):.0f} img/s')
    embed_split('val', f'{OUT}/feats_val'); r = EV.evaluate(f'{OUT}/feats_val', 'val')
    score = r['no_logo']['5shot_top1_macro']
    P(f'EPOCH {ep} done {(time.time()-te)/60:.1f} min | val no_logo {json.dumps(r["no_logo"])} | val with_logo 5shot_macro {r["with_logo"]["5shot_top1_macro"]}')
    if score > best:
        best = score; torch.save({'head': head.state_dict(), 'bb': {k: v for k, v in backbone.state_dict().items()} if args.blocks > 0 else None, 'args': vars(args), 'ep': ep}, f'{OUT}/best.pt')
        P(f'  new best {best}')
# final: reload best, eval on test
if args.skip_final: P('SKIP_FINAL best', best); sys.exit(0)
ck = torch.load(f'{OUT}/best.pt', map_location='cuda'); head.load_state_dict(ck['head'])
if ck['bb'] is not None: backbone.load_state_dict(ck['bb'])
FD = f'{OUT}/feats' + args.tag; os.makedirs(FD, exist_ok=True)
embed_split('val', FD); embed_split('test', FD)
res = {s: EV.evaluate(FD, s) for s in ('val', 'test')}
res['best_epoch'] = ck['ep']; res['train_minutes'] = round((time.time() - t0) / 60, 1); res['gpu_mem_GB'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
json.dump(res, open(f'{OUT}/final{args.tag}.json', 'w'), indent=1)
P('FINAL', json.dumps(res))
