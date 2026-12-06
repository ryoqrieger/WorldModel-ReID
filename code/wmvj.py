"""V-JEPA 2 backbone, pose tokens, camera normalization layer, world-model head, training (WorldModel_ReID project)."""
import math, time, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import wmreid as W, wmpose as WP

DEV = W.DEV
VJ_S = 256                      # frame height fed to V-JEPA (tests use a smaller number)
VJ_NAME = 'facebook/vjepa2-vitl-fpc64-256'
IM_MEAN = (0.485, 0.456, 0.406); IM_STD = (0.229, 0.224, 0.225)
FLIP_PERM = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]


def load_vjepa(name=VJ_NAME, half=False):
    from transformers import AutoModel, VJEPA2Config, VJEPA2Model
    if name == 'tiny':
        return VJEPA2Model(VJEPA2Config(crop_size=VJ_S, frames_per_clip=4, hidden_size=64, num_attention_heads=4, num_hidden_layers=4,
                                        mlp_ratio=2.0, pred_hidden_size=32, pred_num_hidden_layers=1, pred_num_attention_heads=2))
    try: m = AutoModel.from_pretrained(name, dtype=torch.float16 if half else torch.float32)
    except TypeError: m = AutoModel.from_pretrained(name, torch_dtype=torch.float16 if half else torch.float32)
    return m


def prep(x_u8, mode):
    """x_u8: uint8 tensor (B,T,h,w,3) on the device. 'rect': enlarge to S x S/2. 'box': same, then pad to S x S (padding = 0 after normalizing)."""
    B, T = x_u8.shape[:2]
    x = x_u8.flatten(0, 1).permute(0, 3, 1, 2).float() / 255
    return prep_float(x.view(B, T, 3, *x.shape[-2:]), mode)


def prep_float(x, mode):
    B, T = x.shape[:2]
    y = F.interpolate(x.flatten(0, 1), size=(VJ_S, VJ_S // 2), mode='bilinear', align_corners=False)
    mean = torch.tensor(IM_MEAN, device=y.device).view(1, 3, 1, 1); std = torch.tensor(IM_STD, device=y.device).view(1, 3, 1, 1)
    y = (y - mean) / std
    if mode == 'box':
        pad = VJ_S // 4
        y = F.pad(y, (pad, pad, 0, 0))
    return y.view(B, T, 3, *y.shape[-2:])


def grid_of(mode):
    return (VJ_S // 16, VJ_S // 16 if mode == 'box' else VJ_S // 32)


@torch.no_grad()
def frozen_features(vj, d, sel, mode, bs=16):
    """sel: (n_clips,4) global frame indices. Returns pooled features: (n_clips, D) mean over the person area."""
    vj.eval(); outs = []
    gh, gw = grid_of(mode)
    for s in range(0, len(sel), bs):
        fr = torch.from_numpy(np.stack([d['frames'][sel[i]] for i in range(s, min(s + bs, len(sel)))])).to(DEV)
        x = prep(fr, mode).to(next(vj.parameters()).dtype)
        tok = vj.get_vision_features(x).float()
        tok = tok.view(len(tok), 2, gh, gw, -1)
        if mode == 'box': tok = tok[:, :, :, gw // 4: 3 * gw // 4]
        outs.append(tok.mean(dim=(1, 2, 3)).cpu().numpy())
    return np.concatenate(outs)


class CamNorm(nn.Module):
    """Camera normalization inside the model: every feature channel is standardized with the running mean and spread of ITS camera."""
    def __init__(self, dim, momentum=0.05):
        super().__init__()
        self.m = momentum
        self.register_buffer('mean', torch.zeros(2, dim)); self.register_buffer('var', torch.ones(2, dim)); self.register_buffer('init', torch.zeros(2))

    def forward(self, x, cam):             # x (B,N,D), cam (B,)
        if self.training:
            with torch.no_grad():
                for c in (0, 1):
                    sel = cam == c
                    if sel.sum() == 0: continue
                    xs = x[sel].float().flatten(0, 1)
                    mu, var = xs.mean(0), xs.var(0, unbiased=False)
                    if self.init[c] == 0: self.mean[c], self.var[c], self.init[c] = mu, var, 1
                    else: self.mean[c].lerp_(mu, self.m); self.var[c].lerp_(var, self.m)
        mu = self.mean[cam].unsqueeze(1).to(x.dtype); sd = (self.var[cam].unsqueeze(1) + 1e-5).sqrt().to(x.dtype)
        return (x - mu) / sd


class ModelD(nn.Module):
    def __init__(self, n_ids, cfg, vj_name=VJ_NAME):
        super().__init__()
        self.cfg = cfg
        self.use_vj = cfg.get('vjepa', True)
        dm = cfg.get('dm', 384)
        self.gh, self.gw = grid_of(cfg['mode'])
        self.ph, self.pw = (4, 4) if cfg['mode'] == 'box' else (4, 2)
        self.camnorm = None
        if self.use_vj:
            self.vj = load_vjepa(vj_name)
            self.enc = self.vj.encoder
            dim = self.vj.config.hidden_size
            L = len(self.enc.layer); self.n_train = min(cfg.get('n_train_blocks', 6), L)
            for p in self.vj.parameters(): p.requires_grad = False
            for l in self.enc.layer[L - self.n_train:]:
                for p in l.parameters(): p.requires_grad = True
            for p in self.enc.layernorm.parameters(): p.requires_grad = True
            self.camnorm = CamNorm(dim) if cfg.get('camnorm', True) else None
            self.proj = nn.Linear(dim, dm)
            self.pos = nn.Parameter(torch.zeros(1, 2 * self.ph * self.pw, dm)); nn.init.normal_(self.pos, std=0.02)
        self.use_pose = cfg.get('pose', True)
        if self.use_pose:
            self.pose_mlp = nn.Sequential(nn.Linear(36, dm), nn.GELU(), nn.Linear(dm, dm))
            self.pose_missing = nn.Parameter(torch.zeros(dm)); self.pose_time = nn.Parameter(torch.zeros(1, 4, dm))
            nn.init.normal_(self.pose_time, std=0.02)
        self.use_clip = cfg.get('clip', False)
        if self.use_clip:            # appearance branch: CLIP image model reads the same 4 frames (all its blocks are tuned)
            assert cfg['mode'] == 'rect', 'the CLIP branch needs the rect input'
            self.clip = W.clip_vit('tiny' if vj_name == 'tiny' else cfg.get('clip_name', 'openai/clip-vit-base-patch16'))
            for fn in ('activation_checkpointing_enable', 'gradient_checkpointing_enable'):
                if hasattr(self.clip, fn):
                    try: getattr(self.clip, fn)(); break
                    except Exception: pass
            cd = self.clip.config.hidden_size
            self.camnorm_clip = CamNorm(cd) if cfg.get('camnorm', True) else None
            self.use_aux = cfg.get('aux', False)      # direct identity head on the CLIP frame features (the fused path alone has to learn from scratch)
            if self.use_aux:
                self.neck_a = nn.BatchNorm1d(cd); self.neck_a.bias.requires_grad_(False)
                self.cls_a = nn.Linear(cd, n_ids, bias=False); nn.init.normal_(self.cls_a.weight, std=0.001)
            self.proj_clip = nn.Linear(cd, dm); self.clip_pos = nn.Parameter(torch.zeros(1, cfg.get('clip_frames', 4), dm)); nn.init.normal_(self.clip_pos, std=0.02)
            self.register_buffer('im_mean', torch.tensor(IM_MEAN).view(1, 3, 1, 1)); self.register_buffer('im_std', torch.tensor(IM_STD).view(1, 3, 1, 1))
            self.register_buffer('cl_mean', torch.tensor(W.CLIP_MEAN).view(1, 3, 1, 1)); self.register_buffer('cl_std', torch.tensor(W.CLIP_STD).view(1, 3, 1, 1))
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, dm))
        layer = nn.TransformerEncoderLayer(dm, 6 if dm % 6 == 0 else 4, dm * 2, dropout=0.1, batch_first=True, norm_first=True, activation='gelu')
        self.fuse = nn.TransformerEncoder(layer, cfg.get('fuse_layers', 2))
        self.out_ln = nn.LayerNorm(dm)
        self.neck = nn.BatchNorm1d(dm); self.neck.bias.requires_grad_(False)
        self.cls = nn.Linear(dm, n_ids, bias=False); nn.init.normal_(self.cls.weight, std=0.001)
        self.use_wm = cfg.get('wm', True) and self.use_vj      # the world model predicts V-JEPA states, so it needs the V-JEPA branch
        if self.use_wm:
            self.wm = nn.Sequential(nn.Linear(dm + (dm if self.use_pose else 0), dm * 2), nn.GELU(), nn.Linear(dm * 2, dm))

    def visual_tokens(self, x):
        enc = self.enc
        with torch.no_grad():
            h = enc.embeddings(x)
            for l in enc.layer[:len(enc.layer) - self.n_train]: h = l(h, None)[0]
        for l in enc.layer[len(enc.layer) - self.n_train:]:
            h = checkpoint(lambda t, l=l: l(t, None)[0], h, use_reentrant=False) if self.training else l(h, None)[0]
        return enc.layernorm(h)

    def forward(self, x, pose, pmask, cam, xc=None):
        """x (B,4,3,H,W) prepared (V-JEPA frames); xc (B,T,3,H,W) = frames for the CLIP branch (default: x); pose (B,4,36); pmask (B,4) 1 = pose available; cam (B,) 0/1."""
        B = x.shape[0]
        seq = [self.cls_tok.expand(B, -1, -1)]
        v = None
        if self.use_vj:
            tok = self.visual_tokens(x)
            tok = tok.view(B, 2, self.gh, self.gw, -1).permute(0, 1, 4, 2, 3).flatten(0, 1)           # (B*2,D,gh,gw)
            tok = F.adaptive_avg_pool2d(tok.float(), (self.ph, self.pw)).flatten(2).transpose(1, 2)       # (B*2,ph*pw,D)
            tok = tok.reshape(B, 2 * self.ph * self.pw, -1)
            if self.camnorm is not None: tok = self.camnorm(tok, cam)
            v = self.proj(tok) + self.pos
            seq = [self.cls_tok.expand(B, -1, -1).to(v.dtype), v]
        if self.use_clip:
            src = x if xc is None else xc
            T = src.shape[1]
            img = src.flatten(0, 1).float() * self.im_std + self.im_mean                   # back to 0..1 pixels (rect input)
            img = (img - self.cl_mean) / self.cl_std
            ct = self.clip(pixel_values=img, interpolate_pos_encoding=True).pooler_output.float().view(B, T, -1)
            if self.camnorm_clip is not None: ct = self.camnorm_clip(ct, cam)
            seq.append((self.proj_clip(ct) + self.clip_pos).to(seq[0].dtype))
        pt = None
        if self.use_pose:
            pt = self.pose_mlp(pose)
            pt = torch.where(pmask.unsqueeze(-1) > 0, pt, self.pose_missing.expand_as(pt)) + self.pose_time
            seq.append(pt)
        h = self.fuse(torch.cat(seq, 1))
        f = self.out_ln(h[:, 0])
        b = self.neck(f)
        out = {'feat': f, 'bn': b, 'logits': self.cls(b)}
        if self.use_clip and self.use_aux:
            ca = ct.mean(1); ba = self.neck_a(ca)
            out.update({'feat_a': ca, 'logits_a': self.cls_a(ba), 'bn': torch.cat([F.normalize(b.float(), dim=1), F.normalize(ba.float(), dim=1)], 1)})
        if self.use_wm:                       # world model: predict the state of the 2nd half of the clip from the 1st half (+ its poses)
            n = self.ph * self.pw
            z1, z2 = v[:, :n].mean(1), v[:, n:].mean(1)
            inp = z1 if pt is None else torch.cat([z1, pt[:, :2].mean(1)], 1)
            out['wm_loss'] = 1 - F.cosine_similarity(self.wm(inp), z2.detach(), dim=1).mean()
        return out


def fwd(net, x, pv, pm, cam):
    """x (B,T,...) with T = 4 (V-JEPA frames only) or 8 (the first 4 are the V-JEPA frames; all 8 go to the CLIP branch)."""
    return net(x[:, :4], pv, pm, cam, xc=x if x.shape[1] > 4 else None)


def pose_for(pose, c, g):
    gidx, P, V, ok = WP.clip_pose(pose, c)
    j = int(np.argmin(np.abs(gidx - g)))
    if abs(int(gidx[j]) - int(g)) <= 1 and ok[j]: return P[j], V[j], 1.0
    return np.zeros((12, 2), np.float32), np.zeros(12, np.float32), 0.0


def get_clip(d, pose, c, cfg, rng=None):
    """4 frames (uint8), pose vectors (4,36), mask (4,) for clip c. rng given = training sampling."""
    if cfg.get('frames', 'diverse') == 'diverse':
        sel, _ = WP.select_frames(d, pose, c, rng=rng)
    elif rng is None:
        sel = WP.even_frames(d, c)
    else:
        a, b = int(d['start'][c]), int(d['start'][c + 1]); e = np.linspace(a, b, 5)
        sel = np.array([min(b - 1, int(rng.uniform(e[t], e[t + 1]))) for t in range(4)])
    ps, ms = [], []
    for g in sel:
        P, V, m = pose_for(pose, c, g); ps.append(np.concatenate([P.reshape(-1), V])); ms.append(m)
    allsel = sel
    if cfg.get('clip_frames', 4) == 8:       # CLIP also sees 4 more frames (evenly spread; random inside each part when training)
        if rng is None: ex = WP.even_frames(d, c)
        else:
            a, b = int(d['start'][c]), int(d['start'][c + 1]); e = np.linspace(a, b, 5)
            ex = np.array([min(b - 1, int(rng.uniform(e[t], e[t + 1]))) for t in range(4)])
        allsel = np.concatenate([sel, ex])
    return d['frames'][allsel], np.stack(ps).astype(np.float32), np.array(ms, np.float32)


def flip_pose(pv):
    """pv (B,4,36) -> mirrored left/right (x -> -x, left and right joints swapped)."""
    P = pv[..., :24].reshape(*pv.shape[:-1], 12, 2).clone(); V = pv[..., 24:].clone()
    P[..., 0] = -P[..., 0]
    return torch.cat([P[..., FLIP_PERM, :].flatten(-2), V[..., FLIP_PERM]], -1)


def make_batch(d, pose, cids, cfg, rng, train):
    items = [get_clip(d, pose, c, cfg, rng if train else None) for c in cids]
    fr = torch.from_numpy(np.stack([i[0] for i in items])).to(DEV)                    # (B,4 or 8,128,64,3) uint8
    pv = torch.from_numpy(np.stack([i[1] for i in items])).to(DEV); pm = torch.from_numpy(np.stack([i[2] for i in items])).to(DEV)
    cam = torch.from_numpy(d['cam'][cids]).long().to(DEV)
    x = fr.permute(0, 1, 4, 2, 3).float() / 255
    if train:
        flips = torch.from_numpy(rng.rand(len(cids)) < 0.5).to(DEV)
        x = torch.where(flips.view(-1, 1, 1, 1, 1), x.flip(-1), x); pv = torch.where(flips.view(-1, 1, 1), flip_pose(pv), pv)
        x = W.augment(x, rng, flip=False)
    return prep_float(x, cfg['mode']), pv, pm, cam


@torch.no_grad()
def embed_d(net, d, pose, clip_ids, cfg, bs=16, tta=True):
    net.eval(); outs = []
    for s in range(0, len(clip_ids), bs):
        ids = clip_ids[s:s + bs]
        x, pv, pm, cam = make_batch(d, pose, ids, cfg, None, False)
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
            b = F.normalize(fwd(net, x, pv, pm, cam)['bn'].float(), dim=1)
            if tta:
                b2 = F.normalize(fwd(net, x.flip(-1), flip_pose(pv), pm, cam)['bn'].float(), dim=1); b = F.normalize(b + b2, dim=1)
        outs.append(b.cpu().numpy())
    return np.concatenate(outs)


def eval_people_d(net, d, pose, people, cfg):
    ids = np.where(np.isin(d['pid'], people))[0]
    f = embed_d(net, d, pose, ids, cfg)
    cam, pid = d['cam'][ids], d['pid'][ids]
    res = [W.evaluate(f[cam == qc], f[cam != qc], pid[cam == qc], pid[cam != qc]) for qc in (0, 1)]
    return {k: float(np.mean([r[k] for r in res])) for k in res[0]}


def train_d(d, pose, train_p, epochs, out_dir, cfg, P=8, K=4, lr_back=2e-5, lr_head=5e-4, seed=0, val_p=None, log=print, ckpt_every=5, tag='run', vj_name=VJ_NAME):
    W.seed_all(seed); rng = np.random.RandomState(seed)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    label = {p: i for i, p in enumerate(train_p)}
    clips_of = {p: np.where(d['pid'] == p)[0] for p in train_p}
    net = ModelD(len(train_p), cfg, vj_name).to(DEV)
    back = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith('vj.')]
    clipp = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith('clip.')]
    head = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith('vj.') and not n.startswith('clip.')]
    groups = [{'params': head, 'lr': lr_head}]
    if back: groups.insert(0, {'params': back, 'lr': lr_back})
    if clipp: groups.append({'params': clipp, 'lr': cfg.get('lr_clip', 1e-5)})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    iters = max(1, len(train_p) // P); total = epochs * iters; warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=DEV == 'cuda')
    ck = out_dir / (tag + '_ckpt.pt'); ep0 = 0; hist = []
    if ck.exists():
        s = torch.load(ck, map_location=DEV)
        net.load_state_dict(s['net']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched']); ep0 = s['ep']; hist = s['hist']
        rng = np.random.RandomState(seed + ep0); log('resumed from epoch %d' % ep0)
    for ep in range(ep0, epochs):
        net.train(); t0 = time.time(); tl, wl = [], []
        order = rng.permutation(train_p)
        for it in range(iters):
            ps = order[it * P:(it + 1) * P]
            if len(ps) < P: ps = rng.choice(train_p, P, replace=False)
            cids, yy = [], []
            for p in ps:
                for c in rng.choice(clips_of[p], K, replace=True): cids.append(c); yy.append(label[p])
            x, pv, pm, cam = make_batch(d, pose, np.array(cids), cfg, rng, True)
            y = torch.tensor(yy, device=DEV)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
                o = fwd(net, x, pv, pm, cam)
            loss = F.cross_entropy(o['logits'].float(), y, label_smoothing=0.1) + W.triplet_hard(o['feat'].float(), y)
            if 'logits_a' in o:
                loss = loss + F.cross_entropy(o['logits_a'].float(), y, label_smoothing=0.1) + W.triplet_hard(o['feat_a'].float(), y)
            if 'wm_loss' in o:
                loss = loss + cfg.get('wm_weight', 0.5) * o['wm_loss'].float(); wl.append(o['wm_loss'].item())
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 5.0)
            scaler.step(opt); scaler.update(); sched.step(); tl.append(loss.item())
        rec = {'epoch': ep + 1, 'loss': float(np.mean(tl)), 'sec': time.time() - t0}
        if wl: rec['wm_loss'] = float(np.mean(wl))
        if val_p is not None and ((ep + 1) % 5 == 0 or ep + 1 == epochs):
            rec.update({'val_' + k: v for k, v in eval_people_d(net, d, pose, val_p, cfg).items()})
        hist.append(rec); log(json.dumps({k: round(v, 3) for k, v in rec.items()}))
        if (ep + 1) % ckpt_every == 0 or ep + 1 == epochs:
            torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'ep': ep + 1, 'hist': hist}, ck)
    return net, hist


def save_model(net, path):
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in net.state_dict().items()}, path)


def load_model(path, n_ids, cfg, vj_name=VJ_NAME):
    net = ModelD(n_ids, cfg, vj_name)
    sd = torch.load(path, map_location='cpu')
    net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    return net.to(DEV).eval()
