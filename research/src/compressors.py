import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    def __init__(self, dim=512, hidden_dim=512, drop=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden_dim, dim), nn.LayerNorm(dim))

    def forward(self, x):
        return x + self.net(x)


class MaskedSlotCompressor(nn.Module):
    def __init__(self, num_slots=32, top_k=2, input_dim=512, noise_scale=0.1):
        super().__init__()
        self.num_slots = num_slots
        self.top_k = top_k
        self.input_dim = input_dim
        self.noise_scale = noise_scale
        self.gate = nn.Linear(input_dim, num_slots)
        self.experts = nn.ModuleList([Expert(dim=input_dim) for _ in range(num_slots)])

    def route(self, x, mask=None):
        logits = self.gate(x.float() if self.gate.weight.dtype == torch.float32 else x)
        if self.training and self.noise_scale > 0:
            logits = logits + torch.randn_like(logits) * self.noise_scale
        probs = F.softmax(logits, dim=-1)
        topv, topi = torch.topk(probs, self.top_k, dim=-1)
        hard = torch.zeros_like(probs).scatter_(-1, topi, 1.0)
        w = probs * hard
        if mask is not None:
            w = w * mask.unsqueeze(-1).to(w.dtype)
        return logits, probs, hard, w

    def aux_loss(self, logits, probs, hard, mask=None):
        if mask is None:
            mask = torch.ones(probs.shape[:2], device=probs.device, dtype=probs.dtype)
        m = mask.to(probs.dtype).unsqueeze(-1)
        denom = m.sum().clamp_min(1.0)
        P = (probs * m).sum(dim=(0, 1)) / denom
        f = (hard * m).sum(dim=(0, 1)) / denom
        switch = self.num_slots * torch.sum(P * f)
        ent = -torch.sum(P * torch.log(P + 1e-8))
        ent_loss = 1.0 - ent / torch.log(torch.tensor(float(self.num_slots), device=probs.device))
        lse = torch.logsumexp(logits, dim=-1)
        z = ((lse * mask.to(lse.dtype)).sum() / denom) ** 2 * 1e-4
        return switch + 0.5 * ent_loss + z

    def forward(self, x, mask=None, return_stats=False):

        logits, probs, hard, w = self.route(x, mask)
        aux = self.aux_loss(logits, probs, hard, mask) if self.training else x.new_zeros(())
        agg = torch.bmm(w.transpose(1, 2).to(x.dtype), x)
        cnt = w.sum(dim=1).unsqueeze(-1).to(x.dtype) + 1e-9
        c = agg / cnt
        out = torch.stack([self.experts[k](c[:, k]) for k in range(self.num_slots)], dim=1)
        if return_stats:
            m = mask if mask is not None else torch.ones(x.shape[:2], device=x.device)
            stats = {'slot_load': (hard * m.unsqueeze(-1)).sum(1),
                     'slot_mass': w.sum(1),
                     'routing_w': w}
            return out, aux, stats
        return out, aux


class ResidualSlotCompressor(MaskedSlotCompressor):


    RES_KEYS = ('sal.', 'res_experts.', 'res_gate')

    def __init__(self, num_slots=32, top_k=2, input_dim=512, noise_scale=0.1):
        super().__init__(num_slots, top_k, input_dim, noise_scale)
        self.sal = nn.Linear(input_dim, num_slots)
        self.res_experts = nn.ModuleList([Expert(dim=input_dim) for _ in range(num_slots)])
        self.res_gate = nn.Parameter(torch.zeros(num_slots))

    def forward(self, x, mask=None, return_stats=False):
        logits, probs, hard, w = self.route(x, mask)
        aux = self.aux_loss(logits, probs, hard, mask) if self.training else x.new_zeros(())
        wt = w.to(x.dtype)
        cnt = wt.sum(dim=1).unsqueeze(-1) + 1e-9
        c = torch.bmm(wt.transpose(1, 2), x) / cnt
        routed = w > 0
        s = self.sal(x.to(self.sal.weight.dtype)).float().masked_fill(~routed, -1e4)
        a = torch.softmax(s, dim=1) * routed.float()
        a = a / a.sum(1, keepdim=True).clamp_min(1e-9)
        d = torch.bmm(a.transpose(1, 2).to(x.dtype), x) - c
        g = torch.tanh(10.0 * self.res_gate).to(x.dtype)
        out = torch.stack([self.experts[k](c[:, k]) + g[k] * self.res_experts[k](d[:, k]) for k in range(self.num_slots)], dim=1)
        if return_stats:
            m = mask if mask is not None else torch.ones(x.shape[:2], device=x.device)
            stats = {'slot_load': (hard * m.unsqueeze(-1)).sum(1), 'slot_mass': w.sum(1), 'routing_w': w, 'res_attn': a}
            return out, aux, stats
        return out, aux


class MeanPoolCompressor(nn.Module):

    def __init__(self, input_dim=512):
        super().__init__()
        self.num_slots = 1
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x, mask=None, return_stats=False):
        if mask is None:
            mask = torch.ones(x.shape[:2], device=x.device, dtype=x.dtype)
        m = mask.unsqueeze(-1).to(x.dtype)
        out = (x * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)
        return (out, x.new_zeros(()), {}) if return_stats else (out, x.new_zeros(()))


class QueryEvidenceCompressor(nn.Module):


    def __init__(self, num_global=4, num_evidence=4, top_k=2, input_dim=512, q_dim=3584, d=256):
        super().__init__()
        self.num_global = num_global
        self.num_evidence = num_evidence
        self.num_slots = num_global + num_evidence
        self.slot = MaskedSlotCompressor(num_slots=num_global, top_k=top_k, input_dim=input_dim) if num_global > 0 else None
        self.d = d
        self.ln = nn.LayerNorm(input_dim)
        self.key = nn.Linear(input_dim, d)
        self.q_base = nn.Parameter(torch.randn(num_evidence, d) * 0.02)
        self.q_mlp = nn.Sequential(nn.LayerNorm(q_dim), nn.Linear(q_dim, 512), nn.GELU())
        self.q_proj = nn.Linear(512, num_evidence * d)
        nn.init.zeros_(self.q_proj.weight); nn.init.zeros_(self.q_proj.bias)
        self.log_tau = nn.Parameter(torch.zeros(()))
        self.experts = nn.ModuleList([Expert(dim=input_dim) for _ in range(num_evidence)])


    def load_global(self, sd):
        if self.slot is not None:
            return self.slot.load_state_dict(sd, strict=False)

    def evidence_attention(self, x, mask, q_emb):
        B = x.shape[0]
        k = self.key(self.ln(x))
        q = self.q_base.unsqueeze(0).expand(B, -1, -1)
        if q_emb is not None:
            q = q + self.q_proj(self.q_mlp(q_emb.float())).view(B, self.num_evidence, self.d)
        s = torch.einsum('bed,bnd->ben', q.float(), k.float()) / (self.d ** 0.5 * self.log_tau.exp())
        if mask is not None:
            s = s.masked_fill(mask.unsqueeze(1) < 0.5, float('-inf'))
        return s.softmax(-1)

    def forward(self, x, mask=None, q_emb=None, return_stats=False):
        toks, aux, stats = [], x.new_zeros(()), {}
        if self.slot is not None:
            if return_stats:
                g, aux, st = self.slot(x, mask, return_stats=True)
                stats.update(st)
            else:
                g, aux = self.slot(x, mask)
            toks.append(g)
        a = self.evidence_attention(x, mask, q_emb)
        e = torch.bmm(a.to(x.dtype), x)
        e = torch.stack([self.experts[i](e[:, i]) for i in range(self.num_evidence)], 1)
        toks.append(e)
        out = torch.cat(toks, 1)
        if return_stats:
            stats['evidence_attn'] = a
            return out, aux, stats
        return out, aux


class _XBlock(nn.Module):


    def __init__(self, d, heads=8):
        super().__init__()
        self.lq, self.lm, self.ls, self.lf = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.xa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, q, mem, mem_mask=None, extra=None):
        kpm = (mem_mask < 0.5) if mem_mask is not None else None
        m = self.lm(mem)
        q = q + self.xa(self.lq(q), m, m, key_padding_mask=kpm, need_weights=False)[0]
        h = self.ls(q) if extra is None else self.ls(torch.cat([q, extra], 1))
        q = q + self.sa(self.ls(q), h, h, need_weights=False)[0]
        return q + self.ff(self.lf(q))


class QFormerCompressor(nn.Module):


    def __init__(self, num_slots=8, input_dim=512, q_dim=3584, layers=2):
        super().__init__()
        self.num_slots = num_slots
        self.query = nn.Parameter(torch.randn(num_slots, input_dim) * 0.02)
        self.q_in = nn.Sequential(nn.LayerNorm(q_dim), nn.Linear(q_dim, input_dim))
        self.blocks = nn.ModuleList([_XBlock(input_dim) for _ in range(layers)])

    def forward(self, x, mask=None, q_emb=None, return_stats=False):
        B = x.shape[0]
        q = self.query.unsqueeze(0).expand(B, -1, -1).to(x.dtype)
        t = self.q_in(q_emb.to(self.q_in[1].weight.dtype)).unsqueeze(1).to(x.dtype) if q_emb is not None else None
        for blk in self.blocks:
            q = blk(q, x, mask, extra=t)
        out = (q, x.new_zeros(()))
        return out + ({},) if return_stats else out


class LoCPathCompressor(nn.Module):


    def __init__(self, num_slots=96, input_dim=512, q_dim=3584, latents=256, merge=4, layers=2):
        super().__init__()
        self.num_slots, self.merge = num_slots, merge
        self.lat = nn.Parameter(torch.randn(latents, input_dim) * 0.02)
        self.blocks = nn.ModuleList([_XBlock(input_dim) for _ in range(layers)])
        self.q_in = nn.Sequential(nn.LayerNorm(q_dim), nn.Linear(q_dim, input_dim))
        self.score = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, input_dim), nn.GELU(), nn.Linear(input_dim, 1))

    def forward(self, x, mask=None, q_emb=None, return_stats=False):
        B, N, D = x.shape
        r = self.merge
        pad = (-N) % r
        m = mask if mask is not None else x.new_ones(B, N)
        if pad:
            x = torch.cat([x, x.new_zeros(B, pad, D)], 1); m = torch.cat([m, m.new_zeros(B, pad)], 1)
        xm = (x * m.unsqueeze(-1)).view(B, -1, r, D).sum(2)
        cm = m.view(B, -1, r).sum(2)
        xm = xm / cm.clamp_min(1).unsqueeze(-1).to(xm.dtype); mm = (cm > 0).to(m.dtype)
        z = self.lat.unsqueeze(0).expand(B, -1, -1).to(x.dtype)
        for blk in self.blocks:
            z = blk(z, xm, mm)
        h = z if q_emb is None else z + self.q_in(q_emb.to(self.q_in[1].weight.dtype)).unsqueeze(1).to(z.dtype)
        s = self.score(h).squeeze(-1).float()
        idx = s.topk(self.num_slots, dim=1).indices.sort(1).values
        g = torch.sigmoid(s.gather(1, idx)).unsqueeze(-1).to(z.dtype)
        out = z.gather(1, idx.unsqueeze(-1).expand(-1, -1, D)) * (2 * g)
        res = (out, x.new_zeros(()))
        return res + ({'kept_latents': idx},) if return_stats else res


class PatchSelectCompressor(nn.Module):


    def __init__(self, num_slots=8, input_dim=512, tau=0.1):
        super().__init__()
        self.num_slots, self.tau = num_slots, tau
        self.score = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, 256), nn.GELU(), nn.Linear(256, 1))
        self.adapt = Expert(dim=input_dim)

    def forward(self, x, mask=None, q_emb=None, return_stats=False):
        B, N, D = x.shape
        s = self.score(x).squeeze(-1).float()
        if mask is not None:
            s = s.masked_fill(mask < 0.5, -1e4)
        taken = torch.zeros_like(s, dtype=torch.bool)
        toks, picks = [], []
        for _ in range(self.num_slots):
            sk = s.masked_fill(taken, -1e4)
            if self.training:
                gmb = -torch.log(-torch.log(torch.rand_like(sk).clamp(1e-6, 1 - 1e-6)))
                w = torch.softmax((sk + gmb) / self.tau, dim=1)
                hard = torch.zeros_like(w).scatter_(1, w.argmax(1, keepdim=True), 1.0)
                w = hard + w - w.detach()
            else:
                w = torch.zeros_like(sk).scatter_(1, sk.argmax(1, keepdim=True), 1.0)
            picks.append(w.argmax(1)); taken = taken | (w.detach() > 0.5)
            toks.append(torch.bmm(w.unsqueeze(1).to(x.dtype), x).squeeze(1))
        out = self.adapt(torch.stack(toks, 1))
        res = (out, x.new_zeros(()))
        return res + ({'selected': torch.stack(picks, 1)},) if return_stats else res


class TCPCompressor(nn.Module):


    def __init__(self, llm_layers, hidden, num_slots=100, num_heads=28, num_kv=4):
        super().__init__()
        import copy
        self.num_slots, self.nh, self.nkv, self.hd = num_slots, num_heads, num_kv, hidden // num_heads
        self.layers = nn.ModuleList([copy.deepcopy(l).float() for l in llm_layers])
        self.tokens = nn.Parameter(torch.randn(num_slots, hidden) * 0.02)

    def _attn(self, layer, c, ctx, ctx_mask):
        att = layer.self_attn
        B, K, H = c.shape
        hc = layer.input_layernorm(c)
        kv_in = torch.cat([layer.input_layernorm(ctx), hc], 1)
        q = att.q_proj(hc).view(B, K, self.nh, self.hd).transpose(1, 2)
        k = att.k_proj(kv_in).view(B, -1, self.nkv, self.hd).transpose(1, 2)
        v = att.v_proj(kv_in).view(B, -1, self.nkv, self.hd).transpose(1, 2)
        rep = self.nh // self.nkv
        m = torch.cat([ctx_mask, ctx_mask.new_ones(B, K)], 1) > 0.5


        qg = q.reshape(B, self.nkv, rep * K, self.hd)
        o = F.scaled_dot_product_attention(qg, k, v, attn_mask=m[:, None, None, :]).reshape(B, self.nh, K, self.hd)
        return att.o_proj(o.transpose(1, 2).reshape(B, K, H))

    def forward(self, v, mask=None, q_tok=None, q_mask=None, return_stats=False):
        B = v.shape[0]
        m = mask if mask is not None else v.new_ones(v.shape[:2])
        ctx, cm = v, m
        if q_tok is not None:
            ctx = torch.cat([v, q_tok.to(v.dtype)], 1); cm = torch.cat([m, q_mask.to(m.dtype)], 1)
        c = self.tokens.unsqueeze(0).expand(B, -1, -1).to(v.dtype)
        for layer in self.layers:
            c = c + self._attn(layer, c, ctx, cm)
            c = c + layer.mlp(layer.post_attention_layernorm(c))
        res = (c, v.new_zeros(()))
        return res + ({},) if return_stats else res


def build_compressor(name, num_slots=32, top_k=2, input_dim=512, num_evidence=0, q_dim=3584):
    if name in ('tcssa', 'moe'):
        return MaskedSlotCompressor(num_slots=num_slots, top_k=top_k, input_dim=input_dim)
    if name == 'qformer':
        return QFormerCompressor(num_slots=num_slots, input_dim=input_dim, q_dim=q_dim)
    if name == 'locpath':
        return LoCPathCompressor(num_slots=num_slots, input_dim=input_dim, q_dim=q_dim)
    if name == 'pathselect':
        return PatchSelectCompressor(num_slots=num_slots, input_dim=input_dim)
    if name == 'tcssa_res':
        return ResidualSlotCompressor(num_slots=num_slots, top_k=top_k, input_dim=input_dim)
    if name == 'mean':
        return MeanPoolCompressor(input_dim)
    if name == 'qev':
        return QueryEvidenceCompressor(num_global=num_slots, num_evidence=num_evidence, top_k=top_k,
                                       input_dim=input_dim, q_dim=q_dim)
    raise ValueError(name)


def load_compressor_state(comp, path):
    sd = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'model_state_dict' in sd:
        sd = {k[len('compressor.'):]: v for k, v in sd['model_state_dict'].items() if k.startswith('compressor.')}
    if isinstance(comp, QueryEvidenceCompressor):
        if any(k.startswith('slot.') or k.startswith('q_base') for k in sd):
            return comp.load_state_dict(sd, strict=False)
        return comp.load_global(sd)
    missing, unexpected = comp.load_state_dict(sd, strict=False)
    return missing, unexpected
