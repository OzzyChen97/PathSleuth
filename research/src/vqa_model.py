import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .compressors import build_compressor, load_compressor_state
from .data import FEAT_DIM, IMG_PLACEHOLDER, LETTERS


class LossOut:
    def __init__(self, loss, vis=None):
        self.loss = loss
        self.vis = vis


class MLPProjector(nn.Module):


    def __init__(self, input_dim=512, output_dim=3584, hidden_dim=2048, out_norm=False, init_rms=0.0134,
                 center=False, num_tokens=32, momentum=0.01):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim))
        self.out_norm = out_norm or center
        if self.out_norm:
            self.gain = nn.Parameter(torch.full((output_dim,), float(init_rms)))


        self.center = center
        if center:
            self.momentum = momentum
            self.register_buffer('run_mean', torch.zeros(num_tokens, output_dim))
            self.register_buffer('initialised', torch.zeros((), dtype=torch.bool))
            self.slot_embed = nn.Parameter(torch.randn(num_tokens, output_dim) * init_rms)

    def forward(self, x):
        y = self.proj(x)
        if self.center:
            K = y.shape[1]
            if self.training:
                with torch.no_grad():
                    m = y.detach().float().mean(0)
                    if not bool(self.initialised):
                        self.run_mean[:K].copy_(m); self.initialised.fill_(True)
                    else:
                        self.run_mean[:K].lerp_(m, self.momentum)
            y = y - self.run_mean[:K].to(y.dtype)
        if self.out_norm:
            y = y * torch.rsqrt(y.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(y.dtype) * self.gain
        if self.center:
            y = y + self.slot_embed[:y.shape[1]].to(y.dtype)
        return y


class RefinerBlock(nn.Module):
    def __init__(self, hidden, bottleneck=512, heads=8):
        super().__init__()
        self.v_in = nn.Linear(hidden, bottleneck)
        self.q_in = nn.Linear(hidden, bottleneck)
        self.nq = nn.LayerNorm(bottleneck)
        self.attn = nn.MultiheadAttention(bottleneck, heads, batch_first=True)
        self.nf = nn.LayerNorm(bottleneck)
        self.ff = nn.Sequential(nn.Linear(bottleneck, 4 * bottleneck), nn.GELU(), nn.Linear(4 * bottleneck, bottleneck))
        self.out = nn.Linear(bottleneck, hidden)

    def forward(self, state, anchor, question):
        z = self.v_in(state)
        memory = torch.cat([self.q_in(question).unsqueeze(1), z, self.v_in(anchor)], dim=1)
        h = self.attn(self.nq(z), memory, memory, need_weights=False)[0]
        return self.out(self.ff(self.nf(h)))


class RecurrentEvidenceRefiner(nn.Module):
    def __init__(self, hidden, loops, independent=False, bottleneck=512, heads=8):
        super().__init__()
        self.loops = loops
        self.blocks = nn.ModuleList([RefinerBlock(hidden, bottleneck, heads) for _ in range(loops if independent else 1)])
        self.gates = nn.Parameter(torch.zeros(loops))

    def forward(self, anchor, question, return_states=False):
        state = anchor
        states = [anchor]
        for t in range(self.loops):
            block = self.blocks[t if len(self.blocks) > 1 else 0]
            state = state + torch.tanh(self.gates[t]) * block(state, anchor, question)
            states.append(state)
        return states if return_states else state


class WSIVQA(nn.Module):
    def __init__(self, llm_path, compressor='tcssa', num_slots=32, top_k=2, visual_dim=FEAT_DIM,
                 compressor_ckpt=None, attn_impl='flash_attention_2', grad_ckpt=True, num_evidence=0,
                 proj_norm=False, proj_center=False, recurrent_loops=0, recurrent_independent=False,
                 register_mode='off', register_count=4, register_width=128, register_seed=43,
                 register_location='postcompress'):
        if recurrent_loops < 0 or (compressor == 'tcp' and recurrent_loops):
            raise ValueError('Recurrent refinement is supported after standard slot compression only')
        super().__init__()
        if register_mode not in ('off', 'static', 'conditioned'):
            raise ValueError('Invalid register mode')
        if register_mode != 'off' and (compressor != 'tcssa' or recurrent_loops or register_count < 1):
            raise ValueError('Registers require plain TC-SSA and a positive register count')
        if register_location not in ('postcompress', 'precompress'):
            raise ValueError('Invalid register location')
        if register_location == 'precompress' and (register_mode == 'off' or proj_center):
            raise ValueError('Pre-compression registers require an enabled mode and ordinary projector')
        self.tokenizer = AutoTokenizer.from_pretrained(llm_path)
        self.tokenizer.padding_side = 'right'
        self.llm = AutoModelForCausalLM.from_pretrained(llm_path, torch_dtype=torch.bfloat16,
                                                        attn_implementation=attn_impl)
        if grad_ckpt:
            self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.llm.config.use_cache = False
        self.img_id = self.tokenizer.convert_tokens_to_ids(IMG_PLACEHOLDER)
        assert self.img_id != self.tokenizer.unk_token_id
        self.im_end_id = self.tokenizer.convert_tokens_to_ids('<|im_end|>')
        self.compressor_name = compressor
        if compressor == 'tcp':
            from .compressors import TCPCompressor
            cfg = self.llm.config
            self.compressor = TCPCompressor(self.llm.model.layers[:2], cfg.hidden_size, num_slots=num_slots,
                                            num_heads=cfg.num_attention_heads, num_kv=cfg.num_key_value_heads)
        else:
            self.compressor = build_compressor(compressor, num_slots=num_slots, top_k=top_k, input_dim=visual_dim,
                                               num_evidence=num_evidence, q_dim=self.llm.config.hidden_size)
        self.uses_question = compressor in ('qev', 'qformer', 'locpath')
        if compressor_ckpt:
            mis, unex = load_compressor_state(self.compressor, compressor_ckpt)
            print(f'[WSIVQA] loaded compressor from {compressor_ckpt}; missing={len(mis)} unexpected={len(unex)}')
        init_rms = 0.0134
        if proj_norm or proj_center:
            with torch.no_grad():
                Etxt = self.llm.get_input_embeddings().weight[:self.tokenizer.vocab_size].float()
                init_rms = float(Etxt.pow(2).mean().sqrt())
        self.projector = MLPProjector(visual_dim, self.llm.config.hidden_size, out_norm=proj_norm, init_rms=init_rms,
                                      center=proj_center, num_tokens=self.compressor.num_slots)
        if recurrent_loops > 0:
            with torch.random.fork_rng(devices=[]):
                self.refiner = RecurrentEvidenceRefiner(self.llm.config.hidden_size, recurrent_loops, recurrent_independent)
        else:
            self.refiner = None
        self.register_connector = None
        self.patch_registers = None
        self.register_config = dict(mode=register_mode, count=register_count, width=register_width,
                                    seed=register_seed, version=1, positions='contiguous')
        if register_mode != 'off':
            from .register_question import QuestionOnlyTokenizer
            if register_location == 'precompress':
                from .patch_registers import PatchRegisters
                self.patch_registers = PatchRegisters(visual_dim, count=register_count,
                                                      conditioned=register_mode == 'conditioned',
                                                      width=register_width, q_dim=self.llm.config.hidden_size,
                                                      seed=register_seed)
                self.register_config.update(version=2, location='precompress', patch_positions='unordered')
            else:
                from .register_connector import RegisterConnector
                self.register_connector = RegisterConnector(self.llm.config.hidden_size, count=register_count,
                                                           conditioned=register_mode == 'conditioned',
                                                           width=register_width, seed=register_seed)
            self.register_question_tokenizer = QuestionOnlyTokenizer(self.tokenizer, self.img_id, self.im_end_id)
        self.letter_ids = [self.tokenizer.convert_tokens_to_ids(l) for l in LETTERS]
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id


    def enable_lora(self, r=64, alpha=128, dropout=0.05):
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, task_type='CAUSAL_LM',
                         target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
        self.llm = get_peft_model(self.llm, cfg)

    def load_lora(self, path):
        from peft import PeftModel
        self.llm = PeftModel.from_pretrained(self.llm, path)

    @torch.no_grad()
    def question_embedding(self, input_ids, attention_mask):

        emb = self.llm.get_input_embeddings()
        B = input_ids.shape[0]
        out = []
        for b in range(B):
            n = int(attention_mask[b].sum())
            ids = input_ids[b, :n]
            pos = (ids == self.img_id).nonzero()
            s = int(pos[0]) + 1 if len(pos) else 0
            ends = (ids[s:] == self.im_end_id).nonzero()
            e = s + int(ends[0]) if len(ends) else n
            out.append(emb(ids[s:max(e, s + 1)]).float().mean(0))
        return torch.stack(out)

    @torch.no_grad()
    def question_tokens(self, input_ids, attention_mask):

        emb = self.llm.get_input_embeddings()
        seqs = []
        for b in range(input_ids.shape[0]):
            n = int(attention_mask[b].sum()); ids = input_ids[b, :n]
            pos = (ids == self.img_id).nonzero()
            s = int(pos[0]) + 1 if len(pos) else 0
            ends = (ids[s:] == self.im_end_id).nonzero()
            e = s + int(ends[0]) if len(ends) else n
            seqs.append(emb(ids[s:max(e, s + 1)]))
        T = max(x.shape[0] for x in seqs)
        out = seqs[0].new_zeros(len(seqs), T, seqs[0].shape[1]); m = torch.zeros(len(seqs), T, device=out.device)
        for b, x in enumerate(seqs):
            out[b, :len(x)] = x; m[b, :len(x)] = 1
        return out, m

    def project_visual(self, tok, q_emb, loop_states=False):
        v = self.projector(tok)
        if self.refiner is None:
            return [v] if loop_states else v
        return self.refiner(v, q_emb, return_states=loop_states)

    def encode_visual(self, feats, feat_mask, return_stats=False, q_emb=None, loop_states=False):
        dt = self.projector.proj[0].weight.dtype
        registers = getattr(self, 'patch_registers', None)
        if registers is not None:
            if loop_states:
                raise ValueError('Pre-compression registers do not use recurrent loops')
            qt, qm = q_emb if isinstance(q_emb, tuple) else (None, None)
            reg = registers(feats.to(dt), feat_mask, qt, qm)

            out = self.compressor(feats.to(dt), feat_mask, return_stats=return_stats)
            vis = self.projector(torch.cat((out[0], reg.to(out[0].dtype)), dim=1))
            return (vis, out[1], out[2], out[0]) if return_stats else (vis, out[1])
        if getattr(self, 'compressor_name', '') == 'tcp':
            v = self.projector(feats.to(dt))
            qt, qm = q_emb if isinstance(q_emb, tuple) else (None, None)
            out = self.compressor(v, feat_mask, q_tok=qt, q_mask=qm, return_stats=return_stats)
            return (out[0], out[1], out[2], out[0]) if return_stats else out
        if getattr(self, 'legacy_nomask', False):
            feat_mask = None
        kw = {'q_emb': q_emb} if self.uses_question else {}
        if return_stats:
            tok, aux, stats = self.compressor(feats.to(dt), feat_mask, return_stats=True, **kw)
            return self.project_visual(tok, q_emb), aux, stats, tok
        tok, aux = self.compressor(feats.to(dt), feat_mask, **kw)
        return self.project_visual(tok, q_emb, loop_states), aux

    def visual(self, input_ids, attention_mask, feats, feat_mask, loop_states=False):
        registers = getattr(self, 'patch_registers', None)
        if registers is not None:
            rows = ((input_ids == self.img_id) & attention_mask.bool()).any(1).nonzero().flatten()
            if not len(rows):
                if self.training:
                    raise ValueError('Pre-compression register training requires image-bearing rows')
                shape = (len(input_ids), self.compressor.num_slots + registers.count, self.llm.config.hidden_size)
                return self.projector.proj[0].weight.new_zeros(shape), feats.new_zeros(())
            q = None
            if registers.conditioned:
                qi, qm = self.register_question_tokenizer(input_ids[rows], attention_mask[rows])
                with torch.no_grad():
                    qt = self.llm.get_input_embeddings()(qi).detach().float()
                q = (qt, qm)
            vis, aux = self.encode_visual(feats[rows], feat_mask[rows], q_emb=q, loop_states=loop_states)
            if len(rows) == len(input_ids):
                return vis, aux
            full = vis.new_zeros(len(input_ids), vis.shape[1], vis.shape[2])
            return full.index_copy(0, rows, vis), aux
        if getattr(self, 'compressor_name', '') == 'tcp':
            return self.encode_visual(feats, feat_mask, q_emb=self.question_tokens(input_ids, attention_mask))
        q = self.question_embedding(input_ids, attention_mask) if (self.uses_question or self.refiner is not None) else None
        return self.encode_visual(feats, feat_mask, q_emb=q, loop_states=loop_states)

    def splice(self, input_ids, attention_mask, labels, vis_embeds, has_image=None):

        emb_layer = self.llm.get_input_embeddings()
        txt = emb_layer(input_ids)
        B = input_ids.shape[0]
        registered = {}
        connector = getattr(self, 'register_connector', None)
        if connector is not None and vis_embeds is not None:


            rows = ((input_ids == self.img_id) & attention_mask.bool()).any(1).nonzero().flatten()
            if len(rows):
                q = qm = None
                if connector.conditioned:
                    qi, qm = self.register_question_tokenizer(input_ids[rows], attention_mask[rows])
                    with torch.no_grad():
                        q = emb_layer(qi).detach().float()
                rv = connector(vis_embeds[rows], q, qm)
                registered = dict(zip(rows.tolist(), rv))
        seqs, masks, labs = [], [], []
        for b in range(B):
            n = int(attention_mask[b].sum())
            pos = (input_ids[b, :n] == self.img_id).nonzero()
            if len(pos) == 0 or vis_embeds is None:
                e = txt[b, :n]; m = attention_mask[b, :n]
                l = labels[b, :n] if labels is not None else None
            else:
                p = int(pos[0])
                v = registered.get(b, vis_embeds[b]).to(txt.dtype)
                e = torch.cat([txt[b, :p], v, txt[b, p + 1:n]], 0)
                m = torch.ones(e.shape[0], dtype=attention_mask.dtype, device=e.device)
                if labels is not None:
                    l = torch.cat([labels[b, :p], torch.full((v.shape[0],), -100, dtype=labels.dtype, device=e.device),
                                   labels[b, p + 1:n]], 0)
            seqs.append(e); masks.append(torch.ones(e.shape[0], dtype=torch.long, device=e.device))
            if labels is not None:
                labs.append(l)
        L = max(s.shape[0] for s in seqs)
        D = txt.shape[-1]
        E = txt.new_zeros(B, L, D)
        M = torch.zeros(B, L, dtype=torch.long, device=txt.device)
        Lb = torch.full((B, L), -100, dtype=torch.long, device=txt.device) if labels is not None else None
        for b in range(B):
            n = seqs[b].shape[0]
            E[b, :n] = seqs[b]; M[b, :n] = 1
            if labels is not None:
                Lb[b, :n] = labs[b]
        return E, M, Lb

    def _base(self):
        return self.llm.get_base_model() if hasattr(self.llm, 'peft_config') else self.llm

    def hidden(self, E, M):
        return self._base().model(inputs_embeds=E, attention_mask=M, use_cache=False).last_hidden_state

    def lm_loss_from_hidden(self, h, Lb, reduction='mean'):

        tgt = Lb[:, 1:]
        sel = tgt != -100
        logits = self._base().lm_head(h[:, :-1][sel]).float()
        if reduction == 'mean':
            return F.cross_entropy(logits, tgt[sel])
        tok = F.cross_entropy(logits, tgt[sel], reduction='none')
        nz = sel.nonzero()
        bidx = nz[:, 0]
        B = Lb.shape[0]
        if reduction == 'tokens':

            first = torch.ones_like(bidx, dtype=torch.bool)
            first[1:] = bidx[1:] != bidx[:-1]
            start = torch.zeros(B, dtype=torch.long, device=h.device)
            pos = torch.arange(len(bidx), device=h.device)
            start[bidx[first]] = pos[first]
            rank = pos - start[bidx]
            return tok, bidx, rank, tgt[sel]
        s = torch.zeros(B, device=h.device).index_add_(0, bidx, tok)
        n = torch.zeros(B, device=h.device).index_add_(0, bidx, torch.ones_like(tok))
        if reduction == 'sum_count':

            first = torch.ones_like(bidx, dtype=torch.bool)
            first[1:] = bidx[1:] != bidx[:-1]
            f_nll = torch.full((B,), float('nan'), device=h.device)
            f_tok = torch.full((B,), -1, dtype=torch.long, device=h.device)
            f_nll[bidx[first]] = tok[first]
            f_tok[bidx[first]] = tgt[sel][first]
            return s, n, f_nll, f_tok
        return s / n.clamp_min(1)

    def forward(self, input_ids, attention_mask, labels, feats, feat_mask, vis_override=None, reduction='mean',
                return_vis=False, return_letter=False):
        if vis_override is not None:
            vis, aux = vis_override, torch.zeros((), device=input_ids.device)
        else:
            vis, aux = self.visual(input_ids, attention_mask, feats, feat_mask)
        E, M, Lb = self.splice(input_ids, attention_mask, labels, vis)
        h = self.hidden(E, M)
        loss = self.lm_loss_from_hidden(h, Lb, reduction)
        attr_vis = vis
        if getattr(self, 'patch_registers', None) is not None and vis is not None:
            attr_vis = vis[:, :self.compressor.num_slots]
        out = LossOut(loss, attr_vis if return_vis else None)
        if return_letter:

            sel = Lb[:, 1:] != -100
            first = sel.float().argmax(1)
            hl = h[:, :-1][torch.arange(h.shape[0], device=h.device), first]
            W = self._base().lm_head.weight[self.letter_ids].float()
            with torch.autocast('cuda', enabled=False):
                out.letter = hl.float() @ W.t()
        return out, aux

    @torch.no_grad()
    def letter_logits(self, input_ids, attention_mask, feats, feat_mask, vis_transform=None, loop_index=None):

        if loop_index is None:
            vis, _ = self.visual(input_ids, attention_mask, feats, feat_mask)
        else:
            states, _ = self.visual(input_ids, attention_mask, feats, feat_mask, loop_states=True)
            vis = states[loop_index]
        if vis_transform is not None:
            vis = vis_transform(vis)
        E, M, _ = self.splice(input_ids, attention_mask, None, vis)
        h = self.hidden(E, M)
        last = M.sum(1) - 1
        hl = h[torch.arange(E.shape[0], device=E.device), last]
        lg = self._base().lm_head(hl).float()


        W = self._base().lm_head.weight[self.letter_ids].float()
        with torch.autocast('cuda', enabled=False):
            ll = hl.float() @ W.t()
        return ll, lg

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, feats, feat_mask, max_new_tokens=16, repetition_penalty=1.2,
                 return_first_token=False):
        vis, _ = self.visual(input_ids, attention_mask, feats, feat_mask)
        E, M, _ = self.splice(input_ids, attention_mask, None, vis)

        B, L, D = E.shape
        lens = M.sum(1)
        E2 = E.new_zeros(B, L, D); M2 = torch.zeros_like(M)
        for b in range(B):
            n = int(lens[b]); E2[b, L - n:] = E[b, :n]; M2[b, L - n:] = 1
        self.llm.config.use_cache = True
        out = self.llm.generate(inputs_embeds=E2, attention_mask=M2, max_new_tokens=max_new_tokens,
                                do_sample=False, temperature=None, top_p=None, top_k=None,
                                repetition_penalty=repetition_penalty, pad_token_id=self.pad_id,
                                eos_token_id=[self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids('<|endoftext|>')])
        self.llm.config.use_cache = False
        texts = [self.tokenizer.decode(o, skip_special_tokens=True).strip() for o in out]
        if return_first_token:
            return texts, [int(o[0]) if len(o) else -1 for o in out]
        return texts


    def save_trainable(self, out_dir, lora=True):
        os.makedirs(out_dir, exist_ok=True)
        torch.save(self.compressor.state_dict(), os.path.join(out_dir, 'compressor.pt'))
        torch.save(self.projector.state_dict(), os.path.join(out_dir, 'projector.pt'))
        if self.refiner is not None:
            torch.save(self.refiner.state_dict(), os.path.join(out_dir, 'refiner.pt'))
        if self.register_connector is not None:
            torch.save({'config': self.register_config, 'state_dict': self.register_connector.state_dict()},
                       os.path.join(out_dir, 'register_connector.pt'))
        if getattr(self, 'patch_registers', None) is not None:
            torch.save({'config': self.register_config, 'state_dict': self.patch_registers.state_dict()},
                       os.path.join(out_dir, 'patch_registers.pt'))
        if lora and hasattr(self.llm, 'peft_config'):
            self.llm.save_pretrained(os.path.join(out_dir, 'lora_adapter'))

    def load_trainable(self, d, lora=True):
        patch_path = os.path.join(d, 'patch_registers.pt')
        registers = getattr(self, 'patch_registers', None)
        if registers is not None:
            for name in ('compressor.pt', 'projector.pt', 'patch_registers.pt'):
                if not os.path.isfile(os.path.join(d, name)):
                    raise FileNotFoundError(os.path.join(d, name))
            if lora:
                adapter = os.path.join(d, 'lora_adapter')
                if not os.path.isfile(os.path.join(adapter, 'adapter_config.json')) or not any(
                        os.path.isfile(os.path.join(adapter, name))
                        for name in ('adapter_model.safetensors', 'adapter_model.bin')):
                    raise FileNotFoundError('Complete stage-2 LoRA adapter required: ' + adapter)
        if os.path.exists(patch_path):
            if registers is None:
                raise ValueError('Pre-compression register checkpoint requires matching model')
            payload = torch.load(patch_path, map_location='cpu', weights_only=True)
            if payload['config'] != self.register_config:
                raise ValueError('Pre-compression register checkpoint configuration mismatch')
            registers.load_state_dict(payload['state_dict'])
        elif registers is not None:

            raise FileNotFoundError(patch_path)
        register_path = os.path.join(d, 'register_connector.pt')
        if os.path.exists(register_path):
            if self.register_connector is None:
                raise ValueError('Register checkpoint requires matching register_mode/count/width/seed')
            payload = torch.load(register_path, map_location='cpu', weights_only=True)
            if payload['config'] != self.register_config:
                raise ValueError('Register checkpoint configuration mismatch')
            self.register_connector.load_state_dict(payload['state_dict'])
        elif self.register_connector is not None and lora:
            raise FileNotFoundError(register_path)
        if os.path.exists(os.path.join(d, 'compressor.pt')):
            sd = torch.load(os.path.join(d, 'compressor.pt'), map_location='cpu')
            new_keys = getattr(self.compressor, 'RES_KEYS', ())
            mis, unex = self.compressor.load_state_dict(sd, strict=False)
            bad = [k for k in mis if not k.startswith(new_keys)]
            if bad or unex:
                raise RuntimeError(f'compressor checkpoint mismatch: missing {bad[:5]} unexpected {unex[:5]}')
        self.projector.load_state_dict(torch.load(os.path.join(d, 'projector.pt'), map_location='cpu'))
        if self.refiner is not None:
            refiner_path = os.path.join(d, 'refiner.pt')
            if os.path.exists(refiner_path):
                self.refiner.load_state_dict(torch.load(refiner_path, map_location='cpu'))
            elif lora:
                raise FileNotFoundError(refiner_path)
        if lora and os.path.exists(os.path.join(d, 'lora_adapter')):
            self.load_lora(os.path.join(d, 'lora_adapter'))
