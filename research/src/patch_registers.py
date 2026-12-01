import math

import torch
from torch import nn


class PatchRegisters(nn.Module):
    def __init__(self, input_dim=512, count=4, width=128, heads=4,
                 conditioned=False, q_dim=3584, seed=43):
        super().__init__()
        dimensions = (input_dim, count, width, heads, q_dim)
        if (any(not isinstance(value, int) or isinstance(value, bool) or value <= 0
                for value in dimensions) or width % heads):
            raise ValueError('Dimensions must be positive integers and width divisible by heads')
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError('seed must be an integer')
        self.input_dim = input_dim
        self.count = count
        self.width = width
        self.heads = heads
        self.q_dim = q_dim
        self.conditioned = bool(conditioned)


        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            torch.random.default_generator.manual_seed(seed)
            self.tokens = nn.Parameter(torch.randn(count, width) * .02)
            self.patch_norm = nn.LayerNorm(input_dim)
            self.patch_proj = nn.Linear(input_dim, width, bias=False)
            self.register_query_norm = nn.LayerNorm(width)
            self.read_attention = nn.MultiheadAttention(
                width, heads, dropout=0., bias=False, batch_first=True)
            self.read_norm = nn.LayerNorm(width)
            self.read_ffn = nn.Sequential(
                nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
            self.read_ffn_norm = nn.LayerNorm(width)


            self.out = nn.Linear(width, input_dim)

            if self.conditioned:
                self.question_norm = nn.LayerNorm(q_dim)
                self.question_proj = nn.Linear(q_dim, width, bias=False)
                self.question_self_attention = nn.MultiheadAttention(
                    width, heads, dropout=0., bias=False, batch_first=True)
                self.question_context_norm = nn.LayerNorm(width)
                self.question_ffn = nn.Sequential(
                    nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
                self.question_ffn_norm = nn.LayerNorm(width)
                self.question_read_attention = nn.MultiheadAttention(
                    width, heads, dropout=0., bias=False, batch_first=True)
                self.question_read_norm = nn.LayerNorm(width)

    @staticmethod
    def _valid_mask(mask, tensor, name):
        if mask is None:
            mask = torch.ones(tensor.shape[:2], device=tensor.device, dtype=torch.bool)
        elif (not isinstance(mask, torch.Tensor) or mask.shape != tensor.shape[:2]
              or mask.device != tensor.device or mask.is_complex()):
            raise ValueError(f'{name} must match the input [batch, tokens] shape and device')
        if mask.dtype != torch.bool and not bool(((mask == 0) | (mask == 1)).all()):
            raise ValueError(f'{name} values must be 0 or 1')
        mask = mask.bool()
        if not bool(mask.any(dim=1).all()):
            raise ValueError(f'{name} requires at least one valid token in every row')
        return mask

    def _question_memory(self, question, mask, dtype):


        question = question.detach().to(dtype=dtype).masked_fill(~mask.unsqueeze(-1), 0)
        memory = self.question_proj(self.question_norm(question))


        positions = (mask.long().cumsum(dim=1) - 1).clamp_min(0).float()
        frequencies = torch.exp(torch.arange(
            0, self.width, 2, device=memory.device, dtype=torch.float32)
            * (-math.log(10000.) / self.width))
        angles = positions.unsqueeze(-1) * frequencies
        positional = torch.zeros(*mask.shape, self.width, device=memory.device, dtype=torch.float32)
        positional[:, :, 0::2] = angles.sin()
        positional[:, :, 1::2] = angles[:, :, :self.width // 2].cos()
        memory = (memory + positional.to(memory.dtype)).masked_fill(~mask.unsqueeze(-1), 0)
        context, _ = self.question_self_attention(
            memory, memory, memory, key_padding_mask=~mask, need_weights=False)
        memory = self.question_context_norm(memory + context)
        memory = self.question_ffn_norm(memory + self.question_ffn(memory))
        return memory.masked_fill(~mask.unsqueeze(-1), 0)

    def forward(self, features, patch_mask=None, question=None, question_mask=None,
                return_details=False):


        if (not isinstance(features, torch.Tensor) or features.ndim != 3
                or not features.is_floating_point() or features.shape[-1] != self.input_dim
                or features.shape[0] == 0 or features.shape[1] == 0):
            raise ValueError('features must be nonempty floating [batch, patches, input_dim]')
        if features.device != self.tokens.device:
            raise ValueError('features and PatchRegisters must be on the same device')
        patch_mask = self._valid_mask(patch_mask, features, 'patch_mask')
        if not self.conditioned:
            if question is not None or question_mask is not None:
                raise ValueError('static PatchRegisters does not accept question inputs')
        else:
            if (not isinstance(question, torch.Tensor) or question.ndim != 3
                    or not question.is_floating_point() or question.shape[0] != features.shape[0]
                    or question.shape[1] == 0 or question.shape[-1] != self.q_dim
                    or question.device != features.device):
                raise ValueError('question must be floating [batch, words, q_dim] on the feature device')
            question_mask = self._valid_mask(question_mask, question, 'question_mask')

        dtype = self.patch_proj.weight.dtype
        clean_features = features.to(dtype=dtype).masked_fill(~patch_mask.unsqueeze(-1), 0)
        memory = self.patch_proj(self.patch_norm(clean_features))
        registers = self.tokens.to(memory.dtype).unsqueeze(0).expand(features.shape[0], -1, -1)
        question_weights = None
        if self.conditioned:
            question_memory = self._question_memory(question, question_mask, dtype)
            question_read, question_weights = self.question_read_attention(
                self.register_query_norm(registers), question_memory, question_memory,
                key_padding_mask=~question_mask, need_weights=True, average_attn_weights=False)
            registers = self.question_read_norm(registers + question_read)


        read, read_weights = self.read_attention(
            self.register_query_norm(registers), memory, memory, key_padding_mask=~patch_mask,
            need_weights=True, average_attn_weights=False)
        registers = self.read_norm(registers + read)
        registers = self.read_ffn_norm(registers + self.read_ffn(registers))
        output = self.out(registers)
        if return_details:
            details = {'read_weights': read_weights,
                       'register_norms': output.float().norm(dim=-1)}
            if question_weights is not None:
                details['question_read_weights'] = question_weights
            return output, details
        return output
