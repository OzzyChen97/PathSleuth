import math

import torch
from torch import nn


class RegisterConnector(nn.Module):
    def __init__(self, hidden, count=4, conditioned=False, width=128, heads=4,
                 seed=43, std=.0134):
        super().__init__()
        dimensions = (hidden, count, width, heads)
        if (any(not isinstance(value, int) or isinstance(value, bool) or value <= 0
                for value in dimensions) or width % heads
                or not math.isfinite(std) or std <= 0):
            raise ValueError('Register dimensions must be positive integers, width divisible by heads, and std positive')
        self.hidden = hidden
        self.count = count
        self.conditioned = bool(conditioned)
        self.width = width
        self.heads = heads


        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            torch.random.default_generator.manual_seed(seed)
            self.tokens = nn.Parameter(torch.randn(count, hidden) * std)
            self.memory_norm = nn.LayerNorm(hidden, elementwise_affine=False)
            self.memory_proj = nn.Linear(hidden, width, bias=False)
            self.register_norm = nn.LayerNorm(hidden, elementwise_affine=False)
            self.register_proj = nn.Linear(hidden, width, bias=False)


            self.types = nn.Parameter(torch.randn(2, width) * .02)
            self.read_attention = nn.MultiheadAttention(
                width, heads, dropout=0., bias=False, batch_first=True)
            self.read_out = nn.Linear(width, hidden, bias=False)
            self.write_attention = nn.MultiheadAttention(
                width, heads, dropout=0., bias=False, batch_first=True)
            self.write_out = nn.Linear(width, hidden, bias=False)
            nn.init.zeros_(self.read_out.weight)
            nn.init.zeros_(self.write_out.weight)

    def _validate(self, visual, question, question_mask):
        if (not isinstance(visual, torch.Tensor) or visual.ndim != 3
                or not visual.is_floating_point() or visual.shape[-1] != self.hidden
                or visual.shape[0] == 0 or visual.shape[1] == 0):
            raise ValueError('visual must be a nonempty floating tensor [batch, tokens, hidden]')
        if question is None:
            if question_mask is not None:
                raise ValueError('question_mask requires question embeddings')
            return None
        if (not isinstance(question, torch.Tensor) or question.ndim != 3
                or not question.is_floating_point() or question.shape[0] != visual.shape[0]
                or question.shape[-1] != self.hidden or question.device != visual.device):
            raise ValueError('question must match the visual batch, hidden dimension and device')
        if question_mask is None:
            return torch.ones(question.shape[:2], device=question.device, dtype=torch.bool)
        if (not isinstance(question_mask, torch.Tensor)
                or question_mask.shape != question.shape[:2]
                or question_mask.device != question.device
                or question_mask.is_complex()):
            raise ValueError('question_mask must match [batch, question tokens] and device')
        if question_mask.dtype != torch.bool and not bool(
                ((question_mask == 0) | (question_mask == 1)).all()):
            raise ValueError('question_mask values must be 0 or 1')
        return question_mask.bool()

    def forward(self, visual, question=None, question_mask=None, return_details=False):


        question_mask = self._validate(visual, question, question_mask)
        registers = self.tokens.to(visual.dtype).unsqueeze(0).expand(visual.shape[0], -1, -1)
        visual_memory = self.memory_proj(self.memory_norm(visual))
        memory = visual_memory + self.types[0].to(visual_memory.dtype)
        padding = torch.zeros(visual.shape[:2], device=visual.device, dtype=torch.bool)
        if self.conditioned and question is not None and question.shape[1]:


            frozen_question = question.detach().to(visual.dtype).masked_fill(
                ~question_mask.unsqueeze(-1), 0)
            question_memory = self.memory_proj(self.memory_norm(frozen_question))
            question_memory = question_memory + self.types[1].to(question_memory.dtype)
            memory = torch.cat((memory, question_memory), dim=1)
            padding = torch.cat((padding, ~question_mask), dim=1)


        read, read_weights = self.read_attention(
            self.register_proj(self.register_norm(registers)), memory, memory,
            key_padding_mask=padding, need_weights=True, average_attn_weights=False)
        registers = registers + self.read_out(read).to(registers.dtype)
        register_memory = self.register_proj(self.register_norm(registers))
        write, write_weights = self.write_attention(
            visual_memory, register_memory, register_memory,
            need_weights=True, average_attn_weights=False)
        updated_visual = visual + self.write_out(write).to(visual.dtype)
        output = torch.cat((updated_visual, registers), dim=1)
        if return_details:
            return output, {
                'visual': updated_visual,
                'registers': registers,
                'read_weights': read_weights,
                'write_weights': write_weights,
            }
        return output
