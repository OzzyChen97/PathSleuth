import re
from functools import lru_cache

import torch


def question_stem(text):


    option = re.search(r'(?<!\S)A[.)]\s', text)
    return text[:option.start()].strip() if option else text.strip()


class QuestionOnlyTokenizer:
    def __init__(self, tokenizer, image_id, end_id):
        self.tokenizer = tokenizer
        self.image_id = image_id
        self.end_id = end_id
        self.encode_stem = lru_cache(maxsize=16384)(self._encode_stem)

    def _encode_stem(self, user_ids):
        text = self.tokenizer.decode(list(user_ids), skip_special_tokens=False)
        if '<|im_start|>' in text or '<|im_end|>' in text:
            raise ValueError('Unexpected chat boundary inside register question')
        stem = question_stem(text)
        ids = self.tokenizer(stem, add_special_tokens=False)['input_ids']
        if not ids:
            raise ValueError('Empty question for conditioned registers')
        return tuple(ids)

    def __call__(self, input_ids, attention_mask):
        rows = []
        for ids, mask in zip(input_ids.detach().cpu().tolist(), attention_mask.detach().cpu().tolist()):
            n = sum(mask)
            if mask != [1] * n + [0] * (len(mask) - n):
                raise ValueError('Register conditioning expects right padded input')
            ids = ids[:n]
            if self.image_id not in ids:
                raise ValueError('Conditioned register row is missing its image placeholder')
            start = ids.index(self.image_id) + 1
            end = ids.index(self.end_id, start) if self.end_id in ids[start:] else n
            rows.append(self.encode_stem(tuple(ids[start:end])))
        length = max(map(len, rows))
        out = input_ids.new_zeros((len(rows), length))
        mask = attention_mask.new_zeros(out.shape)
        for i, row in enumerate(rows):
            out[i, :len(row)] = torch.tensor(row, device=out.device)
            mask[i, :len(row)] = 1
        return out, mask
