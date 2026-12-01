import argparse
import math

from torch.optim.lr_scheduler import LambdaLR
from transformers import get_cosine_schedule_with_warmup


def add_lr_args(parser):
    parser.add_argument('--lr_schedule', choices=['cosine', 'warmup_stable_cosine'], default=argparse.SUPPRESS)
    parser.add_argument('--lr_warmup_steps', type=int, default=argparse.SUPPRESS)
    parser.add_argument('--lr_stable_until', type=int, default=argparse.SUPPRESS,
                        help='optimizer step ending the constant peak-LR interval')
    parser.add_argument('--lr_min_ratio', type=float, default=argparse.SUPPRESS,
                        help='final LR as a fraction of each parameter group peak LR')


def normalize_lr_args(args):
    for key, default in dict(lr_schedule='cosine', lr_warmup_steps=0,
                             lr_stable_until=0, lr_min_ratio=0.).items():
        if not hasattr(args, key):
            setattr(args, key, default)
    if args.lr_schedule not in ('cosine', 'warmup_stable_cosine'):
        raise ValueError('Unknown --lr_schedule')
    if args.lr_warmup_steps < 0 or args.lr_stable_until < 0:
        raise ValueError('LR warmup and stable-until steps must be nonnegative')
    if not math.isfinite(args.lr_min_ratio) or not 0 <= args.lr_min_ratio <= 1:
        raise ValueError('--lr_min_ratio must be finite and in [0, 1]')
    if args.lr_schedule == 'warmup_stable_cosine' and args.lr_warmup_steps >= args.lr_stable_until:
        raise ValueError('warmup_stable_cosine requires warmup_steps < stable_until')


def warmup_stable_cosine_lambda(total_steps, warmup_steps, stable_until, min_ratio):
    if not 0 <= warmup_steps < stable_until < total_steps:
        raise ValueError('Require 0 <= warmup_steps < stable_until < actual total_steps')
    if not math.isfinite(min_ratio) or not 0 <= min_ratio <= 1:
        raise ValueError('LR minimum ratio must be finite and in [0, 1]')

    def multiplier(step):
        if step < warmup_steps:
            return max(0., step) / warmup_steps
        if step <= stable_until:
            return 1.
        if step >= total_steps:
            return min_ratio
        progress = (step - stable_until) / (total_steps - stable_until)
        return min_ratio + (1. - min_ratio) * .5 * (1. + math.cos(math.pi * progress))
    return multiplier


def build_lr_scheduler(optimizer, args, total_steps):
    if args.lr_schedule == 'cosine':

        return get_cosine_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)
    multiplier = warmup_stable_cosine_lambda(total_steps, args.lr_warmup_steps,
                                             args.lr_stable_until, args.lr_min_ratio)
    return LambdaLR(optimizer, multiplier)
