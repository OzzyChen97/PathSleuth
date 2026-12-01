import argparse
import json
import math
import os
from pathlib import Path

import torch


def add_checkpoint_args(parser):
    parser.add_argument('--save_epoch_trainable', action='store_true', default=argparse.SUPPRESS,
                        help='save immutable epochN trainable checkpoints at complete optimizer-aligned epochs')
    parser.add_argument('--save_after_epoch', type=float, default=argparse.SUPPRESS,
                        help='start periodic --save_every checkpoints after this completed epoch fraction (default 0)')


def validate_checkpoint_args(args):
    for key, default in dict(save_epoch_trainable=False, save_after_epoch=0.).items():
        if not hasattr(args, key):
            setattr(args, key, default)
    if not math.isfinite(args.save_after_epoch) or args.save_after_epoch < 0:
        raise ValueError('--save_after_epoch must be finite and nonnegative')
    enabled = args.save_epoch_trainable or args.save_after_epoch > 0
    if enabled and args.full_ft:
        raise ValueError('Trainable checkpoint schedules do not support --full_ft/FSDP')
    if enabled and args.save_every < 0:
        raise ValueError('--save_every must be nonnegative')
    return enabled


def checkpoint_targets(step, steps_per_epoch, save_every, save_after_epoch, save_epoch_trainable):


    if step < 1 or steps_per_epoch < 1 or save_every < 0 or not math.isfinite(save_after_epoch) or save_after_epoch < 0:
        raise ValueError('Invalid checkpoint schedule step, budget or epoch threshold')
    epoch_completed = step / steps_per_epoch
    targets = []
    if save_every and step % save_every == 0 and epoch_completed >= save_after_epoch:
        targets.append(dict(name=f'step{step}', step=step, epoch_completed=epoch_completed, reason='periodic'))
    if save_epoch_trainable and step % steps_per_epoch == 0:
        targets.append(dict(name=f'epoch{step // steps_per_epoch}', step=step,
                            epoch_completed=epoch_completed, reason='epoch'))
    return targets


def save_trainable_snapshot(core, extra, output_dir, stage, target):

    directory = Path(output_dir) / target['name']
    directory.mkdir(parents=True, exist_ok=False)
    core.save_trainable(str(directory), lora=stage == 2)
    if extra is not None:
        torch.save(extra.state_dict(), directory / 'extra.pt')
    metadata = dict(stage=stage, step=target['step'], epoch_completed=target['epoch_completed'],
                    reason=target['reason'], register_config=core.register_config)
    with (directory / 'checkpoint.json').open('x') as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    return directory
