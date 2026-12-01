import torch
from torch.utils.data import Sampler


def validate_exact_batch_args(args):

    size = getattr(args, 'global_batch_size', None)
    if size is None:
        return
    if args.bs <= 0 or size <= 0 or size % args.bs:
        raise ValueError('--global_batch_size must be positive and divisible by --bs')
    if args.full_ft:
        raise ValueError('--global_batch_size supports DDP/LoRA, not --full_ft/FSDP')
    if args.resume_dir or args.resume_step:
        raise ValueError('--global_batch_size does not support model-only --resume_dir/--resume_step; '
                         'optimizer, RNG and sampler state are not checkpointed')


class ExactGlobalBatchSampler(Sampler):


    def __init__(self, num_samples, batch_size, global_batch_size, rank, world_size, seed=0):
        if batch_size <= 0 or global_batch_size <= 0 or global_batch_size % batch_size:
            raise ValueError('global_batch_size must be positive and divisible by batch_size')
        if world_size <= 0 or not 0 <= rank < world_size:
            raise ValueError('rank must lie in [0, world_size), with world_size positive')
        self.num_samples = num_samples
        self.batch_size = batch_size
        self.global_batch_size = global_batch_size
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 0
        self.global_microbatches = global_batch_size // batch_size
        self.local_rounds = (self.global_microbatches + world_size - 1) // world_size
        self.num_updates = num_samples // global_batch_size
        if not self.num_updates:
            raise ValueError('dataset does not contain a complete global batch')

    def set_epoch(self, epoch):
        self.epoch = epoch

    def is_valid(self, micro):
        return (micro % self.local_rounds) * self.world_size + self.rank < self.global_microbatches

    def loss_scale(self, micro):
        return self.world_size / self.global_microbatches if self.is_valid(micro) else 0.0

    def __len__(self):
        return self.num_updates * self.local_rounds

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(self.num_samples, generator=generator).tolist()
        for update in range(self.num_updates):
            start = update * self.global_batch_size
            for round_ in range(self.local_rounds):
                global_micro = round_ * self.world_size + self.rank
                offset = global_micro * self.batch_size if global_micro < self.global_microbatches else 0
                yield indices[start + offset:start + offset + self.batch_size]

    def metadata(self):
        return dict(valid_global_batch_size=self.global_batch_size, micro_batch_size=self.batch_size,
                    global_microbatches=self.global_microbatches, world_size=self.world_size,
                    local_rounds=self.local_rounds,
                    valid_microbatches_per_rank=[sum(r * self.world_size + rank < self.global_microbatches
                                                     for r in range(self.local_rounds))
                                                for rank in range(self.world_size)],
                    filler_microbatches_per_update=self.local_rounds * self.world_size - self.global_microbatches,
                    filler_policy='repeat_first_microbatch_of_update_with_zero_loss_weight',
                    valid_loss_scale_before_ddp_average=self.world_size / self.global_microbatches,
                    permutation='torch.randperm(seed + epoch), global contiguous update groups',
                    seed=self.seed, steps_per_epoch=self.num_updates,
                    dropped_samples_per_epoch=self.num_samples % self.global_batch_size,
                    epoch_tail_policy='drop_incomplete_global_batch')
