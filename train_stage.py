import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', type=int, choices=(1, 2))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    params = json.loads(Path(f'configs/stage{args.stage}.json').read_text())
    flags = []
    for name, value in params.items():
        if value is False or value is None:
            continue
        flags.append('--' + name)
        if value is not True:
            flags.append(str(value))
    script = 'research/train_vqa.py'
    if args.check:
        sys.path.insert(0, 'research')
        from train_vqa import get_args
        sys.argv = [script, *flags]
        parsed = vars(get_args())
        for name, value in params.items():
            if parsed[name] != value:
                raise ValueError(name)
        print(f'Stage {args.stage} configuration verified.')
        return
    if args.workers < 1:
        parser.error('workers must be positive')
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
               '--nproc_per_node', str(args.workers), script, *flags]
    os.execv(sys.executable, command)


if __name__ == '__main__':
    main()
