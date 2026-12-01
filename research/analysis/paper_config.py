from pathlib import Path

OURS = 'runs/stage2/final'
TC8 = 'runs/baseline/final'


def capture_directory(kind):
    return Path('runs') / kind

RU = 'runs'
TRACE_OURS = 'pathsleuth'
