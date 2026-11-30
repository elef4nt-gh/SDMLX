"""One owned component phase, pinned runtime, bounded cancellation and progress."""
from pathlib import Path
import json
import logging
import os
import signal
import subprocess
import tempfile
import numpy as np


def run(request, arrays, interrupt, progress=None, *, preview=None, prepare_inputs=None):
    from ..qwen21_prompt import ensure_python
    python = ensure_python()
    with tempfile.TemporaryDirectory(prefix='sdmlx-moss-') as temp:
        root = Path(temp)
        (root/'request.json').write_text(json.dumps(request))
        np.savez(root/'input.npz', **arrays)
        if prepare_inputs is not None:
            interrupt()
            prepare_inputs(root)
            interrupt()
        env = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parent.parent),
               'PYTHONDONTWRITEBYTECODE': '1', 'TOKENIZERS_PARALLELISM': 'false',
               'HF_HUB_OFFLINE': '1', 'MLX_ENABLE_TF32': '0'}
        with (root/'worker.log').open('w') as log:
            process = subprocess.Popen([str(python), '-B', '-m', 'moss_native.worker', str(root)],
                cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            last_step = -1
            warned_preview = False
            def report_progress():
                nonlocal last_step, warned_preview
                if progress is None or not (root/'progress.json').is_file():
                    return
                state = json.loads((root/'progress.json').read_text())
                step, total = state['step'], state['total']
                if step == last_step:
                    return
                if preview is not None:
                    from .preview import read_preview
                    try:
                        pixels = read_preview(root, step, total)
                        if pixels is not None:
                            preview(step, total, pixels)
                    except Exception as exc:
                        if not warned_preview:
                            logging.warning('SDMLX MOSS live preview unavailable: %s', exc)
                            warned_preview = True
                progress(step, total)
                last_step = step
            try:
                while process.poll() is None:
                    interrupt()
                    report_progress()
                    try:
                        process.wait(timeout=.1)
                    except subprocess.TimeoutExpired:
                        pass
                if process.returncode:
                    raise RuntimeError('MOSS component failed:\n'+(root/'worker.log').read_text()[-6000:])
                interrupt()
                report_progress()
                with np.load(root/'result.npz', allow_pickle=False) as data:
                    return {k: data[k].copy() for k in data.files}
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=5)
