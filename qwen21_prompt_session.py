"""Single owned PE worker; no weights/dependencies imported into Comfy here."""
import atexit
import contextvars
import functools
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

IDLE_SECONDS = 600
_INTERNAL_UNLOAD = contextvars.ContextVar('sdmlx_pe_internal_unload', default=False)


def session_key(model_path, python, role):
    """Only model/runtime identity, never a prompt or generated-history cache."""
    model = Path(model_path).resolve()
    paths = sorted(p for p in model.iterdir() if p.is_file()
                   and p.suffix in {'.json', '.jinja', '.txt', '.safetensors'})
    runtime = Path(python).parent.parent / 'sdmlx-runtime.json'
    paths += [Path(python), Path(__file__).with_name('qwen21_prompt_worker.py'), Path(__file__)]
    if runtime.is_file():
        paths.append(runtime)
    digest = hashlib.sha256(str((str(model), str(python), role)).encode())
    for path in paths:
        stat = path.stat()
        digest.update(str((str(path), str(path.resolve()), stat.st_dev, stat.st_ino,
                           stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)).encode())
        if path.suffix in {'.json', '.jinja', '.txt', '.py'}:
            digest.update(path.read_bytes())
    return digest.hexdigest()


class PromptSession:
    def __init__(self):
        self.lock = threading.RLock()
        self.process = None
        self.key = None

    def release(self):
        """Never signal any process except our still-owned, unreaped child group."""
        with self.lock:
            process, self.process, self.key = self.process, None, None
            if process is None:
                return False
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass  # Child exited between poll and signal; still reap it.
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=5)
            if process.stdin:
                process.stdin.close()
            return True

    def run(self, python, root, key, log_path, interrupt):
        root, log_path = Path(root), Path(log_path)
        with self.lock:
            try:
                interrupt()
                if self.process is not None and (self.key != key or self.process.poll() is not None):
                    self.release()
                if self.process is None:
                    with log_path.open('a') as log:
                        self.process = subprocess.Popen([str(python),
                            str(Path(__file__).with_name('qwen21_prompt_worker.py')),
                            '--serve', str(IDLE_SECONDS)], stdin=subprocess.PIPE,
                            stdout=log, stderr=subprocess.STDOUT, text=True, start_new_session=True)
                    self.key = key
                process = self.process
                process.stdin.write(json.dumps({'root': str(root), 'key': key}) + '\n')
                process.stdin.flush()
                result_path = root/'result.json'
                while not result_path.is_file():
                    interrupt()
                    if process.poll() is not None:
                        raise RuntimeError(f'SDMLX prompt runtime failed (exit {process.returncode}). See {log_path}')
                    time.sleep(.1)
                interrupt()
                result = json.loads(result_path.read_text())
                if 'error' in result:
                    raise RuntimeError(f'SDMLX prompt runtime failed: {result["error"]}. See {log_path}')
                return result
            except BaseException:
                self.release()
                raise


SESSION = PromptSession()


def release():
    return SESSION.release()


def install_unload_hook(model_management):
    """Comfy /free runs outside node context; ordinary node unloads keep PE warm."""
    original = model_management.unload_all_models
    if getattr(original, '_sdmlx_pe_unload', False) is True:
        return
    from comfy_execution.utils import get_executing_context
    @functools.wraps(original)
    def unload(*args, **kwargs):
        if not _INTERNAL_UNLOAD.get() and get_executing_context() is None:
            release()
        return original(*args, **kwargs)
    unload._sdmlx_pe_unload = True
    model_management.unload_all_models = unload


def unload_for_generation(model_management):
    """Preserve the full current unload chain, including other Suite hooks."""
    token = _INTERNAL_UNLOAD.set(True)
    try:
        model_management.unload_all_models()
    finally:
        _INTERNAL_UNLOAD.reset(token)


atexit.register(release)
