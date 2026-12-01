"""Optional progress/cancellation controls, independent of any GUI."""

import os
import signal
import subprocess
import time


class ProcessingCancelled(Exception):
    """Processing stopped or a remote cancellation outcome needs inspection."""
    def __init__(self, message='Denoising cancelled', *, remote_uncertain=False):
        super().__init__(message)
        self.remote_uncertain=remote_uncertain


def check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise ProcessingCancelled('Denoising cancelled')


def stop_process(process):
    """Stop only this owned process/tree, then reap it; never select by name."""
    if process.poll() is not None:
        return
    if os.name == 'nt':
        try:
            subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), timeout=10)
        except (OSError,subprocess.TimeoutExpired):
            process.terminate()
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_cancellable(command, *, cancel, timeout):
    """Capture a command with the existing text protocol, polling only locally."""
    started = time.monotonic()
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                          start_new_session=os.name != 'nt') as process:
        try:
            while True:
                check_cancel(cancel)
                if time.monotonic() - started > timeout:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    stdout, stderr = process.communicate(timeout=.15)
                    break
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            stop_process(process)
            raise
    if process.returncode:
        raise RuntimeError(f'Processing command exited with {process.returncode}')
    return {'command': command, 'stdout': stdout, 'stderr': stderr,
            'seconds': time.monotonic() - started}
