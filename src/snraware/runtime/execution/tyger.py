"""Tyger CLI transport with service-bound, atomic resume records."""

from .control import ProcessingCancelled, check_cancel, stop_process
from .._storage_paths import io_path

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.parse import urlsplit
import uuid


def file_hash(path: Path) -> str:
    with io_path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_write(path: Path, writer) -> None:
    """Replace one file atomically using a short exclusive sibling temporary file."""
    destination=io_path(path);temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='wb',prefix='.w-',suffix='.tmp',
                dir=destination.parent,delete=False) as stream:
            temporary=Path(stream.name)
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(8):
            try:
                os.replace(temporary,destination)
                return
            except PermissionError:
                if attempt==7:raise
                time.sleep(.1*2**min(attempt,3))
    finally:
        if temporary is not None and temporary.exists():temporary.unlink()


def write_json(path: Path, value: dict) -> None:
    """Atomically replace metadata without extending its filename with a UUID."""
    payload=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode('utf-8')
    atomic_write(path,lambda stream:stream.write(payload))


@dataclass(frozen=True, kw_only=True)
class TygerRuntime:
    """Use the operator's existing CLI login; all runtime choices are explicit.

    No login files, tokens or credentials belong in this object. Reusing a run
    directory resumes only an identical payload, worker, service and settings.
    """
    server_url: str
    image: str
    model_sha256: str
    model_path: str = '/app/models/denoising/model_329m_2700.pts'
    runtime_python: str = '/app/.venv/bin/python'
    executable: str = 'tyger'
    node_pool: str | None = None
    cpu: int = 4
    timeout_seconds: int = 2700
    poll_seconds: float = 10

    def __post_init__(self):
        url = urlsplit(self.server_url)
        if url.scheme != 'https' or not url.netloc or url.username or url.password or url.query or url.fragment:
            raise ValueError('Provide a credential-free HTTPS Tyger service URL')
        if not re.fullmatch('[a-f0-9]{64}', self.model_sha256):
            raise ValueError('Provide the expected lowercase model SHA-256')
        if not self.image or not self.model_path or not self.runtime_python:
            raise ValueError('Image, model path and runtime Python are required')
        if type(self.cpu) is not int or self.cpu < 1 or type(self.timeout_seconds) is not int or self.timeout_seconds < 1:
            raise ValueError('CPU and timeout must be positive integers')
        if not 0 < self.poll_seconds <= 60:
            raise ValueError('Polling interval must be in (0,60] seconds')

    def _command(self, args, *, stdin=None, stdout=None, timeout=60, cancel=None):
        try:
            if cancel is None:
                result = subprocess.run([self.executable, *args], stdin=stdin,
                    stdout=stdout if stdout is not None else subprocess.PIPE,
                    stderr=subprocess.PIPE, timeout=timeout, check=False,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            else:
                check_cancel(cancel)
                started=time.monotonic()
                with subprocess.Popen([self.executable,*args],stdin=stdin,
                        stdout=stdout if stdout is not None else subprocess.PIPE,stderr=subprocess.PIPE,
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
                        start_new_session=os.name!='nt') as process:
                    try:
                        while True:
                            check_cancel(cancel)
                            if time.monotonic()-started>timeout:raise subprocess.TimeoutExpired(args,timeout)
                            try:
                                output,error=process.communicate(timeout=.15)
                                break
                            except subprocess.TimeoutExpired:pass
                        result=subprocess.CompletedProcess(args,process.returncode,output,error)
                    except BaseException:
                        stop_process(process)
                        raise
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f'Tyger command failed: {args[:2]} ({type(error).__name__})') from error
        if result.returncode:
            # Do not persist CLI diagnostics: transport errors may include signed URLs.
            raise RuntimeError(f'Tyger command failed: {args[:2]}, exit {result.returncode}; inspect the CLI locally')
        return result.stdout.decode('utf-8').strip() if stdout is None else ''

    def check_connection(self) -> dict:
        """Check CLI login is bound to the requested service; no credential reads."""
        version = self._command(['--version'])
        status = self._command(['login', 'status'])
        match = re.search(r'logged in to (\S+)', status)
        if match is None or match.group(1).rstrip('/') != self.server_url.rstrip('/'):
            raise RuntimeError('Tyger login does not match the configured service; login explicitly before running')
        return {'cli_version': version, 'server_url': self.server_url}

    def run_inference(self, input_path: Path, directory: Path, worker: str, *, cancel=None, progress=None) -> tuple[Path, dict]:
        """Submit/resume one exact NPY→NPZ job; failed runs are never resubmitted.

        Interrupted uploads or an uncertain submission without a recorded run ID
        require explicit reconciliation, rather than risking duplicate work.
        """
        check_cancel(cancel)
        notify=progress or (lambda message:None)
        notify('Tyger · checking connection')
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        connection = self.check_connection()
        identity = {'runtime': asdict(self), 'input_payload_sha256': file_hash(input_path),
                    'worker_sha256': hashlib.sha256(worker.encode()).hexdigest()}
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        state_path = directory/'tyger_state.json'
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding='utf-8'))
            if state.get('run_id') is not None and not re.fullmatch(r'[0-9]+',str(state['run_id'])):
                raise ValueError('Invalid recorded Tyger run ID')
            if state.get('fingerprint') != fingerprint:
                raise ValueError('Run directory belongs to a different input, worker or runtime; use a new directory')
        else:
            state = {'schema': 1, 'fingerprint': fingerprint, 'identity': identity,
                     'attempt': uuid.uuid4().hex, 'stage': 'prepared', **connection}
            write_json(state_path, state)
        # A new explicit call may restart a CONFIRMED canceled attempt only.
        if state.get('stage')=='cancellation_requested' and state.get('run_id'):
            observed=json.loads(self._command(['run','show',state['run_id']]))['status']
            state['remote_status']=observed
        if state.get('remote_status') in ('Canceled','Cancelled') or state.get('stage')=='canceled_before_submission':
            if not isinstance(state.get('attempt'),str) or not re.fullmatch(r'[a-f0-9]{32}',state['attempt']):
                raise ValueError('Invalid recorded Tyger attempt')
            write_json(directory/('canceled-'+state['attempt']+'.json'),state)
            state={'schema':1,'fingerprint':fingerprint,'identity':identity,
                   'attempt':uuid.uuid4().hex,'stage':'prepared',**connection}
            write_json(state_path,state)
        def save(**changes):
            state.update(changes)
            write_json(state_path, state)
        def checkpoint():
            if cancel is None or not cancel.is_set():return
            run_id=state.get('run_id')
            if run_id:
                notify('Tyger · requesting cancellation of run '+run_id)
                try:
                    self.check_connection()  # never cancel against a different active service
                    status=json.loads(self._command(['run','show',run_id]))['status']
                    if status not in ('Succeeded','Failed','Canceled','Cancelled','TimedOut'):
                        self._command(['run','cancel',run_id])
                        save(stage='cancellation_requested')
                        for _ in range(5):
                            status=json.loads(self._command(['run','show',run_id]))['status']
                            if status in ('Succeeded','Failed','Canceled','Cancelled','TimedOut'):break
                            time.sleep(.2)
                    save(remote_status=status)
                    if status in ('Canceled','Cancelled'):
                        save(stage='canceled')
                        raise ProcessingCancelled('Tyger run '+run_id+' cancelled')
                    if status in ('Succeeded','Failed','TimedOut'):
                        raise ProcessingCancelled('Stopped locally; Tyger run '+run_id+' ended '+status+'. Saved state retained.')
                    raise ProcessingCancelled('Cancel requested for Tyger run '+run_id+'; remote stop not yet confirmed. Saved state retained.',remote_uncertain=True)
                except ProcessingCancelled:raise
                except Exception as error:
                    raise ProcessingCancelled('Stopped locally; remote cancellation unconfirmed for Tyger run '+run_id+'. Inspect saved run state before retrying.',remote_uncertain=True) from error
            raise ProcessingCancelled('Denoising cancelled before submitting a Tyger run')
        def controlled(args,**kwargs):
            try:
                return self._command(args,**kwargs,**({'cancel':cancel} if cancel is not None else {}))
            except ProcessingCancelled:
                if not state.get('run_id'):save(stage='canceled_before_submission')
                checkpoint()
                raise
        checkpoint()
        if state['stage'] in ('uploading', 'submission_pending') and not state.get('run_id'):
            raise RuntimeError(f'Interrupted {state["stage"]}; reconcile attempt {state["attempt"]} before retrying')
        if not state.get('input_buffer'):
            checkpoint()
            save(input_buffer=self._command(['buffer', 'create', '--tag', 'purpose=redeem-snraware-input']))
        if not state.get('output_buffer'):
            checkpoint()
            save(output_buffer=self._command(['buffer', 'create', '--tag', 'purpose=redeem-snraware-output']))
        if state['stage'] == 'prepared':
            checkpoint()
            notify('Tyger · uploading image')
            save(stage='uploading')
            with input_path.open('rb') as stream:
                controlled(['buffer', 'write', state['input_buffer']], stdin=stream, timeout=self.timeout_seconds)
            save(stage='uploaded')
        if not state.get('run_id'):
            checkpoint()
            notify('Tyger · submitting inference')
            spec = {'job': {'codespec': {'image': self.image, 'command': [self.runtime_python],
                'args': ['-u', '-c', worker, '$(INPUT_PIPE)', '$(OUTPUT_PIPE)', '--model', self.model_path,
                         '--model-sha256', self.model_sha256],
                'buffers': {'inputs': ['input'], 'outputs': ['output']},
                'resources': {'gpu': '1', 'requests': {'cpu': str(self.cpu)}}}}}
            spec_path = directory/'inference.json'  # JSON is valid YAML; no YAML dependency.
            write_json(spec_path, spec)
            save(stage='submission_pending')
            args = ['run', 'create', '-f', str(spec_path), '--timeout', f'{self.timeout_seconds}s',
                    '--buffer', f'input={state["input_buffer"]}', '--buffer', f'output={state["output_buffer"]}',
                    '--tag', f'redeem-attempt={state["attempt"]}']
            if self.node_pool:
                args += ['--node-pool', self.node_pool]
            run_id = self._command(args)
            if not run_id.isdecimal():
                raise RuntimeError('Tyger returned an invalid run ID; reconcile the pending submission')
            save(run_id=run_id, stage='submitted')
        deadline = time.monotonic()+self.timeout_seconds+60
        while True:
            checkpoint()
            remote = json.loads(controlled(['run', 'show', state['run_id']]))
            status = remote['status']
            notify('Tyger · run '+state['run_id']+': '+status)
            save(remote_status=status)
            if status == 'Succeeded':
                break
            if status in ('Failed', 'Canceled', 'Cancelled', 'TimedOut'):
                raise RuntimeError(f'Tyger run {state["run_id"]} ended {status}; no automatic resubmission')
            if time.monotonic() > deadline:
                raise TimeoutError(f'Local wait expired; resume recorded Tyger run {state["run_id"]}')
            if cancel is not None:cancel.wait(self.poll_seconds)
            else:time.sleep(self.poll_seconds)
        checkpoint()
        notify('Tyger · downloading result')
        output = directory/'results.npz'
        if not (state.get('result_sha256') and output.is_file() and file_hash(output) == state['result_sha256']):
            # Binary I/O bypasses PowerShell text pipelines; temporary transfer is external.
            with tempfile.TemporaryDirectory(prefix='redeem-tyger-') as temporary:
                downloaded = Path(temporary)/'results.npz'
                with downloaded.open('wb') as stream:
                    controlled(['buffer', 'read', state['output_buffer']], stdout=stream, timeout=self.timeout_seconds)
                os.replace(downloaded, output)
            save(stage='downloaded', result_sha256=file_hash(output))
        checkpoint()
        return output, {'run_id': state['run_id'], **connection, 'image': self.image,
                        'result_sha256': state['result_sha256'], 'request_fingerprint': fingerprint}
