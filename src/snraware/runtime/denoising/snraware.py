"""Direct SNRAware worker contract, separate from normalization and GUI."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..contracts import DenoisingPair, ImageVolume, ProcessingResult
from ..execution.tyger import TygerRuntime, file_hash, write_json


def _array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def denoise_snraware(image: ImageVolume, *, runtime: TygerRuntime, run_directory: Path, allow_unverified_input: bool = False, cancel=None, progress=None) -> ProcessingResult:
    """Denoise a complex image; unverified noise scaling requires explicit opt-in.

    Strict reference calibration is the default. Explicit allow_unverified_input
    accepts other calibrations/brightness units and records a model-scale warning.
    Preserve the supplied complex image; cast its exact inference copy to complex64.
    No additional profile correction, filtering or amplitude normalization occurs.
    Reusing run_directory verifies/resumes the same payload and backend identity.
    """
    submitted = _prepare_input(image, allow_unverified_input=allow_unverified_input)
    directory = Path(run_directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = directory/'input.npy'
    if payload.exists():
        existing = np.load(payload, allow_pickle=False)
        if existing.dtype != submitted.dtype or existing.shape != submitted.shape or _array_hash(existing) != _array_hash(submitted):
            raise ValueError('Run directory contains a different inference input; use a new directory')
    else:
        with payload.open('xb') as stream:
            np.save(stream, submitted, allow_pickle=False)
    payload_hash = file_hash(payload)
    worker = (Path(__file__).parents[1]/'execution/snraware_worker.py').read_text(encoding='utf-8')
    options={'cancel':cancel,'progress':progress} if cancel is not None or progress is not None else {}
    output, execution = runtime.run_inference(payload, directory, worker,**options)
    return _validated_result(image, submitted, payload, output, runtime, execution, directory)


def snraware_input_warning(image):
    """Describe calibration outside the verified reference route; never rescale."""
    calibration = image.metadata.get('normalization', {})
    if (image.units == 'SNR' and calibration.get('method') == 'noise_profile_snr_fft'
            and calibration.get('fully_sampled') and calibration.get('origin') == 'dedicated_rf_off'):
        return None
    return ('SNRAware input is not verified unit-noise SNR (units: ' + image.units +
            '). The model assumes unit component noise; denoising strength and output quality may be inappropriate. '
            'Input is sent as supplied, without automatic normalization.')


def _prepare_input(image, *, allow_unverified_input=False):
    if type(allow_unverified_input) is not bool:
        raise TypeError('allow_unverified_input must be bool')
    if not isinstance(image, ImageVolume) or image.representation != 'complex':
        raise ValueError('SNRAware requires a complex ImageVolume')
    warning = snraware_input_warning(image)
    if warning and not allow_unverified_input:
        raise ValueError('SNRAware requires a complex SNR-unit image with fully sampled FFT and dedicated RF-off calibration; use allow_unverified_input=True explicitly to bypass calibration validation')
    submitted = np.ascontiguousarray(image.data, dtype=np.complex64)
    if not np.isfinite(submitted).all():
        raise ValueError('Input is out of range for complex64 inference')
    return submitted


def _validated_result(image, submitted, payload, output, runtime, execution, directory=None):
    payload_hash = file_hash(payload)
    with np.load(output, allow_pickle=False) as bundle:
        returned, denoised = bundle['returned_original'], bundle['denoised']
        metadata = json.loads(bundle['metadata_json'].item())
    if (returned.dtype != np.complex64 or returned.shape != submitted.shape or
            _array_hash(returned) != _array_hash(submitted)):
        raise ValueError('Worker returned-original differs from the exact submitted input')
    if denoised.dtype != np.complex64 or denoised.shape != submitted.shape or not np.isfinite(denoised).all():
        raise ValueError('Worker returned invalid denoised dtype, shape or values')
    expected = {'input_payload_sha256': payload_hash, 'input_array_sha256': _array_hash(submitted),
                'model_sha256': runtime.model_sha256, 'input_unchanged_by_apply_model': True,
                'cutout': [64,64,16], 'overlap': [16,16,8], 'batch_size': 2,
                'scaling_factor': 1.0, 'g_factor': 'unity'}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError('Worker provenance does not match the requested input, model or inference settings')
    if file_hash(payload) != payload_hash or _array_hash(image.data.astype(np.complex64)) != _array_hash(submitted):
        raise ValueError('Local inference input changed during execution')
    record = {'method': 'snraware', 'input_units': image.units, 'axis_order': 'zyx',
              'input_cast': f'{image.data.dtype} to complex64', 'worker': metadata, 'execution': execution,
              'normalization_repeated': False, 'filtering': None}
    warning = snraware_input_warning(image)
    if warning:record['input_warning'] = warning
    pair = DenoisingPair(
        input_image=ImageVolume(data=submitted, units=image.units, geometry=image.geometry,
                               metadata={**image.metadata, 'inference_input_sha256': _array_hash(submitted)}),
        output_image=ImageVolume(data=denoised, units=image.units, geometry=image.geometry,
                                metadata={'denoising': record}))
    if directory is not None:
        write_json(directory/'validation.json', {'validated': True, **record})
    return ProcessingResult(non_denoised=image, denoising_pair=pair, provenance={'denoising': record})


def snraware_request_identity(image: ImageVolume, runtime: TygerRuntime, *, allow_unverified_input: bool = False) -> dict:
    """Return GUI-independent numerical/model identity without network or writes."""
    from dataclasses import asdict
    submitted = _prepare_input(image, allow_unverified_input=allow_unverified_input)
    worker = (Path(__file__).parents[1]/'execution/snraware_worker.py').read_text(encoding='utf-8')
    identity = {'input_array_sha256': _array_hash(submitted), 'shape_zyx': list(submitted.shape),
            'runtime': asdict(runtime), 'worker_sha256': hashlib.sha256(worker.encode()).hexdigest()}
    if snraware_input_warning(image):
        identity['unverified_input'] = {'units':image.units,'normalization':dict(image.metadata.get('normalization',{}))}
    return identity


def load_snraware_result(image: ImageVolume, *, runtime: TygerRuntime,
                         run_directory: Path, allow_unverified_input: bool = False) -> ProcessingResult:
    """Load/revalidate an identical successful saved pair, entirely offline.

    Verify service/config/worker/payload/output identities and exact numerical pair.
    Never logs in, polls, submits, uploads, writes files or calls inference.
    """
    from dataclasses import asdict
    submitted = _prepare_input(image, allow_unverified_input=allow_unverified_input)
    directory = Path(run_directory)
    payload, output = directory/'input.npy', directory/'results.npz'
    state = json.loads((directory/'tyger_state.json').read_text(encoding='utf-8'))
    worker = (Path(__file__).parents[1]/'execution/snraware_worker.py').read_text(encoding='utf-8')
    identity = {'runtime': asdict(runtime), 'input_payload_sha256': file_hash(payload),
                'worker_sha256': hashlib.sha256(worker.encode()).hexdigest()}
    fingerprint = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    if (state.get('fingerprint') != fingerprint or state.get('identity') != identity or
            state.get('remote_status') != 'Succeeded' or not state.get('run_id') or
            file_hash(output) != state.get('result_sha256')):
        raise ValueError('Saved SNRAware result identity, successful state or output hash mismatch')
    validation = json.loads((directory/'validation.json').read_text(encoding='utf-8'))
    if snraware_input_warning(image) and (validation.get('input_units') != image.units or validation.get('input_warning') != snraware_input_warning(image)):
        raise ValueError('Saved SNRAware input units/calibration warning mismatch')
    execution = validation['execution']
    if (execution.get('run_id') != state['run_id'] or execution.get('request_fingerprint') != fingerprint or
            execution.get('result_sha256') != state['result_sha256'] or
            execution.get('server_url') != runtime.server_url or execution.get('image') != runtime.image):
        raise ValueError('Saved SNRAware execution record mismatch')
    return _validated_result(image,submitted,payload,output,runtime,execution)
