"""File-to-file reference worker. Run inside the authorized CUDA runtime."""

import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np


def digest_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_npy')
    parser.add_argument('output_npz')
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--model-sha256', required=True)
    args = parser.parse_args()

    import torch
    from tinker.toolbox.ai_denoising import apply_model
    from tinker.toolbox.ai_utils import load_scripted_model

    payload = Path(args.input_npy).read_bytes()
    volume = np.load(io.BytesIO(payload), allow_pickle=False)
    if volume.ndim != 3 or volume.dtype != np.complex64 or not np.isfinite(volume).all():
        raise ValueError('Expected finite complex64 input in (z,y,x)')
    if not torch.cuda.is_available():
        raise RuntimeError('This worker requires CUDA')
    with args.model.open('rb') as model_stream:
        model_hash = hashlib.file_digest(model_stream, 'sha256').hexdigest()
    if model_hash != args.model_sha256.lower():
        raise ValueError('Model checksum mismatch')
    model = load_scripted_model(str(args.model))

    original = volume.copy()
    xyz = volume.transpose(2, 1, 0)
    cutout = (64, 64, 16)
    overlap = (16, 16, 8)
    started = time.monotonic()
    prediction = apply_model(
        model, xyz, np.ones(xyz.shape, dtype=np.float32), scaling_factor=1.0,
        cutout=cutout, overlap=overlap, batch_size=2, device=torch.device('cuda'),
    )
    prediction = np.asarray(prediction)
    if prediction.shape != xyz.shape or not np.iscomplexobj(prediction) or not np.isfinite(prediction).all():
        raise ValueError('Model returned an invalid output')
    if not np.array_equal(volume, original):
        raise RuntimeError('Inference modified the submitted input')
    denoised = prediction.transpose(2, 1, 0).astype(np.complex64)
    if not np.isfinite(denoised).all():
        raise ValueError('Model output is out of range for complex64')
    metadata = {
        'input_payload_sha256': hashlib.sha256(payload).hexdigest(),
        'input_array_sha256': digest_array(original),
        'input_unchanged_by_apply_model': True,
        'model_sha256': model_hash,
        'torch_version': str(torch.__version__),
        'device': torch.cuda.get_device_name(0),
        'cutout': cutout,
        'overlap': overlap,
        'batch_size': 2,
        'scaling_factor': 1.0,
        'g_factor': 'unity',
        'seconds': time.monotonic() - started,
    }
    # Open the output explicitly so paths can point to Tyger buffer pipes.
    with Path(args.output_npz).open('wb') as output:
        np.savez_compressed(output, returned_original=original, denoised=denoised,
                            metadata_json=np.array(json.dumps(metadata)))


if __name__ == '__main__':
    main()
