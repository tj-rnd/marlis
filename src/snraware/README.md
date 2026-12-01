# SNRAware in QA

The QA desktop uses this package for SNRAware post-processing of 3D
RARE, DWI, ADC Map and RAPID. A checkout of the QA candidate can run this
path with the desktop Python dependencies and a `tyger` CLI on PATH.
Sign in to the configured Tyger TEP service with an account that can
submit runs and access the configured inference resources.

The bundled [Tyger profile](tyger_329m.json) selects the QA deployment
and identifies the checkpoint to verify remotely. An alternate profile
can be supplied through `QA_SNRAWARE_CONFIG` with an absolute path or a
path to a local JSON file relative to the repository root. If an earlier setup used
`QA_SNRAWARE_REFERENCE_DIR` for a custom profile, point
`QA_SNRAWARE_CONFIG` to that profile's JSON file. Authentication
remains in the Tyger client. The model
weights are served in the configured remote environment.

`QA_SNRAWARE_STATE_DIR` optionally selects a local folder for Tyger
inputs, outputs and resumable run state. Keep it on the same filesystem
as the system temporary directory. On Windows it defaults to
`%LOCALAPPDATA%/QA/snraware`. The desktop saves processed image series
in the acquisition MRD and stores QC under `qc_snraware` in the
acquisition folder.

## Source

The runtime uses the REDEEM modules supplied with the QA TGN
normalization and denoising example. The
[source manifest](runtime/source_manifest.json) records the upstream
paths and transferred hashes. The QA packaging retains the transfer's
reconstruction initializer and PyTorch worker script for the remote
image. The deployment profile includes service, container and
checkpoint identifiers and uses the operator's Tyger session.
External distribution of the transferred sources and deployment
profile remains subject to the QA provenance review.
