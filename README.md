# MaRLIS

MaRCoS Layer for Intelligence and Streaming is a desktop application for
low-field MRI sequence execution, scanner calibration and quality assurance.
It includes Pulseq sequence generation and previews, a synthetic controller
for offline examples, and a MaRCoS acquisition adapter. Configured acquisitions
are recorded in binary MRD v2.

## Control systems

The [controller guide](src/control_system/README.md) explains how to run the
example, configure MaRCoS, prepare a FID offline and add another controller.
Copy the applicable [configuration examples](config/examples/) into `config/`.
`run.toml` selects the controller and the acquisition output directory.
`scanner.toml` holds the shared calibration.
`control_system_marcos.toml` holds the MaRCoS-specific settings.

## Python dependencies

Use a Python environment outside the shared folder. The current versions
were tested with Python 3.14.5 on Windows.

| Workflow | Install from the candidate root |
| --- | --- |
| Sequence generation, analysis and the example controller | `python -m pip install -r requirements.txt` |
| MaRCoS preparation and controller support | `python -m pip install -r requirements-marcos.txt` |
| Acquisition with MRD output, including CLI run mode | Add `python -m pip install mrd-python==2.2.1` to the selected setup |

## Source layout

| Directory | Responsibility |
| --- | --- |
| `src/sequences/` | Pulseq acquisitions and related workflows grouped by sequence family |
| `src/sequences/fid/` | Calibrated and raw FID, Find Larmor, Rabiflops, and shimming |
| `src/gui/` | Desktop acquisition screen and workflow presentation |
| `src/control_system/` | Controller contract and hardware adapters |
| `src/scanner/` | Scanner profile definitions and loading |
| `src/mrd_io/` | Common MRD ADC records, run closure and reader |
| `src/mrd_io/workflows/` | MRD bindings for sequence-specific acquisition and analysis |
| `src/snraware/` | SNRAware runtime, Tyger profile, desktop post-processing and image/QC storage |

Modules in a family can share builders and analysis within that family.

## Desktop GUI

On Windows, double-click [Install and Open QA GUI](Install%20and%20Open%20QA%20GUI.cmd)
for first-time setup. Use [Open QA GUI](Open%20QA%20GUI.wsf) to start it without a terminal.
On Ubuntu, run `bash ./install-qa-gui.sh`, then open **QA Acquisition**
from the Applications menu. [Ubuntu setup and test](docs/desktop_gui.md#ubuntu-launchers)

See [Desktop acquisition](docs/desktop_gui.md) for installation, launch,
estimates, acquisition progress and Find Larmor profile acceptance.
See [SNRAware](src/snraware/README.md) for Tyger TEP access and the
bundled post-processing runtime.

## FID

Put this folder's `src/` on the Python import path to use `sequences.fid`.
Sequence modules live in `src/sequences/`, controllers in
`src/control_system/` and the scanner profile reader in `src/scanner/`.
The CLI currently selects the FID workflow. `run_acquisition` accepts a
Pulseq sequence from its caller and delegates supported events to the adapter.

- `build_fid(system=..., **parameters)` takes a `pypulseq.Opts` instance from
  the caller, validates timing and returns a `pypulseq.Sequence`. Write the
  sequence with its `write()` method when a `.seq` file is needed. Set `tx_phase_deg`
  to change the RF phase for every scan, including dummy scans. It defaults
  to zero degrees. ADC phase offsets remain zero. Check the scanner profile
  and RF settings before using any generated sequence on hardware. The FID
  includes a fixed 600 µs preparation delay before each RF block. The adapter
  applies the hardware shim settings.
- `analyze_fid(windows, dwell_s=...)` takes useful complex ADC samples from
  one RX channel in `[scan, sample]` order and the effective dwell in seconds.
  It returns the complex mean signal, time axis, complex FFT, frequency axis
  and spectral FWHM in Hz. FWHM is NaN when either crossing cannot be resolved.
  Preview analysis can use a subset of complete scans. Run completion and
  window identity are the caller's responsibility.

The same analysis can process live windows and windows read from a saved MRD.
Scanner-specific preparation and receiver processing belong in the adapter.
For a separate project, copy `src/sequences/fid/fid.py` and import
`build_fid` and `analyze_fid` from it with NumPy and PyPulseq installed.
Supply the target controller's Pulseq timing limits and pass the returned
sequence to its runner. Feed the runner's complex samples and effective
dwell to `analyze_fid`.

In `--mode run` the coordinator saves one `.mrd` under `[output].data_dir`
and reports its path. Missing directories are created before acquisition.
Automatic filenames use the Pulseq sequence name and the local time to the
second. A failed run keeps the windows
received before the failure. Offline preparation produces no acquisition file.

## Raw FID

`sequences.fid.fid_raw.build_fid_raw()` builds a FID with an explicit
percentage of digital RF full scale and records its nominal 1 Hz RF
reference in the sequence. The raw and calibrated FID builders each
contain their own RF, block assembly and timing checks. Raw FID and
Raw Spin Echo accept `shims_mt_per_m=(0.0, 0.0, 0.0)` in XYZ order.
The builders record the requested offsets in `ShimOffsets_mT_per_m`.
MaRCoS applies them for that run, independently of the profile offsets.
The desktop MRD records the entered values and the applied offsets.
The working frequency is scanner Larmor plus the entered offset. Use
`sequences.fid.analyze_fid()` for the received samples.

## Find Larmor

`sequences.fid.find_larmor` uses the FID builder with a 1 s TR, 1000 samples
and a 25 µs dwell by default. `build_find_larmor(system=..., freq_offset=...)`
requests a common RF and ADC frequency offset in Hz relative to the
controller's carrier.

`analyze_find_larmor(windows, dwell_s=..., effective_rx_frequency_hz=...,
spectrum_to_rf_sign=...)` returns the FID, the strongest FFT bin and a
proposed Larmor frequency for one acquisition. Use the actual receive
frequency and dwell. The sign is +1 if a higher physical resonance gives
a positive FFT offset and −1 if it gives a negative offset. A zero spectrum
cannot produce an estimate. Applying the result to a scanner profile is a
separate calibration action.

`sequences.fid.find_larmor.run_find_larmor()` calls a supplied acquisition function
at least twice. Each working frequency is an offset from the
controller's configured carrier. It proposes the frequency used in the
final acquisition and reports the residual for review. The caller
provides the receiver's spectrum sign. Saving requires operator acceptance.

## Rabiflops

`sequences.fid.rabiflops.build_rabiflops()` creates one
continuous Pulseq acquisition with ordered RF amplitudes in nominal
nutation Hz. `sequences.fid.rabiflops.run_rabiflops()`
builds that plan from digital amplitude percentages using the supplied
controller RF scale. It returns the acquired
windows and, for a completed run, the phase-corrected spectral integrals
and Rabi fit. A fitted 90° amplitude within the measured fit range can
produce a proposed RF scale for review.

Use `mrd_io.workflows.rabiflops_mrd.run_rabiflops_mrd()` to save the RF-specific analysis
inputs and run the final fit after reopening the file.

## FID shimming

`sequences.fid.shimming.build_shimming()` builds the FID used for each XYZ
measurement. `analyze_shimming()` scores the dwell-scaled spectral peak.
`run_shimming()` takes the initial offsets and search ranges in mT/m.
It tests smaller steps along each axis and reacquires the best setting.
Its acquisition callback receives the sequence and candidate offsets and
returns `(samples, dwell_s, status)`. Accepting and saving a proposed
setting is a separate action.

Use `mrd_io.workflows.shimming_mrd.run_shimming_mrd()` to write a single MRD for the whole
search. Supply a new destination and a controller factory that applies
each trial's temporary XYZ offsets. `read_shimming_mrd()` groups the saved
windows by trial and recovers the role, offsets and effective dwell.

## Spin echo

`sequences.spin_echo.spin_echo` builds a gradient-free echo with refocusing
at TE/2 and the ADC centered at TE. Both transmit phases are editable.
The family also provides raw transmit amplitudes, Find Larmor, Rabiflops
and XYZ shimming. Echo RF and shim calibration use the measured
time-domain echo peak.

Use the common acquisition coordinator for the basic echo, and
`mrd_io.workflows.spin_echo_rabiflops_mrd.run_spin_echo_rabiflops_mrd()` or
`mrd_io.workflows.shimming_mrd.run_shimming_mrd()` for the corresponding calibration files.
MaRCoS runs Raw spin echo with independent digital RF percentages for
excitation and refocusing, using the same frequency and shim rules as Raw FID.

## Spin echo 1D

`sequences.spin_echo_1d.spin_echo_1d` builds a projection along X, Y or Z.
`sequences.spin_echo_1d.gradient_efficiency_1d` uses that projection to
estimate gradient scales from a phantom of known length. The routine
returns a proposal for review.

`mrd_io.workflows.spin_echo_1d_mrd` records a projection or a whole calibration in one file.
The MaRCoS desktop runs the projection and reconstructs the result from MRD.
Select **Spin Echo 1D → Gradient efficiency** for calibration. Enter the
phantom length in cm and select the axes. Enter one length for all axes
or three lengths in XYZ order, such as `7,6,7`. The completed result shows
one plot per selected axis. Each plot overlays the profiles and measured
widths for that axis, with a separate colour for each acquisition. The proposed XYZ full scales appear after a valid width has
been found for every selected axis. **Save calibration** applies the
proposal to the scanner profile. All trials share one MRD, which retains
any windows received before an interruption.

## Receiver noise

The desktop acquires Noise and Noise Profile without RF or gradients
and uses Normal decimation. Noise displays the real-channel trace and
magnitude spectrum for the selected scan, along with RMS (2σ of the real
channel), the Johnson reference and RMS/Johnson. The editable LNA gain
defaults to 36 dB and enters the Johnson calculation. Historical views
use the gain recorded in the MRD. Noise Profile displays the spectral scatter and its
polynomial fit. Both write the received windows and analysis inputs to MRD.

## SPGR fast calibration

Select **Fast calibration → spgr** to acquire the X, Y and Z projections.
The first result selector opens the projection, flip-angle estimate,
shim correction or steady-state check. The second selects the scanner
axis. All ADC windows share one MRD. The saved run can be browsed again
in **History**.

SPGR uses the configured spectrum-to-RF sign. A resolved result offers
RF full scale and shim offsets for review through **Save to scanner profile**.

## External Pulseq files

Select **External → Pulseq file**, browse for a `.seq` and enter its
scan count. Each scan runs the full file once. To queue a folder, use
**External → Pulseq folder**, browse for the folder and review the scan
count for each file before adding them to the queue. A folder queues one
job per `.seq` directly inside it.

One MRD per job stores all complete ADC windows from every scan, their
effective dwell, their scan and window indices, and the name and SHA-256
of the source file. Keep your original `.seq` for reuse. Browse the
signal and FFT of each window during acquisition and from **History**.
From Python use `mrd_io.workflows.pulseq_file_mrd.run_pulseq_file_mrd()`
and `read_pulseq_file_mrd()`.

## RARE

`sequences.rare.rare.build_rare()` returns a basic nonselective Cartesian
RARE plan with a Pulseq sequence, sampling mask and ADC window order.
Select **RARE** in the desktop GUI to run the plan on MaRCoS with ordinary
trapezoids. The programmatic entry points are
`mrd_io.workflows.rare_mrd.run_rare_mrd()` and `reconstruct_rare_mrd()`.
The MRD includes the nominal k-space vector of each image sample.

## DWI

`sequences.dwi.dwi.build_dwi()` builds one image acquisition at a selected
PGSE gradient magnitude and physical XYZ direction, using the shared RARE
readout. `mrd_io.workflows.dwi_mrd` writes one file per acquisition and
can reopen the reconstructed image and nominal per-line diffusion table.
The desktop **ADC Map** workflow acquires a series with editable gradient
amplitudes in mT/m and one direction. Both DWI forms update the nominal
preparation b estimate while inputs are edited. ADC Map adds each completed DWI to the result
selector and appends an ADC map after the complete series. The raw
series and its diffusion settings share one MRD.

DWI starts with one receive-only noise window by default. ADC Map repeats
that noise acquisition for each weighting. Both store noise readouts
with the MRD noise flag. **Noise windows** controls the count.

## Echo-train diagnostics

**RARE echo train** is in the RARE category and **DWI echo train** is in DWI.
Both acquire repeated echo trains. DWI adds a diffusion preparation before
the train. The result selector opens on **Centre phase**, with one curve
per repetition. It also offers centre magnitude and the individual echoes
in magnitude and wrapped phase. The individual-echo views can browse
repetitions, and the center views use a complex mean of five ADC samples by
default. The same plots are available in **History**.

Each run saves one MRD with its received ADC windows and nominal echo times.
To use the workflows in Python, pass the Pulseq sequence from
`sequences.rare.rare_echo_train.build_rare_echo_train()` or
`sequences.dwi.dwi_echo_train.build_dwi_echo_train()` to
`mrd_io.workflows.echo_train_mrd.run_echo_train_mrd()`. Reopen the windows
with `read_echo_train_mrd()` and analyze them with
`sequences.rare.echo_train_analysis.analyze_echo_train()`.

## RAPID

Choose **DWI → RAPID**. The default protocol acquires the starting reference,
three amplitudes (4, 8 and 12 mT/m) in each of the twelve XYZ directions, and
the ending reference. The form previews nominal preparation b. The result
selectors show each acquired volume at its nominal central-line b. A
preliminary directional ADC map becomes available while the next acquisition
runs. The complete series updates these maps with the shared interior mask.

A complete run adds selectable figures for directional signal decay,
linearity, spatial uniformity, axis agreement and relative gradient correction.
The correction plot shows three exploratory scale scenarios with one fixed
axis each. Figures are generated in the acquisition worker after the MRD is
saved. The entire run writes a single MRD v2 with raw complex windows, noise,
trajectory, direction, weighting and reference metadata. Incomplete runs keep
the received windows. Use `mrd_io.workflows.rapid_mrd.read_rapid_mrd(path)` to
recover the volumes and, for complete runs, the shared-mask analysis. Use
`sequences.dwi.rapid.fit_relative_gradient(analysis)` for the optional
relative scale calculation.

## SPDS B₀ map

Choose **Maps → SPDS B₀ map** to acquire two single-point images at different
RF-to-sample delays. Select Image A, Image B or the final field map.
For either image, use the second selector to switch between magnitude
and phase in radians. The map
shows signed field offsets relative to the receive carrier. The colour bar
is in µT and the stored map is in T. Axes and slice positions are in millimetres. With Z matrix size 1 the image is
an XY projection. A larger Z matrix encodes a volume.

One MRD v2 holds the two raw acquisitions, complex images and the float
field map on the native grid. The map has no polynomial fit. Masked voxels
are NaN. Reopen the file in the acquisition history, or read it with
`mrd_io.workflows.spds_mrd.read_spds_mrd(path)`. An interrupted run keeps
the available raw windows and any completed image.

## Using the calibration modules independently

The FID family exposes sequence builders, numerical analysis and
acquisition routines. Use the builders and analyzers directly when
acquisition is handled elsewhere. Each `run_*()` routine takes an
acquisition callable. Find Larmor uses ordered windows and
an outcome with the effective receive frequency. Rabiflops accepts
a plain `(samples, dwell_s, status)` tuple. Here `samples` has axes
`[window, sample]` in ADC order, `dwell_s` is the common effective dwell
in seconds, and `status` is `"completed"` or `"failed"`.

In QA, bind the common coordinator to the selected controller:

```python
from functools import partial
from acquisition_run import run_acquisition
from run_settings import load_run_settings

acquire = partial(run_acquisition, controller, settings=load_run_settings())
```

Pass `acquire` and `system=controller.system` to Find Larmor. For Rabiflops,
get the coordinator result and return its ordered sample rows, common
effective dwell and status in the tuple above. Also pass
`rf_full_scale_hz=controller.rf_full_scale_hz` and the permitted transmit
percentage. A different backend can implement the same callback.
The desktop calls `run_find_larmor_mrd()` to write one MRD for the entire
Find Larmor search. It stores ADC samples and exact dwell for each
iteration, together with the run identity and completion status.
The Rabiflops MRD entry point also supplies the inputs needed to replay its fit.

