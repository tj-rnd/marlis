# Desktop acquisition

## Windows launchers

From the repository folder, double-click **Install and Open QA GUI.cmd** on
first use or after the requirements change. It needs Python 3.14 and
installs into `%LOCALAPPDATA%\QA\gui-venv` on the current PC, outside
OneDrive. The installer keeps its terminal visible for installation and
startup output. It prepares the local configuration for opening the GUI
and previewing sequences. Once installed, double-click **Open QA GUI.wsf**
to open the application without a terminal. **Run** starts an acquisition.

## Ubuntu launchers

Use Ubuntu Desktop with Python 3.12 or newer and `venv` support. If needed,
install `python3-venv` with `sudo apt install python3-venv`. Run the installer
from the repository root.

```bash
bash ./install-qa-gui.sh
```

The installer creates a per-user environment outside the repository and
registers **QA Acquisition** in the Applications menu. It prepares the
same local configuration as the Windows installer. Run the installer
again after moving the checkout or updating its requirements. Repeat
any GUI options you want to keep in the menu shortcut.

### Test without a scanner

1. Use a fresh checkout with no MaRCoS deployment and run the installer.
2. Run `bash ./open-qa-gui.sh --help` in a terminal to check the entry point.
3. Open **QA Acquisition** from the Applications menu. The window should
   open without a terminal, with `data/` as the default output directory
   on first use and **Run** disabled while the scanner is unavailable.

If the menu launch fails, run `bash ./open-qa-gui.sh` in a terminal to see
its output. To set the menu shortcut for an authorized MaRCoS deployment,
rerun `bash ./install-qa-gui.sh --deployment-directory /path/to/deployment`.

## Manual launch

Use a Python environment outside the shared project folder. From the
candidate root in PowerShell, with that environment active:

```powershell
python -m pip install -r requirements-gui.txt
python -I -B src/gui/setup_config.py
$env:PYTHONPATH = (Resolve-Path 'src').Path
python -B -m gui
```

The GUI uses PySide6 Qt Widgets and PyQtGraph. It reads the MaRCoS
controller choice and the default output directory from `config/run.toml`.
Both installers and the manual setup command create missing
`config/run.toml` and `config/control_system_marcos.toml` from
[the examples](../config/examples/), with MaRCoS selected. They preserve
existing local configuration. For calibrated previews and acquisitions,
fill in the scanner profile and controller settings for your equipment.
`--config`, `--controller-settings` and `--deployment-directory` accept
absolute paths or paths relative to the repository root.

The setup panel sits above the **Category**, **Sequence / routine** and
**Run** controls. **View scanner parameters** displays the active
profile path and the current calibration with units in a read-only dialog.
The default profile is shown as `config/scanner.toml`.
Larmor frequency appears in MHz with up to six decimal places. Other
values show up to four decimal places in their existing units. The
display formatting preserves the stored precision.
**Save data to…** shows the active destination beside the button and opens
a directory picker. Use **New Folder** to
create a directory in the displayed location, then select it. The chosen
folder takes precedence over `output.data_dir` for desktop runs and is
remembered in local desktop preferences. Relative paths in `output.data_dir`
start from the repository root. The desktop displays and remembers folders
inside that root by their relative paths. For an external folder it uses
the full path. The run example selects `data/` in the repository.
An empty `output.data_dir` also selects that folder in the desktop app.
The GUI creates it when selected at startup. Git ignores `data/` and the
local run configuration.

## Connect to Red Pitaya

On startup the GUI briefly checks over SSH whether the expected QA MaRCoS
executable is running. **MaRCoS server running** means the process path
and executable checksum match the local deployment. **MaRCoS initialization
needed** means the expected process or checksum is missing. **MaRCoS status
unavailable** means the check could not determine the state. The probe times
out after four seconds and leaves the server and FPGA alone. It checks the
process identity. Board and FPGA operation are covered by initialization and
hardware acceptance.

With the board connected and idle, select **Connect to Red Pitaya**. QA runs
the existing MaRCoS initializer, which starts or restarts the server, reloads
the FPGA and performs an active startup check. The status changes to
**MaRCoS ready** on success. Hover over the status to see the initializer's
output. **Run** becomes available for a supported workflow after the status
check finds the expected server or initialization succeeds. **Run** stays
disabled during a board action, during an acquisition and when board
readiness is unconfirmed.

In the QA workspace, the default deployment source is the existing
`References/pulseq_streaming` directory. In a separate checkout, launch QA
with `--deployment-directory` followed by the path to an authorized local
deployment with its own initializer, settings and board artifacts. Its
`marcos_settings.py` must specify the same host and port as the QA MaRCoS
configuration. The GUI verifies that match before starting the initializer.

## Run a workflow

The parameter pane opens on **Custom**. Select **Category** and
**Sequence / routine** on the same row, edit the parameters, then select
**Run**. Each workflow opens with the inputs
from its last run that received a complete ADC window. On first use it
shows the built-in defaults. The inputs are stored in local desktop
preferences and restored after reopening the GUI. Edits alone are
discarded when switching workflows.
The **Calibration** and **QA** labels appear next to the selector for
applicable workflows. RAPID carries both labels.

Use **Save preset…** at the right of the **Custom** tab row to give the
current inputs a name. **Saved** shows preset names and estimated scan
times for the selected sequence or routine.
Use the same selectors in either tab to change the sequence. Select a
preset and use **Run** or **Add to queue** to use its inputs and the active
data destination. **Copy to Custom** opens an editable copy.
**Delete…** asks for confirmation before removing the selected
preset file. The list reloads when you open **Saved**, change the sequence,
or delete a preset. Each preset lives in a TOML under [params/](../params/).
External Pulseq paths in presets are relative to the project folder.

Select **Import from MRD…** at the right of the **Saved** tab row to open
an acquisition’s inputs in **Custom**. Import requires a supported
workflow identifier. Desktop MRDs preserve the original form values.
When a supported file lacks a form snapshot, the GUI fills inputs it can
read from the header and highlights inputs that still need review. **Use
defaults** explicitly fills highlighted fields that have built-in values.
Use **Save preset…** to keep the draft. For External Pulseq, select the
original `.seq` file. The GUI checks its contents against the hash recorded
in the MRD.

| Category | Available to run in the GUI | Listed with Run disabled |
| --- | --- | --- |
| FID | FID, Find Larmor, Shimming, Rabiflops, Raw FID | |
| Spin Echo | Spin echo, Find Larmor, Shimming, Rabiflops, Raw spin echo | |
| Spin Echo 1D | Spin echo projection, Gradient efficiency | |
| RARE | RARE, RARE echo train | |
| DWI | DWI, DWI echo train, ADC Map, RAPID | |
| Maps | SPDS B₀ map | |
| Fast calibration | spgr | |
| Noise | Noise, Noise Profile | |
| External | Pulseq file, Pulseq folder | |

Select **Preview sequence** next to **Run** to plot one TR from the
current Custom inputs or selected preset in Saved. Imaging workflows
start at the first imaging TR. The selectors show the available TR types
and let you browse the planned amplitudes, directions, axes or timings
where applicable. Adaptive calibrations show the initial acquisition.
The diffusion plots shade the preparation. Rabiflops uses the
accepted transmit scale in the local scanner profile.

Raw FID and Raw Spin Echo take **Shim offsets (mT/m, XYZ)** for each run.
The default is `0, 0, 0`. The entered offsets apply to the acquisition and
are recorded in its MRD. The scanner profile stays separate.

For an external Pulseq file or folder, select the starting block and a
span of up to 32 blocks. The plot time begins at the selected block.
**Full TR** or **Full segment** restores the full time range after
zooming. Preview uses the local MaRCoS Pulseq settings. The viewer can
open with the scanner disconnected and during an active acquisition.

Select **Overlay traces** to compare RF, Gx, Gy, Gz and ADC on one plot.
Each trace is scaled to its own peak. Click a legend sample to hide or
show the trace. **Separate traces** restores the physical scales, and
switching views keeps the time zoom.

Under **Spin Echo 1D**, **Gradient efficiency**
offers a separate summary for each selected axis after completion.
Each summary stacks the iteration profiles on linked position axes.
The segment on each profile marks the measured distance in millimetres.

The read-only panel below the input fields shows estimated Pulseq time,
requested bandwidth and ADC window duration. The diffusion workflows
also show the nominal preparation b for each configured weighting.
RARE and diffusion estimates count the echo trains in the selected phase
encoding plan and include dummy scans, averages and receiver noise windows.
Hover over the BW or acquisition time value to see its effective value
when available for the selected result.
Shimming computes its trial count from
the start range, end range and reduction factor. Preparation, transfer, MRD
writes and analysis add time. The progress bar follows received ADC
windows or shimming trials. **Elapsed** starts during preparation.
**Remaining** estimates the programmed scan time and includes pending
steps of a routine. **Preparation** shows the accumulated time spent
preparing acquisition programs.

Select **Acquisitions** and use the slider to review individual Find Larmor
iterations, shim trials or RF amplitudes. The slider follows new results
while it is at the latest entry.
Complex acquisition traces, spectra and 1D projections overlay
**Magnitude**, **Real** and **Imaginary** using the same legend in the
live view and the MRD viewer.
At completion, FID Rabiflops opens **Fit**, and Spin Echo Rabiflops opens
**Summary**. Both shim searches open **Peak magnitude**. The **Linewidth
(FWHM)** view shows spectral width in Hz, measured inside the selected
peak band for FID and across the echo spectrum for spin echo. A missing
half-height crossing leaves a gap in the linewidth plot.

Shimming starts from the offsets in the scanner profile. Sweep percentages
refer to digital amplitude. **Save to scanner profile** accepts a valid
proposal explicitly, whichever result view is selected.

RARE and DWI open the central image plane and let you switch between **Image**
and **K-space (log)**. Use the slider to browse image slices or second
phase-encoding planes. K-space spans 60 dB relative to the selected
plane peak. Smaller runs show zero-filled previews during reception.
Larger runs show receive progress and render the final result. The GUI
reconstructs the final volume from one saved MRD. The optional custom
RARE phase mask accepts a JSON array of binary rows ordered by
second and first phase encode. Enter a single refocusing angle or a
comma-separated list with one angle per echo.

DWI runs one diffusion weighting and direction at a time. Its MRD
includes the nominal per-line diffusion encoding and echo times.

### SNRAware

Use the **SNRAware** checkbox next to the sequence selector for 3D
RARE, DWI, ADC Map and RAPID. It starts checked for RARE, DWI and ADC
Map and unchecked for RAPID. It requires at least two samples along
each phase axis, 16 readout samples and a matching acquired noise
window. Four or more such windows enable a separate held-out
normalization check when the fit is valid.

The original image appears at acquisition completion. SNRAware
processes the volume in the background with the existing Tyger TEP CLI
session. As the predictions become available, the original magnitude
appears on the left and the denoised magnitude on the right with one
slice slider. Select **QC** to inspect normalization and denoising.
ADC Map and RAPID also compare maps calculated from the respective raw
and denoised volumes. RAPID's calibration proposal uses the raw volumes.
At the end of post-processing, QA saves the processed images in the
same acquisition MRD. Open that file from **Acquisitions** to review
the comparison across sessions. The separate QC file goes in
`qc_snraware/<acquisition>_snraware_qc.npz` inside the acquisition folder.
Previously saved reports in `qc` can still be opened.
The comparison shows **QC unavailable** if that file cannot supply
the saved report.

The [SNRAware package](../src/snraware/README.md) includes the runtime and
Tyger profile. The operator uses the `tyger` CLI on PATH with an authenticated
session on the configured Tyger TEP service. Set `QA_SNRAWARE_CONFIG` to
the path of an alternate local Tyger profile when needed. Relative paths
start from the repository root.
Tyger data and run state go to the user-local QA state directory or
the path in `QA_SNRAWARE_STATE_DIR` on the same filesystem as the system
temporary directory.

### RAPID calibration

After running RAPID, select **Relative gradient correction** in the
result selector. Choose **Hold X fixed**, **Hold Y fixed** or **Hold Z
fixed** to compare the saved and proposed gradient full scales. The
selector starts without a choice. Select **Save to scanner profile**
to apply the chosen values at full precision. If the profile changed
since the run, acquire again with the updated profile. The fit remains
exploratory and the held axis supplies the absolute reference.

Rabiflops, shimming and Find Larmor write one grouped MRD per run. All Find Larmor
slider positions belong to the same file. Standalone FID and Spin Echo
write one MRD per acquisition. A typical filename is
`fid_20261125_153045.mrd`. The time is local to the acquisition PC and
recorded to the second. If the name already exists, QA adds a numbered
suffix.

Find Larmor defaults to `-1` in the MaRCoS GUI, following the existing
`pulseq_streaming` receiver convention. For a receiver with a different
verified convention, launch the GUI with `--spectrum-to-rf-sign 1`.
After the final acquisition, review the
measured residual alongside the saved and proposed frequencies. Select
**Save to scanner profile** to accept the proposal. This updates the
profile used for the run. If the file has changed since it was loaded,
acquire again using the updated profile.

The desktop smoke checks use an offline controller and temporary MRD and
TOML files. They do not establish hardware timing or calibration validity.

## Session acquisitions and execution queue

**Acquisitions**, below the progress bar, lists MRDs in the selected save
folder. Double-click a row to review it in a
separate window while an acquisition continues. Running and interrupted
files show the data that can already be reconstructed. Use **Refresh**
in the viewer to read additional received data. The viewer refreshes
automatically when its displayed run finishes in this GUI.
The viewer shows general file information for unrecognized sequence identifiers.
Drag the divider below the progress bar to resize the session tabs.

While a run is active, edit the form for the next run and select **Add to
queue**. **Queue** lists the active and pending runs and lets you remove
a pending entry. Each entry keeps its parameters, save folder and pause
setting. It loads the accepted scanner calibration when it starts.

The tick inside **Calibration** pauses the queue when a completed run
has a proposal to review. It is checked by default. Clear it before
submitting a run to let the queue continue automatically. Use **Save to
scanner profile** or **Continue without saving** to release a calibration
pause. An interrupted acquisition pauses pending runs until you select
**Resume queue**.

**Queue** keeps failed and stopped runs for the current desktop session.
Hover over the status to see what happened. The output shows **No MRD**
if the writer never opened a file. If an MRD exists, double-click
the row to review the available data.
Use **Clear interrupted** to remove the failed and stopped rows from
the queue. Saved files remain available in **Acquisitions**.

New desktop MRDs record the scanner calibration used at the beginning
of the run and any completed proposals. The history viewer can compare a
recorded or recoverable proposal with the current profile. Select the
proposal and explicitly save it when the controller is idle. The viewer
also shows the archived baseline through **Acquisition calibration**
when it is available. Older files may offer plots without a recoverable
proposal.
