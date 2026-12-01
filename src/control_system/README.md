# Control systems

Run commands from the repository candidate root with the Python environment
outside the shared folder. The common coordinator is `src/acquisition_run.py`.
It uses a controller to prepare a Pulseq sequence and receive complete ADC
windows. It can run the FID analysis from the windows of a successful run.

## Choose a controller and output location

Copy [`config/examples/run.toml`](../../config/examples/run.toml) to
`config/run.toml`. Set `[run].controller` to `marcos` or `example`.
The `nexus` name can be used after a Nexus adapter is registered.
The CLI reads the local file by default. `--config <path>` selects another
file and `--controller <name>` overrides the selection for one invocation.
A checkout without a local run file uses the example controller by default.

Set `[output].data_dir` to an absolute path on the acquisition PC or a path
relative to the repository root. The run example uses `data` for the
repository's `data/` folder. `experiment_name` is an optional label stored
in the MRD header. QA creates missing output directories before acquisition.
The CLI defaults to offline preparation. Passing `--mode run` starts an
acquisition with the selected controller, writes one binary MRD file and
reports its path. A failed run preserves the complete windows already received.

## Run the example without hardware

```powershell
python -m pip install -r requirements.txt
python -m pip install mrd-python==2.2.1
python -B src/acquisition_run.py --controller example --mode prepare
python -B src/acquisition_run.py --controller example --mode run
```

The example returns a deterministic synthetic complex FID. Use
[`example/adapter.py`](example/adapter.py) as a working reference.

## Configure MaRCoS for your scanner

1. Install the preparation and run dependencies. This stack was tested
   with Python 3.14.5 on Windows.

   ```powershell
   python -m pip install -r requirements-marcos.txt
   ```

2. Copy [`config/examples/scanner.toml`](../../config/examples/scanner.toml)
   to `config/scanner.toml`. Set Larmor, RF full scale, gradient
   full scales and shim offsets in its `[scanner]` table. This is the
   shared source of the accepted physical calibration.
3. Copy [`config/examples/control_system_marcos.toml`](../../config/examples/control_system_marcos.toml)
   to `config/control_system_marcos.toml`. Set the endpoint, board,
   FPGA clock, gradient driver parameters, RX convention and Pulseq timing.
   `--settings <path>` selects another controller settings file.
   `--scanner-profile <path>` selects another scanner profile. Keep both
   populated files local.
4. Set `controller = "marcos"` in `config/run.toml` and prepare the FID.
   The default mode is `prepare`, and never connects.

   ```powershell
   python -B src/acquisition_run.py --mode prepare
   ```

5. Before an authorized hardware run, ensure the compatible QA server
   and its matching FPGA are running. The
   [bundled artifacts](marcos/bundle/) are for the RP-122 board, with a
   160 MiB request cap and a 32 MiB reply buffer. The native initializer
   uses the controller TOML, OpenSSH and the bundle to initialize an
   idle board. It performs an active startup check. The GUI invokes
   the same entry point when you select **Connect to Red Pitaya**.

   ```powershell
   $env:PYTHONPATH = (Resolve-Path 'src').Path
   python -B -m control_system.marcos.ini_red_pitaya_streaming
   python -B src/acquisition_run.py --mode run
   ```

   The initializer accepts `--controller-settings <path>`. An optional
   positional directory selects a compatible set of artifacts and
   manifests. The bundled server listens on port `11111`.

MaRCoS supports rectangular RF with RX0 and equal ADC lengths and requested
dwells. Ordinary Pulseq trapezoids use the existing per-axis gradient
scales, static shim offsets and gradient latency compensation. Nominal
mV and `I-iQ` match the historical
receiver convention. The effective dwell comes from the quantized receive
clock. `shim_settle_us` specifies the minimum elapsed time from shim start
to the earliest TX/RX gate. The adapter only adds a lead when the
sequence and gate timing leave less than that minimum. Verify this value
and transmit gate timing on the actual scanner before accepting the path.
Any terminal server error marks the run failed. Software preparation and
simulated replies have been checked. The RARE desktop and MRD path was
checked offline. RARE on the physical scanner remains pending.

ADC-only programs run without shims or TX and use Normal decimation.
Spin echo projection also uses Normal decimation with the scanner's
calibrated gradients and shims. Programs with the explicit
`RFReferenceHzPerUnit = 1.0` marker use digital full scale directly. The
built-in Raw FID and Raw Spin Echo pass static XYZ offsets in
`ShimOffsets_mT_per_m`. These default to zero and use the scanner's
gradient scale for the conversion to hardware units. Raw and calibrated
programs share the same hardware frequency and receiver limits.

### Transfer settings from the historical streaming installation

Use the active values from your own installation. The arrays keep X, Y and
Z order. Use TOML array syntax, and evaluate any Python expressions before
copying their numeric values.

| Historical setting | TOML destination |
|---|---|
| `system_settings.larmor_frequency` | `scanner.larmor_hz` in Hz |
| `system_settings.rf_amp_max_hz` | `scanner.rf_full_scale_hz` in nutation Hz per normalized RF unit |
| `system_settings.gradient_full_scale_t_per_m` | `scanner.gradient_full_scale_t_per_m` in T/m |
| `system_settings.shim_offsets` | `scanner.shims_mt_per_m` in mT/m |
| Keyword arguments to `system_settings.system = pp.Opts(...)` | `[pulseq]`, with the same parameter names and units |
| `marcos_settings.rp_ip_address`, `port`, `grad_board`, `fpga_clk_freq_MHz` | `marcos.host`, `port`, `gradient_board`, `fpga_clock_mhz` |
| `gpa_fhdo_current_per_volt`, `grad_max_update_rate`, `gpa_fhdo_offset_time` | `marcos.gpa_current_per_volt`, `gradient_update_msps`, `gpa_channel_offset_us` |
| `tx_warmup`, `grad_delay`, `shim_start`, `end_buffer` | `marcos.tx_warmup_us`, `gradient_delay_us`, `shim_start_us`, `end_buffer_us` |
| `oversamplingFactor`, `decimation_factor`, `addRdPoints` | `marcos.oversampling`, `fir_factor`, `margin_points` |
| `cic_delay_points`, `decimation_mode`, `set_cic_shift`, `adc_phase_sign` | Same names under `[marcos]` |
| `adcFactor` | `marcos.adc_mv_per_unit` in nominal mV per normalized sample |

Use `shim_settle_us = 0.0` to reproduce the historical adapter's lead
calculation. A nonzero setting requests an additional minimum settling
interval. `socket_timeout_s` limits TCP connection establishment and
defaults to 30 seconds. Upload and ADC streaming use blocking I/O.
The historical `grad_raster` in microseconds corresponds to
`pulseq.grad_raster_time` in seconds. The sequence already includes its
own preparation delay. LNA gain belongs to receiver/noise configuration
when needed. Historical live display, display refresh and temporary
acquisition checkpoints belong to the GUI and writer integrations.

If you already prepared a combined MaRCoS TOML file, move the four
physical calibration entries from `[marcos]` to the new `[scanner]`
table. QA still accepts the old combined file by itself. When a separate
profile is present, QA rejects duplicate calibration sources.

`config/` holds the run selections, the shared scanner calibration
and the active controller configuration. `src/scanner/system_settings.py`
reads the calibration. The root `.gitignore` excludes local files and folders
in `config/` and keeps `config/examples/` available for Git. A local file
such as `config/control_system_nexus.toml` is covered by the same rule.

## Add another controller

Create `src/control_system/<name>/adapter.py`, add its configuration and
optional dependencies, and add a branch in [`registry.py`](registry.py).
The coordinator and sequence analysis use [`interface.py`](interface.py).
Use [`config/examples/control_system_custom.toml`](../../config/examples/control_system_custom.toml)
as a naming and layout example for your own configuration.

- Expose the scanner's Pulseq timing limits as `system`.
- Implement `prepare(sequence)` offline and return adapter-owned prepared
  data. Reject unsupported Pulseq events before starting hardware.
- Implement `run(prepared, on_window)`. Emit each complete ADC window once,
  in zero-based Pulseq ADC order. Use one complex array in time order and
  send the effective dwell in seconds. A controller can deliver windows
  during a run or after its acquisition call returns.
- Return a terminal `RunOutcome`. Mark a partial or unsuccessful acquisition
  as failed even if some windows reached the caller.
- Add offline tests for the adapter, timing, order and failure behavior.

The MaRCoS adapter uses the published client and Pulseq interpreter. The
waveform and streaming path was adapted from the project's internal
`pulseq_streaming/marcos_acquisition.py`. Receiver formulas come from MaRGE
via the project's `pulseq_streaming/receiver.py`. The
[`LICENSE-MaRGE`](marcos/LICENSE-MaRGE) notice accompanies the copied receiver.
Review redistribution rights for the QA adaptations before release.
