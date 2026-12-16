# MaRLIS

MaRCoS Layer for Intelligence and Streaming is a desktop application for
low-field MRI sequence execution, scanner calibration and quality assurance.
It generates and previews Pulseq sequences and includes a MaRCoS acquisition
adapter. Configured acquisitions are recorded in binary MRD v2.

## Install and open MaRLIS

| Platform | Install | Open after installation |
| --- | --- | --- |
| Windows | [Install and Open MaRLIS.cmd](Install%20and%20Open%20MaRLIS.cmd) | **MaRLIS** in the Start menu or [Open MaRLIS.cmd](Open%20MaRLIS.cmd) |
| Linux (Ubuntu) | `bash ./install-marlis.sh` | **MaRLIS** in the Applications menu or `bash ./open-marlis.sh` |

See the [desktop setup guide](docs/desktop_gui.md) for requirements and scanner configuration.

## Authors, contact and licensing

MaRLIS was created by Teresa Guallart-Naval and Joseba Alonso.
For questions, contact [tguanav@i3m.upv.es](mailto:tguanav@i3m.upv.es).

The [MIT License](LICENSE) applies to original MaRLIS source code and
documentation. Third-party components retain their applicable terms. See the
[MaRCoS deployment notices](src/control_system/marcos/bundle/README.md),
[MaRGE notice](src/control_system/marcos/LICENSE-MaRGE)
and [REDEEM CORE provenance](src/snraware/vendor/README.md).
