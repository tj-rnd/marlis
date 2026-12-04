# SNRAware with REDEEM CORE dev40

MaRLIS runs SNRAware for eligible 3D RARE, DWI, ADC Map, RAPID, T1 Map and T2 Map
acquisitions. Its Windows and Ubuntu installers install REDEEM CORE
0.1.0.dev40 into the MaRLIS Python environment. The
[bundled wheel](vendor/README.md) is shipped with the MaRLIS checkout.
For manual setup, run the usual `python -m pip install -r requirements-gui.txt`
from the checkout root. Run the installer again to update an existing
MaRLIS environment.

Open **Compute resources…** after the output folder in the setup bar. Choose
an enabled Tyger or SSH SNRAware tool from the same machine-local
catalogue used by REDEEM Desktop. MaRLIS also offers **Default Tyger
profile**, which uses the existing Tyger TEP deployment and current
Tyger CLI sign-in. `QA_SNRAWARE_CONFIG` optionally points to an
alternate Tyger JSON profile. Manage saved tools, users and access in
REDEEM. MaRLIS reads the catalogue and uses the selected binding in its
post-processing worker. Opening the selector makes no remote calls.

REDEEM CORE calculates the matched-noise normalization and QC. SNRAware
receives a complex normalized volume in REDEEM's geometry. The returned
array and the Q-corrected input are mapped to the native MaRLIS axes.
The comparison and MRD include **Raw**, **Q-corrected**, and
**SNRAware**. ADC and relaxometry comparisons fit and store a map for each stage.
MaRLIS stores REDEEM QC separately under `qc_snraware`.

The default local run cache is `%LOCALAPPDATA%/QA/snraware/redeem-dev40`
on Windows. Set `QA_SNRAWARE_STATE_DIR` to use another user-local
directory. Install, configure and authorize compute resources separately
on each computer.
