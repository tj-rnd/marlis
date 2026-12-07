# MaRCoS deployment files

The bundle contains one MaRCoS 1.0.7 server for 32-bit ARM hard-float
Linux and the existing Red Pitaya RP-122 FPGA files. Both Whole upload and
TX streaming use the same server binary on port 11111. The launcher passes
`--experimental-tx-streaming-gpa-fhdo` only for an opted-in GPA-FHDO
profile. The server advertises the `TXS2` wire protocol in that mode.
The default legacy request limit is 160 MiB and the reply buffer is 32 MiB.

The [server manifest](server/manifest.json) records the source commit,
build inputs and SHA-256. The binary was built from an unmodified Git
archive of [MaRCoS commit 9fe64d1](https://github.com/marcos-mri/marcos/commit/9fe64d1a2587833ee44e432c77ae4378fe76d530)
using Zig 0.15.2. The target was `arm-linux-musleabihf` with
`-mcpu=cortex_a9`, `-O3` and `-Wall -Werror`. MPack was compiled as C11.
The server was linked as C++17 with `-static -pthread -Wl,--strip-debug`.
The build generated `version.hpp` from the upstream template and
`server/VERSION`. Hardware qualification is pending.

The [FPGA manifest](marcos_bitstreams/source_manifest.json) records each
firmware file and its hash. The FPGA files match the reviewed upstream
MaRCoS extras byte for byte.

The [server license](server/LICENSE) and [FPGA license](marcos_bitstreams/LICENSE)
accompany the artifacts. The server links MPack and the Zig 0.15.2
runtime components statically. Their license texts are in
[server/licenses](server/licenses/). The MPack text was extracted from
the vendored MPack 1.0 amalgamation. The Zig, musl, libc++, libc++abi and
libunwind notices come from the corresponding files at the
[Zig 0.15.2 tag](https://github.com/ziglang/zig/tree/0.15.2).
