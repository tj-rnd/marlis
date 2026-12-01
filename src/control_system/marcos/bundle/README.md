# MaRCoS deployment files

The bundle contains the MaRCoS 1.0.7 server for 32-bit ARM hard-float
Linux and its matching Red Pitaya RP-122 FPGA files. The server build
separates the 160 MiB request limit from the 32 MiB reply buffer.
The [server manifest](server/manifest.json) records the artifact,
input source hashes and build adaptation. The [FPGA manifest](marcos_bitstreams/source_manifest.json)
records each firmware file and its hash. The FPGA files match the
reviewed upstream MaRCoS extras byte for byte.

The [server license](server/LICENSE) and [FPGA license](marcos_bitstreams/LICENSE)
accompany the artifacts. The server links MPack and the Zig 0.15.2
runtime components statically. Their license texts are in
[server/licenses](server/licenses/). The MPack text was extracted from
the vendored MPack 1.0 amalgamation. The Zig, musl, libc++, libc++abi and
libunwind notices come from the corresponding files at the
[Zig 0.15.2 tag](https://github.com/ziglang/zig/tree/0.15.2).
