"""Identify and validate the MaRCoS server and its RP-122 FPGA bundle."""

from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
import re


DEFAULT_DEPLOYMENT_DIRECTORY = Path(__file__).resolve().with_name("bundle")
REMOTE_DIRECTORY = "/root/marcos_tx_streaming"
REMOTE_SERVER = f"{REMOTE_DIRECTORY}/marcos_server"
REQUEST_LIMIT_MIB = 160
REPLY_BUFFER_MIB = 32
DEFAULT_SERVER_PORT = 11111
TX_STREAMING_PROTOCOL = "TXS2"
TX_STREAMING_SERVER_FLAG = "--experimental-tx-streaming-gpa-fhdo"
FPGA_SUFFIXES = ("bit", "bit.bin", "dtbo")
_SHA256 = re.compile(r"[a-f0-9]{64}")


@dataclass(frozen=True)
class ServerManifest:
    sha256: str
    version: str
    port: int
    tx_streaming_protocol: str | None = None

    def require_tx_streaming(self) -> None:
        if self.tx_streaming_protocol != TX_STREAMING_PROTOCOL:
            raise ValueError(f"The MaRCoS bundle must declare {TX_STREAMING_PROTOCOL} to enable TX streaming.")

    def require_port(self, port: int) -> None:
        if port != self.port:
            raise ValueError(f"The MaRCoS bundle listens on port {self.port}; marcos.port is {port}.")


def _read_manifest(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Unable to read the MaRCoS manifest at {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a MaRCoS manifest object at {path}.")
    return payload


def load_server_manifest(directory: Path | None = None) -> ServerManifest:
    """Read the identity and protocol limits required for desktop status."""
    bundle = DEFAULT_DEPLOYMENT_DIRECTORY if directory is None else directory
    path = bundle / "server" / "manifest.json"
    payload = _read_manifest(path)
    digest = payload.get("sha256")
    version = payload.get("server_version")
    port = payload.get("port", DEFAULT_SERVER_PORT)
    if (not isinstance(digest, str) or not _SHA256.fullmatch(digest)
            or not isinstance(version, str) or not version.strip()
            or type(port) is not int or not 1 <= port <= 65535):
        raise ValueError(f"Invalid server version, port or SHA-256 in {path}.")
    if (payload.get("request_limit_mib") != REQUEST_LIMIT_MIB
            or payload.get("reply_buffer_mib") != REPLY_BUFFER_MIB):
        raise ValueError(f"MaRCoS server limits in {path} must be {REQUEST_LIMIT_MIB} MiB in and {REPLY_BUFFER_MIB} MiB out.")
    protocol = payload.get("tx_streaming_protocol")
    if protocol is not None and (protocol not in ("TXS1", TX_STREAMING_PROTOCOL)
                                 or payload.get("tx_streaming_flag") != TX_STREAMING_SERVER_FLAG):
        raise ValueError(f"Invalid TX streaming capability in {path}.")
    return ServerManifest(digest, version, port, protocol)


def _verify_file(path: Path, expected_digest: str) -> None:
    with path.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    if digest != expected_digest:
        raise ValueError(f"MaRCoS deployment SHA-256 mismatch for {path}.")


def verify_bundle(directory: Path, manifest: ServerManifest) -> tuple[Path, dict[str, Path]]:
    """Validate all board artifacts before any remote operation."""
    binary = directory / "server" / "marcos_server_streaming"
    _verify_file(binary, manifest.sha256)
    fpga_directory = directory / "marcos_bitstreams"
    fpga_manifest = _read_manifest(fpga_directory / "source_manifest.json")
    images = {}
    for suffix in FPGA_SUFFIXES:
        image = fpga_directory / f"marcos_fpga_rp-122.{suffix}"
        record = fpga_manifest.get(image.name)
        digest = record.get("sha256") if isinstance(record, dict) else None
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ValueError(f"Missing or invalid FPGA SHA-256 for {image.name}.")
        _verify_file(image, digest)
        images[suffix] = image
    return binary, images
