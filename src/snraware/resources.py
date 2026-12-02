"""Resolve MaRLIS compute choices using the local REDEEM resource catalogue."""

from dataclasses import dataclass, field
from hashlib import sha256
from importlib import import_module
from importlib.resources import files
import json
import os

from run_settings import resolve_repository_path


REDEEM_VERSION = "0.1.0.dev40"
DEFAULT_RESOURCE = "__marlis_default_tyger__"
DEFAULT_RESOURCE_LABEL = "Default Tyger profile"


def require_redeem():
    """Load the reviewed standalone package only when compute is requested."""
    try:
        redeem = import_module("redeem")
    except ImportError as error:
        raise RuntimeError(f"Install REDEEM CORE {REDEEM_VERSION} in the MaRLIS Python environment.") from error
    if getattr(redeem, "__version__", None) != REDEEM_VERSION:
        raise RuntimeError(f"MaRLIS requires REDEEM CORE {REDEEM_VERSION} for SNRAware.")
    return redeem


@dataclass(frozen=True)
class SnrawareResource:
    """A selected compute binding captured for a post-processing run."""

    key: str
    label: str
    method: str
    cache_key: str
    _binding: object = field(repr=False)

    def build_runtime(self):
        redeem = require_redeem()
        if self.key == DEFAULT_RESOURCE:
            try:
                runtime = redeem.TygerRuntime(**self._binding)
            except (TypeError, ValueError) as error:
                raise RuntimeError("The default Tyger profile is invalid.") from error
        else:
            runtime = self._binding.runtime()
        return self.method, runtime


def available_snraware_resources() -> tuple[SnrawareResource, ...]:
    """Read enabled Tyger and SSH tools from the same catalogue as REDEEM."""
    require_redeem()
    from redeem.resources import configured_resources, configured_store

    catalogue = configured_store().load().catalogue
    return tuple(
        SnrawareResource(
            binding.binding["id"], binding.label, method,
            binding.provenance()["configuration_sha256"], binding,
        )
        for operation, method in (("snraware", "snraware"), ("snraware_public", "snraware_ssh"))
        for binding in configured_resources(catalogue, operation)
    )


def resolve_resource(key: str | None = None) -> SnrawareResource:
    """Resolve the selected binding offline. A missing selection is an error."""
    if key not in (None, DEFAULT_RESOURCE):
        for resource in available_snraware_resources():
            if resource.key == key:
                return resource
        raise RuntimeError("The selected REDEEM tool is unavailable. Select it again in Compute resources.")
    configured = os.getenv("QA_SNRAWARE_CONFIG")
    try:
        path = resolve_repository_path(configured) if configured else files("snraware").joinpath("tyger_329m.json")
        settings = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise ValueError("Expected a Tyger settings object.")
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise RuntimeError("The default Tyger profile is unavailable or invalid.") from error
    digest = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return SnrawareResource(DEFAULT_RESOURCE, DEFAULT_RESOURCE_LABEL, "snraware", digest, settings)
