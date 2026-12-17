# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Typed errors for KARTIK AI STUDIO.

Every error carries a machine-readable ``code`` and optional ``detail`` so that an AI agent
can react programmatically instead of parsing prose.  The command server serialises these
into JSON-RPC error objects unchanged.
"""

from __future__ import annotations

from typing import Any


class KartikError(Exception):
    """Base class for all KARTIK AI STUDIO errors."""

    code = "error"
    http_status = 400

    def __init__(self, message: str, *, detail: Any | None = None, hint: str | None = None):
        super().__init__(message)
        self.message = message
        self.detail = detail
        # ``detail`` answers "what is legal"; ``hint`` answers "what should I do next".  An agent
        # that only reads one of them still gets an actionable recovery (e.g. "run ./build.sh").
        self.hint = hint

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.detail is not None:
            out["detail"] = self.detail
        if self.hint is not None:
            out["hint"] = self.hint
        return out

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"[{self.code}] {self.message}"


class ValidationError(KartikError):
    """Input failed schema validation (bad type, range, enum, unknown key)."""

    code = "validation_error"

    def __init__(self, message: str, *, path: str | None = None, detail: Any | None = None,
                 hint: str | None = None):
        if path:
            message = f"{path}: {message}"
        super().__init__(message, detail=detail, hint=hint)
        self.path = path


class UnknownObjectError(KartikError):
    """A referenced object/material/collection does not exist."""

    code = "unknown_object"
    http_status = 404


class BackendUnavailableError(KartikError):
    """The requested render backend cannot be used on this machine."""

    code = "backend_unavailable"
    http_status = 503


class BackendError(KartikError):
    """A scene could not be compiled or rendered by the selected backend."""

    code = "backend_error"
    http_status = 500


class MemoryBudgetError(KartikError):
    """An operation would exceed the configured RAM/VRAM budget."""

    code = "memory_budget_exceeded"

    def __init__(self, message: str, *, requested_mb: float | None = None, budget_mb: float | None = None,
                 hint: str | None = None):
        super().__init__(message, detail={"requested_mb": requested_mb, "budget_mb": budget_mb},
                         hint=hint or ("render smaller (render.profile / resolution), stream textures "
                                       "instead of pinning them, or release reservations"))
        self.requested_mb = requested_mb
        self.budget_mb = budget_mb


class NativeExtensionError(KartikError):
    """The optional C kernel extension is missing or failed."""

    code = "native_extension_error"


class JobCancelledError(KartikError):
    """A long-running job was cancelled by the caller."""

    code = "cancelled"


class JobFailedError(KartikError):
    """A render/simulation job failed during execution."""

    code = "job_failed"
