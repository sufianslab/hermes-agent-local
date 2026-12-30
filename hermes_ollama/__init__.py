"""Fork-owned local Ollama sidecar.

``config`` reads the machine-level ``bundled_ollama`` section.
``detect`` probes ``/api/tags`` and decides adopt versus start.
``binary`` locates or downloads the checksum-pinned Ollama build.
``supervisor`` starts and records one machine-wide server.
``models`` lists, pulls, and records the tags the user chose.
``cli`` is ``hermes ollama``.
``launch`` is the thin seam called from Hermes entry points.
``install_tail`` is the post-install bootstrap.

``ensure`` and ``status`` are the process surface. Importing this package
does no I/O.
"""

from hermes_ollama.supervisor import ensure, status

__all__ = ["ensure", "status"]
