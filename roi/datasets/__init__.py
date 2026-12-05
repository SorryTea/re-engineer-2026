"""Extra evaluation pairs from MPI-PCB (Zenodo), prepared by ``python -m roi.datasets``.

``main.py`` stays offline: this package only downloads archive members into a cache and
writes ordinary ``inputs.json`` + ``ground_truth.json`` splits for the same pipeline.

Modules:
- :mod:`roi.datasets.zenodo` - Zenodo REST API client (file list, full download with MD5).
- :mod:`roi.datasets.remote` - HTTP Range reads of single zip members, with retries.
- :mod:`roi.datasets.mpi_pcb` - archive index, local/remote/cached stores (CRC-32 checked).
- :mod:`roi.datasets.manifest` - committed pair manifest and calibration/validation splits.
- :mod:`roi.datasets.overlap` - exclusion of photographs that match the hackathon pairs.
- :mod:`roi.datasets.synth` - deterministic pair generator mimicking the organizers' pairs.
- :mod:`roi.datasets.build` - generation of the splits and their digest.
"""

__version__ = "0.3.0"  # printed by every command, so it is easy to see which patch is applied
