"""Plan V4 (audit remediation) evaluation core: criteria, evidence records, dispositions, ledger.

Nothing in this package assigns a verdict by literal. A disposition is computed from evidence
records that name the measured artifact by SHA-256, the evaluator by source hash, and the frozen
evaluation profile by hash. Thresholds come from the frozen profile, never from a record.
"""

from __future__ import annotations

SCHEMA_EVIDENCE = "moppet.v4.evidence/1"
SCHEMA_LEDGER = "moppet.v4.ledger/1"
