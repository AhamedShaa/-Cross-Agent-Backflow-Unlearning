"""
Audit Log — tamper-evident, append-only deletion log.

Each entry contains a cryptographic hash of the previous entry.
If anyone modifies a past record, the hash chain breaks and
tampering is detectable. Required for HIPAA/GDPR compliance.

Paper reference: Section 3.2.1
  "All deletion operations are logged in a tamper-evident write-ahead
   log with hash-chain verification."
"""

import hashlib
import json
from datetime import datetime, timezone


class AuditLog:
    def __init__(self):
        self._entries: list[dict] = []
        self._prev_hash: str = "0" * 64  # genesis hash

    def log_deletion(
        self,
        request_id: str,
        forget_ids: list[str],
        dependency_closure: set[str],
        deleted_nodes: set[str],
        outdated_nodes: set[str],
        blocklist_size: int,
        index_rebuilt: bool,
        not_found: list[str] | None = None,
    ) -> dict:
        """
        Record a deletion operation with full provenance.

        Every field that matters for auditability:
        - What was requested (forget_ids)
        - What was affected (dependency_closure)
        - What was actually deleted vs marked outdated
        - Requested IDs that were not present in the store
        - System state after (blocklist size, rebuild status)
        - Hash chain link to previous entry
        """
        entry = {
            "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "forget_ids": sorted(forget_ids),
            "dependency_closure": sorted(dependency_closure),
            "deleted_nodes": sorted(deleted_nodes),
            "outdated_nodes": sorted(outdated_nodes),
            "blocklist_size_after": blocklist_size,
            "index_rebuilt": index_rebuilt,
            "not_found": sorted(not_found or []),
            "prev_hash": self._prev_hash,
        }

        # Compute hash of this entry (includes prev_hash, forming the chain)
        entry_bytes = json.dumps(entry, sort_keys=True).encode("utf-8")
        entry_hash = hashlib.sha256(entry_bytes).hexdigest()
        entry["entry_hash"] = entry_hash

        self._entries.append(entry)
        self._prev_hash = entry_hash

        return entry

    def verify_chain(self) -> bool:
        """
        Verify the entire hash chain is intact.
        Returns True if no tampering detected, False otherwise.

        How it works:
        - Recompute each entry's hash from its content
        - Check that each entry's prev_hash matches the previous entry's hash
        - If any mismatch, the chain is broken = tampering detected
        """
        expected_prev = "0" * 64  # genesis

        for entry in self._entries:
            # Check prev_hash link
            if entry["prev_hash"] != expected_prev:
                return False

            # Recompute hash (exclude entry_hash itself from the computation)
            verify_entry = {k: v for k, v in entry.items() if k != "entry_hash"}
            entry_bytes = json.dumps(verify_entry, sort_keys=True).encode("utf-8")
            computed_hash = hashlib.sha256(entry_bytes).hexdigest()

            if computed_hash != entry["entry_hash"]:
                return False

            expected_prev = entry["entry_hash"]

        return True

    def get_entries(self) -> list[dict]:
        """Return all log entries."""
        return self._entries.copy()

    @property
    def entry_count(self) -> int:
        return len(self._entries)
