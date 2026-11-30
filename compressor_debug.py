"""Versioned JSONL diagnostics for EXIT, committed after each compression."""

import json
import os
from pathlib import Path


SCHEMA_VERSION = 1


def recover_debug_tail(path: Path) -> None:
    """Discard only an unterminated final line; reject corrupt committed lines."""
    if not path.exists():
        return
    with path.open("rb+") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                return
            if not line.endswith(b"\n"):
                stream.truncate(start)
                return
            try:
                record = json.loads(line)
                if not isinstance(record, dict) or record.get("schema_version") != SCHEMA_VERSION:
                    raise ValueError("unsupported diagnostic schema")
            except (ValueError, UnicodeDecodeError) as exc:
                raise ValueError(f"Invalid debug JSONL at byte {start} in {path}") from exc


class CompressorDebugWriter:
    """Buffer one attempt and durably append it before the reader starts."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        recover_debug_tail(path)

    def callback(self, *, query_index, query_id, attempt_id, repeat_index, top_k):
        rows = []
        identity = {
            "schema_version": SCHEMA_VERSION, "query_index": query_index,
            "query_id": query_id, "attempt_id": attempt_id,
            "repeat_index": repeat_index, "top_k": top_k,
        }

        def emit(event):
            rows.append({**event, **identity})
            if event["event"] == "compression_complete":
                # Serialize before opening the file, so invalid numeric values
                # cannot leave a partially committed query in normal operation.
                payload = "".join(
                    json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                    for row in rows
                )
                with self.path.open("a", encoding="utf-8", newline="\n") as output:
                    output.write(payload)
                    output.flush()
                    os.fsync(output.fileno())
                rows.clear()

        return emit

    def write_metadata(self, metadata):
        path = self.path.with_suffix(self.path.suffix + ".metadata.json")
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if previous.get("run_fingerprint") != metadata["run_fingerprint"]:
                raise ValueError(f"Debug metadata belongs to another run: {path}")
            return
        path.write_text(
            json.dumps({"schema_version": SCHEMA_VERSION, **metadata},
                       ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
