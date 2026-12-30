"""Extract the evaluation excerpt from a local Hugging Face rows response."""
from hashlib import sha256
import json
from pathlib import Path
import sys

EXPECTED = "cb700e96eb44e3c39a4dd0cfd811896a7eef67cbf8c1d2c4b5739a3449a34386"

if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_bytes())["rows"]
    data = "".join(item["row"]["text"] for item in rows).encode("utf8")
    if sha256(data).hexdigest() != EXPECTED:
        raise SystemExit("WikiText excerpt differs from the recorded benchmark")
    Path(sys.argv[2]).write_bytes(data)
