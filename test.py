from typing import List, Optional
from pathlib import Path
import random

def load_pipe_ids_from_inp(inp_path: str | Path) -> List[str]:
    """Read EPANET pipe ids in [PIPES] order without importing WNTR in this script."""
    pipe_ids: List[str] = []
    current_section: Optional[str] = None
    with Path(inp_path).open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split(";", 1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                current_section = line[1:-1].strip().upper()
                continue
            if current_section == "PIPES":
                toks = line.split()
                if toks:
                    pipe_ids.append(str(toks[0]))
    if not pipe_ids:
        raise ValueError(f"No pipe ids found in [PIPES] section: {inp_path}")
    return pipe_ids


if __name__ == "__main__":
    inp_path = "data/raw/L-TOWN-A/L-TOWN_AreaA.inp"
    pipe_ids = load_pipe_ids_from_inp(inp_path)

    rng = random.Random(42)
    rng.shuffle(pipe_ids)
    print(pipe_ids[:5])