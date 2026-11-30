"""Put src/ (burnrl) and src/reference_sim/ on the path; the latter so the burnsim cross-checks run instead of being skipped."""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC), str(SRC / "reference_sim")]
