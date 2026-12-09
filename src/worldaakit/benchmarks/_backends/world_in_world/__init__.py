"""The World-in-World bridge, evaluator entry and the patch of its pinned source."""
from pathlib import Path

PATCHES = Path(__file__).parent / "patches"
EVALUATOR_ENTRY = Path(__file__).parent / "evaluator_entry.py"
WAN_SOLVER_ENTRY = Path(__file__).parent / "wan_solver_entry.py"
AEQA_CONTEXT_ENTRY = Path(__file__).parent / "aeqa_context_solver_entry.py"
MATRIX_SOLVER_ENTRY = Path(__file__).parent / "matrix_solver_entry.py"
COSMOS_MANIP_SOLVER_ENTRY = Path(__file__).parent / "cosmos_manip_solver_entry.py"
WAN_MANIP_SOLVER_ENTRY = Path(__file__).parent / "wan_manip_solver_entry.py"
