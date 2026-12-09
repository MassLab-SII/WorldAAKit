"""The RoboTwin harnesses: tasks, scoring, recovery and the patches of their pinned sources."""
from pathlib import Path

PATCHES = Path(__file__).parent / "patches"
CLIENT = Path(__file__).parent / "client.py"  # the channel adapter around OpenWAM's RoboTwin client
