"""Cosmos 3 action policies on RoboDojo and RoboTwin, as our accepted evaluations ran them.

``codec`` holds the pure pieces (the RoboDojo joint layout, seed streams, RNG wire formats, the
RoboTwin chunk queue); ``fluxvla`` the FluxVLA builds (Edge and Nano on RoboDojo, Nano on
RoboTwin); ``native`` the cosmos-framework action world models (Edge and Super on RoboTwin, Super
on RoboDojo), single-GPU in process or as a two-rank group run by ``world2``. Nothing heavy is
imported until a policy is constructed.
"""
from pathlib import Path

PATCHES = Path(__file__).parent / "patches"
