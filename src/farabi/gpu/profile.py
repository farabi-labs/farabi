"""The machine a result was measured on. Hardware is an input to the lab, not a constant."""

import os

import torch


def hardware_profile() -> dict:
    """GPU name and VRAM, system RAM, and the torch build. Safe to call without a GPU."""
    ram_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    profile = {"gpu": None, "vram_mib": None, "ram_gb": ram_gb, "torch": str(torch.__version__)}
    if torch.cuda.is_available():
        profile["gpu"] = torch.cuda.get_device_name(0)
        profile["vram_mib"] = int(torch.cuda.get_device_properties(0).total_memory // 2**20)
    return profile
