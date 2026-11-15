from farabi.gpu.profile import hardware_profile


def test_profile_has_the_four_fields_and_real_ram():
    p = hardware_profile()
    assert set(p) == {"gpu", "vram_mib", "ram_gb", "torch"}
    assert p["ram_gb"] > 0
    assert (p["gpu"] is None) == (p["vram_mib"] is None)
