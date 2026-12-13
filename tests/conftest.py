import pytest


@pytest.fixture
def prerefit():
    """Run a test with the pre-2026-12-13-refit classes (8 MGs on 狗子号, one
    CIWS on 小狗子号 / 柯基号, the 30 mm on 狗粮袋子号, no Phalanx / IFF): the
    tests that pin those older mechanics."""
    from naval import ships
    ships.set_refit(False)
    try:
        yield
    finally:
        ships.set_refit(True)
