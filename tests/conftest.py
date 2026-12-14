import pytest


@pytest.fixture
def prerefit():
    """Run a test with the pre-2026-12-13-refit classes (8 MGs on 狗子号, one
    CIWS on 小狗子号 / 柯基号, the 30 mm on 狗粮袋子号, no Phalanx / IFF) and
    without modernization round 2: the tests that pin those older mechanics."""
    from naval import ships
    ships.set_refit(False)
    ships.set_refit2(False)
    try:
        yield
    finally:
        ships.set_refit(True)
        ships.set_refit2(True)


@pytest.fixture
def prerefit2():
    """Run a test without modernization round 2 (no ship SAMs, no 柯基号
    helicopter, no torpedo-bomber / attack-plane loadouts): the tests that
    pin interceptor / carrier / ASW mechanics from before it."""
    from naval import ships
    ships.set_refit2(False)
    try:
        yield
    finally:
        ships.set_refit2(True)
