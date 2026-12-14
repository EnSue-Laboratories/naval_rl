"""小鹈鹕 sprites (Kira's art brief): a cartoon pelican RIDING A BICYCLE —
big bill + throat pouch, wing up, wheels under it — in team colour, drawn
side-on and flipped to face where it flies. The AEW plane (预警机) is the
same pelican with a radar rotodome on a strut. Refit2 payloads: a torpedo
slung under the bike (鱼雷机), two bombs + a nose cannon (攻击机), and the
柯基号 ASW helicopter = the pelican under a spinning rotor with a dipping-sonar
cable. Sprites are drawn 4x big and
smooth-scaled down so they stay readable at ~20-30 px.
"""
from __future__ import annotations

import math
from functools import lru_cache

import pygame

K = 4                    # supersampling
CW, CH = 34, 30          # canvas in sprite units
WHITE = (240, 244, 248)
WHEEL = (235, 238, 242)
BILL = (252, 196, 60)
POUCH = (240, 132, 56)
DARK = (25, 28, 34)


def _pt(x, y):
    return (int(x * K), int(y * K))


@lru_cache(maxsize=64)
def pelican_bike(color: tuple, width: int = 26, facing: int = 1, aew: bool = False,
                 armed: bool = False, payload: str = "", rotor: int = 0) -> pygame.Surface:
    """The sprite (SRCALPHA), ``width`` px wide, facing right (+1) or left (-1)."""
    big = pygame.Surface((CW * K, CH * K), pygame.SRCALPHA)
    dark = tuple(max(0, int(c * 0.55)) for c in color)
    # bicycle: wheels with spokes, frame in a darker team shade
    for cx in (8.0, 25.0):
        pygame.draw.circle(big, DARK + (255,), _pt(cx, 23), int(5.6 * K))
        pygame.draw.circle(big, WHEEL + (255,), _pt(cx, 23), int(5.6 * K), int(1.3 * K))
        for a in range(4):
            ang = a * math.pi / 4
            dx, dy = 4.6 * math.cos(ang), 4.6 * math.sin(ang)
            pygame.draw.line(big, (150, 155, 165, 255), _pt(cx - dx, 23 - dy), _pt(cx + dx, 23 + dy),
                             max(1, K // 2))
        pygame.draw.circle(big, WHEEL + (255,), _pt(cx, 23), int(1.1 * K))
    fw = int(1.6 * K)
    for a, b in (((8, 23), (14, 16)), ((14, 16), (23, 16)), ((23, 16), (25, 23)),
                 ((14, 16), (16, 23)), ((16, 23), (8, 23)), ((23, 16), (24, 12.5))):
        pygame.draw.line(big, dark + (255,), _pt(*a), _pt(*b), fw)
    pygame.draw.line(big, WHITE + (255,), _pt(22.5, 12.5), _pt(25.5, 12.5), int(1.2 * K))  # bars
    if armed:            # two missiles slung under the frame
        for y in (19.6, 21.0):
            pygame.draw.line(big, WHITE + (255,), _pt(10.5, y), _pt(20.5, y), int(1.0 * K))
            pygame.draw.circle(big, (255, 120, 80, 255), _pt(20.8, y), int(0.6 * K))
    if payload == "torpedo":   # one fat torpedo under the frame, red warhead, fins aft
        pygame.draw.line(big, (70, 76, 86, 255), _pt(7.5, 20.4), _pt(23.5, 20.4), int(2.4 * K))
        pygame.draw.circle(big, (225, 70, 55, 255), _pt(24.2, 20.4), int(1.3 * K))
        pygame.draw.polygon(big, (70, 76, 86, 255), [_pt(7.5, 20.4), _pt(5.2, 18.6),
                                                     _pt(5.2, 22.2)])
        pygame.draw.line(big, WHITE + (255,), _pt(9, 19.6), _pt(22, 19.6), max(1, K // 2))
    elif payload == "bombs":   # two round bombs + a 30 mm barrel off the handlebars
        for bx in (12.0, 18.5):
            pygame.draw.circle(big, (45, 48, 54, 255), _pt(bx, 20.6), int(2.0 * K))
            pygame.draw.circle(big, (250, 200, 60, 255), _pt(bx, 20.6), int(2.0 * K),
                               max(1, K // 2))
        pygame.draw.line(big, (60, 64, 72, 255), _pt(25.0, 13.8), _pt(33.0, 14.6), int(1.1 * K))
        pygame.draw.circle(big, (255, 200, 90, 255), _pt(33.2, 14.6), int(0.7 * K))
    # leg to the pedal
    pygame.draw.line(big, POUCH + (255,), _pt(15.5, 13), _pt(16, 21.5), int(1.3 * K))
    pygame.draw.line(big, POUCH + (255,), _pt(16, 21.5), _pt(18, 21.5), int(1.3 * K))
    # body (team colour) + white belly
    body = pygame.Rect(_pt(6.5, 6.5), (int(13.5 * K), int(9.5 * K)))
    pygame.draw.ellipse(big, color + (255,), body)
    pygame.draw.ellipse(big, WHITE + (255,), pygame.Rect(_pt(9, 11.5), (int(10 * K), int(4 * K))))
    pygame.draw.ellipse(big, WHITE + (255,), body, max(1, int(0.9 * K)))
    # tail tuft
    pygame.draw.polygon(big, color + (255,), [_pt(7, 9), _pt(2, 6.5), _pt(3, 10.5)])
    # raised wing (flapping)
    pygame.draw.polygon(big, WHITE + (255,), [_pt(10, 10), _pt(4, 0.8), _pt(9.5, 2.2),
                                              _pt(13.5, 3.5), _pt(17, 9)])
    pygame.draw.polygon(big, dark + (255,), [_pt(10, 10), _pt(4, 0.8), _pt(9.5, 2.2),
                                             _pt(13.5, 3.5), _pt(17, 9)], max(1, int(0.7 * K)))
    # neck + head
    pygame.draw.line(big, WHITE + (255,), _pt(18, 9), _pt(21.5, 6), int(2.6 * K))
    pygame.draw.circle(big, WHITE + (255,), _pt(22.2, 5.6), int(3.0 * K))
    pygame.draw.circle(big, color + (255,), _pt(21.4, 3.6), int(1.4 * K))           # team cap
    pygame.draw.circle(big, DARK + (255,), _pt(23.3, 5.0), int(0.8 * K))           # eye
    # the bill: long upper mandible + big throat pouch
    pygame.draw.polygon(big, POUCH + (255,), [_pt(23.5, 7.2), _pt(33.5, 7.6), _pt(27.5, 12.6),
                                              _pt(24, 10.5)])
    pygame.draw.polygon(big, BILL + (255,), [_pt(23.8, 5.6), _pt(33.8, 6.9), _pt(33.6, 7.9),
                                             _pt(23.8, 7.6)])
    pygame.draw.circle(big, (230, 90, 50, 255), _pt(33.3, 7.4), int(0.7 * K))     # hook tip
    if aew:              # rotodome on a strut above the back
        pygame.draw.line(big, (200, 205, 212, 255), _pt(13, 7), _pt(13, 3.2), int(1.0 * K))
        dome = pygame.Rect(_pt(6.5, 0.4), (int(13 * K), int(3.4 * K)))
        pygame.draw.ellipse(big, (205, 210, 218, 255), dome)
        pygame.draw.ellipse(big, DARK + (255,), pygame.Rect(_pt(6.5, 1.7), (int(13 * K), int(0.9 * K))))
        pygame.draw.ellipse(big, (90, 95, 105, 255), dome, max(1, K // 2))
    if payload == "helo":      # rotor mast + blades (two frames) + dipping-sonar cable
        pygame.draw.line(big, (90, 95, 105, 255), _pt(13, 7), _pt(13, 1.6), int(1.0 * K))
        span = 15.5 if rotor else 9.0
        pygame.draw.line(big, (40, 44, 52, 255), _pt(13 - span, 1.3), _pt(13 + span, 1.9),
                         int(1.1 * K))
        pygame.draw.circle(big, (40, 44, 52, 255), _pt(13, 1.6), int(1.0 * K))
        pygame.draw.line(big, (120, 230, 255, 255), _pt(16.5, 24), _pt(16.5, 29.5), max(1, K // 2))
        pygame.draw.circle(big, (120, 230, 255, 255), _pt(16.5, 29.4), int(0.8 * K))
    h = max(4, int(round(width * CH / CW)))
    out = pygame.transform.smoothscale(big, (width, h))
    if facing < 0:
        out = pygame.transform.flip(out, True, False)
    return out


@lru_cache(maxsize=16)
def deck_emblem(color: tuple, width: int) -> pygame.Surface:
    """The pelican-on-bike painted on the flight deck: a faded roundel."""
    spr = pelican_bike(color, width, 1).copy()
    ring = pygame.Surface(spr.get_size(), pygame.SRCALPHA)
    spr.fill((255, 255, 255, 170), special_flags=pygame.BLEND_RGBA_MULT)
    ring.blit(spr, (0, 0))
    return ring
