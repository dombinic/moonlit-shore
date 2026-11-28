"""Moonlit shore in ASCII: ray-cast ocean with physically based waves. NumPy only."""
import argparse, time
import numpy as np

W, H = 150, 52
HORIZON = 22                 # screen row of the horizon
F = 95.0                     # focal length in columns
EYE = 3.0                    # camera height (m)
LOOP = 16.0                  # seconds; every motion repeats on this period
SET_LOOP = 4 * LOOP          # the wave sets repeat on this longer period
TAU = 2 * np.pi
RAMP = np.array(list(" .`-~:=+*oxO#%@"))

# Moon direction: slightly right of centre, above the horizon.
M_COL, M_ROW = 98, 8
MOON = np.array([(M_COL - W / 2) / F, (HORIZON - M_ROW) * 2 / F, 1.0])
MOON /= np.linalg.norm(MOON)

rng = np.random.default_rng(3)
col, row = np.meshgrid(np.arange(W), np.arange(H))


def loop_freq(w):
    """Snap an angular frequency to a whole number of cycles per loop."""
    return np.maximum(1, np.rint(w * LOOP / TAU)) * TAU / LOOP


# Wave spectrum: wavelength, travel direction, slope, phase.
N = 48
LENGTH = np.geomspace(0.35, 14, N)
K = TAU / LENGTH
HEADING = -np.pi / 2 + rng.normal(0, 0.65, N)        # mostly toward the beach
KX, KZ = K * np.cos(HEADING), K * np.sin(HEADING)
SLOPE = 0.030 * rng.uniform(0.6, 1.4, N)
PHASE = rng.uniform(0, TAU, N)
FREQ = loop_freq(np.sqrt(9.81 * K))                   # deep water: w^2 = gk

# Ray cast each cell below the horizon onto the sea plane.
sea_rows = np.arange(HORIZON, H)
drop = (sea_rows - HORIZON + 0.6) * 2 / F             # cells are 2x tall
Z = (EYE / drop)[:, None] * np.ones((1, W))
X = Z * (col[HORIZON:] - W / 2) / F


def ocean(t):
    """Surface slopes, plus the variance of waves too small for a cell to resolve."""
    sx, sz = np.zeros_like(Z), np.zeros_like(Z)
    lost = np.zeros_like(Z)
    footprint = Z**2 * 2 / (F * EYE)                  # cell length along depth
    for i in range(N):
        seen = np.exp(-(1.6 * footprint / LENGTH[i]) ** 2)   # anti-aliasing
        c = np.cos(KX[i] * X + KZ[i] * Z - FREQ[i] * t + PHASE[i])
        a = SLOPE[i] * seen * c
        sx += a * np.cos(HEADING[i])
        sz += a * np.sin(HEADING[i])
        lost += 0.5 * SLOPE[i] ** 2 * (1 - seen**2)
    return sx, sz, lost


def water(t):
    sx, sz, lost = ocean(t)
    n = np.stack([-sx, np.ones_like(sx), -sz], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    d = np.stack([X, np.full_like(X, -EYE), Z], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    cos_i = np.clip(-(d * n).sum(-1), 0, 1)
    r = d + 2 * (-(d * n).sum(-1))[..., None] * n     # mirror reflection
    # Glitter: how close does the reflected ray come to the moon?
    # Unresolved waves widen the lobe instead of flickering.
    var = 0.0011 + 2.0 * lost
    miss = ((r - MOON) ** 2).sum(-1)
    glint = np.exp(-miss / (2 * var)) * np.minimum(1, np.sqrt(0.004 / var))
    fresnel = 0.02 + 0.98 * (1 - cos_i) ** 5          # Schlick approximation
    sky = fresnel * (0.55 + 2.2 * np.clip(r[..., 1], -0.1, 0.4))
    lum = 0.08 + 0.55 * sky + 1.5 * glint
    deep, lit = np.array([14, 45, 90.]), np.array([70, 140, 195.])
    mix = np.clip(sky * 1.5, 0, 1)[..., None]
    rgb = deep + (lit - deep) * mix
    g = np.clip(glint * 1.6, 0, 1)[..., None]
    rgb = rgb + (np.array([255, 225, 160.]) - rgb) * g
    # Crests facing the viewer are darker than the backs: gives visible swell.
    swell = np.clip(1 + 3.2 * sz * np.exp(-Z / 40), 0.45, 1.6)
    # Moonlit haze: the path under the moon, widening toward the viewer.
    spread = 5 + 0.55 * (row[HORIZON:] - HORIZON)
    path = np.exp(-((col[HORIZON:] - M_COL) / spread) ** 2)
    rgb = rgb * swell[..., None] + path[..., None] * np.array([38, 38, 28.])
    # A cell holds many tiny facets; each flashes with probability ~ brightness.
    # Base flash rate (rad/s): lower = slower glistening.
    flash = np.sin(TAU * GRAIN * 31 + loop_freq(1.6) * t * (1 + (GRAIN * 7).astype(int) % 3))
    sparkle = (flash > 0.8) & (GRAIN[::-1] < path * (0.18 + glint) * 0.85)
    lum = lum * swell
    # Far swell lines: broken, uneven streaks where single waves are too small to resolve.
    rl, c = row[HORIZON:] - HORIZON, col[HORIZON:]
    streak = (np.sin(0.23 * c + 2.1 * rl - loop_freq(1.2) * t + 2 * np.sin(0.07 * c + rl))
              + np.sin(0.41 * c - 1.3 * rl + loop_freq(0.8) * t + 1.7 * np.sin(0.11 * c - 0.6 * rl))) / 2
    far = np.exp(-rl / 11)
    lum = lum * (1 + 0.55 * streak * far)
    rgb = rgb * (1 + 0.30 * streak * far)[..., None]
    lum = np.where((streak < -0.42) & (rl < 13), 0.0, lum)       # gaps break up the rows
    haze = (0.8 * np.exp(-rl / 2.0) * (1 - 0.6 * path))[..., None]
    rgb = rgb * (1 - haze) + np.array([44, 66, 108.]) * haze
    return np.where(sparkle, 1.2, lum), np.where(
        sparkle[..., None], np.array([255, 244, 200.]), rgb)


# ---- beach -------------------------------------------------------------
GRAIN = rng.random(Z.shape)


def terrain(x, z):
    """Sand height (m): dunes, wind ripples warped by noise, mounds and hollows."""
    h = 0.13 * np.sin(0.9 * x + 1.7 * np.sin(0.55 * z)) * np.sin(1.1 * z - 0.35 * x)
    h = h + 0.045 * np.sin(6.2 * z + 1.9 * x + 1.6 * np.sin(1.3 * x))
    for mx, mz, tall, size in ((-2.6, 6.1, .22, .55), (1.9, 5.4, .16, .4), (3.6, 7.4, .2, .7),
                               (-0.4, 7.0, -.14, .5), (-4.5, 8.3, .24, .8), (0.9, 5.9, -.08, .3)):
        h = h + tall * np.exp(-((x - mx) ** 2 + (z - mz) ** 2) / size ** 2)
    return h


# Lambert shading under a low light, which exaggerates relief. Terrain is static.
_e = 0.01
_n = np.stack([-(terrain(X + _e, Z) - terrain(X - _e, Z)) / (2 * _e), np.ones_like(X),
               -(terrain(X, Z + _e) - terrain(X, Z - _e)) / (2 * _e)], -1)
_n /= np.linalg.norm(_n, axis=-1, keepdims=True)
_sun = np.array([0.62, 0.50, 0.60])
SHADE = np.clip(_n @ (_sun / np.linalg.norm(_sun)), 0, 1)
RELIEF = np.clip((SHADE - SHADE[Z < 11].mean()) / (2.2 * SHADE[Z < 11].std()), -1, 1)
PEBBLE = rng.random(Z.shape)
W_SURF = TAU / (LOOP / 4)                             # four surges per loop
SHORE = 9.9                                           # resting waterline distance (m)
SPACING = 8.5                                         # metres between incoming crests
CRESTS = 3                                            # crests visible at once
LAND = 0.845                                          # surge phase at which wave 0 lands

# One entry per wave, in landing order: two sets with calm water between them.
SIZES = np.array([0.6, 0.7, 1.3, 2.4, 2.0, 1.0, 0.5, 0.6,
                  0.7, 0.5, 1.2, 1.9, 2.5, 1.5, 0.7, 0.5])
assert len(SIZES) == round(SET_LOOP * W_SURF / TAU)


def wave_phase(x, t):
    """Wave n lands at distance-along-shore x when this equals n."""
    return W_SURF * t / TAU - LAND + 0.12 * x / TAU


def smooth(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def edge(x, t):
    """Waterline distance. The waves are the only thing that moves it.

    For each wave, `a` counts surge periods since impact:
      a < 0  the water draws back while the wave builds,
      a > 0  it rushes up the beach, then drains slowly.
    Both distances grow with the size of that wave."""
    p = wave_phase(x, t)
    nearest = np.floor(p).astype(int)
    back, up, suck = 0.0, 0.0, 0.0
    for offset in range(-2, 3):
        n = nearest + offset
        a = p - n
        power = np.clip((SIZES[n % len(SIZES)] - 0.4) / 2.0, 0, 1) ** 1.3
        drawback = smooth((a + 1.1) / 0.85) * (1 - smooth((a + 0.22) / 0.34))
        runup = smooth((a + 0.02) / 0.42) * (1 - smooth((a - 0.44) / 1.5))
        back = back + (0.15 + 1.6 * power) * drawback
        suck = suck + power * drawback
        up = up + (0.45 + 3.1 * power) * runup
    up = 3.7 * np.tanh(up / 3.7)                      # overlapping run-ups saturate
    # A building wave also drags back whatever the last one left on the beach.
    up = up * (1 - 0.95 * smooth(1.5 * suck))
    ripple = (0.16 * np.sin(1.7 * x + 2 * W_SURF * t)
              + 0.09 * np.sin(4.1 * x - 3 * W_SURF * t))
    return SHORE - 0.20 * x + back - up + ripple


def noise(a, b):
    """Cheap repeatable per-cell randomness in [0, 1)."""
    return np.modf(np.abs(np.sin(a * 12.9898 + b * 78.233) * 43758.5453))[0]


def breakers(chars, rgb, t):
    """Swells with real height: they rise, curl over, throw spray and roll in as whitewater."""
    cols = np.arange(W)
    rows = np.arange(H - HORIZON)[:, None]
    base_phase = wave_phase(0, t)
    first = int(np.floor(base_phase - 0.4))
    path = np.exp(-((cols - M_COL) / 22) ** 2)
    sea = Z > edge(X, t) - 0.15

    def screen_row(z, height):
        return (EYE - height) * F / (2 * z) - 0.6

    for n in range(first + CRESTS + 1, first - 1, -1):       # far to near
        # Distance depends on x, and x depends on distance: iterate to a fixed point.
        z = np.full(W, 10.0)
        for _ in range(5):
            x = z * (cols - W / 2) / F
            ahead = n - wave_phase(x, t)                     # surge periods until landing
            size = SIZES[n % len(SIZES)]
            # Roll in toward the shore; never sit behind the waterline.
            z = np.maximum(SHORE - 0.2 * x + 0.5 + SPACING * np.maximum(ahead, 0),
                           edge(x, t) + 0.15)
        seed = n % len(SIZES)                                  # keeps the long loop seamless
        alive = smooth(CRESTS - ahead) * smooth(1 + 4 * ahead)
        ragged = 0.22 * np.sin(0.75 * x + 2.1 * seed) + 0.12 * np.sin(2.3 * x + seed)
        # Breaking starts at different places along the crest, so it peels.
        brk = np.clip((1.30 - ahead + ragged) / 0.85, 0, 1) * np.clip((size - 1.05) / 0.45, 0, 1)
        tall = 0.46 * size ** 1.55 * smooth((CRESTS - ahead) / 1.9) * alive
        tall = tall * (0.45 + 0.55 * smooth(0.65 + 0.75 * np.sin(0.42 * x + 2.4 * seed)))
        tall = tall * (0.86 + 0.5 * ragged) * (1 - 0.66 * smooth((brk - 0.45) / 0.55))
        bot = screen_row(z, 0)
        top = screen_row(z, np.maximum(tall, 0))
        thick = bot - top
        visible = (thick > 0.25) & (alive > 0.05) & (z > edge(x, t) - 0.1)
        v = (bot - rows) / np.maximum(thick, 0.8)            # 0 at the foot, 1 at the lip
        body = visible & (rows >= np.floor(top + 0.5)) & (rows <= np.floor(bot + 0.5))
        # Fraction of each cell the wave covers: soft edges instead of hard bars.
        cover = np.clip(rows + 0.5 - top, 0, 1) * np.clip(bot + 0.5 - rows, 0, 1)
        lip = body & (rows == np.floor(top + 0.5))
        tick = np.floor(t * 9)
        grit = noise(cols + 3 * seed, rows * 1.7 + tick)
        # Churn drifts smoothly, so the foam has clumps instead of pure static.
        churn = 0.5 + 0.5 * np.sin(0.9 * cols + 2.2 * rows + 5 * np.sin(0.23 * cols + seed) - 7 * W_SURF * t)

        # Glassy face: dark at the foot, thin translucent teal under the lip.
        k = np.clip(v, 0, 1)[..., None]
        face = np.array([16, 44, 76.]) + k ** 1.5 * np.array([28, 98, 88.])
        face = face + (path[None, :, None] * k ** 2) * np.array([60, 70, 40.])
        lines = np.sin(1.1 * cols + 5.0 * v + 2 * np.sin(0.31 * cols + seed))
        face_c = np.where(lines > 0.75, "/", np.where(lines < -0.8, "-", " "))
        chars[body] = face_c[body]
        alpha = (cover * np.minimum(1, thick / 1.5))[..., None]
        rgb[body] = (rgb * (1 - alpha) + face * alpha)[body]
        edge_light = lip & (thick > 0.6)
        chars[edge_light] = np.where(grit > 0.6, "^", np.where(grit > 0.25, "~", "_"))[edge_light]
        bright = np.array([150, 200, 212.]) + path[None, :, None] * np.array([90, 50, 10.])
        rgb[edge_light] = np.broadcast_to(bright, rgb.shape)[edge_light]

        # Foam pours from the lip down the face as the wave breaks.
        foam = body & (brk > 0.04) & (v + 0.28 * (grit - 0.5) + 0.22 * (churn - 0.5) > 1.08 - 1.3 * brk)
        density = np.clip(0.45 * v + 0.35 * churn + 0.35 * grit, 0, 0.999)
        glyphs = np.array(list(".:\u00b0o*O%@"))[(density * 8).astype(int)]
        chars[foam] = glyphs[foam]
        white = np.array([105, 140, 168.]) + (density ** 1.2)[..., None] * np.array([135, 108, 82.])
        rgb[foam] = white[foam]

        # Splash and fizz in front of the foot after the lip lands.
        splash = (visible & (brk > 0.55) & (rows > np.floor(bot + 0.5)) & (rows <= bot + 2.2) & sea
                  & (grit < 0.55 * brk * np.exp(-(rows - bot) / 1.3)))
        chars[splash] = np.where(churn > 0.5, "o", ":")[splash]
        rgb[splash] = (170, 198, 218)

        # Spray thrown above the lip, strongest in the middle of the break.
        burst = np.maximum(np.sin(np.pi * brk), 0) ** 1.5 * visible
        lift = top - rows
        reach = 0.8 + 2.4 * burst * np.clip(size / 2, 0, 1)
        flick = noise(cols * 1.3 + seed, rows * 2.9 + np.floor(t * 12))
        spray = (burst > 0.1) & (lift > 0.4) & (lift < reach) & (flick < 0.5 * burst * (1 - lift / reach))
        chars[spray] = np.where(flick < 0.07, "*", np.where(flick < 0.18, "'", "."))[spray]
        rgb[spray] = (215, 232, 242)


def sea_and_sand(t):
    lum, rgb = water(t)
    gap = Z - edge(X, t)                              # >0 water, <0 sand
    # Furthest the water has recently reached (smallest distance) leaves wet sand.
    ages = np.linspace(0, 6.0, 20)
    wet = np.max([np.where(Z > edge(X, t - a), 1 - a / 6.6, 0) for a in ages], axis=0)
    sand = gap < 0
    dry_lum = 0.16 + 0.30 * GRAIN
    moonlight = 1 + 0.3 * np.exp(-((col[HORIZON:] - M_COL) / 45) ** 2)
    tone = (1 + 0.40 * np.clip(RELIEF, -0.6, 1)) * (0.92 + 0.16 * GRAIN) * moonlight
    dry_rgb = np.array([132, 111, 88.]) * tone[..., None]
    wet_rgb = np.array([62, 58, 62.]) + (rgb - [14, 45, 90]) * 0.75
    k = wet[..., None]
    s_rgb = dry_rgb * (1 - k) + wet_rgb * k
    s_lum = dry_lum * (1 - wet) + (0.12 + 0.45 * lum) * wet
    lum = np.where(sand, s_lum, lum)
    rgb = np.where(sand[..., None], s_rgb, rgb)

    chars = RAMP[(lum.clip(0, 1) * (len(RAMP) - 1)).astype(int)]
    # Water is drawn with horizontal strokes, sand with grains.
    flat = np.array(list("  .-~~==≈≈≡"))
    chars = np.where(~sand, flat[(lum.clip(0, 1) * (len(flat) - 1)).astype(int)], chars)
    chars = np.where(~sand & (lum > 0.95), "*", chars)
    # Glyph follows the light: dense on lit slopes, sparse in shadow.
    level = np.clip((RELIEF + 1) * 2.5 + (GRAIN - 0.5) * 1.6, 0, 4.99).astype(int)
    grains = np.array(list(" .,:;"))[level]
    dry = sand & (wet < 0.25)
    chars = np.where(dry, grains, chars)
    ridge_line = dry & (RELIEF > 0.72) & (GRAIN > 0.35)
    chars = np.where(ridge_line, "~", chars)
    rgb = np.where(ridge_line[..., None], rgb * 1.18, rgb)
    for lo, mark, colour in ((0.975, "o", (150, 140, 128)), (0.99, "@", (215, 190, 170))):
        stone = dry & (PEBBLE > lo)
        chars = np.where(stone, mark, chars)
        rgb = np.where(stone[..., None], np.array(colour), rgb)

    # Shoreline foam: a ragged, broken lip with a thinning trail of lace behind it.
    tick = np.floor(t * 6)
    grit = noise(col[HORIZON:] + 0.37 * tick, row[HORIZON:] * 3.1)
    width = np.minimum(0.004 * Z**2 / EYE + 0.12, 0.45)
    jitter = 0.55 * width * (np.sin(7.3 * X + 2 * W_SURF * t) * np.sin(2.9 * X - W_SURF * t) + grit - 0.5)
    lip = np.exp(-((gap - jitter) / width) ** 2)
    front = (lip > 0.4) & (gap > -width) & (grit > 0.16) & (Z < 18)
    web = np.abs(np.sin(3.1 * X + 2.2 * np.sin(2.4 * Z + W_SURF * t))
                 + np.sin(4.3 * (gap) + 1.8 * np.sin(1.9 * X - W_SURF * t)))
    lace = (gap > 0) & (gap < 2.2) & (web < 0.45) & (grit < 0.9 * np.exp(-gap / 1.1)) & (Z < 18)
    chars = np.where(lace, np.where(grit > 0.22, ":", "\u00b0"), chars)
    rgb = np.where(lace[..., None], np.array([135, 172, 198.]), rgb)
    mix = np.clip(lip * 0.7 + grit * 0.45, 0, 0.999)
    marks = np.array(list(".\u00b7:\u00b0oo%@"))[(mix * 8).astype(int)]
    chars = np.where(front, marks, chars)
    rgb = np.where(front[..., None], np.array([200, 220, 235.]) * (0.45 + 0.55 * mix)[..., None], rgb)
    breakers(chars, rgb, t)
    return chars, rgb


# ---- beach life --------------------------------------------------------
# Two frames per sprite (legs alternate). Spaces are transparent.
BIG_CRAB = (["(\\/)     (\\/)", " \\\\_(o.o)_//", "  //#####\\\\", "  /\\     /\\"],
            ["(\\|)     (|/)", " \\\\_(o.o)_//", "  \\\\#####//", "  \\/     \\/"])
MID_CRAB = (["V (o o) V", " \\(###)/", " /\\   /\\"],
            ["v (o o) v", " \\(###)/", " \\/   \\/"])
TINY_CRAB = (["v(\"\")v", " /\\/\\"], ["v(\"\")v", " \\/\\/"])
HERMIT = (["   _@@_", "o_(@@@@)", " /\\/\\"], ["   _@@_", "o_(@@@@)", " \\/\\/"])
STARFISH = ([" \\ | /", "-- * --", " /   \\"],) * 2
SHELL = ([" _.._", "(\\||/)"],) * 2

# sprite, centre column, bottom row, travel (cells), trips per loop, phase, colour
CRITTERS = (
    (STARFISH, 54, 49, 0, 0, 0.0, (214, 112, 88)),
    (SHELL, 128, 46, 0, 0, 0.0, (222, 196, 184)),
    (SHELL, 8, 42, 0, 0, 0.0, (184, 170, 178)),
    (BIG_CRAB, 100, 50, 17, 1, 0.0, (255, 112, 68)),
    (MID_CRAB, 26, 46, 13, 2, 2.1, (232, 92, 62)),
    (TINY_CRAB, 72, 43, 9, 3, 4.0, (240, 140, 90)),
    (TINY_CRAB, 138, 50, 7, 2, 1.0, (222, 118, 80)),
    (HERMIT, 14, 50, 6, 1, 3.6, (206, 170, 128)),
)


def beach_life(chars, rgb, t, sea_t):
    for frames, x0, y0, travel, trips, phase, colour in CRITTERS:
        u = TAU * trips * t / LOOP + phase
        # The nested sine makes them pause, then scuttle.
        def where(u_):
            return x0 + travel * np.sin(u_ + 0.75 * np.sin(2 * u_))
        x = int(np.rint(where(u)))
        moving = abs(where(u + 0.01) - where(u)) > 0.025 * max(travel, 1) / 10
        sprite = frames[int(t * 8) % 2 if moving else 0]
        width = max(map(len, sprite))
        cx = min(max(x, 0), W - 1)
        if Z[y0 - HORIZON, cx] > edge(X[y0 - HORIZON, cx], sea_t) - 0.25:
            continue                          # submerged: hidden until the water drains
        left, top = x - width // 2, y0 - len(sprite) + 1
        # Soft shadow, offset away from the moon.
        if y0 + 1 < H:
            rgb[y0 + 1, max(left - 2, 0):max(left + width - 2, 0)] *= 0.55
        for j, line in enumerate(sprite):
            for i, c in enumerate(line):
                if c != " " and 0 <= left + i < W and 0 <= top + j < H:
                    chars[top + j, left + i] = c
                    rgb[top + j, left + i] = colour


# ---- sky ---------------------------------------------------------------
# Many faint stars and few bright ones: brightness follows a steep power law.
STARS = [(rng.integers(0, W), rng.integers(0, HORIZON - 1), rng.uniform(0, TAU),
          loop_freq(rng.uniform(0.5, 3)), rng.random() ** 3) for _ in range(420)]
TINTS = np.array([[185, 205, 255], [255, 255, 255], [255, 232, 200]], float)


def sky(t):
    k = (row[:HORIZON] / HORIZON)[..., None] ** 2
    base = np.array([5, 8, 22.]) + k * np.array([18, 32, 55.])
    c, r = col[:HORIZON], row[:HORIZON]
    dist = np.hypot(c - M_COL, 2 * (r - M_ROW))
    base = base + (np.exp(-dist / 11) * 0.75 + np.exp(-dist / 38) * 0.3)[..., None] * np.array([85, 92, 105.])
    # Whole-number frequencies in u make the drift loop seamlessly.
    u = TAU * (c / W - t / SET_LOOP)
    shape = (np.sin(2 * u + 0.45 * r) + 0.8 * np.sin(3 * u - 0.8 * r + 2)
             + 0.45 * np.sin(7 * u + 0.9 * r + 2 * np.sin(2 * u)) + 0.25 * np.sin(13 * u - 1.3 * r))
    band = np.exp(-((r - 12.5) / 2.8) ** 2) + 0.6 * np.exp(-((r - 5) / 1.8) ** 2) * (c < 66)
    dens = smooth((shape * band - 0.25) / 1.3)
    near = np.exp(-dist / 28)[..., None]
    body = np.array([32, 41, 66.]) + near * np.array([62, 62, 56.])
    rim = (4 * dens * (1 - dens))[..., None] * (0.12 + near) * np.array([70, 72, 70.])
    cover = (0.85 * dens)[..., None]
    base = base * (1 - cover) + body * cover + rim
    return np.full((HORIZON, W), " ", dtype="<U1"), base, dens


def render(t):
    sea_t = t % SET_LOOP
    t = t % LOOP
    chars = np.full((H, W), " ", dtype="<U1")
    rgb = np.zeros((H, W, 3))
    sc, glow, dens = sky(sea_t)
    chars[:HORIZON] = sc
    rgb[:HORIZON] = glow
    # Drawn faint to bright, so large stars sit on top.
    for i, (x, y, phase, freq, mag) in sorted(enumerate(STARS), key=lambda s_: s_[1][4]):
        twinkle = 0.75 + 0.25 * np.sin(freq * t + phase)
        c = "." if mag < 0.45 else "\u00b7" if mag < 0.65 else "+" if mag < 0.88 else "*"
        tint = TINTS[i % 3]
        if dens[y, x] > 0.3:
            continue                         # behind a cloud
        chars[y, x] = c
        rgb[y, x] = tint * (0.38 + 0.62 * mag) * twinkle
        if mag > 0.95:                       # brightest: four diffraction spikes
            for ox, oy, sp in ((-1, 0, "-"), (1, 0, "-"), (0, -1, "|"), (0, 1, "|")):
                if 0 <= x + ox < W and 0 <= y + oy < HORIZON:
                    chars[y + oy, x + ox] = sp
                    rgb[y + oy, x + ox] = tint * 0.5 * twinkle

    # Moon: a shaded disc with dark maria, and a halo.
    dx, dy = (col - M_COL) / 11.0, (row - M_ROW) / 5.5
    rad = np.hypot(dx, dy)
    disc = rad <= 1
    maria = sum(np.exp(-((dx - a) ** 2 + (dy - b) ** 2) / s)
                for a, b, s in ((-.35, -.3, .07), (.15, .15, .1), (-.2, .45, .03), (.5, -.2, .03)))
    tone = np.clip(1.0 - 0.45 * maria - 0.2 * rad**4, 0, 1)
    chars[disc] = np.array(list(":=+*#%@"))[(tone[disc] * 6).astype(int)]
    rgb[disc] = np.array([255, 246, 215]) * tone[disc][:, None]

    # Shooting stars: fixed schedule, so the loop stays seamless.
    for start, x0, y0, dx_, dy_ in ((2.0, 20, 2, 34, 8), (9.5, 140, 1, -28, 9), (13.2, 52, 4, 22, 6)):
        age = t - start
        if 0 <= age < 1.1:
            for j in range(14):
                a_ = age - j * 0.028
                if a_ < 0:
                    break
                x, y = int(x0 + dx_ * a_), int(y0 + dy_ * a_)
                if 0 <= x < W and 0 <= y < HORIZON:
                    chars[y, x] = "*" if j == 0 else ("\\" if dx_ > 0 else "/")
                    rgb[y, x] = np.array([235, 240, 255]) * (1 - j / 15) * np.sin(np.pi * age / 1.1) ** 0.4

    sea_c, sea_rgb = sea_and_sand(sea_t)
    chars[HORIZON:] = sea_c
    rgb[HORIZON:] = sea_rgb
    beach_life(chars, rgb, t, sea_t)
    # Light layer: the soft colour behind each letter.
    light = rgb * 0.34 + np.array([3, 5, 14.])
    light[:HORIZON] = glow
    light[:HORIZON][disc[:HORIZON]] = rgb[:HORIZON][disc[:HORIZON]] * 0.55
    return chars, rgb.clip(0, 255), light.clip(0, 255)


# ---- drawing -----------------------------------------------------------
CW, CH = 7, 13
_atlas = {}


def glyph(c):
    """Greyscale mask of one character, rendered once and cached."""
    if c not in _atlas:
        from PIL import Image, ImageDraw, ImageFont
        for name in ("consola.ttf", "DejaVuSansMono.ttf", "Menlo.ttc"):
            try:
                font = ImageFont.truetype(name, 11)
                break
            except OSError:
                font = ImageFont.load_default()
        im = Image.new("L", (CW, CH))
        ImageDraw.Draw(im).text((0, 0), c, 255, font)
        _atlas[c] = np.asarray(im, np.float32) / 255
    return _atlas[c]


def headland(im, t):
    """Rocky point, pines and a lighthouse, in pixel space for a clean outline."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(im, "RGBA")
    y0 = HORIZON * CH + 2
    xs = np.arange(0, 366, 3)
    u = xs / 365
    hill = 74 * (1 - u) ** 0.75 * (1 + 0.13 * np.sin(17 * u) + 0.07 * np.sin(43 * u + 1)) + 3 * (u < 0.97)
    pts = [(int(a), int(y0 - b)) for a, b in zip(xs, hill)]
    d.polygon([(0, y0)] + pts + [(365, y0)], fill=(9, 15, 28, 255))
    d.line(pts, fill=(72, 94, 128, 170), width=1)                  # moonlit rim
    trees = np.random.default_rng(5)
    for a in np.sort(trees.uniform(0, 205, 46)):
        if 62 < a < 112:
            continue                                               # clearing for the tower
        foot = y0 - np.interp(a, xs, hill) + 4
        tall = trees.uniform(9, 21)
        for frac, half in ((1.0, 2.6), (0.72, 3.8), (0.46, 5.0)):
            d.polygon([(a, foot - tall * frac), (a - half, foot - tall * (frac - 0.46)),
                       (a + half, foot - tall * (frac - 0.46))], fill=(7, 13, 24, 255))
    lx = 88
    foot = int(y0 - np.interp(lx, xs, hill)) + 2
    top = foot - 40
    d.polygon([(lx - 7, foot), (lx - 4, top), (lx + 4, top), (lx + 7, foot)], fill=(112, 124, 146, 255))
    d.polygon([(lx, foot), (lx, top), (lx + 4, top), (lx + 7, foot)], fill=(160, 170, 188, 255))
    d.rectangle((lx - 6, top - 2, lx + 6, top), fill=(30, 36, 52, 255))
    lit = max(0.0, np.cos(TAU * t / 4)) ** 6
    for sign in (-1, 1):
        if lit > 0.05:
            d.polygon([(lx, top - 6), (lx + sign * 150, top - 17), (lx + sign * 150, top + 3)],
                      fill=(255, 226, 150, int(34 * lit)))
    d.rectangle((lx - 3, top - 9, lx + 3, top - 3), fill=(int(150 + 105 * lit), int(130 + 100 * lit), 110, 255))
    d.polygon([(lx - 5, top - 9), (lx, top - 15), (lx + 5, top - 9)], fill=(24, 30, 46, 255))


def frame(t):
    """Composite all cells at once: pixel = light + mask * (ink - light)."""
    from PIL import Image, ImageChops, ImageFilter
    chars, ink, light = render(t)
    names, ids = np.unique(chars, return_inverse=True)
    masks = np.stack([glyph(str(c)) for c in names])[ids.reshape(H, W)]
    ink, light = ink[:, :, None, None, :], light[:, :, None, None, :]
    px = light + masks[..., None] * (ink - light)
    px = px.transpose(0, 2, 1, 3, 4).reshape(H * CH, W * CW, 3)
    im = Image.fromarray(px.clip(0, 255).astype(np.uint8))
    headland(im, t % LOOP)
    # Soft glow: blur a quarter-size copy and screen it back on top.
    small = im.resize((im.width // 4, im.height // 4)).filter(ImageFilter.GaussianBlur(2))
    halo = small.resize(im.size, Image.BILINEAR).point(lambda v: int(v * 0.5))
    return ImageChops.screen(im, halo)


def save_gif(path, start=0.0, seconds=12.0, fps=10, scale=1.0):
    from PIL import Image
    from PIL import ImageDraw
    frames = int(seconds * fps)
    images, palette = [], None
    for i in range(frames):
        im = frame(start + i / fps)
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
        if palette is None:
            # One shared palette. Large swatches stop rare colours (crabs) being dropped.
            sample = Image.new("RGB", (im.width, im.height * 2))
            sample.paste(im, (0, 0))
            keys = [c[-1] for c in CRITTERS] + [(255, 245, 205), (255, 214, 120)]
            draw = ImageDraw.Draw(sample)
            band = im.width // len(keys)
            for k, colour in enumerate(keys):
                for step, level in enumerate((1.0, 0.8, 0.6, 0.4)):
                    y = im.height + step * im.height // 4
                    draw.rectangle((k * band, y, (k + 1) * band, y + im.height // 4),
                                   tuple(int(v * level) for v in colour))
            palette = sample.quantize(128)
        images.append(im.quantize(palette=palette, dither=Image.Dither.NONE))
    images[0].save(path, save_all=True, append_images=images[1:],
                   duration=int(1000 / fps), loop=0)


def play():
    import pygame
    pygame.init()
    screen = pygame.display.set_mode((W * CW, H * CH), pygame.SCALED | pygame.RESIZABLE)
    pygame.display.set_caption("Moonlit Shore  |  Space pause, R restart, S screenshot, Esc exit")
    clock = pygame.time.Clock()
    t, paused, running = 0.0, False, True
    while running:
        dt = clock.tick(30) / 1000
        if not paused:
            t += dt
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    t = 0.0
                elif e.key == pygame.K_s:
                    pygame.image.save(screen, f"shore_{int(time.time())}.png")
        im = frame(t)
        screen.blit(pygame.image.frombuffer(im.tobytes(), im.size, "RGB"), (0, 0))
        pygame.display.flip()
    pygame.quit()


BIG_SET = 7.0                # GIF clip start time (s): the first big set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", help="export an animated GIF to this path")
    args = ap.parse_args()
    save_gif(args.gif, start=BIG_SET, scale=0.7) if args.gif else play()


if __name__ == "__main__":
    main()