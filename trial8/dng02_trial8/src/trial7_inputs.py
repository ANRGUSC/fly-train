"""Study stimulus and target conventions. Keep stimulus labels outside the brain."""
from __future__ import annotations

import numpy as np

# Direction of the moving pattern as seen by the fly. See Namiki et al., Fig S3B.
GROUPS = {"yaw_left": "Y+", "yaw_right": "Y-", "roll_left": "R-", "roll_right": "R+",
          "pitch_up": "P-", "pitch_down": "P+", "progressive": "Pg", "regressive": "Rg"}
# Alias for decoding historical arrays only. Legacy renderer applied the forward
# matrix to the lookup ray for roll and pitch, reversing apparent pattern motion.
LEGACY_KEY = {**{k: k for k in (*GROUPS, "static")},
              "pitch_down": "pitch_up", "pitch_up": "pitch_down",
              "roll_left": "roll_right", "roll_right": "roll_left"}
WIDTH, HEIGHT, STEP = 96, 32, np.deg2rad(2.25)
DT = .02
N_FRAMES = 450


def targets(path, *, include_yaw):
    """Read only authorized grand means. 0 to <3 s, left then right."""
    import h5py
    result = {}
    grid = np.arange(150) * DT
    with h5py.File(path, "r") as f:
        for name, code in GROUPS.items():
            if not include_yaw and name.startswith("yaw"):
                continue
            g = f["fig4D " + code]
            time = g["xF"][()].ravel()
            if not (np.diff(time) > 0).all() or time[0] > grid[0] or time[-1] < grid[-1]:
                raise ValueError("Invalid target time axis")
            z = np.column_stack([np.interp(grid, time, g[key][()].ravel())
                                 for key in ("yFLgrandMn", "yFRgrandMn")])
            if not np.isfinite(z).all():
                raise ValueError("Invalid target")
            result[name] = z
    return result


def bitmap(texture_id):
    """One fixed spherical starfield, period 360 degrees in azimuth."""
    rng = np.random.Generator(np.random.PCG64(texture_id))
    return np.where(rng.random((40, 80)) < 3 / 13, .95, .08).astype(np.float32)


def screen_rays():
    az, el = np.meshgrid(((WIDTH-1)/2 - np.arange(WIDTH)) * STEP,
                         ((HEIGHT-1)/2 - np.arange(HEIGHT)) * STEP)
    return np.stack((np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)), -1)


def source_rays(rays, condition, elapsed):
    """Inverse lookup. Body frame is forward, left, up. Freeze the final moving image."""
    rays = np.asarray(rays, dtype=float)
    t = np.clip(elapsed, 0., 3. - DT)
    if condition == "static":
        return rays
    if condition not in GROUPS:
        raise ValueError(condition)
    if condition in ("progressive", "regressive"):
        pos = np.array([(.35 if condition == "progressive" else -.35)*t, 0., 0.])
        p = rays @ pos
        dist = -p + np.sqrt(p*p + 4.**2 - pos @ pos)
        return (pos + dist[..., None]*rays)/4.
    # Seen from the fly, positive roll moves the top right, positive pitch
    # moves the center down, and negative yaw moves the center right.
    angle = np.deg2rad(30.) * t * (1 if condition in ("roll_right", "pitch_down", "yaw_left") else -1)
    c, s = np.cos(angle), np.sin(angle)
    axis = condition.split("_")[0]
    forward = {"roll": [[1,0,0], [0,c,-s], [0,s,c]],
               "pitch": [[c,0,s], [0,1,0], [-s,0,c]],
               "yaw": [[c,-s,0], [s,c,0], [0,0,1]]}[axis]
    return rays @ np.asarray(forward)


def led(texture, condition, frame):
    """Return the actual LED image to use for both display and receptor sampling."""
    if not 0 <= frame < N_FRAMES:
        raise ValueError(frame)
    x, y, z = np.moveaxis(source_rays(screen_rays(), condition, (frame-150)*DT), -1, 0)
    col = np.floor((np.arctan2(y, x)+np.pi)/(2*STEP)).astype(int) % 80
    row = np.floor((np.arcsin(np.clip(z, -1., 1.))+np.pi/2)/(2*STEP)).astype(int).clip(0, 39)
    return texture[row, col]


def receptors(image, rays, valid):
    """Sample the same LED pixels displayed in the preview, gray outside the arena."""
    x, y, z = np.asarray(rays).T
    col = WIDTH//2 - 1 - np.floor(np.arctan2(y, x)/STEP).astype(int)
    row = HEIGHT//2 - 1 - np.floor(np.arcsin(np.clip(z, -1., 1.))/STEP).astype(int)
    ok = (col >= 0) & (col < WIDTH) & (row >= 0) & (row < HEIGHT) & np.asarray(valid, bool)
    result = np.full(len(row), .5, dtype=np.float32)
    result[ok] = image[row[ok], col[ok]]
    return result
