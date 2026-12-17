"""LiDAR-only voxel off-road mapping in the style of G-VOM, in PyTorch (CPU or GPU).

Written from the method description in Overbye and Saripalli, "G-VOM: A GPU Accelerated Voxel
Off-Road Mapping System" (IEEE IV 2022, arXiv 2109.13176). Default parameter values are those of
the authors' ROS 1 launch file (github.com/unmannedlab/G-VOM, GPL-3.0); no code was copied from it.

Per scan (pointcloud processing):
  - points are moved into the odometry frame; points closer than ``min_distance`` are dropped;
  - every point adds a hit to its voxel, and every voxel its ray passes through on the way from
    the sensor adds a miss (pass-through); each voxel keeps the lowest return height;
  - the scan's voxels are stored in a buffer of the last ``buffer_size`` scans.
Map processing (combining the buffer into one rolling map centred on the newest scan):
  - height map: lowest return of the lowest occupied voxel in each column; cells within
    ``robot_radius`` of the vehicle that have no return get the vehicle's ground height;
  - positive obstacles: voxels between ``positive_obstacle_threshold`` and ``robot_height``
    above the height map with more than ``min_obstacle_hits`` returns; their density
    hits / (hits + misses) splits them into hard (dense, solid) and soft (sparse, e.g. vegetation)
    obstacles at ``density_threshold``;
  - slope and roughness from a least-squares plane over the 3 x 3 cells around each cell
    (roughness = mean squared residual); slope at or above ``slope_obstacle_threshold`` is a
    hard obstacle;
  - negative obstacles: cells without a height but seen as free space; the nearest heights found
    in four cone-shaped directions (up to ``negative_search_cells``) are compared, and a height
    difference above ``negative_obstacle_threshold`` marks a negative obstacle (hole or drop).

Differences from the authors' code, on purpose: slope is reported as the plane's tilt angle,
roughness as the plain mean squared residual (the paper's definition, not its logarithm), and all
four search directions are always used for negative obstacles.
"""
from collections import deque
from dataclasses import dataclass, fields
import math

import numpy as np
import torch

STATES = ('unobserved', 'traversable', 'soft_obstacle', 'hard_obstacle', 'negative_obstacle')


@dataclass
class GvomSettings:
    xy_resolution: float = .4
    z_resolution: float = .4
    xy_size: int = 256
    z_size: int = 64
    buffer_size: int = 4
    min_distance: float = 1.
    max_range: float = 0.             # 0 = no limit beyond the map
    positive_obstacle_threshold: float = .5
    negative_obstacle_threshold: float = .5
    density_threshold: float = .5
    slope_obstacle_threshold: float = .3   # rad
    robot_height: float = 2.
    robot_radius: float = 4.
    ground_to_lidar_height: float = 1.
    min_obstacle_hits: int = 10
    negative_search_cells: int = 15
    ray_step_fraction: float = .5     # ray sample spacing as a fraction of the smaller resolution
    ray_chunk_points: int = 4096

    def __post_init__(self):
        if min(self.xy_resolution, self.z_resolution) <= 0 or self.xy_size < 8 or self.z_size < 4:
            raise ValueError('Resolutions must be positive and the map at least 8 x 8 x 4')
        if self.buffer_size < 1 or not 0 < self.ray_step_fraction <= 1:
            raise ValueError('Need buffer_size >= 1 and 0 < ray_step_fraction <= 1')
        if not 0 <= self.density_threshold <= 1:
            raise ValueError('density_threshold is a fraction in [0, 1]')

    @classmethod
    def from_dict(cls, values):
        names = {f.name for f in fields(cls)}
        unknown = set(values) - names
        if unknown:
            raise ValueError(f'Unknown G-VOM settings: {sorted(unknown)}')
        return cls(**values)


def pick_device(requested='auto'):
    """'cpu', 'cuda' or 'auto'. A GPU is only used if a small kernel actually runs on it."""
    if requested == 'cpu':
        return torch.device('cpu')
    try:
        if torch.cuda.is_available():
            x = torch.ones(64, 64, device='cuda')
            float((x @ x).sum())
            return torch.device('cuda')
    except Exception:  # e.g. a GPU this PyTorch build has no kernels for
        if requested == 'cuda':
            raise
    if requested == 'cuda':
        raise RuntimeError('CUDA requested but not usable')
    return torch.device('cpu')


@dataclass
class ScanVoxels:
    origin: torch.Tensor   # integer voxel coordinates of the scan grid's corner
    index: torch.Tensor    # flat index of each voxel touched in the scan grid
    hits: torch.Tensor
    total: torch.Tensor    # hits + misses
    min_z: torch.Tensor    # lowest return height (m), +inf if none


@dataclass
class GvomMaps:
    origin: np.ndarray         # world x, y of cell [0, 0]'s corner and z of voxel layer 0 (m)
    resolution: float
    ego: np.ndarray            # sensor position (m)
    height: np.ndarray         # m, NaN where unknown
    inferred_height: np.ndarray
    observed: np.ndarray       # height map defined (returns, or the area under the vehicle)
    obstacle_density: np.ndarray  # NaN where no positive obstacle
    slope: np.ndarray          # rad, NaN where not fitted
    roughness: np.ndarray      # mean squared residual (m^2), NaN where not fitted
    hard: np.ndarray
    soft: np.ndarray
    negative: np.ndarray
    state: np.ndarray          # index into STATES
    voxels: dict               # occupied voxels: centres (m), density, hits


class Gvom:
    def __init__(self, settings=GvomSettings(), device='auto'):
        self.s = settings
        self.device = pick_device(device) if isinstance(device, str) else device
        self.buffer = deque(maxlen=settings.buffer_size)
        self.latest_ego = None

    # ----- pointcloud processing -------------------------------------------------------------
    def _origin(self, ego):
        s = self.s
        ix, iy = math.floor(ego[0]/s.xy_resolution), math.floor(ego[1]/s.xy_resolution)
        iz = math.floor(ego[2]/s.z_resolution)
        return np.array([ix-s.xy_size//2, iy-s.xy_size//2, iz-s.z_size//2], dtype=np.int64)

    def process_pointcloud(self, points, sensor_position):
        """Add one scan. ``points`` (N, 3) and ``sensor_position`` (3,) in the odometry frame."""
        s, dev = self.s, self.device
        W, H = s.xy_size, s.z_size
        N = W*W*H
        points = np.asarray(points, dtype=np.float64)
        sensor_position = np.asarray(sensor_position, dtype=np.float64)
        points = points[np.isfinite(points).all(1)]
        r = np.linalg.norm(points-sensor_position, axis=1)
        keep = r >= s.min_distance
        if s.max_range > 0:
            keep &= r <= s.max_range
        origin = self._origin(sensor_position)
        res = np.array([s.xy_resolution, s.xy_resolution, s.z_resolution])
        corner = origin*res
        # Work in voxel units relative to the scan grid's corner (float32 keeps cm precision here).
        p = torch.as_tensor(((points[keep]-corner)/res).astype(np.float32), device=dev)
        ego = torch.as_tensor(((sensor_position-corner)/res).astype(np.float32), device=dev)
        size = torch.tensor([W, W, H], device=dev, dtype=torch.float32)
        z_world = torch.as_tensor(points[keep, 2].astype(np.float32), device=dev)

        def flat(v):  # integer voxel coordinates (..., 3) -> flat index
            return (v[..., 0]*W+v[..., 1])*H+v[..., 2]

        end_v = torch.floor(p).int()
        end_in = ((p >= 0) & (p < size)).all(1)
        end_flat = flat(end_v)
        hit_flat = end_flat[end_in].long()
        hits = torch.bincount(hit_flat, minlength=N).int()
        min_z = torch.full((N,), math.inf, device=dev)
        min_z.scatter_reduce_(0, hit_flat, z_world[end_in], reduce='amin')

        misses = torch.zeros(N, dtype=torch.int32, device=dev)
        # Ray samples in voxel units; a sample spacing below one voxel visits every voxel on the way.
        scale = torch.tensor([1., 1., s.xy_resolution/s.z_resolution], device=dev)
        step = s.ray_step_fraction*min(1., s.z_resolution/s.xy_resolution)
        n_samples = 0
        # Rays sorted by length, so each chunk is padded only to rays of similar length.
        order = torch.argsort(torch.linalg.norm((p-ego)/scale, dim=1))
        p, end_flat = p[order], end_flat[order]
        for start in range(0, len(p), s.ray_chunk_points):
            q = p[start:start+s.ray_chunk_points]
            d = q-ego
            length = torch.linalg.norm(d/scale, dim=1)       # in xy-voxel units
            if not len(q):
                continue
            n = int(torch.ceil(length.max()/step).item())
            t = torch.arange(n, device=dev, dtype=torch.float32)*step
            frac = t[None, :]/length.clamp(min=1e-6)[:, None]                     # (m, n)
            samples = ego+d[:, None, :]*frac[..., None]                              # (m, n, 3)
            valid = (frac < 1) & ((samples >= 0) & (samples < size)).all(2)
            keys = flat(torch.floor(samples).int())
            valid &= keys != end_flat[start:start+len(q), None]                     # not the end voxel
            # Count each voxel once per ray: samples are ordered, so drop repeats of the previous one.
            valid[:, 1:] &= keys[:, 1:] != keys[:, :-1]
            keys = keys[valid].long()
            n_samples += len(keys)
            misses += torch.bincount(keys, minlength=N).int()

        total = hits+misses
        touched = torch.nonzero(total).squeeze(1)
        self.buffer.append(ScanVoxels(torch.as_tensor(origin, device=dev), touched.int(), hits[touched],
                                      total[touched], min_z[touched]))
        self.latest_ego = sensor_position.copy()
        return dict(points=int(len(p)), hit_points=int(len(hit_flat)), ray_samples=n_samples,
                    voxels=int(len(touched)))

    # ----- map processing --------------------------------------------------------------------
    def combine_maps(self):
        if not self.buffer:
            raise RuntimeError('No scan processed yet')
        s, dev = self.s, self.device
        W, H = s.xy_size, s.z_size
        origin_np = self._origin(self.latest_ego)
        origin = torch.as_tensor(origin_np, device=dev)
        hits = torch.zeros(W*W*H, dtype=torch.int32, device=dev)
        total = torch.zeros_like(hits)
        min_z = torch.full((W*W*H,), math.inf, device=dev)
        for scan in self.buffer:
            i = scan.index.long()
            v = torch.stack([i//(W*H), (i//H) % W, i % H], 1)+(scan.origin-origin)
            ok = ((v >= 0) & (v < torch.tensor([W, W, H], device=dev))).all(1)
            flat = (v[ok, 0]*W+v[ok, 1])*H+v[ok, 2]
            hits.index_add_(0, flat, scan.hits[ok])
            total.index_add_(0, flat, scan.total[ok])
            min_z.scatter_reduce_(0, flat, scan.min_z[ok], reduce='amin')
        hits, total, min_z = hits.view(W, W, H), total.view(W, W, H), min_z.view(W, W, H)
        z_index = torch.arange(H, device=dev)
        z0 = float(origin[2])*s.z_resolution
        xy0 = origin_np[:2]*s.xy_resolution

        # Height map: lowest return of the lowest occupied voxel.
        occupied = hits > 0
        has = occupied.any(2)
        lowest = torch.where(occupied, z_index, H).amin(2).clamp(max=H-1)
        height = torch.gather(min_z, 2, lowest[..., None])[..., 0]
        height = torch.where(has, height, torch.tensor(math.nan, device=dev))
        cx = (torch.arange(W, device=dev)+.5)*s.xy_resolution+float(xy0[0])
        cy = (torch.arange(W, device=dev)+.5)*s.xy_resolution+float(xy0[1])
        ego = torch.as_tensor(self.latest_ego, device=dev, dtype=torch.float32)
        near = (cx[:, None]-ego[0])**2+(cy[None, :]-ego[1])**2 <= s.robot_radius**2
        height = torch.where(near & ~has, ego[2]-s.ground_to_lidar_height, height)
        observed = torch.isfinite(height)

        # Inferred height: bottom of the lowest voxel seen as free space.
        free = (total > 0) & (hits == 0)
        first_free = torch.where(free, z_index, H).amin(2)
        inferred = torch.where(first_free < H, z0+first_free.float()*s.z_resolution,
                               torch.tensor(math.nan, device=dev))

        # Positive obstacles and their density.
        h = torch.nan_to_num(height, nan=-1e6)
        lo = torch.floor((h+s.positive_obstacle_threshold-z0)/s.z_resolution).long()+1
        hi = torch.floor((h+s.robot_height-z0)/s.z_resolution).long()
        window = observed & (lo >= 0) & (hi < H)
        band = (window[..., None] & (z_index >= lo[..., None]) & (z_index <= hi[..., None])
                & (hits > s.min_obstacle_hits))
        band_hits = torch.where(band, hits, 0).sum(2).float()
        band_total = torch.where(band, total, 0).sum(2).float()
        positive = band_total > 0
        density = torch.where(positive, band_hits/band_total.clamp(min=1), torch.tensor(math.nan, device=dev))

        slope, roughness = self._slope_roughness(height)
        steep = torch.nan_to_num(slope, nan=0.) >= s.slope_obstacle_threshold
        negative = self._negative(height, inferred)
        hard = (positive & (torch.nan_to_num(density) > s.density_threshold)) | steep | negative
        soft = positive & ~hard
        state = torch.full((W, W), STATES.index('unobserved'), dtype=torch.uint8, device=dev)
        state[observed] = STATES.index('traversable')
        state[soft] = STATES.index('soft_obstacle')
        state[hard] = STATES.index('hard_obstacle')
        state[negative] = STATES.index('negative_obstacle')

        occ = occupied.nonzero()
        res = torch.tensor([s.xy_resolution, s.xy_resolution, s.z_resolution], device=dev)
        centres = (occ+origin+.5)*res
        voxel_hits = hits[occupied]
        voxels = dict(centres=centres.cpu().numpy(), hits=voxel_hits.cpu().numpy(),
                      density=(voxel_hits.float()/total[occupied].float()).cpu().numpy())
        n = lambda x: x.cpu().numpy()  # noqa: E731
        return GvomMaps(origin=np.array([xy0[0], xy0[1], z0]), resolution=s.xy_resolution,
                        ego=self.latest_ego.copy(), height=n(height), inferred_height=n(inferred),
                        observed=n(observed), obstacle_density=n(density), slope=n(slope),
                        roughness=n(roughness), hard=n(hard), soft=n(soft), negative=n(negative),
                        state=n(state), voxels=voxels)

    def _slope_roughness(self, height):
        """Least-squares plane z = a x + b y + c over each 3 x 3 window (at least 3 cells)."""
        r = self.s.xy_resolution
        valid = torch.isfinite(height).float()
        z = torch.nan_to_num(height)
        pad = lambda x: torch.nn.functional.pad(x[None, None], (1, 1, 1, 1))[0, 0]  # noqa: E731
        vz, zz = pad(valid), pad(z)
        W = height.shape[0]
        offsets = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        V = torch.stack([vz[1+dx:1+dx+W, 1+dy:1+dy+W] for dx, dy in offsets])
        Z = torch.stack([zz[1+dx:1+dx+W, 1+dy:1+dy+W] for dx, dy in offsets])
        X = torch.tensor([dx*r for dx, _ in offsets], device=height.device)[:, None, None].expand_as(Z)
        Y = torch.tensor([dy*r for _, dy in offsets], device=height.device)[:, None, None].expand_as(Z)
        n = V.sum(0)
        safe = n.clamp(min=1)
        mx, my, mz = (V*X).sum(0)/safe, (V*Y).sum(0)/safe, (V*Z).sum(0)/safe
        dx, dy, dz = X-mx, Y-my, Z-mz
        xx, xy, yy = (V*dx*dx).sum(0), (V*dx*dy).sum(0), (V*dy*dy).sum(0)
        xz, yz = (V*dx*dz).sum(0), (V*dy*dz).sum(0)
        det = xx*yy-xy*xy
        good = (n >= 3) & (det.abs() > 1e-9) & torch.isfinite(height)
        det = torch.where(good, det, torch.ones_like(det))
        a = (yy*xz-xy*yz)/det
        b = (xx*yz-xy*xz)/det
        residual = (V*(dz-a*dx-b*dy)**2).sum(0)/safe
        nan = torch.tensor(math.nan, device=height.device)
        return (torch.where(good, torch.atan(torch.sqrt(a*a+b*b)), nan),
                torch.where(good, residual, nan))

    def _negative(self, height, inferred):
        """Unseen cells next to a drop: compare the nearest known heights in four cone directions."""
        s = self.s
        W, R = height.shape[0], s.negative_search_cells
        known = torch.isfinite(height)
        candidate = ~known & torch.isfinite(inferred)
        if not candidate.any():
            return candidate
        big = 1e6
        # Channel 0 gives the highest, channel 1 (negated) the lowest known height in a window.
        values = torch.stack([torch.where(known, height, -big), torch.where(known, -height, -big)])
        padded = torch.nn.functional.pad(values, (R, R, R, R), value=-big)          # (2, W+2R, W+2R)
        found_max = torch.full_like(height, -math.inf)
        found_min = torch.full_like(height, math.inf)
        found_any = torch.zeros_like(known)
        for transpose in (False, True):
            grid = padded.transpose(1, 2) if transpose else padded
            for sign in (1, -1):
                # Rings at distance i = 1..R along the axis, within +-i across it (a cone).
                rings = []
                for i in range(1, R+1):
                    rows = grid[:, R+sign*i:R+sign*i+W, :]                            # (2, W, W+2R)
                    pooled = torch.nn.functional.max_pool1d(rows, 2*i+1, stride=1)  # (2, W, W+2R-2i)
                    rings.append(pooled[:, :, R-i:R-i+W])
                rings = torch.stack(rings)                                             # (R, 2, W, W)
                if transpose:
                    rings = rings.transpose(2, 3)
                seen = rings[:, 0] > -big/2                                            # (R, W, W)
                hit = seen.any(0) & candidate
                first = seen.int().argmax(0)                                           # nearest ring
                ring = torch.gather(rings, 0, first[None, None].expand(1, 2, W, W))[0]
                found_max = torch.where(hit, torch.maximum(found_max, ring[0]), found_max)
                found_min = torch.where(hit, torch.minimum(found_min, -ring[1]), found_min)
                found_any |= hit
        top = torch.maximum(found_max, torch.nan_to_num(inferred, nan=-math.inf))
        return candidate & found_any & ((top-found_min) > s.negative_obstacle_threshold)
