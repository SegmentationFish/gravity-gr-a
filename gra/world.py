import torch
import torch.nn as nn
import torch.nn.functional as F


class GrAWorld(nn.Module):
    """Differentiable gravitational world: the whole generative model.

    No neural network is involved. Each tag owns K bodies with physical parameters
    (position, velocity, push, mass, radius, anisotropy) plus an emission colour;
    an image is rendered analytically from the gravitational weights of those bodies.

    M = number of condition tags. Conditioning is a multi-hot vector (B, M);
    each tag owns a row of body parameters and a combination blends those rows.
    """

    BG_WEIGHT = 0.3  # pseudo-body weight of the background colour

    def __init__(self, size=64, K=6, M=3, T_phys=8, dt=0.15):
        super().__init__()
        self.size, self.K, self.M = size, K, M
        self.T_phys, self.dt = T_phys, dt
        # Bodies start on a dense grid covering the image (16x8 for K=128), with small
        # radii and steep per-body potentials so each body paints a fine local patch.
        cols = max(4, int(round((K * 2) ** 0.5)))
        rows = max(1, (K + cols - 1) // cols)
        xs = torch.linspace(-0.85, 0.85, cols)
        ys = torch.linspace(-0.85, 0.85, rows)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)      # (cols*rows, 2)
        reps = (K + base.shape[0] - 1) // base.shape[0]
        centers = base.repeat(reps, 1)[:K]                                 # (K, 2)
        self.mu0 = nn.Parameter(
            centers.unsqueeze(0).repeat(M, 1, 1) + torch.randn(M, K, 2) * 0.025
        )
        self.v0 = nn.Parameter(torch.zeros(M, K, 2))
        self.push = nn.Parameter(torch.randn(M, K, 2) * 0.01)
        self.log_m = nn.Parameter(torch.randn(M, K) * 0.3 + 0.8)
        self.log_r = nn.Parameter(torch.randn(M, K) * 0.3 - 3.0)
        self.log_p = nn.Parameter(torch.tensor(3.0))
        self.aniso = nn.Parameter(torch.zeros(M, K, 2))
        self.coupling = nn.Parameter(torch.zeros(K, K))
        self.bg = nn.Parameter(torch.zeros(2))
        self.color = nn.Parameter(torch.randn(M, K, 3) * 0.5)  # per-body emission colour logits
        self.bg_rgb = nn.Parameter(torch.zeros(3))             # background colour logits
        self.log_g = nn.Parameter(torch.tensor(-6.0))          # gravitational constant (softplus)
        self.theta = nn.Parameter(torch.zeros(M, K))           # per-body ellipse rotation
        self.log_pk = nn.Parameter(torch.full((M, K), 1.6))    # per-body potential steepness
        self.register_buffer("grid", self._make_grid(size), persistent=False)

    @staticmethod
    def _make_grid(size):
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, size),
            torch.linspace(-1, 1, size),
            indexing="ij",
        )
        return torch.stack([xx, yy], dim=-1)

    @classmethod
    def _as_cond(cls, mod, M):
        """Accept multi-hot vectors (B, M) or legacy integer ids (B,) -> float (B, M)."""
        if not torch.is_tensor(mod):
            mod = torch.as_tensor(mod)
        if mod.dtype not in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            ids = mod.reshape(-1).long().clamp(0, M - 1)
            mod = F.one_hot(ids, M).float()
        mod = mod.float()
        if mod.dim() == 1:
            mod = mod.unsqueeze(0)
        return mod

    @staticmethod
    def _blend(param, w):
        """Weighted blend of per-tag parameter rows: (M, ...) x (B, M) -> (B, ...)."""
        return torch.einsum("bm,m...->b...", w, param)

    @staticmethod
    def _norm(w):
        return w / w.sum(-1, keepdim=True).clamp(min=1e-6)

    def masses(self):
        return F.softplus(self.log_m) + 0.2

    def radii(self):
        return F.softplus(self.log_r) + 0.15

    def decay(self):
        return F.softplus(self.log_p) + 1.0

    def grav_const(self):
        return F.softplus(self.log_g)

    def evolve(self, mod):
        """Differentiable N-body rollout; returns [T_phys+1, B, K, 2]."""
        mod = self._as_cond(mod, self.M)
        w = self._norm(mod)
        mus = self._blend(self.mu0, w)
        vel = self._blend(self.v0, w)
        m = F.softplus(self._blend(self.log_m, w)) + 0.2
        r = F.softplus(self._blend(self.log_r, w)) + 0.15
        push = self._blend(self.push, w)
        dec = F.softplus(self.log_p) + 1.0
        coup = 1.0 + 0.2 * torch.tanh(self.coupling)
        G = self.grav_const()
        traj = [mus]
        for _ in range(self.T_phys):
            d = mus.unsqueeze(2) - mus.unsqueeze(1)
            s2 = (r.unsqueeze(1).pow(2) + r.unsqueeze(2).pow(2) + 0.10).unsqueeze(-1)
            grav = d / (d.pow(2).sum(-1, keepdim=True) + s2).pow((dec + 1.0) / 2)
            grav = grav * m.unsqueeze(1).unsqueeze(-1) * coup.unsqueeze(-1) * G
            force = push + grav.sum(2) - 0.25 * vel + self.bg
            vel = vel + self.dt * force / m.unsqueeze(-1)
            mus = mus + self.dt * vel
            traj.append(mus)
        return torch.stack(traj, dim=0)

    def _field_from_mus(self, mus, mod):
        """Compute field map [B,1,H,W] and displacement flow [B,2,H,W] from star positions."""
        mod = self._as_cond(mod, self.M)
        w = self._norm(mod)
        B = w.size(0)
        m = F.softplus(self._blend(self.log_m, w)) + 0.2
        r = F.softplus(self._blend(self.log_r, w)) + 0.15
        aniso = torch.exp(self._blend(self.aniso, w))
        dec = self.decay()
        grid = self.grid
        d = (grid.unsqueeze(0).unsqueeze(3) - mus.unsqueeze(1).unsqueeze(1)) * aniso.unsqueeze(1).unsqueeze(1)
        d2 = d.pow(2).sum(-1)
        s = r + 0.15
        wgt = m.unsqueeze(1).unsqueeze(1) * (1.0 + d2 / s.unsqueeze(1).unsqueeze(1).pow(2)).pow(-dec / 2.0)
        wgt = wgt / (wgt.sum(-1, keepdim=True) + 1e-6)
        fmap = wgt.sum(-1).unsqueeze(1)
        target = (wgt.unsqueeze(-1) * mus.unsqueeze(1).unsqueeze(1)).sum(-2)
        flow = (target - grid.unsqueeze(0)).permute(0, 3, 1, 2)
        return fmap.expand(B, -1, -1, -1), flow

    def field(self, mod, frac):
        """Return field map [B,1,H,W] and displacement flow [B,2,H,W]."""
        mod = self._as_cond(mod, self.M)
        B = mod.size(0)
        traj = self.evolve(mod)
        if torch.is_tensor(frac):
            idx = (frac.clamp(0.0, 1.0).reshape(-1) * self.T_phys).round().long()
            idx = idx.expand(B) if idx.numel() == 1 else idx
            idx = idx.clamp(0, self.T_phys)
            mus = traj[idx, torch.arange(B, device=traj.device)]
        else:
            idx = max(0, min(self.T_phys, int(round(float(frac) * self.T_phys))))
            mus = traj[idx]
        return self._field_from_mus(mus, mod)

    @torch.no_grad()
    def prepare(self, mod):
        """Precompute the discrete field cache used by sampling (avoids repeated rollouts)."""
        mod = self._as_cond(mod, self.M)
        traj = self.evolve(mod)
        return {i: self._field_from_mus(traj[i], mod) for i in range(self.T_phys + 1)}

    def transport(self, x, mod, frac, strength=0.03):
        """Differentiable geodesic-like transport of images [B,3,H,W]."""
        _, flow = self.field(mod, frac)
        g = self.grid.unsqueeze(0) + strength * flow.permute(0, 2, 3, 1)
        return F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=True)

    def _render_from_mus(self, mus, mod):
        """Analytic gravitational rendering with custom per-body geometry.

        Each body k has mass m, radius r, anisotropy a, rotation theta and potential
        steepness gamma_k. Pixel colour is the gravitational-influence-weighted blend
        of body colours, plus a background pseudo-body.

        mus: (B, K, 2) body positions; returns [B, 3, H, W] in [-1, 1].
        """
        mod = self._as_cond(mod, self.M)
        w = self._norm(mod)
        B = w.size(0)
        m = F.softplus(self._blend(self.log_m, w)) + 0.2
        r = F.softplus(self._blend(self.log_r, w)) + 0.15
        aniso = torch.exp(self._blend(self.aniso, w))
        theta = self._blend(self.theta, w)
        gamma = F.softplus(self._blend(self.log_pk, w)) + 1.0
        s = r * 0.25 + 0.03                                        # compact patch radius
        grid = self.grid
        d = grid.unsqueeze(0).unsqueeze(3) - mus.unsqueeze(1).unsqueeze(1)   # (B, H, W, K, 2)
        ct = torch.cos(theta)[:, None, None, :]
        st = torch.sin(theta)[:, None, None, :]
        dx = d[..., 0] * ct + d[..., 1] * st
        dy = -d[..., 0] * st + d[..., 1] * ct
        ax = dx * aniso[:, None, None, :, 0]
        ay = dy * aniso[:, None, None, :, 1]
        d2 = ax * ax + ay * ay
        s2 = s.unsqueeze(1).unsqueeze(1).pow(2)
        wgt = m.unsqueeze(1).unsqueeze(1) * (1.0 + d2 / s2).pow(-gamma[:, None, None, :] / 2.0)
        denom = self.BG_WEIGHT + wgt.sum(-1, keepdim=True)          # background pseudo-weight
        colors = torch.clamp(self._blend(self.color, w), -1.0, 1.0)  # (B, K, 3)
        bg = torch.clamp(self.bg_rgb, -1.0, 1.0).view(1, 1, 1, 3)
        img = torch.einsum("bhwk,bkc->bhwc", wgt / denom, colors) + self.BG_WEIGHT * bg / denom
        return img.permute(0, 3, 1, 2).contiguous()

    def render(self, mod, frac=1.0, frames=False):
        """Render an image from the gravitational state.

        frames=True returns all T_phys+1 evolution frames [T_phys+1, B, 3, H, W].
        """
        mod = self._as_cond(mod, self.M)
        traj = self.evolve(mod)
        if frames:
            outs = [self._render_from_mus(traj[i], mod) for i in range(self.T_phys + 1)]
            return torch.stack(outs, dim=0)
        B = mod.size(0)
        if torch.is_tensor(frac):
            idx = (frac.clamp(0.0, 1.0).reshape(-1) * self.T_phys).round().long()
            idx = idx.expand(B) if idx.numel() == 1 else idx
            idx = idx.clamp(0, self.T_phys)
            mus = traj[idx, torch.arange(B, device=traj.device)]
        else:
            idx = max(0, min(self.T_phys, int(round(float(frac) * self.T_phys))))
            mus = traj[idx]
        return self._render_from_mus(mus, mod)

    def regularize(self, mod=None):
        mus = self.mu0
        eye = torch.eye(self.K, device=mus.device).unsqueeze(0) * 1e4
        d = torch.cdist(mus, mus) + eye
        repel = F.relu(0.35 - d).pow(2).mean()
        bound = (
            self.push.pow(2).mean()
            + self.v0.pow(2).mean()
            + self.log_m.pow(2).mean()
            + self.log_r.pow(2).mean()
            + 0.5 * self.color.pow(2).mean()
            + 0.5 * self.bg_rgb.pow(2).mean()
            + 0.05 * self.theta.pow(2).mean()
            + 0.05 * (self.log_pk - 1.6).pow(2).mean()
        )
        return repel + 0.01 * bound

    def snapshot(self):
        return {
            "arch": "GrAWorld",
            "cond": "multi-hot",
            "size": self.size,
            "K": self.K,
            "M": self.M,
            "T_phys": self.T_phys,
            "dt": self.dt,
            "objects": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
        }
