from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn


@dataclass
class DomainConfig:
    x_min: float = -1.5
    x_max: float = 3.0
    y_min: float = -1.0
    y_max: float = 1.0
    cylinder_center: Tuple[float, float] = (0.0, 0.0)
    cylinder_radius: float = 0.2


@dataclass
class TrainingConfig:
    epochs: int = 1500
    lr: float = 1e-3
    n_interior: int = 3000
    n_boundary: int = 800
    reynolds: float = 100.0
    inlet_velocity: float = 1.0
    hidden_layers: int = 5
    hidden_dim: int = 64
    log_every: int = 50
    seed: int = 42


@dataclass
class TrainingState:
    status: str = "idle"
    epoch: int = 0
    total_epochs: int = 0
    loss: float = 0.0
    history: List[float] = field(default_factory=list)
    message: str = ""


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, hidden_layers: int):
        super().__init__()
        layers: List[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class CylinderFlowPINN:
    def __init__(self, domain: DomainConfig, config: TrainingConfig, device: str | None = None):
        self.domain = domain
        self.config = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MLP(2, 3, config.hidden_dim, config.hidden_layers).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.lr)
        self.state = TrainingState(total_epochs=config.epochs, status="ready")
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

    def _inside_cylinder(self, points: np.ndarray) -> np.ndarray:
        cx, cy = self.domain.cylinder_center
        r = self.domain.cylinder_radius
        return (points[:, 0] - cx) ** 2 + (points[:, 1] - cy) ** 2 <= r**2

    def _sample_interior(self, n: int) -> torch.Tensor:
        pts = []
        while len(pts) < n:
            samples = np.random.rand(n, 2)
            samples[:, 0] = self.domain.x_min + (self.domain.x_max - self.domain.x_min) * samples[:, 0]
            samples[:, 1] = self.domain.y_min + (self.domain.y_max - self.domain.y_min) * samples[:, 1]
            valid = samples[~self._inside_cylinder(samples)]
            pts.append(valid)
            merged = np.vstack(pts)
            if merged.shape[0] >= n:
                merged = merged[:n]
                return torch.tensor(merged, dtype=torch.float32, device=self.device)
        raise RuntimeError("Failed to sample interior points")

    def _sample_boundaries(self, n: int) -> Dict[str, torch.Tensor]:
        y = np.random.uniform(self.domain.y_min, self.domain.y_max, size=(n, 1))
        x = np.random.uniform(self.domain.x_min, self.domain.x_max, size=(n, 1))

        inlet = np.hstack([np.full_like(y, self.domain.x_min), y])
        outlet = np.hstack([np.full_like(y, self.domain.x_max), y])
        top = np.hstack([x, np.full_like(x, self.domain.y_max)])
        bottom = np.hstack([x, np.full_like(x, self.domain.y_min)])

        theta = np.random.uniform(0, 2 * np.pi, size=(n, 1))
        cx, cy = self.domain.cylinder_center
        r = self.domain.cylinder_radius
        cylinder = np.hstack([cx + r * np.cos(theta), cy + r * np.sin(theta)])

        return {
            "inlet": torch.tensor(inlet, dtype=torch.float32, device=self.device),
            "outlet": torch.tensor(outlet, dtype=torch.float32, device=self.device),
            "top": torch.tensor(top, dtype=torch.float32, device=self.device),
            "bottom": torch.tensor(bottom, dtype=torch.float32, device=self.device),
            "cylinder": torch.tensor(cylinder, dtype=torch.float32, device=self.device),
        }

    def _forward_uvp(self, xy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(xy)
        return out[:, :1], out[:, 1:2], out[:, 2:3]

    def _ns_residual(self, interior: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        interior = interior.clone().detach().requires_grad_(True)
        u, v, p = self._forward_uvp(interior)

        du = torch.autograd.grad(u, interior, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        dv = torch.autograd.grad(v, interior, grad_outputs=torch.ones_like(v), create_graph=True)[0]
        dp = torch.autograd.grad(p, interior, grad_outputs=torch.ones_like(p), create_graph=True)[0]

        d2u_dx2 = torch.autograd.grad(du[:, 0:1], interior, grad_outputs=torch.ones_like(du[:, 0:1]), create_graph=True)[0][:, 0:1]
        d2u_dy2 = torch.autograd.grad(du[:, 1:2], interior, grad_outputs=torch.ones_like(du[:, 1:2]), create_graph=True)[0][:, 1:2]
        d2v_dx2 = torch.autograd.grad(dv[:, 0:1], interior, grad_outputs=torch.ones_like(dv[:, 0:1]), create_graph=True)[0][:, 0:1]
        d2v_dy2 = torch.autograd.grad(dv[:, 1:2], interior, grad_outputs=torch.ones_like(dv[:, 1:2]), create_graph=True)[0][:, 1:2]

        nu = 1.0 / self.config.reynolds
        continuity = du[:, 0:1] + dv[:, 1:2]
        x_momentum = u * du[:, 0:1] + v * du[:, 1:2] + dp[:, 0:1] - nu * (d2u_dx2 + d2u_dy2)
        y_momentum = u * dv[:, 0:1] + v * dv[:, 1:2] + dp[:, 1:2] - nu * (d2v_dx2 + d2v_dy2)
        return continuity, x_momentum, y_momentum

    def _boundary_loss(self, boundaries: Dict[str, torch.Tensor]) -> torch.Tensor:
        loss = torch.tensor(0.0, device=self.device)
        inlet_u, inlet_v, _ = self._forward_uvp(boundaries["inlet"])
        loss = loss + torch.mean((inlet_u - self.config.inlet_velocity) ** 2) + torch.mean(inlet_v**2)

        cyl_u, cyl_v, _ = self._forward_uvp(boundaries["cylinder"])
        loss = loss + torch.mean(cyl_u**2) + torch.mean(cyl_v**2)

        top_u, top_v, _ = self._forward_uvp(boundaries["top"])
        bottom_u, bottom_v, _ = self._forward_uvp(boundaries["bottom"])
        loss = loss + torch.mean((top_u - self.config.inlet_velocity) ** 2) + torch.mean(top_v**2)
        loss = loss + torch.mean((bottom_u - self.config.inlet_velocity) ** 2) + torch.mean(bottom_v**2)

        outlet = boundaries["outlet"].clone().detach().requires_grad_(True)
        out_u, out_v, out_p = self._forward_uvp(outlet)
        du = torch.autograd.grad(out_u, outlet, grad_outputs=torch.ones_like(out_u), create_graph=True)[0][:, 0:1]
        dv = torch.autograd.grad(out_v, outlet, grad_outputs=torch.ones_like(out_v), create_graph=True)[0][:, 0:1]
        dp = torch.autograd.grad(out_p, outlet, grad_outputs=torch.ones_like(out_p), create_graph=True)[0][:, 0:1]
        loss = loss + torch.mean(du**2) + torch.mean(dv**2) + torch.mean(dp**2)
        return loss

    def train(self, progress_callback=None) -> TrainingState:
        self.state = TrainingState(status="running", total_epochs=self.config.epochs, epoch=0)

        for epoch in range(1, self.config.epochs + 1):
            interior = self._sample_interior(self.config.n_interior)
            boundaries = self._sample_boundaries(self.config.n_boundary)

            continuity, x_mom, y_mom = self._ns_residual(interior)
            pde_loss = torch.mean(continuity**2) + torch.mean(x_mom**2) + torch.mean(y_mom**2)
            bc_loss = self._boundary_loss(boundaries)
            loss = pde_loss + 10.0 * bc_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            if epoch % self.config.log_every == 0 or epoch == 1 or epoch == self.config.epochs:
                loss_v = float(loss.detach().cpu().item())
                self.state.epoch = epoch
                self.state.loss = loss_v
                self.state.history.append(loss_v)
                if progress_callback:
                    progress_callback(self.state)

        self.state.status = "done"
        self.state.message = "训练完成"
        return self.state

    @torch.no_grad()
    def predict_grid(self, nx: int = 120, ny: int = 80) -> Dict[str, np.ndarray]:
        x = np.linspace(self.domain.x_min, self.domain.x_max, nx)
        y = np.linspace(self.domain.y_min, self.domain.y_max, ny)
        xx, yy = np.meshgrid(x, y)
        coords = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1)

        mask = ~self._inside_cylinder(coords)
        xy = torch.tensor(coords, dtype=torch.float32, device=self.device)
        u, v, p = self._forward_uvp(xy)

        u_np = u.cpu().numpy().reshape(ny, nx)
        v_np = v.cpu().numpy().reshape(ny, nx)
        p_np = p.cpu().numpy().reshape(ny, nx)

        mask2 = mask.reshape(ny, nx)
        u_np[~mask2] = np.nan
        v_np[~mask2] = np.nan
        p_np[~mask2] = np.nan

        return {"x": xx, "y": yy, "u": u_np, "v": v_np, "p": p_np}
