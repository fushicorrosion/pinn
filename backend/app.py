from __future__ import annotations

import base64
import io
import threading
import uuid
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.pinn import CylinderFlowPINN, DomainConfig, TrainingConfig


class TrainRequest(BaseModel):
    epochs: int = Field(default=800, ge=100, le=20000)
    learning_rate: float = Field(default=1e-3, gt=1e-6, le=1e-1)
    reynolds: float = Field(default=100.0, ge=10.0, le=500.0)
    inlet_velocity: float = Field(default=1.0, ge=0.1, le=5.0)
    n_interior: int = Field(default=2500, ge=200, le=20000)
    n_boundary: int = Field(default=600, ge=100, le=8000)


class Job:
    def __init__(self, req: TrainRequest):
        config = TrainingConfig(
            epochs=req.epochs,
            lr=req.learning_rate,
            reynolds=req.reynolds,
            inlet_velocity=req.inlet_velocity,
            n_interior=req.n_interior,
            n_boundary=req.n_boundary,
        )
        self.model = CylinderFlowPINN(DomainConfig(), config)
        self.thread: threading.Thread | None = None


app = FastAPI(title="PINN 圆柱绕流计算平台", version="0.1.0")
ROOT = Path(__file__).resolve().parent.parent
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

jobs: Dict[str, Job] = {}


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.post("/api/train")
def start_train(req: TrainRequest):
    job_id = str(uuid.uuid4())
    job = Job(req)
    jobs[job_id] = job

    def _run():
        try:
            job.model.train()
        except Exception as exc:  # noqa: BLE001
            job.model.state.status = "error"
            job.model.state.message = f"训练异常: {exc}"

    t = threading.Thread(target=_run, daemon=True)
    job.thread = t
    t.start()
    return {"job_id": job_id, "message": "训练已启动"}


@app.get("/api/jobs/{job_id}/status")
def get_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job 不存在")
    st = job.model.state
    return {
        "status": st.status,
        "epoch": st.epoch,
        "total_epochs": st.total_epochs,
        "loss": st.loss,
        "history": st.history,
        "message": st.message,
    }


@app.get("/api/jobs/{job_id}/field")
def get_field(job_id: str, nx: int = 120, ny: int = 80):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job 不存在")
    if job.model.state.status not in {"done", "running"}:
        raise HTTPException(status_code=400, detail="模型尚未训练")

    field = job.model.predict_grid(nx=nx, ny=ny)
    speed = (field["u"] ** 2 + field["v"] ** 2) ** 0.5

    return {
        "x": field["x"].tolist(),
        "y": field["y"].tolist(),
        "u": field["u"].tolist(),
        "v": field["v"].tolist(),
        "p": field["p"].tolist(),
        "speed": speed.tolist(),
    }


@app.get("/api/jobs/{job_id}/plot")
def get_plot(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job 不存在")
    if job.model.state.status not in {"done", "running"}:
        raise HTTPException(status_code=400, detail="模型尚未训练")

    field = job.model.predict_grid(nx=110, ny=70)
    speed = (field["u"] ** 2 + field["v"] ** 2) ** 0.5

    fig, ax = plt.subplots(figsize=(10, 4))
    cs = ax.contourf(field["x"], field["y"], speed, levels=25)
    ax.streamplot(field["x"][0], field["y"][:, 0], field["u"], field["v"], color="k", density=1.0, linewidth=0.4)

    cx, cy = job.model.domain.cylinder_center
    circle = plt.Circle((cx, cy), job.model.domain.cylinder_radius, color="white")
    ax.add_patch(circle)
    ax.set_title("PINN 预测速度场")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(cs, ax=ax, label="|V|")
    ax.set_aspect("equal", "box")

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return {"image_base64": b64}
