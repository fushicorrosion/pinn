# PINN 圆柱绕流网页软件

这是一个基于 **Physics-Informed Neural Network (PINN)** 的圆柱绕流（2D 稳态不可压 Navier-Stokes）全流程示例项目，包含：

- Web 前端参数配置与可视化
- FastAPI 后端训练任务管理
- PyTorch PINN 建模、采样、损失计算、训练与场预测

## 1. 快速启动

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

浏览器打开 `http://localhost:8000`。

## 2. 功能流程

1. 在网页中设置训练参数（Re、入口速度、采样点、轮次等）
2. 点击“启动训练”，后端创建独立 Job
3. 后台线程执行 PINN 训练，前端轮询状态
4. 实时绘制损失曲线
5. 训练完成后自动拉取速度场图像

## 3. PINN 建模说明

网络输入与输出：

- 输入：`(x, y)`
- 输出：`(u, v, p)`

损失由两部分组成：

- PDE 残差：连续方程 + x/y 方向动量方程
- 边界条件：
  - 入口速度
  - 圆柱壁面无滑移
  - 上下边界近似自由来流
  - 出口零梯度（近似）

总损失：

```text
Loss = PDE_Loss + 10 * BC_Loss
```

## 4. API 一览

- `POST /api/train`：启动训练
- `GET /api/jobs/{job_id}/status`：查询状态与 loss 历史
- `GET /api/jobs/{job_id}/field`：获取网格预测结果（json）
- `GET /api/jobs/{job_id}/plot`：获取可视化 png（base64）

## 5. 项目结构

```text
backend/
  app.py         # FastAPI 接口与任务管理
  pinn.py        # PINN 模型、采样、PDE/BC 损失、训练
static/
  index.html     # 前端页面
  style.css      # 样式
  main.js        # 前端逻辑（轮询、绘图、加载结果）
requirements.txt
README.md
```

## 6. 注意事项

- 该示例追求“全流程可运行”与“结构清晰”，并非工业级高保真 CFD 求解器。
- 若需更高精度，建议引入：
  - 更合理的边界条件与远场处理
  - 自适应采样（残差驱动）
  - 损失权重动态平衡
  - 更深网络与更长训练 + 学习率策略
