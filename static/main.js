const startBtn = document.getElementById('startBtn');
const statusText = document.getElementById('statusText');
const fieldImg = document.getElementById('fieldImg');
const canvas = document.getElementById('lossCanvas');
const ctx = canvas.getContext('2d');

let currentJobId = null;
let timer = null;

function payload() {
  return {
    epochs: Number(document.getElementById('epochs').value),
    learning_rate: Number(document.getElementById('learning_rate').value),
    reynolds: Number(document.getElementById('reynolds').value),
    inlet_velocity: Number(document.getElementById('inlet_velocity').value),
    n_interior: Number(document.getElementById('n_interior').value),
    n_boundary: Number(document.getElementById('n_boundary').value),
  };
}

function drawLoss(history) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  if (!history.length) return;

  const pad = 32;
  const max = Math.max(...history);
  const min = Math.min(...history);
  const range = Math.max(max - min, 1e-9);

  ctx.strokeStyle = '#2f5ae4';
  ctx.lineWidth = 2;
  ctx.beginPath();

  history.forEach((v, i) => {
    const x = pad + (i / Math.max(history.length - 1, 1)) * (canvas.width - 2 * pad);
    const y = canvas.height - pad - ((v - min) / range) * (canvas.height - 2 * pad);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.strokeStyle = '#9eb2eb';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, pad / 2);
  ctx.lineTo(pad, canvas.height - pad);
  ctx.lineTo(canvas.width - pad / 2, canvas.height - pad);
  ctx.stroke();

  ctx.fillStyle = '#1f2a44';
  ctx.font = '12px sans-serif';
  ctx.fillText(`min=${min.toExponential(2)}`, pad + 4, pad);
  ctx.fillText(`max=${max.toExponential(2)}`, pad + 4, canvas.height - pad - 8);
}

async function fetchStatus() {
  if (!currentJobId) return;

  const res = await fetch(`/api/jobs/${currentJobId}/status`);
  if (!res.ok) return;
  const data = await res.json();

  statusText.textContent = `状态：${data.status} | 轮次 ${data.epoch}/${data.total_epochs} | loss=${Number(data.loss || 0).toExponential(3)}`;
  drawLoss(data.history || []);

  if (data.status === 'done') {
    clearInterval(timer);
    timer = null;
    startBtn.disabled = false;
    await fetchPlot();
  }

  if (data.status === 'error') {
    clearInterval(timer);
    timer = null;
    startBtn.disabled = false;
    statusText.textContent = `状态：失败 - ${data.message}`;
  }
}

async function fetchPlot() {
  const res = await fetch(`/api/jobs/${currentJobId}/plot`);
  if (!res.ok) return;
  const data = await res.json();
  fieldImg.src = `data:image/png;base64,${data.image_base64}`;
}

startBtn.addEventListener('click', async () => {
  startBtn.disabled = true;
  fieldImg.removeAttribute('src');
  drawLoss([]);

  const res = await fetch('/api/train', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload()),
  });

  if (!res.ok) {
    statusText.textContent = '状态：训练启动失败';
    startBtn.disabled = false;
    return;
  }

  const data = await res.json();
  currentJobId = data.job_id;
  statusText.textContent = `状态：训练任务已创建 ${currentJobId}`;

  if (timer) clearInterval(timer);
  timer = setInterval(fetchStatus, 1200);
  fetchStatus();
});
