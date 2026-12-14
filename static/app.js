const tbody = document.querySelector('#works tbody');

// ---------- Утилиты ----------
function addRow(id = '', preds = '', to = 1, tm = 2, tp = 3) {
  const tr = document.createElement('tr');
  tr.innerHTML = `
    <td><input class="id" value="${id}" placeholder="A" style="width:50px; text-align:center;"></td>
    <td><input class="preds" value="${preds}" placeholder="-"></td>
    <td><input class="to" type="number" min="0" step="0.1" value="${to}"></td>
    <td><input class="tm" type="number" min="0" step="0.1" value="${tm}"></td>
    <td><input class="tp" type="number" min="0" step="0.1" value="${tp}"></td>
    <td><button class="btn-del" title="Удалить">×</button></td>`;
  tr.querySelector('.btn-del').onclick = () => tr.remove();
  tbody.appendChild(tr);
}

function readWorks() {
  return [...tbody.rows].map(tr => ({
    id:    tr.querySelector('.id').value.trim(),
    preds: tr.querySelector('.preds').value.split(',').map(s => s.trim()).filter(Boolean),
    t_o: +tr.querySelector('.to').value,
    t_m: +tr.querySelector('.tm').value,
    t_p: +tr.querySelector('.tp').value,
  }));
}

function validateClient(works, T_target, N) {
  if (!works.length) throw new Error("Добавьте хотя бы одну работу.");
  const ids = new Set();
  for (const w of works) {
    if (!w.id) throw new Error("У работы пустой ID.");
    if (ids.has(w.id)) throw new Error(`Дублирующийся ID: ${w.id}`);
    ids.add(w.id);
    if (!(w.t_o <= w.t_m && w.t_m <= w.t_p))
      throw new Error(`Работа ${w.id}: нужно t_o ≤ t_m ≤ t_p`);
    if (w.t_o < 0) throw new Error(`Работа ${w.id}: t_o < 0`);
  }
  for (const w of works)
    for (const p of w.preds)
      if (!ids.has(p)) throw new Error(`Работа ${w.id}: предшественник "${p}" не найден`);
  if (!(N >= 100)) throw new Error("Итераций должно быть ≥ 100.");
}

function showError(msg) {
  const el = document.getElementById('error-box');
  el.textContent = msg;
  el.style.display = 'block';
  clearTimeout(showError._t);
  showError._t = setTimeout(() => { el.style.display = 'none'; }, 6000);
}

// ---------- Инициализация: демо-данные ----------
function seedDemo() {
  tbody.innerHTML = '';
  addRow('A', '',    2, 4, 6);
  addRow('B', 'A',   3, 5, 8);
  addRow('C', 'A',   2, 3, 5);
  addRow('D', 'B,C', 4, 6, 9);
  addRow('E', 'D',   1, 2, 4);
}
seedDemo();

// ---------- Кнопка "Add Task" ----------
document.getElementById('add').onclick = () => addRow();

// ---------- Запуск ----------
document.getElementById('run').onclick = async () => {
  const works    = readWorks();
  const T_target = +document.getElementById('Ttarget').value;
  const N        = +document.getElementById('N').value;

  try {
    validateClient(works, T_target, N);
  } catch (e) {
    showError(e.message);
    return;
  }

  const btn = document.getElementById('run');
  const oldText = btn.innerText;
  btn.innerText = "Calculating…";
  btn.disabled = true;

  try {
    const res = await fetch('/api/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ works, T_target, N, seed: 42 }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Server error");

    document.getElementById('res-mean').textContent = data.mean.toFixed(2);
    document.getElementById('res-std').textContent  = data.std.toFixed(2);

    const probEl = document.getElementById('res-prob');
    probEl.textContent = `${(data.P_target * 100).toFixed(1)}%`;
    probEl.style.color =
      data.P_target > 0.8 ? '#27ae60' :
      data.P_target > 0.5 ? '#f39c12' : '#e74c3c';

    document.getElementById('res-q').textContent =
      `${data.q50.toFixed(1)} / ${data.q80.toFixed(1)} / ${data.q90.toFixed(1)}`;

    // Критичность
    const cpEl = document.getElementById('res-cp');
    if (cpEl) {
      cpEl.innerHTML = Object.entries(data.work_criticality)
        .sort((a, b) => b[1] - a[1])
        .map(([id, p]) =>
          `<span class="badge" title="вероятность быть критической">
             ${id}: ${(p * 100).toFixed(0)}%
           </span>`).join(' ');
    }

    drawHistogram(data.hist, data.T_target);
  } catch (err) {
    showError(err.message);
  } finally {
    btn.innerText = oldText;
    btn.disabled = false;
  }
};

// ---------- Гистограмма ----------
function drawHistogram(hist, Ttarget) {
  const canvas = document.getElementById('chart');
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width  = rect.width  * dpr;
  canvas.height = rect.height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);

  const W = rect.width, H = rect.height, pad = 20;
  const { edges, counts } = hist;
  if (!counts || !counts.length) return;

  const min = edges[0], max = edges[edges.length - 1];
  const maxC = Math.max(...counts);
  const bw = (W - 2 * pad) / counts.length;

  counts.forEach((c, i) => {
    const h = (c / maxC) * (H - 2 * pad);
    const x = pad + i * bw;
    const y = H - pad - h;
    const binCenter = (edges[i] + edges[i + 1]) / 2;
    ctx.fillStyle = binCenter <= Ttarget
      ? 'rgba(138,182,249,0.85)'
      : 'rgba(255,143,163,0.85)';
    const r = Math.min(5, bw / 2, h);
    ctx.beginPath();
    ctx.moveTo(x, y + r);
    ctx.arcTo(x, y, x + r, y, r);
    ctx.lineTo(x + bw - 1 - r, y);
    ctx.arcTo(x + bw - 1, y, x + bw - 1, y + r, r);
    ctx.lineTo(x + bw - 1, H - pad);
    ctx.lineTo(x, H - pad);
    ctx.closePath();
    ctx.fill();
  });

  if (Ttarget >= min && Ttarget <= max) {
    const targetX = pad + ((Ttarget - min) / (max - min)) * (W - 2 * pad);
    ctx.strokeStyle = '#2c3e50';
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(targetX, pad);
    ctx.lineTo(targetX, H - pad);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  ctx.fillStyle = '#7f8c8d';
  ctx.font = '10px Montserrat, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(min.toFixed(0), pad, H - 5);
  ctx.fillText(max.toFixed(0), W - pad, H - 5);
}