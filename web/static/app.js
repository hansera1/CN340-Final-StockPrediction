const state = {
  overview: null,
  bars: [],
};

const fmtNum = (v, digits = 2) => (v === null || v === undefined ? "-" : Number(v).toFixed(digits));
const fmtPct = (v, digits = 1) => (v === null || v === undefined ? "-" : `${(Number(v) * 100).toFixed(digits)}%`);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function apiGet(url) {
  const res = await fetch(url);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

// Tabs
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "charts") loadChart();
    if (btn.dataset.tab === "history") {
      loadHistory();
      loadBacktestSummary();
    }
    if (btn.dataset.tab === "health") loadHealth(false);
  });
});

function renderPredictionCard(p) {
  const isUp = p.direction_display === "ขึ้น";
  const pct = Math.max(0, Math.min(100, Number(p.p_up || 0) * 100));
  const q = p.price_quantiles || {};
  const fb = p.fallback_reason
    ? `<div class="status-note warn">Fallback: ${escapeHtml(p.fallback_reason)}</div>`
    : `<div class="status-note">ใช้โมเดลที่ล็อกครบ (ไม่มี fallback)</div>`;

  return `
    <div class="card">
      <div class="card-header">
        <div>
          <h3 class="card-title">${escapeHtml(p.symbol)} — รอบ${escapeHtml(p.session_th || p.session)} (${escapeHtml(p.date)})</h3>
          <p class="card-sub">โมเดล: ${escapeHtml(p.model_version)} · เป้าหมาย: ${escapeHtml(p.direction_target)}</p>
        </div>
        <span class="${isUp ? "badge-up" : "badge-notup"}">${escapeHtml(p.direction_display)}</span>
      </div>

      <div class="prob-bar-wrap">
        <div class="prob-bar-labels">
          <span>P(ขึ้น) = <strong>${fmtNum(p.p_up, 3)}</strong> (${pct.toFixed(1)}%)</span>
          <span>ราคาคาด q50: <strong>${fmtNum(q.q50)} ฿</strong></span>
        </div>
        <div class="prob-bar-track">
          <div class="prob-bar-fill" style="width:${pct}%"></div>
          <div class="prob-bar-mid"></div>
        </div>
      </div>

      <div class="metric-rows">
        <div class="metric-item"><span>ราคาอ้างอิง P(c)</span><span>${fmtNum(p.reference_price)} ฿</span></div>
        <div class="metric-item"><span>ที่มา P(c)</span><span>${escapeHtml(p.reference_source || "-")}</span></div>
        <div class="metric-item"><span>ช่วง 50%</span><span>${fmtNum(q.q25)} – ${fmtNum(q.q75)}</span></div>
        <div class="metric-item"><span>ช่วง 80%</span><span>${fmtNum(q.q10)} – ${fmtNum(q.q90)}</span></div>
        <div class="metric-item"><span>P(ราคาเท่า P(c))</span><span>${fmtNum(p.p_eq, 3)}</span></div>
        <div class="metric-item"><span>P(สูงกว่า P(c))</span><span>${fmtNum(p.p_higher, 3)}</span></div>
        <div class="metric-item"><span>แหล่งแท่งวันนี้</span><span>${escapeHtml(p.data_source || "-")}</span></div>
        <div class="metric-item"><span>cutoff</span><span>${escapeHtml((p.data_cutoff || "").slice(0, 16))}</span></div>
      </div>
      ${fb}
    </div>
  `;
}

async function loadOverview() {
  const data = await apiGet("/api/overview");
  state.overview = data;

  document.getElementById("pill-clock").textContent = `เวลาไทย: ${data.now_bangkok}`;
  const tr = document.getElementById("pill-trading");
  tr.textContent = data.is_trading_day ? "วันนี้: วันทำการตลาด" : `วันนี้: วันหยุด/เสาร์-อาทิตย์ (วันทำการก่อน ${data.prev_trading_day})`;
  tr.className = `pill ${data.is_trading_day ? "ok" : "warn"}`;

  const envBadges = [];
  envBadges.push(`<span class="pill ${data.env.has_settrade ? "ok" : "warn"}">Settrade: ${data.env.has_settrade ? "ตั้งค่าแล้ว" : "ใช้ yfinance"}</span>`);
  envBadges.push(`<span class="pill ${data.env.has_telegram ? "ok" : ""}">Telegram: ${data.env.has_telegram ? "พร้อม" : "ไม่ตั้ง"}</span>`);
  document.getElementById("env-badges").innerHTML = envBadges.join(" ");

  const kpiHtml = data.snapshots.map((s) => {
    const yf60 = s.sources?.yfinance?.["60m"];
    const st1d = s.sources?.settrade?.["1d"];
    const srcTag = st1d ? "Settrade 1d" : "yfinance 60m";
    return `
      <div class="card">
        <div class="kpi-label">${escapeHtml(s.symbol)} · ปิดล่าสุด (${srcTag})</div>
        <div class="kpi-value">${fmtNum(s.latest_close)} ฿</div>
        <div class="card-sub">ข้อมูลถึง: ${escapeHtml(s.latest_timestamp || "-")}</div>
        <div class="card-sub">60m: ${yf60 ? `${yf60.rows} แท่ง` : "-"}</div>
      </div>
    `;
  });
  kpiHtml.push(`
    <div class="card">
      <div class="kpi-label">โมเดลที่ล็อกไว้</div>
      <div class="kpi-value">${data.locked_models_count} ช่อง</div>
      <div class="card-sub">เช้า: ${escapeHtml(data.sessions.morning.direction_model)}</div>
      <div class="card-sub">บ่าย: ${escapeHtml(data.sessions.afternoon.direction_model)}</div>
    </div>
    <div class="card">
      <div class="kpi-label">บันทึกคำทำนาย</div>
      <div class="kpi-value">${data.counts.live_predictions} / ${data.counts.dryrun_predictions}</div>
      <div class="card-sub">ส่งจริงจาก VM / Dryrun</div>
      <div class="card-sub">วันทำการล่าสุด: ${escapeHtml(data.prev_trading_day)}</div>
    </div>
  `);
  document.getElementById("market-kpis").innerHTML = kpiHtml.join("");

  const simDate = document.getElementById("sim-date");
  if (!simDate.value) {
    simDate.value = data.is_trading_day ? data.target_trading_day : data.prev_trading_day;
  }
}

async function loadLatestPredictions() {
  const data = await apiGet("/api/predictions/latest");
  const grid = document.getElementById("latest-predictions-grid");
  const label = document.getElementById("latest-source-label");
  if (data.vm.length) {
    label.textContent = `คำทายที่ส่งจริงครั้งสุดท้ายจาก VM (${data.vm[0].date} รอบ${data.vm[0].session_th}) · ผลที่จำลองเองดูได้ในกล่องด้านบนและแท็บประวัติ (Dryrun)`;
    grid.innerHTML = data.vm.map(renderPredictionCard).join("");
  } else if (data.dryrun.length) {
    label.textContent = "แสดงผลที่จำลองล่าสุดจาก Dryrun (outputs/logs/dryrun/predictions.jsonl)";
    grid.innerHTML = data.dryrun.map(renderPredictionCard).join("");
  } else if (data.draft.length) {
    label.textContent = "แสดงผลล่าสุดจากร่างรอบเช้า (outputs/predictions/draft/)";
    grid.innerHTML = data.draft.map(renderPredictionCard).join("");
  } else {
    label.textContent = "ยังไม่มี log คำทำนายในเครื่องนี้";
    grid.innerHTML = `<div class="empty-state" style="grid-column:1/-1">ยังไม่มีไฟล์ log — สามารถใช้แบบฟอร์ม <strong>จำลอง / คำนวณคำทาย</strong> ด้านบนเพื่อทดลองรันโมเดลได้ทันที (เช่น วันที่ 2026-11-13 หรือ 2026-12-04)</div>`;
  }
}

document.getElementById("btn-refresh-latest").addEventListener("click", loadLatestPredictions);

document.getElementById("sim-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("sim-submit");
  const statusEl = document.getElementById("sim-status");
  const wrap = document.getElementById("sim-results-wrap");
  btn.disabled = true;
  btn.textContent = "กำลังคำนวณ...";
  statusEl.innerHTML = `<div class="status-note">กำลังสร้าง feature และรันโมเดลที่ล็อกไว้...</div>`;

  try {
    const payload = {
      date: document.getElementById("sim-date").value,
      session: document.getElementById("sim-session").value,
      now: document.getElementById("sim-now").value.trim() || null,
      fetch: document.getElementById("sim-fetch").checked,
      save_dryrun: document.getElementById("sim-save").checked,
    };
    const res = await apiPost("/api/predict/simulate", payload);
    const savedMsg = res.saved_dryrun ? " · บันทึกลง dryrun log แล้ว" : " · โหมด Preview (ไม่เขียนไฟล์)";
    statusEl.innerHTML = `<div class="status-note">คำนวณสำเร็จ: ${escapeHtml(res.date)} รอบ${escapeHtml(res.session_th)} (cutoff ${escapeHtml(res.now)})${savedMsg}</div>`;
    wrap.innerHTML = `<div class="grid-2">${res.predictions.map(renderPredictionCard).join("")}</div>`;
    if (res.saved_dryrun) {
      loadOverview();
      loadLatestPredictions();
    }
  } catch (err) {
    statusEl.innerHTML = `<div class="status-note error">เกิดข้อผิดพลาด: ${escapeHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "คำนวณคำทาย";
  }
});

// Charts
async function loadChart() {
  const sym = document.getElementById("chart-symbol").value;
  const iv = document.getElementById("chart-interval").value;
  const limit = document.getElementById("chart-limit").value;
  const meta = document.getElementById("chart-meta");
  const svg = document.getElementById("price-chart");
  try {
    const data = await apiGet(`/api/market-bars?symbol=${encodeURIComponent(sym)}&interval=${encodeURIComponent(iv)}&limit=${limit}`);
    state.bars = data.bars;
    meta.textContent = `${data.symbol} · กรอบ ${data.interval} · แหล่ง ${data.source} · แสดง ${data.bars.length} แท่ง`;
    drawCandlestickChart(svg, data.bars);
  } catch (err) {
    svg.innerHTML = "";
    meta.textContent = `โหลดกราฟไม่ได้: ${err.message}`;
  }
}

function drawCandlestickChart(svg, bars) {
  if (!bars.length) {
    svg.innerHTML = "";
    return;
  }
  const W = 960;
  const H = 360;
  const padL = 62;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const lows = bars.map((b) => Number(b.low ?? b.close));
  const highs = bars.map((b) => Number(b.high ?? b.close));
  let minP = Math.min(...lows);
  let maxP = Math.max(...highs);
  const span = Math.max(maxP - minP, 0.5);
  minP -= span * 0.06;
  maxP += span * 0.06;

  const yOf = (p) => padT + ((maxP - p) / (maxP - minP)) * plotH;
  const step = plotW / bars.length;
  const candleW = Math.max(2, Math.min(10, step * 0.65));

  let parts = [];
  // Gridlines
  for (let i = 0; i <= 4; i++) {
    const val = minP + ((maxP - minP) * i) / 4;
    const y = yOf(val);
    parts.push(`<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#1f2a3e" stroke-width="1" />`);
    parts.push(`<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#8294ae" font-size="11">${val.toFixed(2)}</text>`);
  }

  // X labels
  const tickCount = Math.min(6, bars.length);
  for (let i = 0; i < tickCount; i++) {
    const idx = Math.min(bars.length - 1, Math.floor((i * (bars.length - 1)) / Math.max(1, tickCount - 1)));
    const x = padL + (idx + 0.5) * step;
    const label = bars[idx].timestamp.slice(5, 16);
    parts.push(`<text x="${x}" y="${H - 10}" text-anchor="middle" fill="#8294ae" font-size="11">${escapeHtml(label)}</text>`);
  }

  // Candles
  bars.forEach((b, idx) => {
    const o = Number(b.open ?? b.close);
    const h = Number(b.high ?? b.close);
    const l = Number(b.low ?? b.close);
    const c = Number(b.close);
    const x = padL + (idx + 0.5) * step;
    const color = c >= o ? "#22c55e" : "#f43f5e";
    const yH = yOf(h);
    const yL = yOf(l);
    const yO = yOf(o);
    const yC = yOf(c);
    const top = Math.min(yO, yC);
    const rectH = Math.max(1.5, Math.abs(yO - yC));

    parts.push(`<line x1="${x}" y1="${yH}" x2="${x}" y2="${yL}" stroke="${color}" stroke-width="1.3" />`);
    parts.push(`<rect x="${x - candleW / 2}" y="${top}" width="${candleW}" height="${rectH}" fill="${color}" rx="1" />`);
    parts.push(`<rect class="hover-hit" data-idx="${idx}" x="${padL + idx * step}" y="${padT}" width="${step}" height="${plotH}" fill="transparent" />`);
  });

  svg.innerHTML = parts.join("");
  svg.querySelectorAll(".hover-hit").forEach((el) => {
    el.addEventListener("mouseenter", () => {
      const b = bars[Number(el.dataset.idx)];
      document.getElementById("chart-hover-info").innerHTML =
        `<strong>${escapeHtml(b.timestamp)}</strong> · O: ${fmtNum(b.open)} · H: ${fmtNum(b.high)} · L: ${fmtNum(b.low)} · C: <strong>${fmtNum(b.close)}</strong> · Vol: ${Number(b.volume || 0).toLocaleString()}`;
    });
  });
}

["chart-symbol", "chart-interval", "chart-limit"].forEach((id) => {
  document.getElementById(id).addEventListener("change", loadChart);
});

// History & Scoring
let historyFallbackDone = false;

async function loadHistory() {
  const select = document.getElementById("history-mode");
  let mode = select.value;
  let data = await apiGet(`/api/history?mode=${encodeURIComponent(mode)}&limit=100`);
  let fellBack = false;
  // A fresh clone has no VM log (gitignored: it holds Settrade prices) -> fall back to dryrun once.
  if (mode === "vm" && data.missing_path && !historyFallbackDone) {
    historyFallbackDone = true;
    select.value = "dryrun";
    mode = "dryrun";
    data = await apiGet(`/api/history?mode=dryrun&limit=100`);
    fellBack = true;
  }
  const kpiWrap = document.getElementById("history-summary-kpis");
  const tableWrap = document.getElementById("history-table-wrap");

  const all = (data.summary || []).find((r) => r.group === "ALL");
  kpiWrap.innerHTML = [
    `<div class="card"><div class="kpi-label">จำนวนคำทาย / รู้ผลแล้ว</div><div class="kpi-value">${data.total} / ${data.scored}</div></div>`,
    `<div class="card"><div class="kpi-label">แม่นยำ (ขึ้น/ไม่ขึ้น)</div><div class="kpi-value">${all ? fmtPct(all.acc_up_notup) : "-"}</div></div>`,
    `<div class="card"><div class="kpi-label">MAE / RMSE ราคา (บาท)</div><div class="kpi-value">${all ? `${fmtNum(all.mae_baht, 2)} / ${fmtNum(all.rmse_baht, 2)}` : "-"}</div></div>`,
    `<div class="card"><div class="kpi-label">Coverage 50% / 80%</div><div class="kpi-value">${all ? `${fmtPct(all.coverage50, 0)} / ${fmtPct(all.coverage80, 0)}` : "-"}</div></div>`,
  ].join("");

  const vmNote = fellBack
    ? `<div class="status-note warn">ไม่พบ log ส่งจริงจาก VM ในเครื่องนี้ (<code>outputs/vm_final/</code> ไม่อยู่ใน repo เพราะมีราคาจาก Settrade) จึงแสดง Dryrun แทน</div>`
    : "";
  if (!data.records.length) {
    const why = data.missing_path
      ? `ไม่พบไฟล์ <code>${escapeHtml(data.missing_path)}</code>` +
        (mode === "vm" ? " — ไฟล์นี้มีเฉพาะเครื่องที่ดึง log จาก VM ไว้ (ไม่อยู่ใน repo)" : " — ลองจำลองคำทายแล้วติ๊ก \"บันทึกลง dryrun log\"")
      : `ยังไม่มีประวัติในโหมด <strong>${escapeHtml(mode)}</strong>`;
    tableWrap.innerHTML = `${vmNote}<div class="empty-state">${why}</div>`;
    return;
  }

  const rowsHtml = data.records.map((r) => {
    const q = r.price_quantiles || {};
    const act = r.actual;
    const actDir = act ? act.direction : "-";
    const actPrice = act ? fmtNum(act.p_end) : "-";
    const hitBadge = act
      ? act.correct_up_notup
        ? `<span class="pill ok">ถูก</span>`
        : `<span class="pill fail">ผิด</span>`
      : `<span class="pill">รอผล</span>`;
    return `
      <tr>
        <td>${escapeHtml(r.date)}</td>
        <td>${escapeHtml(r.session_th)}</td>
        <td><strong>${escapeHtml(r.symbol)}</strong></td>
        <td><span class="${r.direction_display === "ขึ้น" ? "badge-up" : "badge-notup"}">${escapeHtml(r.direction_display)}</span></td>
        <td>${fmtNum(r.p_up, 3)}</td>
        <td>${fmtNum(r.reference_price)}</td>
        <td>${fmtNum(q.q50)}</td>
        <td>${fmtNum(q.q25)}–${fmtNum(q.q75)}</td>
        <td>${escapeHtml(actDir)} (${actPrice})</td>
        <td>${hitBadge}</td>
        <td>${escapeHtml(r.fallback_reason || "-")}</td>
      </tr>
    `;
  }).join("");

  tableWrap.innerHTML = `${vmNote}
    <table>
      <thead>
        <tr>
          <th>วันที่</th><th>รอบ</th><th>หุ้น</th><th>ทาย</th><th>P(ขึ้น)</th>
          <th>P(c)</th><th>ราคาคาด</th><th>ช่วง 50%</th><th>ผลจริง</th><th>สถานะ</th><th>หมายเหตุ</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;
}

const STRATEGY_TH = {
  S1: "ซื้อเมื่อโมเดลทายขึ้น",
  S2: "ซื้อเมื่อทายขึ้น / ขายชอร์ตเมื่อทายไม่ขึ้น",
  B1: "ซื้อทุกรอบ",
  B2: "ซื้อแล้วถือ",
  B3: "ถือเงินสด",
};
const SLOT_TH = {
  morning_dir: "ทิศทางรอบเช้า",
  afternoon_dir: "ทิศทางรอบบ่าย",
  morning_price: "ราคารอบเช้า",
  afternoon_price: "ราคารอบบ่าย",
};
let backtestData = null;

function feeLabel(v) {
  return String(v).startsWith("0.0000") ? "ไม่คิด" : String(v).replace("0.1680%", "0.168%");
}

const GLOSSARY_HTML = `
  <details class="glossary">
    <summary>คำย่อในตาราง (กดเพื่อดู)</summary>
    <table>
      <tbody>
        <tr><td><strong>A-ud</strong></td><td>โมเดลทิศทางรอบเช้าที่ล็อกไว้: E12 <code>fd_lr</code> (Logistic Regression + bagging 20 ชุด) ใช้เป็นค่าตั้งต้นของช่องทิศทาง</td></tr>
        <tr><td><strong>PR-A</strong></td><td>โมเดลราคาที่ล็อกไว้: E9FLAT <code>aprice_lr</code> + <code>pprice_lr</code> กับกฎค่ามัธยฐาน (P(c) ± 1 ช่องราคา)</td></tr>
        <tr><td><strong>E14 D</strong></td><td>ฝึกรวมสองหุ้นสองรอบ (ใส่ตัวแปรบอกหุ้นและรอบ) แล้วปรับต่อแยกแต่ละรอบ</td></tr>
        <tr><td><strong>E14 D+C</strong></td><td>เหมือน D แต่ปรับต่อด้วยเฉพาะแถวที่ช่องราคาเป็น 1 บาท</td></tr>
        <tr><td><strong>E15 ENS-w</strong></td><td>รวม 7 โมเดล (LR, ElasticNet, LightGBM, XGBoost, Random Forest, SVM, MLP) ถ่วงน้ำหนักตามผล inner CV</td></tr>
        <tr><td><strong>E15 mlp</strong></td><td>neural network เล็ก (≤ 2 ชั้น ชั้นละ ≤ 16 โหนด) · ตัวที่ใช้ส่งจริงรอบบ่าย</td></tr>
        <tr><td><strong>E17a PR-D</strong></td><td>วิธีแบบ E14 D กับโมเดลราคา</td></tr>
        <tr><td><strong>E17b ENS-top / mlp</strong></td><td>วิธีแบบ E15 กับโมเดลราคา · ENS-top = เฉลี่ยเฉพาะโมเดลที่ inner CV ดีกว่า baseline</td></tr>
        <tr><td><strong>PR-mean</strong></td><td>ราคาเฉลี่ยถ่วงด้วยความน่าจะเป็น ไม่ปัดเป็นช่องราคา</td></tr>
        <tr><td><strong>CI 99.7%</strong></td><td>ช่วงความเชื่อมั่นจาก block bootstrap รายวัน · ทั้งช่วงติดลบ = ตัวแทนดีกว่าค่าตั้งต้นอย่างมีนัยสำคัญ</td></tr>
        <tr><td><strong>log loss / MAE</strong></td><td>ค่าความคลาดของความน่าจะเป็น / ของราคา (บาท) · ยิ่งต่ำยิ่งดี</td></tr>
        <tr><td><strong>XIRR / Sharpe</strong></td><td>ผลตอบแทนต่อปี / ผลตอบแทนเทียบความผันผวน</td></tr>
      </tbody>
    </table>
  </details>`;

// Sharpe from a handful of trades is meaningless (afternoon S1 trades once). B2 holds every day, so keep it.
function fewTrades(r) {
  const n = Number(r["ครั้งที่ซื้อขาย"]);
  return r["กลยุทธ์"] !== "B2" && Number.isFinite(n) && n > 0 && n < 10;
}

function renderFinancial() {
  const period = document.getElementById("fin-period").value;
  const fee = document.getElementById("fin-fee").value;
  const rows = backtestData.financial
    .filter((r) => r["ช่วง"] === period && (fee === "all" || r["ค่าธรรมเนียม"] === fee))
    .map((r) => `
      <tr>
        <td>${escapeHtml(r["รอบ"])}</td>
        <td>${escapeHtml(STRATEGY_TH[r["กลยุทธ์"]] || r["กลยุทธ์"])} <span class="muted">(${escapeHtml(r["กลยุทธ์"])})</span></td>
        <td>${escapeHtml(feeLabel(r["ค่าธรรมเนียม"]))}</td>
        <td>${fmtNum(r["ครั้งที่ซื้อขาย"], 0)}</td>
        <td>${fmtPct(r["อัตราชนะ"])}</td>
        <td>${fmtPct(r["XIRR"])}</td>
        <td>${fewTrades(r) ? `<span class="muted" title="ซื้อขายน้อยกว่า 10 ครั้ง ค่า Sharpe ไม่มีความหมาย">-</span>` : fmtNum(r["Sharpe"], 2)}</td>
        <td>${fmtPct(r["ผลตอบแทนสะสม"])}</td>
        <td>${fmtPct(r["max_drawdown"])}</td>
      </tr>`).join("");
  document.getElementById("fin-body").innerHTML = rows ||
    `<tr><td colspan="9" class="empty-state">ไม่มีแถวตามตัวกรอง</td></tr>`;
}

async function loadBacktestSummary() {
  const data = await apiGet("/api/backtest-summary");
  backtestData = data;
  const box = document.getElementById("backtest-tables");
  let html = "";
  if (data.slots.length) {
    const rows = data.slots.map((r) => `
      <tr>
        <td>${escapeHtml(SLOT_TH[r["ช่อง"]] || r["ช่อง"])}</td>
        <td>${escapeHtml(r["ตัวแทน"])}</td>
        <td>${escapeHtml(r["ค่าตั้งต้น"])}</td>
        <td>${r["แม่น_ตัวแทน"] == null ? "-" : `${fmtPct(r["แม่น_ตัวแทน"])} / ${fmtPct(r["แม่น_ค่าตั้งต้น"])}`}</td>
        <td>${r["d_logloss"] != null
          ? `log loss ${fmtNum(r["d_logloss"], 4)} [${fmtNum(r["lo"], 4)}, ${fmtNum(r["hi"], 4)}]`
          : r["d_mae"] != null ? `MAE ${fmtNum(r["d_mae"], 3)} [${fmtNum(r["mae_lo"], 3)}, ${fmtNum(r["mae_hi"], 3)}] บาท` : "-"}</td>
        <td>${r["ผ่าน"] === true ? "ผ่าน" : r["ผ่าน"] === false ? "ไม่ผ่าน" : "-"}</td>
      </tr>`).join("");
    html += `
      <h3 class="card-title mb-12">ตัดสินโมเดล 4 ช่อง (results/decision_4slots.csv)</h3>
      <p class="card-sub mb-12">ตัวแทนแต่ละช่องเทียบกับโมเดลตั้งต้น · ผลต่างติดลบ = ตัวแทนดีกว่า (CI 99.7%) · ราคาใช้ MAE (บาท) แทน log loss</p>
      <div class="table-wrap mb-12">
        <table>
          <thead><tr><th>ช่อง</th><th>ตัวแทน</th><th>ค่าตั้งต้น</th><th>ความแม่น ตัวแทน / ตั้งต้น</th><th>ผลต่าง [CI]</th><th>ผล</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>`;
  }
  if (data.financial.length) {
    const periods = [...new Set(data.financial.map((r) => r["ช่วง"]))];
    const fees = [...new Set(data.financial.map((r) => r["ค่าธรรมเนียม"]))];
    html += `
      <h3 class="card-title mb-12">ผลจำลองการเงิน (results/financial/metrics.csv)</h3>
      <p class="card-sub mb-12">ลงทุน 100,000 บาทต่อหุ้นต่อรอบ ไม่ทบต้น · ผลตอบแทนสะสม = กำไรขาดทุนรวม ÷ เงินลงทุน</p>
      <div class="form-row mb-12">
        <select id="fin-period">${periods.map((p) => `<option value="${escapeHtml(p)}">${escapeHtml(p)}</option>`).join("")}</select>
        <select id="fin-fee"><option value="all">ค่าธรรมเนียม: ทั้งสองแบบ</option>${fees.map((f) => `<option value="${escapeHtml(f)}">ค่าธรรมเนียม: ${escapeHtml(feeLabel(f))}</option>`).join("")}</select>
      </div>
      <div class="table-wrap mb-12">
        <table>
          <thead><tr><th>รอบ</th><th>กลยุทธ์</th><th>ค่าธรรมเนียม</th><th>จำนวนรายการ</th><th>อัตราชนะ</th><th>XIRR</th><th>Sharpe</th><th>ผลตอบแทนสะสม</th><th>Max Drawdown</th></tr></thead>
          <tbody id="fin-body"></tbody>
        </table>
      </div>
      <p class="card-sub">หมายเหตุ: ลงเงินใหม่ทุกรอบแบบไม่ทบต้น ขาดทุนสะสมจึงเกิน 100% ได้ ·
        ค่าธรรมเนียม 0.168% ต่อขา (ซื้อและขายรวม 0.336% ต่อครั้ง) ·
        Sharpe หักอัตราดอกเบี้ยไร้ความเสี่ยง และแสดง "-" เมื่อซื้อขายน้อยกว่า 10 ครั้ง ·
        B2 ซื้อหุ้นละ 1 ครั้งแล้วถือ ใช้เงินลงทุน 200,000 บาท</p>`;
  }
  if (!html) {
    html = `<div class="empty-state">ไม่พบไฟล์สรุป backtest ใน results/</div>`;
  } else {
    html = GLOSSARY_HTML + html;
  }
  box.innerHTML = html;
  if (data.financial.length) {
    document.getElementById("fin-period").addEventListener("change", renderFinancial);
    document.getElementById("fin-fee").addEventListener("change", renderFinancial);
    renderFinancial();
  }
}

document.getElementById("history-mode").addEventListener("change", loadHistory);
document.getElementById("btn-refresh-history").addEventListener("click", loadHistory);

// Health & Fetch
async function loadHealth(checkSettrade = false) {
  const data = await apiGet(`/api/health?check_settrade=${checkSettrade}`);
  const pill = document.getElementById("pill-health");
  pill.textContent = data.ready ? "สถานะระบบ: พร้อมใช้งาน" : `สถานะระบบ: พบ ${data.n_fail} FAIL`;
  pill.className = `pill ${data.ready ? "ok" : "fail"}`;

  document.getElementById("health-targets").textContent =
    `เตรียมรอบเช้า: ${data.morning_target} · รอบบ่าย: ${data.afternoon_target}`;

  const rows = data.checks.map((c) => {
    const cls = c.status === "PASS" ? "ok" : c.status === "WARN" ? "warn" : "fail";
    return `
      <tr>
        <td>${escapeHtml(c.check)}</td>
        <td><span class="pill ${cls}">${escapeHtml(c.status)}</span></td>
        <td>${escapeHtml(c.detail)}</td>
      </tr>
    `;
  }).join("");
  document.getElementById("health-table-wrap").innerHTML = `
    <table>
      <thead><tr><th>รายการตรวจ</th><th>สถานะ</th><th>รายละเอียด</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

async function runFetch(source) {
  const box = document.getElementById("fetch-result-box");
  box.innerHTML = `<div class="status-note">กำลังดึงข้อมูลจาก ${escapeHtml(source)}...</div>`;
  try {
    const res = await apiPost("/api/data/fetch", { source, intervals: ["1d", "60m", "1m"] });
    const lines = res.results.map((r) =>
      r.ok
        ? `${r.source} ${r.symbol} ${r.interval}: +${r.added} แท่ง (ล่าสุด ${r.last_timestamp || "-"})`
        : `${r.source} ${r.symbol || ""} ${r.interval || ""}: ล้ม (${r.error})`
    );
    box.innerHTML = `<div class="status-note">${lines.map(escapeHtml).join("<br>")}</div>`;
    loadOverview();
  } catch (err) {
    box.innerHTML = `<div class="status-note error">${escapeHtml(err.message)}</div>`;
  }
}

document.getElementById("btn-fetch-yf").addEventListener("click", () => runFetch("yfinance"));
document.getElementById("btn-fetch-st").addEventListener("click", () => runFetch("settrade"));
document.getElementById("btn-health-basic").addEventListener("click", () => loadHealth(false));
document.getElementById("btn-health-settrade").addEventListener("click", () => loadHealth(true));

// Init
(async function init() {
  try {
    await Promise.all([loadOverview(), loadLatestPredictions(), loadHealth(false)]);
  } catch (err) {
    console.error(err);
  }
})();

