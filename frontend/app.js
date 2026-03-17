async function getJSON(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const msg = await res.text();
    throw new Error(msg || `Request failed: ${res.status}`);
  }
  return await res.json();
}

function el(tag, attrs = {}, children = []) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k === "html") n.innerHTML = v;
    else n.setAttribute(k, v);
  }
  for (const c of children) n.appendChild(c);
  return n;
}

function clamp01(x) {
  const v = Number(x);
  if (Number.isNaN(v)) return 0;
  return Math.max(0, Math.min(1, v));
}

function fmt3(x) {
  const v = Number(x);
  if (Number.isNaN(v)) return "—";
  return v.toFixed(3);
}

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function riskColor(risk) {
  if (risk === "High Risk") return cssVar("--bad");
  if (risk === "Medium Risk") return cssVar("--warn");
  return cssVar("--good");
}

const QUESTIONS = [
  { key: "Contract", title: "Contract type", help: "Longer contracts usually reduce churn." },
  { key: "tenure", title: "Tenure (months)", help: "New customers churn more often." },
  { key: "MonthlyCharges", title: "Monthly charges", help: "Higher bills can increase churn risk." },
  { key: "InternetService", title: "Internet service", help: "Fiber/DSL/no-internet correlates with churn." },
  { key: "TechSupport", title: "Tech support", help: "Support add-ons often correlate with retention." },
  { key: "OnlineSecurity", title: "Online security", help: "Security add-ons often correlate with retention." },
  { key: "PaymentMethod", title: "Payment method", help: "A strong churn signal in this dataset." },
  { key: "PaperlessBilling", title: "Paperless billing", help: "Different billing habits, different churn profiles." },
  { key: "SeniorCitizen", title: "Senior citizen (0/1)", help: "Binary indicator from the dataset." },
];

let schema = null;
let meta = null;
let wizardIndex = 0;
let answers = {};
let lastPrediction = null;

function setActiveNav(route) {
  for (const a of document.querySelectorAll(".navLink")) {
    const href = a.getAttribute("href") || "";
    a.classList.toggle("active", href === `#/${route}`);
  }
}

function stepFor(col) {
  if (col === "SeniorCitizen") return "1";
  if (col === "tenure") return "1";
  if (col.toLowerCase().includes("charges")) return "0.01";
  return "any";
}

function defaultAnswersFromSchema(s) {
  const payload = {};
  for (const col of s.feature_columns) {
    if (s.categorical_columns.includes(col)) payload[col] = s.categorical_defaults?.[col] ?? "";
    else payload[col] = s.numeric_defaults?.[col] ?? null;
  }
  return payload;
}

function renderPredict() {
  const hero = el("section", { class: "grid2" }, [
    el("div", { class: "card heroCard" }, [
      el("h1", { class: "title", text: "Predict churn. Explain it. Act on it." }),
      el("p", {
        class: "subtitle",
        html:
          "Vercel-style: minimal UI, maximum clarity. Answer a few questions, get a probability score + drivers + risk tier. This demo keeps the workflow transparent and reproducible.",
      }),
      el("div", { class: "pillRow" }, [
        el("div", { class: "pill", text: "Yes/No + probability" }),
        el("div", { class: "pill", text: "Top drivers (explainable)" }),
        el("div", { class: "pill", text: "Risk tiering" }),
        el("div", { class: "pill", text: "Model card metrics" }),
      ]),
    ]),
    el("div", { class: "card" }, [
      el("div", { class: "sectionTitle", text: "Transparent workflow" }),
      el("p", {
        class: "subtitle",
        html:
          "<span class='mono'>dataset → train/test split → preprocessing → logistic regression → evaluation → explain</span>",
      }),
      el("div", { class: "callout", html: "<b>Hackathon-ready:</b> every metric shown is computed on a held-out test set and stored in <span class='mono'>artifacts/</span>." }),
    ]),
  ]);

  const q = QUESTIONS[wizardIndex];
  const isCat = schema.categorical_columns.includes(q.key);
  const progressPct = Math.round(((wizardIndex + 1) / QUESTIONS.length) * 100);

  const top = el("div", { class: "wizardTop" }, [
    el("div", { class: "progress" }, [el("div", { class: "progressBar", style: `width:${progressPct}%` })]),
    el("div", { class: "progressText", text: `${wizardIndex + 1}/${QUESTIONS.length}` }),
  ]);

  const wizard = el("div", { class: "wizard" }, [
    el("div", { class: "qTitle", text: q.title }),
    el("p", { class: "qHelp", text: q.help }),
  ]);

  let input;
  if (isCat) {
    input = el("select", { id: "qInput" });
    input.appendChild(el("option", { value: "", text: "Select…" }));
    const vals = schema.categories[q.key] || [];
    for (const v of vals) input.appendChild(el("option", { value: v, text: v }));
    input.value = answers[q.key] ?? schema.categorical_defaults?.[q.key] ?? "";
  } else {
    const lim = schema.numeric_limits?.[q.key];
    input = el("input", {
      id: "qInput",
      type: "number",
      step: stepFor(q.key),
      placeholder: lim ? `${lim.min} – ${lim.max}` : "",
      value: answers[q.key] ?? schema.numeric_defaults?.[q.key] ?? "",
    });
    if (lim) {
      input.min = String(lim.min);
      input.max = String(lim.max);
    }
  }
  // Entry field container + small UX helpers
  const entryMeta = (() => {
    const isLast = wizardIndex === QUESTIONS.length - 1;
    const hint = isLast ? "Enter to run" : "Enter to next";
    return el("div", { class: "entryMeta" }, [
      el("div", { class: "entryMetaTop" }, [
        el("div", { class: "entryMetaLabel", text: "Keyboard" }),
        el("div", { class: "kbd", text: "Enter" }),
      ]),
      el("div", { class: "entryMetaValue", text: hint }),
      el("div", { class: "entryMetaLabel", text: "Shift+Enter for new line (N/A)" }),
    ]);
  })();

  const entry = el("div", { class: "entry" }, [
    el("div", { class: "entryMain" }, [input]),
    entryMeta,
  ]);
  wizard.appendChild(entry);

  // Autofocus on each step
  setTimeout(() => {
    const n = document.getElementById("qInput");
    if (n) n.focus();
  }, 0);

  const backBtn = el("button", { class: "secondary", text: "Back" });
  backBtn.disabled = wizardIndex === 0;
  backBtn.onclick = () => {
    persistCurrentAnswer();
    wizardIndex = Math.max(0, wizardIndex - 1);
    // If we're already on #/predict, hash won't change -> no re-render.
    // Render directly so the next question appears immediately.
    renderRoute("predict");
  };

  const nextBtn = el("button", { class: "secondary", text: "Next" });
  nextBtn.disabled = wizardIndex === QUESTIONS.length - 1;
  nextBtn.onclick = () => {
    persistCurrentAnswer();
    wizardIndex = Math.min(QUESTIONS.length - 1, wizardIndex + 1);
    renderRoute("predict");
  };

  const runBtn = el("button", { text: "Run prediction" });
  runBtn.disabled = wizardIndex !== QUESTIONS.length - 1;
  runBtn.onclick = async () => {
    persistCurrentAnswer();
    await runPrediction(runBtn);
  };

  // Enter key: next step or run
  setTimeout(() => {
    const n = document.getElementById("qInput");
    if (!n) return;
    n.addEventListener("keydown", async (e) => {
      if (e.key !== "Enter" || e.shiftKey) return;
      e.preventDefault();
      persistCurrentAnswer();
      if (wizardIndex < QUESTIONS.length - 1) {
        wizardIndex = Math.min(QUESTIONS.length - 1, wizardIndex + 1);
        renderRoute("predict");
      } else {
        await runPrediction(runBtn);
      }
    });
  }, 0);

  const actions = el("div", { class: "actions" }, [
    el("div", { class: "leftActions" }, [backBtn, nextBtn]),
    el("div", { class: "rightActions" }, [runBtn, el("span", { class: "hint", text: "We auto-fill the remaining fields using dataset defaults." })]),
  ]);

  const formCard = el("section", { class: "card" }, [
    el("div", { class: "sectionTitle", text: "Quick questionnaire" }),
    el("p", { class: "subtitle", text: "A few business questions — the rest is auto-completed to keep the UX fast." }),
    top,
    wizard,
    actions,
  ]);

  const infoCard = el("section", { class: "card" }, [
    el("div", { class: "sectionTitle", text: "What you’ll get" }),
    el("p", { class: "subtitle", html: "<b>1)</b> Prediction (Yes/No) · <b>2)</b> Probability · <b>3)</b> Drivers · <b>4)</b> Risk tier · <b>5)</b> Decision threshold" }),
    el("div", { class: "callout", html: "After predicting, open <b>Results</b> to see an output-first dashboard (gauge + factor chart + explanation)." }),
  ]);

  return el("div", {}, [hero, el("section", { class: "grid2" }, [formCard, infoCard])]);
}

function persistCurrentAnswer() {
  const q = QUESTIONS[wizardIndex];
  const node = document.getElementById("qInput");
  if (!node) return;
  if (schema.categorical_columns.includes(q.key)) answers[q.key] = node.value;
  else {
    const raw = node.value;
    answers[q.key] = raw === "" ? null : Number(raw);
  }
}

async function runPrediction(button) {
  button.disabled = true;
  const old = button.textContent;
  button.textContent = "Running…";
  try {
    const payload = { ...defaultAnswersFromSchema(schema), ...answers };
    const res = await getJSON("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    lastPrediction = { input: payload, output: res, at: new Date().toISOString() };
    localStorage.setItem("lastPrediction", JSON.stringify(lastPrediction));
    navigate("results");
  } finally {
    button.textContent = old;
    button.disabled = false;
  }
}

function renderResults() {
  const stored = localStorage.getItem("lastPrediction");
  lastPrediction = stored ? JSON.parse(stored) : lastPrediction;

  if (!lastPrediction) {
    return el("div", { class: "card" }, [
      el("div", { class: "sectionTitle", text: "No results yet" }),
      el("p", { class: "subtitle", html: "Run a prediction first from <b>Predict</b>." }),
    ]);
  }

  const p = clamp01(lastPrediction.output.churn_probability);
  const risk = lastPrediction.output.risk_category || "—";
  const pred = lastPrediction.output.churn_prediction || "—";
  const thr = lastPrediction.output.decision_threshold ?? meta?.threshold ?? 0.5;
  const col = riskColor(risk);

  const kpis = el("div", { class: "kpiRow" }, [
    el("div", { class: "kpi" }, [
      el("div", { class: "kpiLabel", text: "Prediction" }),
      el("div", { class: "kpiValue", text: `Churn: ${pred}` }),
      el("div", { class: "muted", html: `Uses threshold <span class="mono">${Number(thr).toFixed(2)}</span>.` }),
    ]),
    el("div", { class: "kpi" }, [
      el("div", { class: "kpiLabel", text: "Probability" }),
      el("div", { class: "kpiValue", text: fmt3(p) }),
      el("div", { class: "muted", text: "Higher means more likely to churn." }),
    ]),
    el("div", { class: "kpi" }, [
      el("div", { class: "kpiLabel", text: "Risk tier" }),
      el("div", { class: "kpiValue" }, [
        el("span", { class: "badge" }, [
          el("span", { class: "dot", style: `background:${col}` }),
          el("span", { text: risk }),
        ]),
      ]),
      el("div", { class: "muted", text: "Low < 0.33, Medium 0.33–0.66, High ≥ 0.66." }),
    ]),
  ]);

  const left = el("div", { class: "card" }, [
    el("div", { class: "sectionTitle", text: "Results dashboard" }),
    el("p", { class: "subtitle", html: `Generated at <span class="mono">${new Date(lastPrediction.at).toLocaleString()}</span>.` }),
    kpis,
    el("div", { class: "callout", html: "<b>Interpretation:</b> Probability is a score. The Yes/No label applies a threshold optimized for accuracy (see Model page)." }),
  ]);

  const right = el("div", { class: "card" }, [
    el("div", { class: "sectionTitle", text: "Probability gauge" }),
    el("p", { class: "subtitle", text: "A quick visual summary of churn likelihood." }),
    el("canvas", { id: "probGauge", height: "160" }),
  ]);

  const factors = el("div", { class: "card" }, [
    el("div", { class: "sectionTitle", text: "Top drivers (per customer)" }),
    el("p", { class: "subtitle", html: "Positive bars push toward churn; negative bars push away (log‑odds contributions)." }),
    el("canvas", { id: "factorBar", height: "190" }),
    el("div", { class: "callout", html: "<b>Actionable:</b> target the biggest positive drivers with retention offers (contract upgrade, add-ons, payment change)." }),
  ]);

  const factorsList = (lastPrediction.output.key_factors || [])
    .slice(0, 3)
    .map((f) => `${f.feature} (${f.direction.replace(" churn risk", "")})`)
    .join(", ");
  const summary = el("div", { class: "summary" }, [
    el("div", { class: "summaryTitle", text: "One‑paragraph summary" }),
    el("p", {
      class: "summaryText",
      text:
        `We predict this customer will ${pred === "Yes" ? "churn" : "not churn"} with an estimated churn probability of ${fmt3(p)} (${risk}). ` +
        `This decision uses a threshold of ${Number(thr).toFixed(2)} (so probabilities above it are labeled “Yes”). ` +
        `The model’s strongest drivers for this customer are: ${factorsList || "not available"}. ` +
        `Use this to prioritize retention actions: reduce friction for the top risk drivers (e.g., contract upgrade incentives, add-on bundles, or payment method changes).`,
    }),
  ]);

  setTimeout(() => {
    renderProbabilityGauge(p);
    renderFactorChart(lastPrediction.output.key_factors || []);
  }, 0);

  return el("div", {}, [
    el("section", { class: "grid2" }, [left, right]),
    el("section", { style: "margin-top:14px;" }, [summary]),
    el("section", { style: "margin-top:14px;" }, [factors]),
  ]);
}

function renderProbabilityGauge(p) {
  const ctx = document.getElementById("probGauge");
  if (!ctx) return;
  const col = p >= 0.66 ? cssVar("--bad") : p >= 0.33 ? cssVar("--warn") : cssVar("--good");
  new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: ["Churn probability", "Remaining"],
      datasets: [{ data: [p, 1 - p], backgroundColor: [col, "rgba(255,255,255,.06)"], borderWidth: 0 }],
    },
    options: { cutout: "78%", plugins: { legend: { display: false } } },
  });
}

function renderFactorChart(factors) {
  const ctx = document.getElementById("factorBar");
  if (!ctx) return;
  const labels = factors.map((f) => f.feature);
  const vals = factors.map((f) => Number(f.impact_log_odds || 0));
  const colors = vals.map((v) => (v >= 0 ? "rgba(239,68,68,.70)" : "rgba(34,197,94,.55)"));
  new Chart(ctx, {
    type: "bar",
    data: { labels, datasets: [{ data: vals, backgroundColor: colors, borderWidth: 0 }] },
    options: {
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "rgba(255,255,255,.62)" }, grid: { color: "rgba(255,255,255,.06)" } },
        y: { ticks: { color: "rgba(255,255,255,.62)" }, grid: { color: "rgba(255,255,255,.06)" } },
      },
    },
  });
}

async function renderDataExplorer() {
  const state = { offset: 0, limit: 25, include_target: false };
  const header = el("div", { class: "card heroCard" }, [
    el("h1", { class: "title", text: "Database" }),
    el("p", { class: "subtitle", html: "A paginated, read-only view into the dataset used for training. Built for transparency and demo storytelling." }),
  ]);

  const controls = el("div", { class: "card" }, [
    el("div", { class: "sectionTitle", text: "Controls" }),
    el("div", { class: "actions" }, [
      el("div", { class: "leftActions" }, [
        el("button", { class: "secondary", id: "prevBtn", text: "Previous" }),
        el("button", { class: "secondary", id: "nextBtn", text: "Next" }),
      ]),
      el("div", { class: "rightActions" }, [
        el("button", { class: "secondary", id: "toggleBtn", text: "Toggle target (Churn)" }),
      ]),
    ]),
  ]);

  const tableCard = el("div", { class: "card" }, [
    el("div", { class: "sectionTitle", text: "Rows" }),
    el("div", { class: "tableWrap" }, [el("div", { id: "tableSlot" })]),
    el("div", { class: "pager muted", id: "pageInfo", text: "—" }),
  ]);

  const container = el("div", {}, [el("section", { class: "grid2" }, [header, controls]), el("section", { style: "margin-top:14px;" }, [tableCard])]);

  const prevBtn = container.querySelector("#prevBtn");
  const nextBtn = container.querySelector("#nextBtn");
  const toggleBtn = container.querySelector("#toggleBtn");
  const tableSlot = container.querySelector("#tableSlot");
  const pageInfo = container.querySelector("#pageInfo");

  async function load() {
    const data = await getJSON(`/api/data?offset=${state.offset}&limit=${state.limit}&include_target=${state.include_target ? "true" : "false"}`);
    pageInfo.textContent = `Showing ${data.offset + 1}–${Math.min(data.offset + data.limit, data.total)} of ${data.total}`;
    tableSlot.innerHTML = "";

    const table = el("table");
    const thead = el("thead");
    const trh = el("tr");
    for (const c of data.columns) trh.appendChild(el("th", { text: c }));
    thead.appendChild(trh);
    table.appendChild(thead);

    const tbody = el("tbody");
    for (const r of data.rows) {
      const tr = el("tr");
      for (const c of data.columns) tr.appendChild(el("td", { text: r[c] == null ? "" : String(r[c]) }));
      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    tableSlot.appendChild(table);

    prevBtn.disabled = state.offset === 0;
    nextBtn.disabled = state.offset + state.limit >= data.total;
  }

  prevBtn.onclick = async () => {
    state.offset = Math.max(0, state.offset - state.limit);
    await load();
  };
  nextBtn.onclick = async () => {
    state.offset = state.offset + state.limit;
    await load();
  };
  toggleBtn.onclick = async () => {
    state.include_target = !state.include_target;
    state.offset = 0;
    await load();
  };

  await load();
  return container;
}

function renderModelCard() {
  const m = meta || {};
  const threshold = m.threshold ?? 0.5;
  const cm = m.confusion_matrix || [[0, 0], [0, 0]];

  const left = el("div", { class: "card heroCard" }, [
    el("h1", { class: "title", text: "Model" }),
    el("p", { class: "subtitle", html: "This page explains the model, its evaluation, and how the accuracy was computed. Everything is reproducible via <span class='mono'>churn_model/train.py</span>." }),
    el("div", { class: "callout", html: `<b>Accuracy</b> is computed by converting probabilities into Yes/No using threshold <span class='mono'>${Number(threshold).toFixed(2)}</span>, then measuring fraction correct on the test split.` }),
    el("div", { class: "kpiRow" }, [
      el("div", { class: "kpi" }, [el("div", { class: "kpiLabel", text: "AUC (ROC)" }), el("div", { class: "kpiValue", text: fmt3(m.auc) }), el("div", { class: "muted", text: "Ranking quality across thresholds." })]),
      el("div", { class: "kpi" }, [el("div", { class: "kpiLabel", text: "Accuracy" }), el("div", { class: "kpiValue", text: fmt3(m.accuracy) }), el("div", { class: "muted", text: "Held-out test set." })]),
      el("div", { class: "kpi" }, [el("div", { class: "kpiLabel", text: "Threshold" }), el("div", { class: "kpiValue", text: Number(threshold).toFixed(2) }), el("div", { class: "muted", text: "Tuned for accuracy on validation split." })]),
    ]),
  ]);

  const right = el("div", { class: "card" }, [
    el("div", { class: "sectionTitle", text: "Evaluation" }),
    el("p", { class: "subtitle", text: "ROC curve + confusion matrix from the held-out test split." }),
    el("canvas", { id: "rocChart", height: "180" }),
    el("div", { class: "callout", style: "margin-top:12px;", html: `
      <div class="mono">Confusion matrix (rows=actual, cols=predicted)</div>
      <div style="margin-top:10px" class="tableWrap">
        <table>
          <thead><tr><th></th><th>Pred No</th><th>Pred Yes</th></tr></thead>
          <tbody>
            <tr><td>Actual No</td><td class="mono">${cm[0]?.[0] ?? 0}</td><td class="mono">${cm[0]?.[1] ?? 0}</td></tr>
            <tr><td>Actual Yes</td><td class="mono">${cm[1]?.[0] ?? 0}</td><td class="mono">${cm[1]?.[1] ?? 0}</td></tr>
          </tbody>
        </table>
      </div>
    ` }),
  ]);

  setTimeout(() => renderRocChart(m.roc_curve), 0);
  return el("div", {}, [el("section", { class: "grid2" }, [left, right])]);
}

function renderRocChart(roc) {
  const ctx = document.getElementById("rocChart");
  if (!ctx || !roc) return;
  const fpr = roc.fpr || [];
  const tpr = roc.tpr || [];
  const pts = fpr.map((x, i) => ({ x, y: tpr[i] ?? 0 }));
  new Chart(ctx, {
    type: "line",
    data: {
      datasets: [
        { label: "ROC", data: pts, borderColor: "rgba(255,255,255,.85)", backgroundColor: "rgba(255,255,255,.08)", fill: true, tension: 0.25, pointRadius: 0 },
        { label: "Random", data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: "rgba(255,255,255,.25)", borderDash: [6, 6], pointRadius: 0 },
      ],
    },
    options: {
      plugins: { legend: { labels: { color: "rgba(255,255,255,.62)" } } },
      scales: {
        x: { type: "linear", min: 0, max: 1, ticks: { color: "rgba(255,255,255,.62)" }, grid: { color: "rgba(255,255,255,.06)" } },
        y: { min: 0, max: 1, ticks: { color: "rgba(255,255,255,.62)" }, grid: { color: "rgba(255,255,255,.06)" } },
      },
    },
  });
}

async function renderRoute(route) {
  const app = document.getElementById("app");
  app.innerHTML = "";
  setActiveNav(route);

  if (route === "predict") app.appendChild(renderPredict());
  else if (route === "results") app.appendChild(renderResults());
  else if (route === "data") app.appendChild(await renderDataExplorer());
  else if (route === "model") app.appendChild(renderModelCard());
  else app.appendChild(renderPredict());
}

function currentRoute() {
  const h = window.location.hash || "#/predict";
  const r = h.replace(/^#\//, "");
  return r || "predict";
}

function navigate(route) {
  window.location.hash = `#/${route}`;
}

async function boot() {
  meta = await getJSON("/api/meta").catch(() => ({}));
  if (meta) {
    document.getElementById("auc").textContent = meta.auc ? Number(meta.auc).toFixed(3) : "—";
    document.getElementById("acc").textContent = meta.accuracy ? Number(meta.accuracy).toFixed(3) : "—";
  }
  schema = await getJSON("/api/schema");
  answers = { ...defaultAnswersFromSchema(schema) };
  const stored = localStorage.getItem("lastPrediction");
  if (stored) lastPrediction = JSON.parse(stored);
  window.addEventListener("hashchange", () => renderRoute(currentRoute()));
  await renderRoute(currentRoute());
}

boot();

