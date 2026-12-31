window.MEDIDOSE_THEMES = [
  { id: "academic-blue", name: "Academic Blue", primary: "#2563EB", secondary: "#1E40AF", bg: "#F1F5F9" },
  { id: "emerald-green", name: "Emerald Green", primary: "#059669", secondary: "#047857", bg: "#ECFDF5" },
  { id: "royal-purple", name: "Royal Purple", primary: "#7C3AED", secondary: "#5B21B6", bg: "#F5F3FF" },
  { id: "midnight-dark", name: "Midnight Dark", primary: "#6366F1", secondary: "#818CF8", bg: "#0B1120" },
  { id: "ocean-teal", name: "Ocean Teal", primary: "#0D9488", secondary: "#0F766E", bg: "#F0FDFA" },
  { id: "sunset-orange", name: "Sunset Orange", primary: "#EA580C", secondary: "#C2410C", bg: "#FFF7ED" },
  { id: "rose-pink", name: "Rose Pink", primary: "#DB2777", secondary: "#BE185D", bg: "#FFF1F2" },
  { id: "slate-professional", name: "Slate Professional", primary: "#475569", secondary: "#334155", bg: "#F8FAFC" },
  { id: "cyber-neon", name: "Cyber Neon", primary: "#A855F7", secondary: "#06B6D4", bg: "#09090F" }
];

const THEME_STORAGE_KEY = "medidose_theme";
const DEFAULT_THEME = "academic-blue";

function getThemeColors() {
  const cs = getComputedStyle(document.documentElement);
  return {
    primary: cs.getPropertyValue("--primary").trim() || "#2563EB",
    secondary: cs.getPropertyValue("--secondary").trim() || "#1E40AF",
    text: cs.getPropertyValue("--text").trim() || "#0F172A",
    muted: cs.getPropertyValue("--muted").trim() || "#475569",
    surface: cs.getPropertyValue("--surface").trim() || "#FFFFFF",
    grid: cs.getPropertyValue("--chart-grid").trim() || "rgba(15,23,42,0.08)"
  };
}

function applyTheme(themeId) {
  const valid = window.MEDIDOSE_THEMES.some(t => t.id === themeId) ? themeId : DEFAULT_THEME;
  document.documentElement.setAttribute("data-theme", valid);
  localStorage.setItem(THEME_STORAGE_KEY, valid);
  renderThemeMenu(valid);
  updateChartThemes();
  window.dispatchEvent(new CustomEvent("medidose:themechange", { detail: { theme: valid, colors: getThemeColors() } }));
}

function renderThemeMenu(activeId) {
  const menus = document.querySelectorAll(".theme-dropdown-menu");
  const labels = document.querySelectorAll(".active-theme-label");
  const activeObj = window.MEDIDOSE_THEMES.find(t => t.id === activeId) || window.MEDIDOSE_THEMES[0];
  labels.forEach(el => { el.textContent = activeObj.name; });

  menus.forEach(menu => {
    menu.innerHTML = window.MEDIDOSE_THEMES.map(t => `
      <li>
        <button type="button" class="dropdown-item d-flex align-items-center justify-content-between gap-2 py-2 ${t.id === activeId ? 'fw-bold' : ''}"
                onclick="applyTheme('${t.id}')">
          <span class="d-flex align-items-center gap-2">
            <span class="theme-swatch" style="background: linear-gradient(135deg, ${t.primary} 50%, ${t.bg} 50%);"></span>
            <span>${t.name}</span>
          </span>
          ${t.id === activeId ? '<i class="bi bi-check-lg text-primary"></i>' : ''}
        </button>
      </li>
    `).join("") + `
      <li><hr class="dropdown-divider"></li>
      <li>
        <button type="button" class="dropdown-item small text-muted" onclick="applyTheme('${DEFAULT_THEME}')">
          <i class="bi bi-arrow-counterclockwise me-1"></i> Reset to Default
        </button>
      </li>
    `;
  });
}

function updateChartThemes() {
  if (typeof Chart === "undefined") return;
  const c = getThemeColors();
  Chart.defaults.color = c.text;
  Chart.defaults.borderColor = c.grid;
  Object.values(Chart.instances || {}).forEach(chart => {
    if (chart.options.scales) {
      Object.values(chart.options.scales).forEach(s => {
        if (s.ticks) s.ticks.color = c.text;
        if (s.grid) s.grid.color = c.grid;
      });
    }
    if (chart.options.plugins?.legend?.labels) {
      chart.options.plugins.legend.labels.color = c.text;
    }
    chart.update("none");
  });
}

window.API = {
  async request(path, opts = {}) {
    const token = localStorage.getItem("medidose_token");
    const headers = opts.headers ? { ...opts.headers } : {};
    if (token) headers["Authorization"] = `Bearer ${token}`;
    if (opts.body && !(opts.body instanceof FormData) && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    const url = path.startsWith("/api") ? path : `/api${path}`;
    const res = await fetch(url, { ...opts, headers, credentials: "same-origin" });
    const data = await res.json().catch(() => ({ success: false, message: "Invalid JSON response" }));
    return data;
  }
};

function showToast(msg, type = "info") {
  const host = document.getElementById("toastHost");
  if (!host) return;
  const el = document.createElement("div");
  el.className = `alert alert-${type} shadow-sm mb-2 py-2 px-3`;
  el.textContent = msg;
  host.appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

async function doLogout() {
  await API.request("/auth/logout", { method: "POST" });
  localStorage.removeItem("medidose_token");
  localStorage.removeItem("medidose_user");
  window.location.href = "/login";
}

document.addEventListener("DOMContentLoaded", () => {
  const saved = localStorage.getItem(THEME_STORAGE_KEY) || DEFAULT_THEME;
  applyTheme(saved);

  const userJson = localStorage.getItem("medidose_user");
  if (userJson) {
    try {
      const u = JSON.parse(userJson);
      document.querySelectorAll(".topbar-user-name").forEach(el => { el.textContent = u.name || u.email; });
      document.querySelectorAll(".topbar-demo-badge").forEach(el => {
        el.style.display = u.is_demo ? "inline-block" : "none";
      });
    } catch (_) {}
  }

  document.querySelectorAll(".logout-btn").forEach(btn => {
    btn.addEventListener("click", doLogout);
  });

  const sidebarToggle = document.getElementById("sidebarToggle");
  const sidebar = document.getElementById("appSidebar");
  if (sidebarToggle && sidebar) {
    sidebarToggle.addEventListener("click", () => {
      if (window.innerWidth < 992) {
        sidebar.classList.toggle("mobile-open");
      } else {
        sidebar.classList.toggle("collapsed");
      }
    });
  }
});
