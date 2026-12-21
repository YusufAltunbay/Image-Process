"use strict";
const $ = (id) => document.getElementById(id);
const KINDS = { face: "Yüz", plate: "Plaka", screen: "Ekran", manual: "Elle çizilen" };
const SAFE_BLOCKS = 8;

let cfg, image = null, boxes = [], split = 50;
let searching = false;      // tespit bitmeden indirme açılmaz: yüzleri henüz kapatılmamış fotoğraf inmesin
const kindOn = { face: true, plate: true, screen: true, manual: true };
let renderCtl = null, renderTimer = 0, loadSeq = 0, originalUrl = "", resultUrl = "";

// ---------------------------------------------------------------- sunucu
async function api(path, opts = {}) {
  let r;
  try {
    r = await fetch(path, opts);
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new Error("Sunucuya ulaşılamıyor. `python -m web` çalışıyor mu?");
  }
  if (!r.ok) {
    const d = await r.json().then((j) => j.detail, () => null);
    throw new Error(typeof d === "string" ? d : `İşlem tamamlanamadı (hata ${r.status}).`);
  }
  return r;
}

function status(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
  $("hint").hidden = !image || !!text || view() !== "edit";
}

// ---------------------------------------------------------------- fotoğraf açma
async function open(request, label) {
  const seq = ++loadSeq;
  status(`${label} açılıyor…`);
  try {
    const info = await (await request()).json();
    const blob = await (await api(`/api/images/${info.id}`)).blob();
    if (seq !== loadSeq) return;
    clearTimeout(renderTimer);
    renderCtl?.abort();
    URL.revokeObjectURL(originalUrl);
    originalUrl = URL.createObjectURL(blob);
    image = info;
    boxes = [];
    searching = true;
    $("before").src = $("after").src = originalUrl;
    $("empty").hidden = true;
    $("frame").hidden = $("views").hidden = $("new").hidden = false;
    $("save").disabled = true;
    document.querySelector("[name=view][value=edit]").checked = true;
    layout(); setView(); drawBoxes(); drawKinds();
    status("Yüz, plaka ve ekran aranıyor…");
    const found = await (await api(`/api/images/${info.id}/detect`, { method: "POST" })).json();
    if (seq !== loadSeq) return;
    searching = false;
    boxes = [...found.boxes.map((b) => ({ ...b, on: true })), ...boxes];   // arama sürerken çizilenler kalsın
    const failed = Object.keys(found.errors).map((k) => KINDS[k].toLocaleLowerCase("tr"));
    if (failed.length) status(`Şunlar aranamadı: ${failed.join(", ")}. Gerekirse elle kutu çiz.`, true);
    else if (!found.boxes.length) status("Yüz, plaka veya ekran bulunamadı. Kapatmak istediğin yerin üstünde sürükle.");
    else status("");
    changed();
  } catch (e) {
    if (seq === loadSeq && e.name !== "AbortError") { searching = false; status(e.message, true); }
  }
}
const openFile = (f) => f && open(() => api(`/api/images?name=${encodeURIComponent(f.name)}`, { method: "POST", body: f }), "Fotoğraf");
const openSample = (n) => n && open(() => api(`/api/samples/${encodeURIComponent(n)}`, { method: "POST" }), "Örnek");

// ---------------------------------------------------------------- sahne
const view = () => document.querySelector("[name=view]:checked").value;

function layout() {
  if (!image) return;
  const s = $("stage"), c = getComputedStyle(s);
  const w = s.clientWidth - parseFloat(c.paddingLeft) - parseFloat(c.paddingRight);
  const h = s.clientHeight - parseFloat(c.paddingTop) - parseFloat(c.paddingBottom);
  const k = Math.max(0.01, Math.min(w / image.width, h / image.height, 3));
  $("frame").style.width = image.width * k + "px";
  $("frame").style.height = image.height * k + "px";
}

function setView() {
  const v = view(), cmp = v === "compare";
  $("frame").className = v;
  $("boxes").hidden = v !== "edit";
  $("divider").hidden = $("split").hidden = !cmp;
  $("before").hidden = v === "edit";
  $("before").style.clipPath = cmp ? `inset(0 ${100 - split}% 0 0)` : "none";
  $("divider").style.left = split + "%";
  $("split").value = split;
  $("hint").hidden = v !== "edit" || !image || !!$("status").textContent;
}

function drawBoxes() {
  const focused = document.activeElement?.dataset?.i;
  $("boxes").replaceChildren(...boxes.map((b, i) => [b, i]).filter(([b]) => kindOn[b.kind])
    .sort(([a], [b]) => b.w * b.h - a.w * a.h)                       // küçük kutu üstte kalsın, tıklanabilsin
    .map(([b, i]) => {
      const el = document.createElement("button");
      el.dataset.i = i;
      el.dataset.kind = b.kind;
      el.className = [b.on ? "" : "off", b.y < image.height * 0.08 ? "low" : "", b.x > image.width * 0.7 ? "right" : ""].join(" ").trim();
      el.dataset.tip = b.kind === "manual" ? "Çizilen kutuyu sil" : `${KINDS[b.kind]}: ${b.on ? "açık bırak" : "kapat"}`;
      el.setAttribute("aria-label", el.dataset.tip);
      Object.assign(el.style, {
        left: 100 * b.x / image.width + "%", top: 100 * b.y / image.height + "%",
        width: 100 * b.w / image.width + "%", height: 100 * b.h / image.height + "%",
      });
      return el;
    }));
  if (focused !== undefined) $("boxes").querySelector(`[data-i="${focused}"]`)?.focus();
}

function drawKinds() {
  $("kinds").querySelectorAll(".kind").forEach((row) => {
    const k = row.dataset.kind, all = boxes.filter((b) => b.kind === k), on = all.filter((b) => b.on).length;
    row.hidden = k === "manual" && !all.length;
    if (!(k in cfg.unavailable)) row.querySelector("b").textContent = !image ? "" : on === all.length ? all.length : `${on}/${all.length}`;
  });
}

function changed() { drawBoxes(); drawKinds(); scheduleRender(); }

let drag = null, swallowClick = false;
const at = (e) => {
  const r = $("frame").getBoundingClientRect(), c = (v) => Math.max(0, Math.min(1, v));
  return [c((e.clientX - r.left) / r.width), c((e.clientY - r.top) / r.height)];
};
$("frame").addEventListener("pointerdown", (e) => {
  if (e.button || view() === "original") return;
  swallowClick = false;
  drag = { from: at(e), x: e.clientX, y: e.clientY, moved: false };
  if (view() === "compare") { split = drag.from[0] * 100; setView(); }
});
addEventListener("pointermove", (e) => {
  if (!drag) return;
  const [x, y] = at(e);
  if (view() === "compare") { split = x * 100; setView(); return; }
  if (!drag.moved && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 6) return;
  drag.moved = true;
  const [a, b] = drag.from;
  drag.rect = [Math.min(a, x), Math.min(b, y), Math.abs(a - x), Math.abs(b - y)];
  const [l, t, w, h] = drag.rect.map((v) => v * 100 + "%");
  Object.assign($("rubber").style, { left: l, top: t, width: w, height: h });
  $("rubber").hidden = false;
});
addEventListener("pointerup", () => {
  const d = drag;
  drag = null;
  $("rubber").hidden = true;
  if (!d?.moved || view() !== "edit") return;
  swallowClick = true;                                                 // çizim bir kutunun üstünde bittiyse onu değiştirmesin
  setTimeout(() => { swallowClick = false; });
  const [x, y, w, h] = d.rect;
  const box = { kind: "manual", on: true, x: Math.round(x * image.width), y: Math.round(y * image.height),
                w: Math.round(w * image.width), h: Math.round(h * image.height) };
  if (box.w < 4 || box.h < 4) return;
  kindOn.manual = true;
  $("kinds").querySelector("[data-kind=manual] input").checked = true;
  boxes.push(box);
  status("");
  changed();
});
addEventListener("pointercancel", () => { drag = null; $("rubber").hidden = true; });
$("boxes").addEventListener("click", (e) => {
  const i = e.target.dataset.i;
  if (i === undefined || swallowClick) return;
  if (boxes[i].kind === "manual") boxes.splice(i, 1);
  else boxes[i].on = !boxes[i].on;
  changed();
});

// ---------------------------------------------------------------- ayarlar
function settings() {
  const m = $("method").value;
  return {
    method: m, strength: +$("strength").value, base: $("base").value, impl: $("impl").value,
    blocks: m === "mosaic" && $("auto").checked ? +$("blocks").value : null,
    angle: +$("angle").value, seed: Math.max(0, Math.min(1e6, Math.round(+$("seed").value) || 0)),
    expand: +$("expand").value, shape: $("shape").value, feather: +$("feather").value,
  };
}

function setMethod(m) {
  const s = cfg.methods[m];
  $("method").value = m;
  Object.assign($("strength"), { min: s.lo, max: s.hi, step: s.step });
  $("strength").value = s.default;
  $("strengthLabel").textContent = s.strength_label;
}

function syncControls() {
  const s = settings(), target = s.method === "adaptive" ? s.base : s.method;
  const auto = s.blocks !== null, pct = (v) => `%${Math.round(v * 100)}`;
  $("baseRow").hidden = s.method !== "adaptive";
  $("autoRow").hidden = s.method !== "mosaic";
  $("blocksRow").hidden = !auto;
  $("strengthRow").hidden = auto;
  $("implRow").hidden = !(cfg.filters.includes(target) || target === "motion");
  $("angleRow").hidden = target !== "motion";
  $("seedRow").hidden = target !== "shuffle";
  $("strengthOut").textContent = s.method === "adaptive" ? pct(s.strength) : s.strength;
  $("blocksOut").textContent = $("blocks").value;
  $("expandOut").textContent = pct(s.expand);
  $("featherOut").textContent = pct(s.feather);
  $("angleOut").textContent = s.angle + "°";
}

function showProtection(p, method) {
  const name = (m) => cfg.methods[m].label;
  const text = {
    none: ["Kapatılan yüz yok", "Koruma tahmini yalnızca yüzler için yapılır."],
    ok: ["Yüz tanımaya karşı yeterli", "Deneyimizde yüz tanıma modeli bu düzeyde kapatılan yüzlerin en fazla onda birini tanıyabildi. Bu bir tahmindir."],
    weak: [p.weak === p.faces ? "Bu ayar yetersiz" : `${p.faces} yüzün ${p.weak} tanesi için yetersiz`,
           "Yüz bozuk görünse de yüz tanıma modeli kişiyi hâlâ bulabilir. Şiddeti artır."],
    never: ["Bu yöntem yüzü korumuyor", `${name(method)}, deneyimizde denenen hiçbir şiddette güvenli çıkmadı.`],
  }[p.level];
  $("protection").dataset.level = p.level;
  $("verdict").textContent = text[0];
  $("why").textContent = text[1] + (p.measured || p.level === "none" || p.level === "never" ? "" : " Elips ve kenar yumuşatma deneyde ölçülmedi.");
  const open = boxes.filter((b) => b.kind === "face" && !(b.on && kindOn.face)).length;
  if (open) $("why").textContent += ` ${open} yüz açık bırakıldı.`;
  $("fix").hidden = !["weak", "never"].includes(p.level);
}

// ---------------------------------------------------------------- sansürleme
const activeBoxes = () => boxes.filter((b) => b.on && kindOn[b.kind]).map(({ kind, x, y, w, h }) => ({ kind, x, y, w, h }));
const renderRequest = (format, signal) => api(`/api/images/${image.id}/render`, {
  method: "POST", signal, headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ ...settings(), boxes: activeBoxes(), format }),
});

function scheduleRender() {
  if (!image) return;
  clearTimeout(renderTimer);
  renderTimer = setTimeout(render, 60);
}

async function render() {
  renderCtl?.abort();
  const ctl = renderCtl = new AbortController();
  const s = settings(), slow = setTimeout(() => status("Sansürleniyor…"), 500);
  try {
    const r = await renderRequest("jpeg", ctl.signal);
    const res = JSON.parse(r.headers.get("X-Result")), url = URL.createObjectURL(await r.blob());
    if (ctl !== renderCtl) { URL.revokeObjectURL(url); return; }
    $("after").src = url;
    URL.revokeObjectURL(resultUrl);
    resultUrl = url;
    showProtection(res.protection, s.method === "adaptive" ? s.base : s.method);
    const f = (v, u) => (v === null ? "–" : v.toLocaleString("tr") + u);
    $("mMs").textContent = f(res.ms, " ms");
    $("mSsim").textContent = f(res.ssim_in, "");
    $("mPsnr").textContent = f(res.psnr_in, " dB");
    $("mLeak").textContent = f(res.leak_px, "");
    $("save").disabled = searching;
    if ($("status").textContent === "Sansürleniyor…") status("");
  } catch (e) {
    if (e.name !== "AbortError") { $("save").disabled = true; status(e.message, true); }
  } finally {
    clearTimeout(slow);
  }
}

async function save() {
  $("save").disabled = true;
  try {
    const url = URL.createObjectURL(await (await renderRequest("png")).blob());
    const a = Object.assign(document.createElement("a"), { href: url, download: `sansurlu_${image.name.replace(/\.[^.]*$/, "")}.png` });
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  } catch (e) {
    status(e.message, true);
  } finally {
    $("save").disabled = searching;
  }
}

// ---------------------------------------------------------------- başlangıç
async function init() {
  cfg = await (await api("/api/config")).json();
  for (const [k, s] of Object.entries(cfg.methods)) $("method").add(new Option(s.label, k));
  for (const k of cfg.bases) $("base").add(new Option(cfg.methods[k].label, k));
  for (const n of cfg.samples) $("samples").add(new Option(n.replace(/\.jpg$/, "").replaceAll("_", " ").trim(), n));
  for (const [k, label] of Object.entries(KINDS)) {
    const row = document.createElement("label"), why = cfg.unavailable[k];
    row.className = "kind" + (why ? " na" : "");
    row.dataset.kind = k;
    row.innerHTML = '<input type="checkbox"><i></i><span></span><b></b>';
    row.querySelector("span").textContent = label;
    const input = row.querySelector("input");
    input.checked = !why;
    input.disabled = !!why;
    if (why) row.append(Object.assign(document.createElement("small"), { textContent: why }));
    input.addEventListener("change", () => { kindOn[k] = input.checked; changed(); });
    $("kinds").append(row);
  }
  setMethod("mosaic");
  $("base").value = "mean";
  syncControls(); drawKinds();
  showProtection({ level: "none", measured: true }, "mosaic");

  const update = () => { syncControls(); scheduleRender(); };
  $("method").addEventListener("change", () => { setMethod($("method").value); update(); });
  for (const id of ["base", "strength", "blocks", "auto", "expand", "shape", "feather", "impl", "angle", "seed"]) $(id).addEventListener("input", update);
  $("fix").addEventListener("click", () => {
    setMethod("mosaic");
    $("auto").checked = true;
    $("blocks").value = SAFE_BLOCKS;
    update();
  });
  $("pick").addEventListener("click", () => $("file").click());
  $("new").addEventListener("click", () => $("file").click());
  $("file").addEventListener("change", () => { openFile($("file").files[0]); $("file").value = ""; });
  $("samples").addEventListener("change", () => { openSample($("samples").value); $("samples").value = ""; });
  $("save").addEventListener("click", save);
  $("split").addEventListener("input", () => { split = +$("split").value; setView(); });
  $("views").addEventListener("change", setView);
  addEventListener("dragover", (e) => { e.preventDefault(); $("stage").classList.add("over"); });
  addEventListener("dragleave", (e) => { if (!e.relatedTarget) $("stage").classList.remove("over"); });
  addEventListener("drop", (e) => { e.preventDefault(); $("stage").classList.remove("over"); openFile(e.dataTransfer.files[0]); });
  addEventListener("paste", (e) => openFile([...e.clipboardData.files].find((f) => f.type.startsWith("image/"))));
  new ResizeObserver(layout).observe($("stage"));
}
init().catch((e) => status(e.message, true));
