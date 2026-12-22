"use strict";
const $ = (id) => document.getElementById(id);
const KINDS = { face: "Yüz", plate: "Plaka", screen: "Ekran", manual: "Elle çizilen" };
const SAFE_BLOCKS = 8;
const VIDEO_FILE = /\.(mp4|m4v|mov|avi|mkv|webm)$/i;

let cfg, image = null, boxes = [], split = 50;
let searching = false;      // tespit bitmeden indirme açılmaz: yüzleri henüz kapatılmamış fotoğraf inmesin
const kindOn = { face: true, plate: true, screen: true, manual: true };
// Video: image, videonun önizleme karesidir. stage: "preview" | "working" | "done"
let video = null;
// Canlı kamera: {id, n, last}. image yalnızca kare boyutunu taşır
let live = null;
// Açık kalacak kişiler (sunucuda, yalnızca bellekte). seen: şu anki görüntüde tanınanların numaraları, null: bakılmadı
let people = { people: [], threshold: 0.4, same_person: false }, seen = null;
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
  showHint();
}

function showHint() {
  $("hint").textContent = live ? "Canlı görüntü kaydedilmez."
    : video ? "Bu yalnızca önizleme. Çubuğu kaydırıp başka karelere de bak, sonra videoyu sansürle."
    : "Kutuya tıkla: sansürü kaldır veya geri koy. Kaçırılan yer varsa üstünde sürükleyip yeni kutu çiz.";
  $("hint").hidden = !image || !!$("status").textContent || view() !== "edit" || (video && video.stage !== "preview");
}

// ---------------------------------------------------------------- dosya açma
async function open(request, { isVideo = false, keepVideo = false } = {}) {
  if (video?.stage === "working") {
    if (!confirm("Video işleniyor. İşlem iptal edilsin mi?")) return;
    cancelVideo();
  }
  closeLive();
  if (location.hash) location.hash = "";                  // sonuçlar ekranına bırakılan dosya da açılsın
  const seq = ++loadSeq;
  if (!keepVideo) status("Açılıyor…");
  try {
    let info = await (await request()).json();
    if (seq !== loadSeq) return;
    let opened = keepVideo ? video : null;
    if (isVideo) {
      opened = { ...info, stage: "preview" };
      info = info.frame;
    }
    const blob = await (await api(`/api/images/${info.id}`)).blob();
    if (seq !== loadSeq) return;
    clearTimeout(renderTimer);
    renderCtl?.abort();
    URL.revokeObjectURL(originalUrl);
    originalUrl = URL.createObjectURL(blob);
    image = info;
    video = opened;
    if (!keepVideo) { stopVideo(); $("seek").value = 0; }
    boxes = [];
    seen = null;
    searching = true;
    $("before").src = $("after").src = originalUrl;
    $("empty").hidden = true;
    $("frame").hidden = $("views").hidden = $("new").hidden = false;
    $("save").disabled = true;
    if (!keepVideo) document.querySelector("[name=view][value=edit]").checked = true;
    showStage();
    layout(); setView(); drawBoxes(); drawKinds();
    status("Yüz, plaka ve ekran aranıyor…");
    const found = await (await api(`/api/images/${info.id}/detect`, { method: "POST" })).json();
    if (seq !== loadSeq) return;
    boxes = [...found.boxes.map((b) => ({ ...b, on: true })), ...boxes];   // arama sürerken çizilenler kalsın
    await matchPeople();
    if (seq !== loadSeq) return;
    searching = false;
    const failed = Object.keys(found.errors).map((k) => KINDS[k].toLocaleLowerCase("tr"));
    if (failed.length) status(`Şunlar aranamadı: ${failed.join(", ")}. Gerekirse elle kutu çiz.`, true);
    else if (!found.boxes.length && video) status("Bu karede yüz, plaka veya ekran yok. Çubuğu kaydırıp başka bir kareye bak.");
    else if (!found.boxes.length) status("Yüz, plaka veya ekran bulunamadı. Kapatmak istediğin yerin üstünde sürükle.");
    else status("");
    changed();
  } catch (e) {
    if (seq === loadSeq && e.name !== "AbortError") { searching = false; status(e.message, true); }
  }
}
function openFile(f) {
  if (!f) return;
  const isVideo = f.type.startsWith("video/") || VIDEO_FILE.test(f.name);
  open(() => api(`/api/${isVideo ? "videos" : "images"}?name=${encodeURIComponent(f.name)}`, { method: "POST", body: f }), { isVideo });
}
function openSample(n) {
  if (!n) return;
  const isVideo = cfg.video_samples.includes(n);
  open(() => api(`/api/${isVideo ? "video-samples" : "samples"}/${encodeURIComponent(n)}`, { method: "POST" }), { isVideo });
}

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
  const v = view(), cmp = v === "compare", playing = video?.stage === "done" && video.playable;
  $("frame").className = v + (video || live ? " video" : "");
  $("boxes").hidden = v !== "edit" || playing;
  $("vAfter").hidden = !playing;
  $("vBefore").hidden = !playing || v === "edit";
  $("vBefore").style.clipPath = cmp ? `inset(0 ${100 - split}% 0 0)` : "none";
  $("divider").hidden = $("split").hidden = !cmp;
  $("before").hidden = v === "edit";
  $("before").style.clipPath = cmp ? `inset(0 ${100 - split}% 0 0)` : "none";
  $("divider").style.left = split + "%";
  $("split").value = split;
  showHint();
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
      el.dataset.tip = b.kind === "manual" ? "Çizilen kutuyu sil" : `${b.person != null ? `${b.person + 1}. kişi` : KINDS[b.kind]}: ${b.on ? "açık bırak" : "kapat"}`;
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
    if (live) {
      const n = live.counts?.[row.dataset.kind], open = row.dataset.kind === "face" ? seen?.length : 0;
      row.querySelector("b").textContent = open ? `${n ?? 0}/${(n ?? 0) + open}` : n ?? "";
      return;
    }
    const k = row.dataset.kind, all = boxes.filter((b) => b.kind === k), on = all.filter((b) => b.on).length;
    row.hidden = k === "manual" && !all.length;
    if (!(k in cfg.unavailable)) row.querySelector("b").textContent = !image ? "" : on === all.length ? all.length : `${on}/${all.length}`;
  });
}

function changed() { drawBoxes(); drawKinds(); drawPeople(); scheduleRender(); }

let drag = null, swallowClick = false;
const at = (e) => {
  const r = $("frame").getBoundingClientRect(), c = (v) => Math.max(0, Math.min(1, v));
  return [c((e.clientX - r.left) / r.width), c((e.clientY - r.top) / r.height)];
};
$("frame").addEventListener("pointerdown", (e) => {
  if (e.button || view() === "original" || ((video || live) && view() === "edit")) return;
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
    angle: +$("angle").value, seed: $("seed").value === "" ? null : Math.max(0, Math.min(1e6, Math.round(+$("seed").value) || 0)),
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
  $("everyOut").textContent = $("every").value;
}

function showProtection(p, method) {
  const name = (m) => cfg.methods[m].label;
  const text = {
    none: ["Kapatılan yüz yok", "Koruma tahmini yalnızca yüzler için yapılır."],
    ok: ["Yüz tanımaya karşı yeterli", "Deneyimizde yüz tanıma modeli bu düzeyde kapatılan yüzlerin en fazla onda birini tanıyabildi. Bu bir tahmindir."],
    weak: [p.weak === p.faces ? "Bu ayar yetersiz" : `${p.faces} yüzün ${p.weak} tanesi için yetersiz`,
           "Yüz bozuk görünse de yüz tanıma modeli kişiyi hâlâ bulabilir. Şiddeti artır."],
    reversible: ["Bu karıştırma geri alınabilir", "Sabit tohumu bilen biri yüzü aynen geri getirebilir. Gelişmiş ayarlarda tohumu boş bırak."],
    never: ["Bu yöntem yüzü korumuyor", `${name(method)}, deneyimizde denenen hiçbir şiddette güvenli çıkmadı.`],
  }[p.level];
  $("protection").dataset.level = p.level;
  $("verdict").textContent = text[0];
  $("why").textContent = text[1] + (p.measured || ["none", "never", "reversible"].includes(p.level) ? "" : " Elips ve kenar yumuşatma deneyde ölçülmedi.");
  const open = live ? seen?.length ?? 0 : boxes.filter((b) => b.kind === "face" && !(b.on && kindOn.face)).length;
  if (video && p.level !== "none") $("why").textContent += " Yalnızca bu kareye bakıldı.";
  if (open) $("why").textContent += ` ${open} yüz açık bırakıldı.`;
  $("fix").hidden = !["weak", "never", "reversible"].includes(p.level);
}

// ---------------------------------------------------------------- sansürleme
const activeBoxes = () => boxes.filter((b) => b.on && kindOn[b.kind]).map(({ kind, x, y, w, h }) => ({ kind, x, y, w, h }));
const renderRequest = (format, signal) => api(`/api/images/${image.id}/render`, {
  method: "POST", signal, headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ ...settings(), boxes: activeBoxes(), format }),
});

function scheduleRender() {
  if (!image && !live) return;
  clearTimeout(renderTimer);
  renderTimer = setTimeout(live ? sendLive : render, 60);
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

function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  Object.assign(document.createElement("a"), { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

async function save() {
  if (live) { saveBlob(live.last, `sansurlu_kamera_${new Date().toLocaleTimeString("tr").replaceAll(":", "-")}.jpg`); return; }
  if (video) { video.stage === "done" ? downloadVideo() : processVideo(); return; }
  $("save").disabled = true;
  try {
    saveBlob(await (await renderRequest("png")).blob(), `sansurlu_${image.name.replace(/\.[^.]*$/, "")}.png`);
  } catch (e) {
    status(e.message, true);
  } finally {
    $("save").disabled = searching;
  }
}

// ---------------------------------------------------------------- açık kalacak kişiler
// Tanınan yüzlerin sansürünü kaldırır. Elle değiştirilen kutulara, eşleşmesi değişmedikçe dokunmaz.
async function matchPeople() {
  const id = image?.id;
  if (!id) return;
  let found = [], error = "";
  if (people.people.length) {
    try {
      found = await (await api(`/api/images/${id}/match`, { method: "POST" })).json();
    } catch (e) {
      error = `Kişiler aranamadı, bütün yüzler kapalı. ${e.message}`;
    }
  }
  if (image?.id !== id) return;
  for (const b of boxes) {
    if (b.kind !== "face") continue;
    const person = found.find((f) => f.x === b.x && f.y === b.y && f.w === b.w && f.h === b.h)?.person ?? null;
    if ((person === null) !== (b.person == null)) b.on = person === null;
    b.person = person;
  }
  seen = people.people.length && !error ? boxes.filter((b) => b.person != null).map((b) => b.person) : null;
  $("peopleError").textContent = error;
  drawPeople();
}

function drawPeople() {
  const many = people.people.length > 1, face = kindOn.face;
  const closed = boxes.filter((b) => b.person != null && b.on).map((b) => b.person);
  const key = JSON.stringify([people.people.map((p) => p.id), people.same_person, seen, closed, face, !!live]);
  if ($("peopleList").dataset.key === key) return;       // canlıda saniyede birkaç kez çağrılır
  $("peopleList").dataset.key = key;
  $("peopleHelp").hidden = !!people.people.length;
  $("peopleList").replaceChildren(...people.people.map((p, i) => {
    const n = people.same_person ? 0 : i, found = face && seen?.includes(n), shut = closed.includes(n);
    const li = document.createElement("li"), text = document.createElement("div"), del = document.createElement("button");
    li.className = found && !shut ? "found" : "";
    text.append(`${n + 1}. kişi`, Object.assign(document.createElement("small"), {
      textContent: found ? (shut ? "Tanındı, sen kapattın" : "Tanındı, açık") : seen && face ? (live ? "Şu an tanınmıyor" : video ? "Bu karede tanınmadı" : "Bu fotoğrafta tanınmadı")
        : p.faces > 1 ? `Fotoğraftaki ${p.faces} yüzün en büyüğü` : p.name,
    }));
    text.title = p.name;
    del.className = "quiet";
    del.textContent = "Kaldır";
    del.setAttribute("aria-label", `${n + 1}. kişiyi kaldır (${p.name})`);
    del.addEventListener("click", () => changePeople(() => api(`/api/people/${p.id}`, { method: "DELETE" })));
    li.append(Object.assign(new Image(), { src: p.thumb, alt: "" }), text, del);
    return li;
  }));
  $("sameRow").hidden = !many;
  $("thresholdRow").hidden = !people.people.length;
}

function syncPeople() {
  $("same").checked = people.same_person;
  $("threshold").value = people.threshold;
  $("thresholdOut").textContent = people.threshold.toFixed(2).replace(".", ",");
}

async function changePeople(request) {
  $("peopleError").textContent = "";
  try {
    people = await (await request()).json();
  } catch (e) {
    $("peopleError").textContent = e.message;
    return;
  }
  seen = null;
  syncPeople(); drawPeople();
  if (live || !image) return;                             // canlıda sunucu yeni listeyi kendisi kullanır
  backToPreview();
  if (searching) return;                                  // tespit bitince eşleştirme zaten yapılacak
  await matchPeople();
  changed();
}

async function addPeople(files) {
  const errors = [];
  $("addPerson").disabled = true;
  $("addPerson").textContent = "Ekleniyor…";
  for (const f of files) {
    await changePeople(() => api(`/api/people?name=${encodeURIComponent(f.name)}`, { method: "POST", body: f }));
    if ($("peopleError").textContent) errors.push(`${f.name}: ${$("peopleError").textContent}`);
  }
  $("peopleError").textContent = errors.join(" ");
  $("addPerson").disabled = false;
  $("addPerson").textContent = "Kişi ekle";
}

const configurePeople = () => changePeople(() => api("/api/people", {
  method: "PUT", headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ threshold: +$("threshold").value, same_person: $("same").checked }),
}));

// ---------------------------------------------------------------- canlı kamera
const activeKinds = () => Object.keys(KINDS).filter((k) => k !== "manual" && kindOn[k] && !(k in cfg.unavailable));
const postLive = () => api("/api/live", {
  method: "POST", headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ ...settings(), kinds: activeKinds(), source: +$("source").value, mirror: $("mirror").checked }),
}).then((r) => r.json());

async function startLive() {
  loadSeq++;
  renderCtl?.abort();
  clearTimeout(renderTimer);
  stopVideo();
  const l = live = { id: null, n: 0, last: null };
  image = video = null;
  boxes = [];
  seen = null;
  $("boxes").replaceChildren();
  searching = false;
  $("save").disabled = true;
  $("before").removeAttribute("src");
  $("after").removeAttribute("src");
  document.querySelector("[name=view][value=edit]").checked = true;
  syncControls();
  showStage();
  status("Kamera açılıyor…");
  try {
    l.id = (await postLive()).id;
    if (live !== l) { api(`/api/live/${l.id}`, { method: "DELETE" }).catch(() => {}); return; }
    await liveLoop(l);
  } catch (e) {
    if (live === l && !l.switching) { closeLive(); status(e.message, true); }   // switching: kamera değişirken eski oturum kapanır
  }
}

async function liveLoop(l) {
  let shown = 0;
  while (live === l) {
    const raw = view() !== "edit";                       // sansürsüz görüntü yalnızca istenince gelir
    const r = await (l.next ?? liveFrame(l, raw));
    l.next = null;
    if (r.status === 204) continue;
    const info = JSON.parse(r.headers.get("X-Result")), body = await r.blob();
    if (live !== l) return;
    l.n = info.n;
    l.counts = info.counts;
    l.last = body.slice(0, info.split, "image/jpeg");
    l.next = liveFrame(l, raw);                          // bu kare çizilirken sıradaki yola çıksın
    l.next.catch(() => {});                              // hata, sıradaki turda beklenince ele alınır
    const original = body.size > info.split;
    await Promise.all([show($("after"), l.last), original && show($("before"), body.slice(info.split, body.size, "image/jpeg"))]);
    if (live !== l) return;
    if (!image || image.width !== info.width || image.height !== info.height) {
      image = { width: info.width, height: info.height, name: "kamera" };
      $("empty").hidden = true;
      $("frame").hidden = $("views").hidden = $("new").hidden = false;
      $("save").disabled = false;
      status("");
      layout(); setView();
    }
    if (performance.now() - shown > 400) {
      shown = performance.now();
      const s = settings();
      seen = people.people.length ? info.people : null;
      drawKinds(); drawPeople();
      showProtection(info.protection, s.method === "adaptive" ? s.base : s.method);
      if (view() === "edit") $("hint").textContent = `Canlı görüntü kaydedilmez. Saniyede ${Math.round(info.fps)} kare.`;
    }
  }
}

const liveFrame = (l, raw) => api(`/api/live/${l.id}/frame?after=${l.n}&raw=${raw}`);

function show(img, blob) {
  return new Promise((done) => {
    const url = URL.createObjectURL(blob);
    img.onload = img.onerror = () => { URL.revokeObjectURL(url); done(); };
    img.src = url;
  });
}

async function sendLive() {
  const l = live;
  if (!l?.id) return;
  l.switching = true;
  try {
    const { id } = await postLive();                     // kamera veya ayna değiştiyse sunucu yeniden açar
    if (live !== l) return;
    if (id !== l.id) {
      live = { ...l, id, n: 0, next: null, switching: false };
      await liveLoop(live);
    } else l.switching = false;
  } catch (e) {
    if (live && !(live !== l && live.switching)) { closeLive(); status(e.message, true); }
  }
}

function closeLive() {
  if (!live) return;
  if (live.id) api(`/api/live/${live.id}`, { method: "DELETE" }).catch(() => {});
  live = image = seen = null;
  $("after").onload = $("after").onerror = $("before").onload = $("before").onerror = null;
  $("frame").hidden = $("views").hidden = $("new").hidden = true;
  $("empty").hidden = false;
  $("save").disabled = true;
  status("");
  showStage(); drawKinds(); drawPeople();
  showProtection({ level: "none", measured: true }, "mosaic");
}

// ---------------------------------------------------------------- video
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

function showStage() {
  const s = video?.stage;
  $("stage").classList.toggle("video", !!video);
  $("transport").hidden = !video || s === "working" || (s === "done" && !video.playable);
  $("play").hidden = s !== "done";
  $("everyRow").hidden = !video;
  $("audioRow").hidden = !video || !cfg.audio;
  $("closeCam").hidden = !live;
  $("camRow").hidden = !live && !!image;               // açılamayan kameradan sonra başkası seçilebilsin
  $("progress").hidden = s !== "working";
  $("save").hidden = s === "working";
  $("save").textContent = live ? "Bu kareyi indir" : !video ? "Sansürlü fotoğrafı indir" : s === "done" ? "Sansürlü videoyu indir" : "Videoyu sansürle";
  $("settings").inert = s === "working";
  $("kinds").querySelector("[data-kind=manual]").hidden = true;
  if (video) showTime();
  layout(); setView();
}

function showTime() {
  $("time").textContent = `${clock($("seek").value * video.duration)} / ${clock(video.duration)}`;
}

function stopVideo() {
  for (const id of ["vAfter", "vBefore"]) { $(id).pause(); $(id).removeAttribute("src"); $(id).load(); }
}

function backToPreview() {                          // ayar değişti: eldeki sonuç artık bu ayara ait değil
  if (video?.stage !== "done") return;
  video.stage = "preview";
  stopVideo();
  status("");
  showStage();
}

async function processVideo() {
  const v = video, kinds = activeKinds();
  if (!kinds.length) { status("Önce kapatılacak bir tür seç.", true); return; }
  v.stage = "working";
  v.started = Date.now();
  $("progressText").textContent = "Başlıyor…";
  $("bar").value = 0;
  status("");
  showStage();
  try {
    await api(`/api/videos/${v.id}/process`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...settings(), kinds, detect_every: +$("every").value, keep_audio: $("audio").checked }),
    });
    for (;;) {
      await new Promise((r) => setTimeout(r, 400));
      const s = await (await api(`/api/videos/${v.id}`)).json();
      if (video !== v) return;
      if (s.state === "working") {
        const left = s.done > 20 ? (Date.now() - v.started) / s.done * (s.frames - s.done) / 1000 : 0;
        $("bar").value = Math.min(1, s.done / s.frames);
        $("progressText").textContent = `${s.done} / ${s.frames} kare` + (left > 2 ? `, yaklaşık ${clock(left)} kaldı` : "");
      } else if (s.state === "encoding") {
        $("bar").removeAttribute("value");
        $("progressText").textContent = "Video dosyası hazırlanıyor…";
      } else {
        finishVideo(v, s);
        return;
      }
    }
  } catch (e) {
    if (video !== v) return;
    v.stage = "preview";
    showStage();
    status(e.message, true);
  }
}

function finishVideo(v, s) {
  v.stage = s.state === "done" ? "done" : "preview";
  v.playable = s.playable;
  $("vAfter").muted = !s.audio;
  if (v.stage === "done" && s.playable) {
    for (const [id, which] of [["vAfter", "result"], ["vBefore", "source"]]) $(id).src = `/api/videos/${v.id}/${which}?t=${Date.now()}`;
    $("seek").value = 0;
  }
  showStage();
  if (s.state === "error") status(`Video sansürlenemedi: ${s.error}`, true);
  else if (s.state === "cancelled") status("İptal edildi.");
  else if (!s.playable) status("Video hazır ama burada oynatılamıyor (ffmpeg yok). İndirip aç.");
  else status(`Hazır: ${s.frames} kare, ${Math.round(s.seconds)} saniyede. ${s.audio ? "Ses eklendi." : $("audio").checked ? "Videoda ses yok." : "Ses eklenmedi."}`);
}

const cancelVideo = () => api(`/api/videos/${video.id}/cancel`, { method: "POST" }).catch(() => {});

function downloadVideo() {
  Object.assign(document.createElement("a"), { href: `/api/videos/${video.id}/result?download=true`, download: "" }).click();
}

function initVideo() {
  const a = $("vAfter"), b = $("vBefore");
  const label = () => { $("play").textContent = a.paused ? "Oynat" : "Duraklat"; };
  $("play").addEventListener("click", () => (a.paused ? a.play().catch(() => {}) : a.pause()));
  a.addEventListener("play", () => { b.currentTime = a.currentTime; b.play().catch(() => {}); label(); });
  a.addEventListener("pause", () => { b.pause(); b.currentTime = a.currentTime; label(); });
  a.addEventListener("ended", label);
  a.addEventListener("timeupdate", () => {
    if (video?.stage !== "done" || !a.duration) return;
    if (Math.abs(a.currentTime - b.currentTime) > 0.08) b.currentTime = a.currentTime;   // iki video kaymasın
    $("seek").value = a.currentTime / a.duration;
    showTime();
  });
  $("seek").addEventListener("input", () => {
    showTime();
    if (video.stage === "done" && a.duration) b.currentTime = a.currentTime = $("seek").value * a.duration;
  });
  $("seek").addEventListener("change", () => {
    if (video.stage !== "preview") return;
    const id = video.id, at = $("seek").value;
    open(() => api(`/api/videos/${id}/frame?at=${at}`, { method: "POST" }), { keepVideo: true });
  });
  $("cancel").addEventListener("click", () => { $("progressText").textContent = "İptal ediliyor…"; cancelVideo(); });
  addEventListener("beforeunload", (e) => { if (video?.stage === "working") e.preventDefault(); });
}

// ---------------------------------------------------------------- başlangıç
async function init() {
  [cfg, people] = await Promise.all(["/api/config", "/api/people"].map((p) => api(p).then((r) => r.json())));
  for (const [k, s] of Object.entries(cfg.methods)) $("method").add(new Option(s.label, k));
  for (const k of cfg.bases) $("base").add(new Option(cfg.methods[k].label, k));
  for (const n of cfg.video_samples) $("samples").add(new Option(`${n.replace(/\.mp4$/, "").replaceAll("_", " ")} (video)`, n));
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
    input.addEventListener("change", () => { kindOn[k] = input.checked; backToPreview(); changed(); });
    $("kinds").append(row);
  }
  setMethod("mosaic");
  $("base").value = "mean";
  syncControls(); drawKinds(); syncPeople(); drawPeople();
  showProtection({ level: "none", measured: true }, "mosaic");

  const update = () => { syncControls(); backToPreview(); scheduleRender(); };
  initVideo();
  $("method").addEventListener("change", () => { setMethod($("method").value); update(); });
  for (const id of ["base", "strength", "blocks", "auto", "expand", "shape", "feather", "impl", "angle", "seed", "every", "audio", "source", "mirror"]) $(id).addEventListener("input", update);
  $("fix").addEventListener("click", () => {
    setMethod("mosaic");
    $("auto").checked = true;
    $("blocks").value = SAFE_BLOCKS;
    update();
  });
  $("addPerson").addEventListener("click", () => $("personFile").click());
  $("personFile").addEventListener("change", () => { const f = [...$("personFile").files]; $("personFile").value = ""; addPeople(f); });
  $("same").addEventListener("change", configurePeople);
  $("threshold").addEventListener("input", () => { $("thresholdOut").textContent = (+$("threshold").value).toFixed(2).replace(".", ","); });
  $("threshold").addEventListener("change", configurePeople);
  $("pick").addEventListener("click", () => $("file").click());
  $("camera").addEventListener("click", startLive);
  $("closeCam").addEventListener("click", closeLive);
  $("new").addEventListener("click", () => $("file").click());
  $("file").addEventListener("change", () => { openFile($("file").files[0]); $("file").value = ""; });
  $("samples").addEventListener("change", () => { openSample($("samples").value); $("samples").value = ""; });
  $("save").addEventListener("click", save);
  $("split").addEventListener("input", () => { split = +$("split").value; setView(); });
  $("views").addEventListener("change", () => {
    if (!searching && !$("status").classList.contains("error")) status("");   // bilgi yazısı çubuğu örtmesin
    setView();
  });
  addEventListener("dragover", (e) => { e.preventDefault(); $("stage").classList.add("over"); });
  addEventListener("dragleave", (e) => { if (!e.relatedTarget) $("stage").classList.remove("over"); });
  addEventListener("drop", (e) => { e.preventDefault(); $("stage").classList.remove("over"); openFile(e.dataTransfer.files[0]); });
  addEventListener("paste", (e) => openFile([...e.clipboardData.files].find((f) => /^(image|video)\//.test(f.type))));
  new ResizeObserver(layout).observe($("stage"));
}
init().catch((e) => status(e.message, true));
