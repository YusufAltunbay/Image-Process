"use strict";
// Sonuçlar ekranı. Veri /api/results'tan bir kez alınır; adres #sonuclar olunca açılır.
(() => {
  const root = document.getElementById("results"), button = document.getElementById("toResults");
  const SAFE = 0.1, W = 300, H = 150, L = 38, R = 10, T = 8, B = 24;
  const num = (v, d = 0) => v.toLocaleString("tr", { minimumFractionDigits: d, maximumFractionDigits: d });
  const pct = (v) => "%" + ((v > 0 && v < 0.01) || (v > 0.99 && v < 1) ? num(v * 100, 1) : num(v * 100));
  const el = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; };
  const table = (head, rows) => `<div class="scroll"><table><thead><tr>${head.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(({ cells, used }) => `<tr${used ? ' class="used"' : ""}>${cells.map((c, i) => (i ? `<td>${c}</td>` : `<th scope="row">${c}</th>`)).join("")}</tr>`).join("")}</tbody></table></div>`;
  const bar = (v, text) => `<span class="bar"><i style="width:${v * 100}%"></i></span><span class="val">${text}</span>`;
  let loaded = null;

  function panel(m) {
    const pts = m.points, max = pts.at(-1).strength, safe = (p) => m.safe !== null && p.strength >= m.safe;
    const x = (s) => L + (W - L - R) * s / (max * 1.03), y = (v) => T + (H - T - B) * (1 - v);
    const node = el(`<article class="method">
      <h3>${m.label}</h3>
      <p class="verdict ${m.safe === null ? "no" : "yes"}">${m.safe === null ? "Denenen hiçbir ayarda güvenli değil" : `${num(m.safe)} px ${m.unit} ve üstünde güvenli`}</p>
      <div class="look"><img alt="" width="96" height="96"><p><b></b><span></span></p></div>
      <svg viewBox="0 0 ${W} ${H}" tabindex="0" role="slider" aria-label="${m.label}: ${m.unit} boyutu" aria-valuemin="${pts[0].strength}" aria-valuemax="${max}">
        <rect class="zone" x="${L}" y="${y(SAFE)}" width="${W - L - R}" height="${y(0) - y(SAFE)}"/>
        ${[0, 0.5, 1].map((v) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${pct(v)}</text>`).join("")}
        ${pts.map((p) => `<text x="${x(p.strength)}" y="${H - 7}" text-anchor="middle">${p.strength}</text>`).join("")}
        <line class="cursor" y1="${T}" y2="${y(0)}"/>
        <polyline class="informed" points="${pts.map((p) => `${x(p.strength)},${y(p.informed)}`).join(" ")}"/>
        <polyline points="${pts.map((p) => `${x(p.strength)},${y(p.rank1)}`).join(" ")}"/>
        ${pts.map((p) => `<circle class="${safe(p) ? "safe" : ""}" cx="${x(p.strength)}" cy="${y(p.rank1)}" r="4.5"/>`).join("")}
      </svg></article>`);
    const svg = node.querySelector("svg"), dots = svg.querySelectorAll("circle"), cursor = svg.querySelector(".cursor");
    let now = -1;
    const pick = (i) => {
      i = Math.max(0, Math.min(pts.length - 1, i));
      if (i === now) return;
      now = i;
      const p = pts[i];
      node.querySelector("img").src = p.face;
      node.querySelector("b").textContent = `${pct(p.rank1)} tanındı`;
      node.querySelector(".look span").textContent = `Yöntemi bilen saldırgan: ${pct(p.informed)}. ${p.strength} px ${m.unit}. ${safe(p) ? "Yüz tanımaya karşı yeterli." : "Saldırgan kişiyi hâlâ bulabiliyor."}`;
      dots.forEach((d, k) => d.setAttribute("r", k === i ? 7 : 4.5));
      cursor.setAttribute("x1", x(p.strength)); cursor.setAttribute("x2", x(p.strength));
      svg.setAttribute("aria-valuenow", p.strength);
      svg.setAttribute("aria-valuetext", `${p.strength} piksel, yüzlerin ${pct(p.rank1)} kadarı, yöntemi bilen saldırganda ${pct(p.informed)} kadarı tanındı`);
    };
    const follow = (e) => {
      const r = svg.getBoundingClientRect(), at = (e.clientX - r.left) / r.width * W;
      pick(pts.reduce((best, p, i) => (Math.abs(x(p.strength) - at) < Math.abs(x(pts[best].strength) - at) ? i : best), 0));
    };
    svg.addEventListener("pointermove", follow);
    svg.addEventListener("pointerdown", follow);
    svg.addEventListener("keydown", (e) => {
      const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, Home: -99, End: 99 }[e.key];
      if (step) { e.preventDefault(); pick(now + step); }
    });
    // Güvenli yöntem güvenli ayarında, güvensizler göze yeterince bulanık görünen 31 px'te açılır
    pick(pts.findIndex((p) => p.strength === (m.safe ?? 31)));
    return node;
  }

  function draw(d) {
    const { reid, faces, plates, people } = d, methods = Object.values(reid.methods);
    const g31 = reid.methods.gaussian.points.find((p) => p.strength === 31);
    const at = (m) => m.points.find((p) => p.strength === m.safe);
    const used = faces.sweep.find((s) => Math.abs(s.threshold - faces.used) < 0.001) ?? faces.sweep[0];
    const known = people.rows.find((r) => Math.abs(r.threshold - people.used) < 0.001) ?? people.rows[0];
    root.replaceChildren(el(`<div class="page">
      <section>
        <h2>Bulanık görünen yüz hâlâ tanınabiliyor</h2>
        <div class="intro"><figure><img src="${reid.original}" alt="Sansürsüz örnek yüz" width="96" height="96"><figcaption>Sansürsüz: ${pct(reid.baseline)} tanındı</figcaption></figure>
        <p>${num(reid.people)} kişinin ${num(reid.probes)} fotoğrafını sansürleyip bir yüz tanıma modeline kim olduğunu sorduk. 31 px Gauss bulanıklığında bile yüzlerin ${pct(g31.rank1)} kadarını doğru bildi.
        Sonra saldırganı güçlendirdik: yöntemi bilsin ve kendi fotoğraflarını da aynı şekilde sansürleyip karşılaştırsın. İki saldırıda da tanınma %10'un altına inip orada kalıyorsa ayarı güvenli saydık (yeşil bant, dolu noktalar). Grafiklerin üstünde gez: örnek yüz o ayara göre değişir.</p></div>
        <p class="legend"><span><i></i>Sansürsüz fotoğraflarla karşılaştıran</span><span><i class="informed"></i>Yöntemi bilen</span></p>
        <div class="methods"></div>
        <p class="note">Yüz kutusunun uzun kenarı yaklaşık ${reid.face_px} px. Daha büyük yüzde daha güçlü ayar gerekir; sansür ekranındaki koruma tahmini bunu hesaba katar. Örnek yüz yalnızca gösterim içindir, oranlar LFW veri setinden gelir.</p>
      </section>
      <section>
        <h2>Güvenli ayarda görüntüden ne kalıyor?</h2>
        <p>Her yöntemi güvenli olduğu en hafif ayarda karşılaştırdık. Benzerlik (SSIM), sansürlü bölgenin özgününe ne kadar benzediğidir; 1 aynısı demektir.</p>
        ${table(["Yöntem", "Güvenli ayar", "Benzerlik (SSIM)", "Süre"], methods.map((m) => ({
          cells: m.safe === null ? [m.label, "Yok", "–", "–"] : [m.label, `${num(m.safe)} px ${m.unit}`, bar(at(m).ssim, num(at(m).ssim, 2)), `${num(at(m).ms, 1)} ms`] })))}
      </section>
      <section>
        <h2>Yüzlerin ${pct(used.recall)} kadarı bulunuyor, büyük yüzlerin ${pct(used.sizes[2])} kadarı</h2>
        <p>WIDER Face veri setinde ${num(faces.images)} fotoğraf ve ${num(faces.faces)} yüzle ölçtük. Bu, kalabalık ve zor fotoğraflardan oluşan bir settir. Kaçan yüz açıkta kaldığı için eşiği düşük tuttuk: daha çok yüz bulunur, karşılığında yanlış kutu da artar.</p>
        ${table(["Eşik", "Bulunan yüz", "Küçük (32 px altı)", "Orta (32–96 px)", "Büyük (96 px üstü)", "Doğru kutu"], faces.sweep.map((s) => ({
          used: s === used, cells: [num(s.threshold, 2) + (s === used ? " (kullanılan)" : ""), bar(s.recall, pct(s.recall)), ...s.sizes.map(pct), pct(s.precision)] })))}
      </section>
      <section>
        <h2>Plakada eğitilmiş model klasik yöntemi geçiyor</h2>
        <p>Etiketli plaka sayımız az; bu tablo kesin bir başarı oranı değil, yöntemler arası bir karşılaştırmadır.</p>
        ${table(["Yöntem", "Etiketli plakalar", "Ayrı fotoğraflarda kutu", "İlgisiz fotoğrafta kutu", "Süre"], plates.map((p) => ({
          cells: [p.label, `${p.found}/${p.total}`, `${p.test}/${p.test_total}`, `${p.false}/${p.false_total}`, `${num(p.ms)} ms`] })))}
        <p class="note">Ayrı fotoğraflar etiketsizdir: en az bir kutu çıkan fotoğraf sayılır. İlgisiz fotoğraflar WIDER Face'ten rastgele seçildi; birkaçında gerçek plaka olabilir.</p>
      </section>
      <section>
        <h2>Açık kalacak kişi ${pct(known.same)} tanınıyor</h2>
        <p>${num(people.people)} kişinin ikişer farklı fotoğrafını karşılaştırdık. Eşik yükseldikçe yabancının açık kalma ihtimali azalır, ama kişinin kendisi de daha sık kapatılır.</p>
        ${table(["Eşik", "Kişi tanındı", "Yabancı karıştı"], people.rows.map((r) => ({
          used: r === known, cells: [num(r.threshold, r.threshold === 0.363 ? 3 : 2) + (r === known ? " (kullanılan)" : ""), bar(r.same, "%" + num(r.same * 100, 1)), r.other > 0 ? `yaklaşık ${num(Number((1 / r.other).toPrecision(2)))} çiftte 1` : "hiç"] })))}
      </section>
      <details><summary>Yeniden tanıma deneyinin bütün sayıları</summary>
        ${table(["Yöntem", "Ayar (px)", "Tanınan", "Yöntemi bilen saldırgan", "Benzerlik (SSIM)", "Süre"], methods.flatMap((m) => m.points.map((p) => ({
          cells: [m.label, p.strength, "%" + num(p.rank1 * 100, 1), "%" + num(p.informed * 100, 1), num(p.ssim, 2), `${num(p.ms, 1)} ms`] }))))}
      </details>
    </div>`));
    root.querySelector(".methods").append(...methods.map((m) => panel(m)));
  }

  async function route() {
    const on = location.hash === "#sonuclar";
    if (on) closeLive();                                   // görünmeyen kamera açık kalmasın
    document.body.classList.toggle("showing-results", on);
    root.hidden = !on;
    document.querySelector("main").hidden = on;
    button.textContent = on ? "Sansür ekranı" : "Sonuçlar";
    if (!on || loaded) return;
    loaded = true;
    root.textContent = "Sonuçlar yükleniyor…";
    try {
      draw(await (await api("/api/results")).json());
    } catch (e) {
      loaded = null;
      root.textContent = `Sonuçlar açılamadı. ${e.message}`;
    }
  }
  button.addEventListener("click", () => { location.hash = location.hash === "#sonuclar" ? "" : "sonuclar"; });
  addEventListener("hashchange", route);
  route();
})();
