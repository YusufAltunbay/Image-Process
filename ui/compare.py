"""Önce/sonra karşılaştırma kaydırıcısı: tamamen tarayıcıda (JS) çalışır, sürüklerken anında güncellenir
(Streamlit'in st.slider'ı yalnızca bırakınca yeniden çalıştırır). st.html(..., unsafe_allow_javascript=True) ile gösterilir."""
import base64
import html
import itertools
import uuid

import cv2

_COUNTER = itertools.count()


def _jpeg_b64(img, max_width, quality=92) -> str:
    h, w = img.shape[:2]
    if w > max_width:
        img = cv2.resize(img, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG kodlanamadı")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def compare_html(before, after, max_width=1600, pos=50, left_label="Sansürsüz", right_label="Sansürlü") -> str:
    """before/after: aynı boyutta BGR görüntüler. Sol taraf `before`, sağ taraf `after`; pos başlangıç yüzdesi.
    Konum sayfa yeniden çizilse de (window.__cmpPos) korunur."""
    if before.shape[:2] != after.shape[:2]:
        raise ValueError("önce/sonra görüntüleri aynı boyutta olmalı")
    left_label, right_label = html.escape(left_label), html.escape(right_label)
    uid = f"cmp{next(_COUNTER)}_{uuid.uuid4().hex[:8]}"
    b, a = _jpeg_b64(before, max_width), _jpeg_b64(after, max_width)
    pos = max(0, min(100, int(pos)))
    return f"""
<div id="{uid}" class="cmp" style="--pos:{pos}%">
  <div class="cmp-stage">
    <img class="cmp-after" src="data:image/jpeg;base64,{a}" alt="{right_label}" draggable="false">
    <img class="cmp-before" src="data:image/jpeg;base64,{b}" alt="{left_label}" draggable="false">
    <div class="cmp-line"></div>
    <span class="cmp-tag cmp-l">{left_label}</span><span class="cmp-tag cmp-r">{right_label}</span>
  </div>
  <input class="cmp-range" type="range" min="0" max="100" step="0.1" value="{pos}" aria-label="Bölme konumu">
</div>
<style>
#{uid} {{ width:100%; }}
#{uid} .cmp-stage {{ position:relative; width:100%; line-height:0; overflow:hidden; border-radius:6px; touch-action:none; cursor:ew-resize; user-select:none; }}
#{uid} img {{ display:block; width:100%; height:auto; }}
#{uid} .cmp-before {{ position:absolute; inset:0; clip-path:inset(0 calc(100% - var(--pos)) 0 0); }}
#{uid} .cmp-line {{ position:absolute; top:0; bottom:0; left:var(--pos); width:2px; margin-left:-1px; background:#fff; box-shadow:0 0 4px rgba(0,0,0,.6); }}
#{uid} .cmp-tag {{ position:absolute; top:8px; padding:2px 8px; font:600 12px/18px sans-serif; color:#fff; background:rgba(0,0,0,.55); border-radius:4px; }}
#{uid} .cmp-l {{ left:8px; }} #{uid} .cmp-r {{ right:8px; }}
#{uid} .cmp-range {{ width:100%; margin-top:6px; }}
</style>
<script>
(function() {{
  var root = document.getElementById("{uid}");
  if (!root) return;
  var stage = root.querySelector(".cmp-stage"), range = root.querySelector(".cmp-range");
  window.__cmpPos = window.__cmpPos === undefined ? {pos} : window.__cmpPos;
  function set(p) {{
    p = Math.max(0, Math.min(100, p));
    window.__cmpPos = p; root.style.setProperty("--pos", p + "%"); range.value = p;
  }}
  set(window.__cmpPos);
  range.addEventListener("input", function() {{ set(parseFloat(range.value)); }});
  function fromX(e) {{ var r = stage.getBoundingClientRect(); set((e.clientX - r.left) / r.width * 100); }}
  stage.addEventListener("pointerdown", function(e) {{ stage.setPointerCapture(e.pointerId); fromX(e); }});
  stage.addEventListener("pointermove", function(e) {{ if (stage.hasPointerCapture(e.pointerId)) fromX(e); }});
}})();
</script>
"""
