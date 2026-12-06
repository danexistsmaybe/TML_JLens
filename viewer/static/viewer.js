// Shared drawing code for index.html (precomputed) and live.html (free text).
// A readout (see viewer/readout.py) holds, for one prompt: tokens, rows (layers, deepest first),
// final (model top 5 per position) and lenses[id].top[layer][position] / .rank[layer][position].
(function () {
  "use strict";

  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };

  function shownToken(t) {
    // Keep spaces; show newlines and tabs, then break the line after a newline.
    return t.replace(/\t/g, "⇥").replace(/\n/g, "↵\n");
  }

  // onPill(tokenText): if given, pills are clickable (the live page appends the token to the prompt).
  function pillsCell(pills, onPill) {
    const td = el("td");
    const box = el("div", "pills");
    for (const [text, prob, hit, raw] of pills) {
      const shown = /^[\s\u00ad\u034f\u115f\u1160\u180e\u200b-\u200f\u2028-\u202f\u205f-\u2064\u3000\u3164\ufeff\ufe00-\ufe0f]*$/.test(text) ? "␣" : text;
      const p = el("span", "pill" + (hit ? " hit" : ""), shown);
      p.title = `${text}  p = ${prob < 0.001 ? prob.toExponential(1) : prob.toFixed(3)}`;
      if (onPill) {
        p.classList.add("clickable");
        p.title += "  (click to append to the prompt)";
        p.addEventListener("click", () => onPill(raw !== undefined ? raw : " " + text));
      }
      box.appendChild(p);
    }
    td.appendChild(box);
    return [td, box];
  }

  // Draw bubble + caption + panels into `root`.
  // opts: {data, pos, panels: [lensId], lensMeta: [{id,label,secondary}], showRank, modelLabel,
  //        onPos(i), onLens(panelIndex, lensId), onPill(tokenText) (optional)}
  function renderFigure(root, opts) {
    const { data, pos, panels, lensMeta, showRank } = opts;
    root.innerHTML = "";
    const fig = el("div", "figure");

    const bubble = el("div", "bubble");
    bubble.appendChild(document.createTextNode("“"));
    data.tokens.forEach((t, i) => {
      const s = el("span", "tok" + (i === pos ? " sel" : ""), shownToken(t));
      s.addEventListener("click", () => opts.onPos(i));
      bubble.appendChild(s);
    });
    bubble.appendChild(document.createTextNode("”"));
    fig.appendChild(bubble);

    const cap = el("div", "caption");
    const parts = [];
    if (data.concept) parts.push(`hidden concept <b>${escapeHtml(data.concept)}</b>`);
    parts.push(`reading position <code>${escapeHtml(shownToken(data.tokens[pos]).replace(/\n/g, ""))}</code>`);
    parts.push(escapeHtml(opts.modelLabel));
    cap.innerHTML = parts.join(" &nbsp;·&nbsp; ");
    fig.appendChild(cap);

    const grid = el("div", "panels");
    grid.style.gridTemplateColumns = `repeat(${panels.length}, minmax(260px, 420px))`;
    panels.forEach((lensId, k) => grid.appendChild(panel(data, pos, lensId, k, lensMeta, showRank, opts.onLens, opts.onPill)));
    fig.appendChild(grid);
    root.appendChild(fig);
  }

  function panel(data, pos, lensId, k, lensMeta, showRank, onLens, onPill) {
    const wrap = el("div", "panel");
    const table = el("table");
    const head = el("tr");
    head.appendChild(el("th", "", "Layer"));
    const th = el("th");
    const sel = el("select");
    let divided = false;
    for (const m of lensMeta) {
      if (m.secondary && !divided) {
        const sep = el("option", "", "──────────");
        sep.disabled = true;
        sel.appendChild(sep);
        divided = true;
      }
      const o = el("option", "", m.label);
      o.value = m.id;
      if (m.id === lensId) o.selected = true;
      sel.appendChild(o);
    }
    sel.addEventListener("change", () => onLens(k, sel.value));
    th.appendChild(sel);
    head.appendChild(th);
    table.appendChild(head);

    const fin = el("tr", "final");
    fin.appendChild(el("td", "layer", "Final"));
    fin.appendChild(pillsCell(data.final[pos], onPill)[0]);
    table.appendChild(fin);

    const lens = data.lenses[lensId];
    for (const layer of data.rows) {
      const tr = el("tr");
      tr.appendChild(el("td", "layer", String(layer)));
      const [td, box] = pillsCell(lens.top[layer][pos], onPill);
      const ranks = lens.rank[layer];
      if (showRank && ranks) {
        const r = ranks[pos];
        const tag = el("span", "rank" + (r <= 5 ? " hit" : ""), `#${r.toLocaleString()}`);
        tag.title = `rank of “${data.concept}” in this lens's readout`;
        box.appendChild(tag);
      }
      tr.appendChild(td);
      table.appendChild(tr);
    }
    wrap.appendChild(table);
    return wrap;
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  }

  function defaultPanels(domain, n) {
    const base = ["logit", "uniform", `ours_${domain || "wiki"}`];
    const extra = ["uniform_" + (domain || "wiki"), "ours_wiki", "ours_stories", "ours_python"];
    const out = base.slice(0, n);
    for (const x of extra) if (out.length < n && !out.includes(x)) out.push(x);
    return out;
  }

  window.Viewer = { renderFigure, defaultPanels, el, escapeHtml };
})();
