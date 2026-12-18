/* Research trail: data snapshot -> factors -> experiments -> forward -> conclusion.
   Also answers "where is this factor or snapshot used?" for the Factor Lab and the Data Center. */
"use strict";

window.ResearchTrail = (function () {
  let request = null;

  function load(force = false) {
    if (force || !request) {
      request = api("/research/trail").catch((err) => { request = null; throw err; });
    }
    return request;
  }

  const links = (items) => items.map((l) => `<a class="btn-link" href="${esc(l.href)}">${esc(l.label)}</a>`).join(" ");
  const PILL = { ok: ["up-bg", "Ready"], warn: ["warn-bg", "Check notes"], missing: ["down-bg", "Missing"] };

  async function render(el) {
    if (!el) return;
    try {
      const t = await load(true);
      el.innerHTML = t.steps.map((s) => {
        const [c, label] = PILL[s.status] || PILL.missing;
        return `<div class="trail-step"><div class="trail-head"><b>${esc(s.title)}</b><span class="pill ${c}">${label}</span></div>
          <div class="trail-main">${esc(s.headline)}</div>
          ${s.lines.map((x) => `<p class="small muted">${esc(x)}</p>`).join("")}
          <div class="trail-links">${links(s.links)}</div></div>`;
      }).join("");
    } catch (err) {
      el.innerHTML = `<p class="small down">The research trail could not be loaded: ${esc(err.message)}</p>`;
    }
  }

  // Where a factor is used; empty when the trail is not available
  async function factorNote(fid) {
    try {
      const u = (await load()).factor_use[fid];
      if (!u) return `<p class="small muted">Not used by the three frozen forward strategies.</p>`;
      const mc = u.market_cap;
      const used = u.strategies.length
        ? `Used by: ${esc(u.strategies.join(", "))}. ${links([{ label: "Models", href: "#/research/modelcompare" }, { label: "Attribution", href: "#/research/attribution" }])}`
        : "Not used by the three frozen forward strategies.";
      return `<p class="small">${used}</p>${mc ? `<p class="small muted">Reads market cap. With corrected share counts: median daily rank correlation ${num(mc.median_daily_rank_corr, 3)}, Rank IC ${num(mc.rank_ic_v1, 4)} → ${num(mc.rank_ic_v2, 4)}, coverage ${pctUnsigned(mc.coverage_v1)} → ${pctUnsigned(mc.coverage_v2)} (2022–2026). Frozen strategies keep the earlier values.</p>` : ""}`;
    } catch {
      return "";
    }
  }

  async function snapshotUse() {
    try { return (await load()).snapshot_use; } catch { return {}; }
  }

  return { load, render, factorNote, snapshotUse, links };
})();
