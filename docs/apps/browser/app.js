/* The pages of the browser. They read records.json, which scripts/build_browser.py writes from
   configs/browser/ and results/metrics/browser/: no text about a problem, a dataset, a model or
   a bench stands here, and no number. */
"use strict";

(async () => {
  const $ = (q, e = document) => e.querySelector(q);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const ext = ({ url, text }) => (/^https:\/\//.test(url) ? `<a href="${esc(url)}">${esc(text)}</a>` : esc(text));
  const by = (list) => Object.fromEntries(list.map((x) => [x.id, x]));
  const n = (count, one, many = `${one}s`) => `${count.toLocaleString("en-GB")} ${count === 1 ? one : many}`;
  const REPO = "https://github.com/jejjohnson/geobench/blob/main/";
  const EMPTY = (text) => `<span class="none">${esc(text)}</span>`;

  let records;
  try {
    const reply = await fetch("records.json");
    if (!reply.ok) throw new Error(reply.status);
    records = await reply.json();
  } catch (error) {
    $("#main").innerHTML = `<p class="failed">The records could not be read (${esc(error.message)}). In a local copy, build the site with <code>pixi run docs</code> and serve <code>_build/html</code>.</p>`;
    return;
  }
  const { categories, problems, datasets, models, benches, waiting } = records;
  const [C, P, D, M, B] = [categories, problems, datasets, models, benches].map(by);
  const QUESTIONS = { right: "Does the answer look right?", curves: "What did each method say?", where: "Where is the main score lost?", range: "Is the range honest?", blind: "What can’t the main score see?", steady: "Does the order hold everywhere?" };
  const ROLES = { main: "The main score", beside: "Read beside it", blind: "What the main score can’t see" };
  const state = { part: {} };

  /* ---------- scores ---------- */

  const scoreOf = (b, part, result) => b.metrics[`${result.id}.${part.id}.${b.score.name.toLowerCase()}`];
  const nameOf = (r) => `${M[r.model].name}, ${r.setup}`;
  /** The results of one part, best first; equal scores share a place. */
  function ranked(b, part) {
    const sign = b.score?.better === "high" ? -1 : 1;
    const rows = (b.results ?? []).map((r) => ({ r, v: scoreOf(b, part, r) })).filter(({ v }) => v !== undefined);
    rows.sort((x, y) => sign * (x.v - y.v));
    return rows.map((x) => ({ ...x, pos: 1 + rows.filter((y) => sign * (y.v - x.v) < 0).length, of: rows.length }));
  }
  /** The parts that lists show: those marked `main`, or else the first. */
  const mains = (b) => {
    const marked = (b.parts ?? []).filter((part) => part.main);
    return marked.length ? marked : (b.parts ?? []).slice(0, 1);
  };
  const leads = (b) => (b.results ? mains(b).map((part) => ({ part, ...ranked(b, part)[0] })) : []);
  const amount = (b, v) => Common.amount(v, esc(b.score.unit));
  function against(b, part, { r, v }) {
    const rival = b.results.find((x) => x.model === b.rival);
    if (r === rival) return '<span class="riv">the simple rival</span>';
    const base = scoreOf(b, part, rival);
    const percent = Math.round((100 * Math.abs(v - base)) / Math.abs(base));
    return percent ? `${percent} % ${v < base ? "lower" : "higher"} than the rival` : "within 1 % of the rival";
  }
  function ranking(b) {
    if (!b.results) return `<p>${EMPTY(b.figures ? "The report scores no method, so there is nothing to rank." : "Nobody has run this bench.")}</p>`;
    const part = b.parts.find((x) => x.id === state.part[b.id]) ?? b.parts[0];
    const rows = ranked(b, part);
    const most = Math.max(...rows.map((x) => x.v));
    const out = b.results.filter((r) => !rows.some((x) => x.r === r));
    const cells = b.metrics[`${part.id}.cells`];
    return `<div class="seg" role="group" aria-label="Part that is scored">${b.parts.map((x) => `<button type="button" data-part="${esc(x.id)}" aria-pressed="${x === part}">${esc(x.label)}</button>`).join("")}</div>
<p class="dim" role="status">${esc(part.label)}, ${n(cells, "value")}: ${esc(b.score.name)}${b.score.unit ? ` in ${esc(b.score.unit)}` : ""}. ${b.score.better === "high" ? "Higher" : "Lower"} is better.</p>
<ol class="rank">${rows.map((x) => `<li><span class="pos">${x.pos}</span><div><a class="big" href="#m-${x.r.model}">${esc(M[x.r.model].name)}</a><br><span class="small">${esc(x.r.setup)}</span></div><div class="trk"><i class="${x.pos === 1 ? "one" : ""}" style="width:${(72 * x.v) / most}%"></i><b>${Common.amount(x.v)}</b></div><div class="small">${against(b, part, x)}</div></li>`).join("")}</ol>
${out.length ? `<p class="dim small">Not run for this part: ${out.map((r) => esc(nameOf(r))).join("; ")}.</p>` : ""}`;
  }

  /* ---------- pieces of a page ---------- */

  const link = (kind, x) => `<a class="big" href="#${kind}-${x.id}">${esc(x.name)}</a>`;
  const trail = (...steps) => `<p class="trail">${steps.join(" / ")}</p>`;
  const table = (heads, rows) => `<table class="stack"><thead><tr>${heads.map((h) => `<th scope="col">${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr>${row.map((cell, i) => `<td${i ? ` data-h="${esc(heads[i])}"` : ""}>${cell}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  const benchTable = (list) => (list.length ? table(["Bench", "Problem", "Dataset", "What the method may see", "Leads now", "Main score"], list.map((b) => {
    const first = leads(b);
    // with more than one main part, each says which it is
    const of = (x) => (first.length > 1 ? `${esc(x.part.label)}: ` : "");
    return [link("b", b), `<a href="#p-${b.problem}">${esc(P[b.problem].name)}</a>`, `<a href="#d-${b.dataset}">${esc(D[b.dataset].name)}</a>`, esc(b.seen), first.map((x) => of(x) + esc(nameOf(x.r))).join("<br>") || EMPTY("no results"), first.map((x) => `${of(x)}${amount(b, x.v)} <span class="dim">${esc(b.score.name)}</span>`).join("<br>")];
  })) : `<p>${EMPTY("No bench yet")}</p>`);
  const facts = (rows) => `<dl class="facts">${rows.map(([name, value]) => `<div><dt>${esc(name)}</dt><dd>${value}</dd></div>`).join("")}</dl>`;
  const plotPlace = (b, name) => `<div class="plot" data-plot="${esc(name)}" data-bench="${esc(b.id)}"><div class="read"></div><div class="stage"></div><div class="controls"></div></div>`;
  function plots(b) {
    // a plot that answers two questions is drawn at the first
    const drawn = {};
    const place = (name, question) => {
      if (drawn[name]) return `<p>The plot above, under “${drawn[name]}”, shows this too.</p>`;
      drawn[name] = question;
      return plotPlace(b, name);
    };
    return Object.entries(QUESTIONS).filter(([key]) => b.plots[key]).map(([key, question]) => {
      const { plot, none } = b.plots[key];
      return `<section><h3>${question}</h3>${none ? `<p>${EMPTY("No plot")} ${esc(none)}</p>` : [plot].flat().map((name) => place(name, question)).join("")}</section>`;
    }).join("");
  }
  // the figures of a tutorial report: pages of their own, so each stands in a frame
  const figures = (b) => Object.entries(b.figures).map(([name, title]) => `<iframe class="figure" loading="lazy" title="${esc(title)}" src="data/${esc(b.id)}/${esc(name)}.html"></iframe>`).join("");
  function fit({ target }) {
    const page = target.contentDocument;
    if (!page?.getElementById("figure")) return target.replaceWith(Object.assign(document.createElement("p"), { className: "failed", textContent: `${target.title}: this figure is not here. In a local copy, pixi run data-pull brings it; on the site, the last build could not reach it.` }));
    page.documentElement.classList.toggle("dark", matchMedia("(prefers-color-scheme: dark)").matches);
    new ResizeObserver(() => (target.style.height = `${Math.ceil(page.documentElement.getBoundingClientRect().height + 40)}px`)).observe(page.body);
  }
  function source(b) {
    const [path, name] = b.scenario ? [`configs/scenarios/${b.scenario}.yaml`, b.scenario] : [`reports/${b.report}`, `report ${b.report}`];
    if (b.figures) return ext({ url: REPO + path, text: name });
    if (!b.scenario && !(b.report && b.results)) return EMPTY("proposed, not run");
    return `${ext({ url: REPO + path, text: name })}<br>${ext({ url: `${REPO}results/metrics/browser/${b.id}.json`, text: "all scores (JSON)" })}`;
  }
  const noPage = (p) => (p.page ? "" : ` ${EMPTY("no page yet")}`);
  const benchesOf = (key, x) => benches.filter((b) => b[key] === x.id);
  const wait = `The rest of GeoBench is still to come: ${n(waiting.scenarios, "scenario")} and ${n(waiting.reports, "tutorial report")} have no page here yet. <a href="../../results">What the bench measured</a> has the scenarios’ tables.`;

  /* ---------- pages ---------- */

  const PAGES = {
    problems: () => `<h1 tabindex="-1">Problems</h1><p class="lead">A problem is a question you can ask of data, stated without saying how to answer it. Some readings go in, an answer comes out, and a hidden part of the data says how good the answer was.</p>
<p>There are ${categories.length} kinds. The quickest way to find yours is to ask what is missing: something between your readings, something behind them, or something after them.</p>
${table(["Category", "The question", "You have", "You want"], categories.map((c) => [`<a class="big" href="#c-${c.id}">${esc(c.name)}</a>`, esc(c.question), esc(c.have), esc(c.want)]))}
${categories.map((c) => {
  const kinds = problems.filter((p) => p.category === c.id);
  return `<section class="intro" id="c-${c.id}"><h2 tabindex="-1">${esc(c.name)}</h2><p class="lead">${esc(c.question)}</p>
<div class="two"><p>${esc(c.intro)}</p><dl><dt>You have</dt><dd>${esc(c.have)}</dd><dt>You want</dt><dd>${esc(c.want)}</dd><dt>How we can check it</dt><dd>${esc(c.check)}</dd></dl></div>
${kinds.length ? `<h3>The kinds of ${esc(c.name.toLowerCase())}</h3><p>${esc(c.tell)}</p><ul class="kinds">${kinds.map((p) => `<li>${link("p", p)}${noPage(p)}<br>${esc(p.tell)}</li>`).join("")}</ul>` : `<p>${EMPTY("No problem of this kind yet")}</p>`}</section>`;
}).join("")}`,

    list: () => `<h1 tabindex="-1">Problem list</h1><p class="lead">Every problem, sorted by category. A problem leads to its benches: real data with a part hidden, and the scores of the methods that tried to guess it.</p><p>${wait}</p>
${categories.map((c) => {
  let group = null;
  const rows = problems.filter((p) => p.category === c.id).map((p) => {
    const head = p.group && p.group !== group ? `<p class="grp">${esc(p.group)}</p>` : "";
    group = p.group;
    const list = benchesOf("problem", p);
    return `${head}<article class="prob"><h3>${link("p", p)}${noPage(p)}</h3><p>${esc(p.ask)}</p>${list.length ? `<ul class="links">${list.map((b) => `<li><a href="#b-${b.id}">${esc(b.name)}</a>${b.results ? "" : ` ${EMPTY("no results")}`}</li>`).join("")}</ul>` : ""}</article>`;
  });
  return `<section class="cat"><div><h2><a href="#c-${c.id}">${esc(c.name)}</a></h2><p class="dim">${esc(c.question)}</p></div><div>${rows.join("") || `<p>${EMPTY("No problem yet")}</p>`}</div></section>`;
}).join("")}`,

    datasets: () => `<h1 tabindex="-1">Datasets</h1><p class="lead">Real data, described in numbers.</p>${table(["Dataset", "Carrier", "Size", "Years", "Source", "Benches"], datasets.map((d) => [`${link("d", d)}<br><span class="dim">${esc(d.what)}</span>`, `<code>${esc(d.carrier)}</code>`, esc(d.size), esc(d.years), esc(d.source), benchesOf("dataset", d).length]))}`,

    models: () => `<h1 tabindex="-1">Models</h1><p class="lead">The simple rivals are models too. Places are counted inside each bench and never averaged, since two benches have different units.</p>${table(["Model", "What it does", "Kind", "Gives", "Leads in"], models.map((m) => {
      const ran = benches.filter((b) => b.results?.some((r) => r.model === m.id));
      return [link("m", m), esc(m.what), esc(m.kind), esc(m.gives), `${ran.filter((b) => leads(b).some((x) => x.r.model === m.id)).length} of ${n(ran.length, "bench", "benches")}`];
    }))}`,

    benches: () => `<h1 tabindex="-1">Benches</h1><p class="lead">A bench is one problem on one dataset, with a fixed part hidden and one score for each part.</p><p>${wait}</p>${benchTable(benches)}`,

    results: () => {
      const kinds = [...new Set(models.map((m) => m.kind))];
      return `<h1 tabindex="-1">Results</h1><p class="lead">Each row is one part of a bench, and each column one kind of model, with its best setup. Read along a row only: two rows need not have the same unit.</p>
<div class="key"><span><i style="background:var(--deep)"></i>leads this part</span><span><i style="background:var(--sea);outline:1px solid var(--line)"></i>was run, another leads</span><span><i style="background:var(--sand)"></i>nobody has run it</span></div>
<div class="scroll" tabindex="0" role="region" aria-label="Results by bench and kind of model"><table class="results"><thead><tr><th scope="col">Bench</th>${kinds.map((k) => `<th scope="col">${esc(k)}</th>`).join("")}</tr></thead>${benches.map((b) => `<tbody><tr><th colspan="${kinds.length + 1}" scope="rowgroup">${link("b", b)}</th></tr>${(b.parts ?? [{ id: "none", label: "Not run" }]).map((part) => {
        const rows = ranked(b, part);
        return `<tr><th scope="row">${esc(part.label)}</th>${kinds.map((k) => {
          const x = rows.find(({ r }) => M[r.model].kind === k);
          return x ? `<td class="${x.pos === 1 ? "r1" : "r"}"><b>${amount(b, x.v)}</b>${esc(x.r.short)}</td>` : "<td>not run</td>";
        }).join("")}</tr>`;
      }).join("")}</tbody>`).join("")}</table></div>`;
    },
  };

  const ONE = {
    p: (p) => {
      const c = C[p.category];
      const head = `${trail('<a href="#problems">Problems</a>', `<a href="#c-${c.id}">${esc(c.name)}</a>`, ...(p.group ? [esc(p.group)] : []))}<h1 tabindex="-1">${esc(p.name)}</h1><p class="lead">${esc(p.ask)}</p>`;
      if (!p.page) return `${head}<p>${EMPTY("This problem has no page and no bench yet.")}</p><p>${wait}</p>`;
      const { give, ask, back, hides, left, call } = p.contract;
      const item = ({ what, carrier, here }) => `<p><b>${esc(what)}</b><br><code>${esc(carrier)}</code><br><span class="dim">Here: ${esc(here)}</span></p>`;
      const b = B[p.example];
      return `${head}<h2>What it looks like</h2>${plotPlace(b, [b.plots.right.plot].flat()[0])}
<h2>Why it is hard</h2><p>${esc(p.hard)}</p>
<h2>The contract</h2><div class="deal"><div><h3>You give</h3>${give.map(item).join("")}</div><div><h3>You ask for</h3>${item(ask)}</div><div class="back"><h3>You get back</h3>${item(back)}</div></div><p class="call"><code>${esc(call)}</code></p>
<p><b>What we hide:</b> ${esc(hides)}</p><p><b>Left to the method:</b> ${esc(left.join("; "))}.</p>
<h2>How an answer is scored</h2>${table(["Role", "Score", "Question", "On the bench below"], p.scores.map((s) => [ROLES[s.role], `<b>${esc(s.name)}</b><br><span class="dim">${esc(s.formula)}</span>`, esc(s.question), s.example ? esc(s.example) : EMPTY("not computed yet")]))}<p style="margin-top:14px"><b>When a method wins:</b> ${esc(p.win)}</p>
<h2>How the methods do today</h2><p>On <a href="#b-${b.id}">${esc(b.name)}</a>. ${esc(b.verdict)}</p><div data-ranking="${b.id}">${ranking(b)}</div>
<h2>All benches of this problem</h2>${benchTable(benchesOf("problem", p))}
<h2>What every bench of this problem plots</h2>${table(["Question", "Plot"], Object.entries(p.plots).map(([key, plots]) => [QUESTIONS[key], plots.map(esc).join("<br>") || "—"]))}
${p.links?.length ? `<p style="margin-top:20px">${p.links.map(ext).join("<br>")}</p>` : ""}`;
    },
    d: (d) => `${trail('<a href="#datasets">Datasets</a>')}<h1 tabindex="-1">${esc(d.name)}</h1><p class="lead">${esc(d.what)}.</p>
${facts([["Size", esc(d.size)], ["Carrier", `<code>${esc(d.carrier)}</code>`], ["Unit", esc(d.unit)], ["Place", esc(d.place)], ["Years", esc(d.years)], ["Source", esc(d.source)], ["Reference", ext(d.reference)], ["Download", ext(d.get)], ["Papers that used it", d.used.length ? d.used.map(ext).join("<br>") : EMPTY("none noted")]])}
${d.trap ? `<p class="trap"><b>Watch out.</b> ${esc(d.trap)}</p>` : ""}<h2>Benches on this dataset</h2>${benchTable(benchesOf("dataset", d))}`,
    m: (m) => {
      const rows = benches.filter((b) => b.results).flatMap((b) => mains(b).flatMap((part) => ranked(b, part).filter((x) => x.r.model === m.id).map((x) => [link("b", b), esc(part.label), esc(x.r.setup), `${x.pos} of ${x.of}`, amount(b, x.v), against(b, part, x)])));
      return `${trail('<a href="#models">Models</a>', esc(m.kind))}<h1 tabindex="-1">${esc(m.name)}</h1><p class="lead">${esc(m.what)}</p><p>It gives ${esc(m.gives)}.</p>
<h2>Where it was tried</h2>${rows.length ? table(["Bench", "Part", "Setup", "Place", "Main score", "Against the rival"], rows) : `<p>${EMPTY("No results yet")}</p>`}`;
    },
    b: (b) => {
      const [p, d] = [P[b.problem], D[b.dataset]];
      return `${trail('<a href="#problems">Problems</a>', `<a href="#c-${p.category}">${esc(C[p.category].name)}</a>`, `<a href="#p-${p.id}">${esc(p.name)}</a>`)}<h1 tabindex="-1">${esc(b.name)}</h1><p class="lead">${esc(b.verdict)}</p>
${facts([["Problem", link("p", p)], ["Dataset", link("d", d)], ["What is hidden", esc(b.hidden)], ["What the method may see", esc(b.seen)], ["Simple rival", link("m", M[b.rival])], ["Where the numbers come from", source(b)]])}
<h2>Ranking</h2><div data-ranking="${b.id}">${ranking(b)}</div>
${b.why ? `<h2>Why it comes out this way</h2><p>${esc(b.why)}</p>` : ""}${d.trap ? `<p class="trap"><b>Watch out.</b> ${esc(d.trap)}</p>` : ""}
${b.plots ? `<h2>How it looks</h2>${plots(b)}` : ""}${b.figures ? `<h2>The figures of the report</h2>${figures(b)}` : ""}
${b.next ? `<h2>What to run next</h2><p>${esc(b.next)}</p>` : ""}`;
    },
  };

  /* ---------- drawing the plots of a page, each when it comes near ---------- */

  async function start(place) {
    const b = B[place.dataset.bench];
    const at = { bench: b, read: $(".read", place), stage: $(".stage", place), controls: $(".controls", place) };
    try {
      await PLOTS[place.dataset.plot](at);
    } catch (error) {
      console.error(error);
      at.read.remove();
      at.controls.remove();
      at.stage.innerHTML = '<p class="failed">The data of this plot are not here. In a local copy, <code>pixi run data-pull</code> brings them; on the site, the last build could not reach them. The scores above are complete.</p>';
    }
  }
  const near = new IntersectionObserver((entries) => entries.forEach(({ isIntersecting, target }) => {
    if (!isIntersecting) return;
    near.unobserve(target);
    start(target);
  }), { rootMargin: "400px" });

  /* ---------- which page ---------- */

  const TABS = { problems: "Problems", list: "Problem list", datasets: "Datasets", models: "Models", benches: "Benches", results: "Results" };
  const HOME = { p: "list", d: "datasets", m: "models", b: "benches" };
  const LISTS = { p: P, d: D, m: M, b: B };
  function draw() {
    const hash = location.hash.slice(1);
    const [, kind, id] = /^([pdmb])-(.+)$/.exec(hash) ?? [];
    const one = kind && Object.hasOwn(LISTS[kind], id) ? LISTS[kind][id] : null;
    const tab = one ? HOME[kind] : Object.hasOwn(TABS, hash) ? hash : "problems";
    near.disconnect();
    $("#main").innerHTML = one ? ONE[kind](one) : PAGES[tab]();
    $("#nav").innerHTML = Object.entries(TABS).map(([key, text]) => `<a href="#${key}"${key === tab ? ' aria-current="page"' : ""}>${text}</a>`).join("");
    const nav = $("#nav");
    nav.scrollLeft = $("[aria-current]", nav).offsetLeft - nav.offsetLeft - 40;
    document.title = `${one ? one.name : TABS[tab]} · GeoBench browser`;
    document.querySelectorAll("[data-plot]").forEach((place) => near.observe(place));
    document.querySelectorAll("iframe.figure").forEach((frame) => frame.addEventListener("load", fit));
    const part = hash.startsWith("c-") && document.getElementById(hash);
    if (part) part.scrollIntoView();
    else scrollTo(0, 0);
    return part ? $("h2", part) : $("h1");
  }
  addEventListener("hashchange", () => draw().focus({ preventScroll: true }));
  document.addEventListener("click", ({ target }) => {
    const button = target.closest("[data-part]");
    if (!button) return;
    const place = button.closest("[data-ranking]");
    state.part[place.dataset.ranking] = button.dataset.part;
    place.innerHTML = ranking(B[place.dataset.ranking]);
    $('[aria-pressed="true"]', place).focus();
  });
  $("#foot").textContent = "Every score on these pages is read from the results in the GeoBench repository.";
  draw();
})();
