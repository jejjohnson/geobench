"use strict";

/* ---------- start each plot when the reader comes near ---------- */

{
  const near = new IntersectionObserver((seen) => {
    for (const { target, isIntersecting } of seen) {
      if (!isIntersecting) continue;
      near.unobserve(target);
      const at = Object.fromEntries(["stage", "read", "controls", "table", "more", "when"].map((part) => [part, target.querySelector(`.${part}`)]));
      PLOTS[target.dataset.plot](at).then(() => at.stage.classList.add("ready")).catch((error) => {
        at.stage.append(Geo.element("p", { class: "failed", text: "This plot could not be drawn. Reload the page to try again." }));
        console.error(target.dataset.plot, error);
      });
    }
  }, { rootMargin: "700px 0px" });

  /* ---------- one view at a time, chosen by the address ---------- */

  /* The address ends in #name: the name of a view, or of a plot or a group inside one. A hidden
     view draws nothing, and its scripts and data are read only when it is first shown. */
  const views = [...document.querySelectorAll(".view")];
  const links = Object.fromEntries([...document.querySelectorAll("nav a")].map((a) => [a.hash.slice(1), a]));
  const nav = document.querySelector("nav");
  const code = {};
  const script = (name) => (code[name] ??= new Promise((done, failed) => {
    document.head.append(Geo.element("script", { src: `plots/${name}.js`, onload: done, onerror: () => failed(new Error(`plots/${name}.js`)) }));
  }));
  const open = (view) => {
    if (!view.dataset.scripts) return;
    const names = view.dataset.scripts.split(" ");
    delete view.dataset.scripts;
    Promise.all(names.map(script)).then(() => view.querySelectorAll("[data-plot]").forEach((home) => near.observe(home)), console.error);
  };

  let target = null; // where a link points, while the plots above it still grow
  const settle = () => {
    if (!target) return;
    if (target.matches(".view")) scrollTo(0, 0);
    else target.scrollIntoView({ block: "start" });
  };
  const follow = (moved) => {
    const found = document.getElementById(location.hash.slice(1));
    const view = found?.closest(".view") ?? views[0];
    for (const one of views) one.hidden = one !== view;
    for (const [name, link] of Object.entries(links)) name === view.id ? link.setAttribute("aria-current", "page") : link.removeAttribute("aria-current");
    // the bar of sections scrolls sideways on a phone; keep the open one in sight
    const link = links[view.id];
    nav.scrollLeft = link.offsetLeft - (nav.clientWidth - link.offsetWidth) / 2;
    open(view);
    if (!found && !moved) return;
    target = found ?? view;
    settle();
    if (moved) {
      // the keyboard goes on from here, not from the link
      target.tabIndex = -1;
      target.focus({ preventScroll: true });
    }
    const mine = target;
    setTimeout(() => { if (target === mine) target = null; }, 3000);
  };
  new ResizeObserver(settle).observe(document.querySelector("main"));
  // the reader takes over with the first movement
  for (const kind of ["wheel", "touchstart", "keydown", "pointerdown"]) addEventListener(kind, () => (target = null), { passive: true });
  // a second click on the same link changes no address, but should still go there
  document.addEventListener("click", (e) => {
    const link = e.target.closest?.("a[href^='#']");
    if (link && link.hash === location.hash) follow(true);
  });
  addEventListener("hashchange", () => follow(true));
  follow(false);
}
