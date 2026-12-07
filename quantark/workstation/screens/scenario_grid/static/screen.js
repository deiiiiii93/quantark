/* Scenario-grid screen (SGRID). Draws the snapshot the server sends and posts view changes back.
   It computes no exposure: every figure on it is a number from the snapshot, formatted. All text goes through
   textContent; panels are standalone documents in an iframe. */
(function () {
  "use strict";
  var MINUS = "\u2212", DASH = "\u2013";
  var LAYOUTS = [["split", "SPLIT"], ["blotter", "BLOTTER"], ["ladder", "LADDER"]];
  var STEPS = [0.25, 0.5, 1];
  var PANELS = [["heatmap", "HEATMAP"], ["gate", "GATE"], ["provenance", "PROVENANCE"]];
  var GREEKS = [["pv", "PV"], ["delta", "Delta"], ["gamma", "Gamma"], ["theta", "Theta"], ["vega", "Vega"]];
  var SORTS = { position_id: "Position", product_type: "Type", quantity: "Qty", pv: "PV", delta: "Delta",
                gamma: "Gamma", theta: "Theta", vega: "Vega" };

  var api = null, msg = null, data = null, ui = null;
  var panel = "main", dragging = false, previewed = null, layoutRestored = false, iframeSrc = null;

  /* ---- formatting --------------------------------------------------------------------------------------- */
  function finite(v) { return typeof v === "number" && isFinite(v); }
  function grouped(s) {
    var parts = s.split(".");
    parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ",");
    return parts.join(".");
  }
  function num(v, d) {
    if (!finite(v)) return DASH;
    var s = Math.abs(v).toFixed(d);
    return (v < 0 && Number(s) !== 0 ? MINUS : "") + grouped(s);
  }
  function signed(v, d) {
    if (!finite(v)) return DASH;
    var s = num(v, d);
    return v > 0 && Number(Math.abs(v).toFixed(d)) !== 0 ? "+" + s : s;
  }
  function pct(fraction) { return finite(fraction) ? signed(fraction * 100, 2) + "%" : DASH; }
  /* green/red follow the sign of the figure as SHOWN: a value that rounds to zero is not coloured */
  function tone(v, d) {
    if (!finite(v)) return "";
    var shown = Number(v.toFixed(d === undefined ? 2 : d));
    return shown > 0 ? "up" : shown < 0 ? "dn" : "";
  }
  function dec(field) { return (data && data.decimals && data.decimals[field] !== undefined) ? data.decimals[field] : 2; }
  function hhmmss(iso) { var m = /T(\d\d:\d\d:\d\d)/.exec(iso || ""); return m ? m[1] : (iso || ""); }
  function hhmm(iso) { var m = /T(\d\d:\d\d)/.exec(iso || ""); return m ? m[1] : (iso || ""); }

  /* ---- small DOM helpers -------------------------------------------------------------------------------- */
  function el(tag, cls, text) { return api.el(tag, cls, text); }
  function button(cls, text, onClick, title) {
    var b = el("button", cls, text);
    b.type = "button";
    if (title) b.title = title;
    if (onClick) b.addEventListener("click", onClick);
    return b;
  }
  function cell(tag, text, cls) { return el(tag, cls || null, text); }
  function heading(title, detail) {
    var h = el("div", "h", title);
    if (detail) h.appendChild(el("i", null, detail));
    return h;
  }
  function flag(text, title) { var f = el("span", "flag", text); if (title) f.title = title; return f; }
  function scroll(node) { var w = el("div", "sg-scroll"); w.appendChild(node); return w; }
  function table(headers) {
    var t = el("table"), head = el("thead"), tr = el("tr");
    headers.forEach(function (h) {
      if (typeof h === "string") tr.appendChild(cell("th", h));
      else tr.appendChild(h);
    });
    head.appendChild(tr);
    t.appendChild(head);
    var body = el("tbody");
    t.appendChild(body);
    return { table: t, body: body };
  }

  /* ---- view changes -------------------------------------------------------------------------------------- */
  function change(mutate) {
    if (!data) return;
    var v = JSON.parse(JSON.stringify(data.view));
    mutate(v);
    api.postView(v).catch(function () { /* the frame shows the error as an alert */ });
  }
  function underlying(name) {
    return data.underlyings.filter(function (u) { return u.name === name; })[0] || null;
  }
  function atText() {
    var h = data.horizon;
    if (h.at === null || h.at === undefined) return "now";
    return (h.set === "closes" ? "close " : "today ") + h.label + (h.fixing ? " " + h.side : "");
  }

  /* ---- the bar: layout, horizon, step, side; the numbered menu ------------------------------------------ */
  function seg(id, items, onPick) {
    var box = el("span", "seg");
    box.id = id;
    items.forEach(function (it) {
      var b = button("", it[1], function () { onPick(it[0]); });
      b.setAttribute("data-v", String(it[0]));
      box.appendChild(b);
    });
    return box;
  }
  function paintSeg(box, value, disabled) {
    Array.prototype.forEach.call(box.children, function (b) {
      var v = b.getAttribute("data-v"), off = disabled && disabled[v];
      b.className = off ? "off" : (String(value) === v ? "on" : "");
      b.disabled = !!off;
      b.title = off || "";
    });
  }

  function mountBar() {
    var bar = el("div", "hbar sg-hbar");
    bar.appendChild(el("span", "lab", "LAYOUT"));
    ui.layout = seg("sg-layout", LAYOUTS, function (v) {
      panel = "main";
      api.store.set("sg-layout", v);
      change(function (view) { view.layout = v; });
    });
    bar.appendChild(ui.layout);
    bar.appendChild(el("span", "lab", "HORIZON"));
    ui.set = seg("sg-set", [["1d", "1D"], ["closes", "CLOSES"]], function (v) {
      change(function (view) { view.set = v; view.stop = "now"; });
    });
    bar.appendChild(ui.set);
    var track = el("div", "sg-track");
    ui.slider = el("input");
    ui.slider.type = "range";
    ui.slider.min = "0";
    ui.slider.step = "1";
    ui.slider.setAttribute("aria-label", "horizon stop");
    /* While dragging, the bar previews the stop under the thumb; on release that exact stop is posted (the list can
       shift if the clock passes a stop mid-drag). A release at the starting point fires no "change", so every way
       a drag can end clears it, and the bar repaints from the latest snapshot. */
    ui.slider.addEventListener("input", function () {
      dragging = true;
      previewed = stops()[Number(ui.slider.value)] || null;
      paintAt(previewed);
    });
    ui.slider.addEventListener("change", function () {
      var stop = previewed || stops()[Number(ui.slider.value)];
      endDrag();
      if (stop) change(function (view) { view.stop = stop.id; });   /* always post: a second move may undo an unacked one */
    });
    ["pointerup", "pointercancel", "blur", "keyup"].forEach(function (type) {
      ui.slider.addEventListener(type, function () { if (dragging) setTimeout(endDrag, 0); });
    });
    document.addEventListener("pointerup", function () { if (dragging) setTimeout(endDrag, 0); });   /* released off it */
    ui.ticks = el("div", "sg-ticks");
    track.appendChild(ui.slider);
    track.appendChild(ui.ticks);
    bar.appendChild(track);
    ui.side = seg("sg-side", [["before", "BEFORE"], ["after", "AFTER"]], function (v) {
      change(function (view) { view.side = v; });
    });
    ui.side.title = "At a fixing instant: read the grid before or after the event";
    bar.appendChild(ui.side);
    ui.at = el("span", "sg-at");
    bar.appendChild(ui.at);
    bar.appendChild(el("span", "lab", "STEP"));
    ui.step = seg("sg-step", STEPS.map(function (s) { return [s, s + "%"]; }), function (v) {
      change(function (view) { view.step = Number(v); });
    });
    bar.appendChild(ui.step);
    ui.menu = el("div", "menu sg-menu");
    api.top().appendChild(bar);
    api.top().appendChild(ui.menu);
  }

  function endDrag() {
    if (!dragging) return;
    dragging = false;
    previewed = null;
    if (data) paintBar();
  }

  function stops() {
    var h = data.horizon, list = (h.set === "1d" ? h.one_day : h.closes).slice();
    if (h.now_available) list.unshift({ id: "now", label: "NOW", fixing: false });
    return list;
  }
  function paintAt(stop) {
    var h = data.horizon, text;
    if (!stop || stop.id === "now") {
      text = "NOW " + hhmmss(msg.now) + " \u00B7 follows the clock";
    } else {
      text = (h.set === "closes" ? "CLOSE " : "TODAY ") + stop.label + (stop.fixing ? " \u25C6" : "") +
             " \u00B7 pinned, price live";
    }
    api.clear(ui.at).appendChild(document.createTextNode(text));
    if (h.previous_session) ui.at.appendChild(flag("PREVIOUS SESSION", h.one_day_reason || ""));
    if (!h.now_available) ui.at.appendChild(flag("NOW OUTSIDE GRID", h.now_reason || ""));
  }
  function paintBar() {
    var h = data.horizon, v = data.view;
    paintSeg(ui.layout, v.layout);
    paintSeg(ui.set, h.set, h.one_day_available ? null : { "1d": h.one_day_reason || "1D not available" });
    paintSeg(ui.side, h.side);
    paintSeg(ui.step, v.step);
    ui.side.style.visibility = h.fixing ? "visible" : "hidden";
    var list = stops(), index = 0;
    list.forEach(function (s, i) { if (s.id === h.stop) index = i; });
    ui.slider.max = String(Math.max(list.length - 1, 0));
    ui.slider.disabled = list.length < 2;
    if (!dragging) ui.slider.value = String(index);
    api.clear(ui.ticks);
    var every = Math.max(1, Math.ceil(list.length / 8));
    list.forEach(function (s, i) {
      if (i % every !== 0 && i !== list.length - 1) return;
      ui.ticks.appendChild(el("span", s.fixing ? "ev" : "", s.label + (s.fixing ? " \u25C6" : "")));
    });
    if (!dragging) paintAt(list[index]);
    api.clear(ui.menu);
    data.underlyings.forEach(function (u, i) {
      var on = panel === "main" && u.name === v.selected;
      ui.menu.appendChild(button(on ? "on" : "", (i < 9 ? "0" : "") + (i + 1) + " " + u.name, function () {
        panel = "main";
        if (u.name === data.view.selected) draw(); else change(function (view) { view.selected = u.name; });
      }));
    });
    ui.menu.appendChild(el("span", "gap"));
    PANELS.forEach(function (p) {
      ui.menu.appendChild(button(panel === p[0] ? "on view" : "view", p[1], function () { panel = p[0]; draw(); }));
    });
  }

  function paintFields() {
    var f = api.clear(api.fields()), a = data.artifact || {};
    var built = el("span", "hide-narrow", "GRID BUILT");
    built.appendChild(el("b", null, hhmm(data.built.latest)));
    if (data.built.earliest !== data.built.latest) built.title = "earliest " + data.built.earliest;
    f.appendChild(built);
    var pos = el("span", "hide-narrow", "UNDERLYINGS");
    pos.appendChild(el("b", null, String(data.underlyings.length)));
    f.appendChild(pos);
    if (a.name) {
      var art = el("span", "hide-narrow", "ARTIFACT");
      art.appendChild(el("b", null, a.name + " v" + a.version));
      f.appendChild(art);
    }
  }

  /* ---- book ------------------------------------------------------------------------------------------------ */
  function priceCell(u) {
    var td = cell("td", u.price.price === null ? DASH : num(u.price.price, dec("spot")));
    var s = u.price.state;
    if (s === "stale") td.appendChild(flag("STALE " + hhmmss(u.price.at)));
    else if (s === "out_of_range") td.appendChild(flag("OUT OF RANGE", "spot axis " + num(u.spot_range[0], 2) +
                                                     "\u2013" + num(u.spot_range[1], 2)));
    else if (s === "no_price") td.appendChild(flag("NO PRICE"));
    return td;
  }
  function statusCell(u) {
    var td = cell("td", null, "txt sg-status"), st = u.status, any = false;
    function add(text, title) { td.appendChild(flag(text, title)); any = true; }
    if (st.gate_failed.length) add(st.gate_failed.length + " GATE", "failed the gate: " + st.gate_failed.join(", "));
    if (st.uncovered.length) add(st.uncovered.length + " UNCOV",
                                 st.uncovered.map(function (x) { return x.position_id; }).join(", "));
    if (st.legs_excluded.length) add(st.legs_excluded.length + " LEGS", "cash legs excluded: " +
                                     st.legs_excluded.join(", "));
    if (st.provisional.length) add(st.provisional.length + " PROV", "in the total on provisional terms (struck " +
                                   "after the build; fixed-strike delta until the strike close): " +
                                   st.provisional.join(", "));
    if (st.near_level) add("NEAR LEVEL", "the price is near an event level");
    if (u.non_default) add("NON-DEFAULT", "states or arrears differ from the defaults");
    if (u.time_state !== "ok") add("OUT OF TIME", "the horizon is outside this grid's time range");
    if (!any) td.appendChild(el("span", "dim", "OK"));
    return td;
  }
  function book(extra) {
    var blotter = data.view.layout === "blotter";
    var headers = ["Underlying", "Last", "vs build"].concat(GREEKS.map(function (g) { return g[1]; }));
    if (extra) headers = headers.concat(["Delta cash", "Gamma cash 1%"]);
    headers.push(cell("th", "Status", "txt"));
    var t = table(headers), view = data.view;
    data.underlyings.forEach(function (u) {
      var selected = u.name === view.selected, open = view.open.indexOf(u.name) >= 0;
      var tr = el("tr", "click" + (selected ? " sel" : "") + (u.price.state === "stale" ? " stale" : ""));
      tr.appendChild(cell("td", (blotter ? (open ? "\u25BE " : "\u25B8 ") : "") + u.name, selected ? "am" : ""));
      tr.appendChild(priceCell(u));
      tr.appendChild(cell("td", pct(u.change_pct), tone(u.change_pct, 4)));
      var e = u.exposure || {};
      GREEKS.forEach(function (g) {
        tr.appendChild(cell("td", g[0] === "pv" ? num(e.pv, dec("pv")) : signed(e[g[0]], dec(g[0]))));
      });
      if (extra) {
        tr.appendChild(cell("td", signed(e.delta_cash, dec("delta_cash"))));
        tr.appendChild(cell("td", signed(e.gamma_cash_1pct, dec("gamma_cash_1pct"))));
      }
      tr.appendChild(statusCell(u));
      tr.addEventListener("click", function () {
        change(function (v) {
          if (blotter) {
            var at = v.open.indexOf(u.name);
            if (v.selected === u.name && at >= 0) v.open.splice(at, 1);
            else if (at < 0) v.open.push(u.name);
          }
          v.selected = u.name;
        });
      });
      t.body.appendChild(tr);
      if (blotter && open && data.open[u.name]) {
        data.open[u.name].forEach(function (p) {
          var sub = el("tr", "sub");
          var id = cell("td", p.position_id);
          if (!p.gate_passed) id.appendChild(flag("GATE"));
          if (p.provisional) id.appendChild(flag("PROV"));
          sub.appendChild(id);
          sub.appendChild(cell("td", p.product_type, "dim"));
          sub.appendChild(cell("td", "qty " + signed(p.quantity, dec("quantity")), "dim"));
          var c = p.contribution || {};
          GREEKS.forEach(function (g) {
            sub.appendChild(cell("td", g[0] === "pv" ? num(c.pv, dec("pv")) : signed(c[g[0]], dec(g[0]))));
          });
          if (extra) { sub.appendChild(cell("td", "")); sub.appendChild(cell("td", "")); }
          var st = cell("td", null, "txt");
          st.appendChild(stateSwitch(u.name, p));
          sub.appendChild(st);
          t.body.appendChild(sub);
        });
      }
    });
    var wrap = el("div");
    wrap.appendChild(heading("Book", (data.view.states && Object.keys(data.view.states).length ? "toggled states" :
                                      "default states") + " \u00B7 latest price \u00B7 " + atText()));
    wrap.appendChild(scroll(t.table));
    return wrap;
  }

  /* ---- ladder and compact strip -------------------------------------------------------------------------- */
  function ladder() {
    var sel = data.selected, lad = sel.ladder, pinned = data.horizon.at !== null && data.horizon.at !== undefined;
    var wrap = el("div");
    wrap.appendChild(heading(sel.name + " \u00B7 Quick check", "fixed spot levels from the build spot \u00B7 " +
                             atText() + " \u00B7 step " + lad.step + "%"));
    if (lad.time_state !== "ok") {
      wrap.appendChild(el("p", "note", "The horizon is outside this grid's time range: nothing to read."));
      return wrap;
    }
    var headers = ["Spot", "vs build", "PV"];
    if (pinned) headers.push("PnL vs now" + (lad.fixing_on_the_way ? " \u25C6" : ""));
    headers = headers.concat(["Delta", "Gamma", "Theta", "Vega"]);
    var t = table(headers);
    lad.rows.forEach(function (r) {
      var tr = el("tr", r.last ? "now" : "");
      var spot = cell("td", num(r.spot, dec("spot")));
      if (r.near_event_level) spot.appendChild(flag("LEVEL", "near an event level"));
      tr.appendChild(spot);
      tr.appendChild(cell("td", (r.last ? "LAST " : "") + pct(r.move), r.last ? "" : "dim"));
      tr.appendChild(cell("td", num(r.pv, dec("pv"))));
      if (pinned) tr.appendChild(cell("td", signed(r.pnl_vs_now, dec("pnl_vs_now")), tone(r.pnl_vs_now, dec("pnl_vs_now"))));
      ["delta", "gamma", "theta", "vega"].forEach(function (f) { tr.appendChild(cell("td", signed(r[f], dec(f)))); });
      t.body.appendChild(tr);
    });
    wrap.appendChild(scroll(t.table));
    var u = underlying(sel.name);
    if (u && (u.price.state === "no_price" || u.price.state === "out_of_range")) {
      wrap.appendChild(el("p", "note", "No usable price: the fixed rows are shown, with no LAST row and no PnL."));
    }
    if (pinned && lad.fixing_on_the_way) {
      wrap.appendChild(el("p", "note", "\u25C6 a fixing lies between now and this horizon: cash fixed on the way " +
                                       "is not credited."));
    }
    return wrap;
  }
  function strip() {
    var sel = data.selected, cells = sel.compact;
    var headers = [cell("th", "Move from last", "txt")].concat(cells.map(function (c) {
      return cell("th", c.move === 0 ? "LAST" : pct(c.move));
    }));
    var t = table(headers);
    [["spot", "Spot"], ["delta", "Delta"], ["gamma", "Gamma"]].forEach(function (f) {
      var tr = el("tr");
      tr.appendChild(cell("td", f[1]));
      cells.forEach(function (c) {
        var text = f[0] === "spot" ? num(c.spot, dec("spot")) : signed(c[f[0]], dec(f[0]));
        tr.appendChild(cell("td", text, c.move === 0 ? "am" : ""));
      });
      t.body.appendChild(tr);
    });
    var wrap = el("div");
    wrap.appendChild(heading(sel.name + " \u00B7 Quick check, compact", atText()));
    wrap.appendChild(scroll(t.table));
    return wrap;
  }

  /* ---- positions ----------------------------------------------------------------------------------------- */
  function stateSwitch(name, p) {
    var box = el("span", "sg-cell");
    if (p.states.length > 1) {
      var sw = el("span", "sw");
      p.states.forEach(function (s) {
        sw.appendChild(button(s === p.state ? "on" : "", s.toUpperCase(), function (ev) {
          ev.stopPropagation();
          change(function (v) { v.states[name] = v.states[name] || {}; v.states[name][p.position_id] = s; });
        }, s === p.default_state ? "default state" : "toggled state"));
      });
      box.appendChild(sw);
    }
    if (p.arrears) {
      var a = p.arrears, ar = el("span", "sw");
      var set = function (n) {
        return function (ev) {
          ev.stopPropagation();
          change(function (v) { v.arrears[name] = v.arrears[name] || {}; v.arrears[name][p.position_id] = n; });
        };
      };
      if (a.adjustable) ar.appendChild(button("", MINUS, set(Math.max(a.count - 1, 0)), "one fewer coupon in arrears"));
      ar.appendChild(el("span", a.count !== a.count0 ? "on" : "", "ARR " + a.count));
      if (a.adjustable) ar.appendChild(button("", "+", set(a.count + 1), "one more coupon in arrears"));
      box.appendChild(ar);
    }
    if (!box.firstChild) box.appendChild(el("span", "dim", DASH));
    return box;
  }
  function sorted(positions) {
    var s = data.view.sort, key = s.key, sign = s.desc ? -1 : 1;
    return positions.slice().sort(function (a, b) {
      var x, y;
      if (key === "abs_delta") { x = a.contribution ? Math.abs(a.contribution.delta) : -1;
                                 y = b.contribution ? Math.abs(b.contribution.delta) : -1; }
      else if (key in a) { x = a[key]; y = b[key]; }
      else { x = a.contribution ? a.contribution[key] : null; y = b.contribution ? b.contribution[key] : null; }
      if (x === y) return a.position_id < b.position_id ? -1 : 1;
      if (x === null || x === undefined || (typeof x === "number" && isNaN(x))) return 1;
      if (y === null || y === undefined || (typeof y === "number" && isNaN(y))) return -1;
      return (x < y ? -1 : 1) * sign;
    });
  }
  function sortHeader(key, label) {
    var s = data.view.sort, th = cell("th", label + (s.key === key ? (s.desc ? " \u25BE" : " \u25B4") : ""));
    th.className = "click" + (key === "position_id" || key === "product_type" ? " txt" : "");
    th.addEventListener("click", function () {
      change(function (v) { v.sort = { key: key, desc: v.sort.key === key ? !v.sort.desc : true }; });
    });
    return th;
  }
  function positions() {
    var sel = data.selected, name = sel.name, u = underlying(name);
    var wrap = el("div");
    var by = data.view.sort.key === "abs_delta" ? "sorted by |delta|" : "sorted by " + SORTS[data.view.sort.key];
    var h = heading("Positions", sel.positions.length + " \u00B7 contribution at last \u00B7 " + by);
    if (u && u.non_default) {
      h.appendChild(button("sg-reset", "RESET STATES", function () {
        change(function (v) { delete v.states[name]; delete v.arrears[name]; });
      }));
    }
    wrap.appendChild(h);
    var headers = Object.keys(SORTS).map(function (k) { return sortHeader(k, SORTS[k]); });
    headers.push(cell("th", "State", "txt"));
    var t = table(headers);
    sorted(sel.positions).forEach(function (p) {
      var tr = el("tr");
      var id = cell("td", p.position_id);
      if (!p.gate_passed) id.appendChild(flag("GATE", "failed the gate: excluded from the total"));
      if (p.legs_excluded) id.appendChild(flag("LEGS", "cash legs excluded"));
      if (p.provisional) id.appendChild(flag("PROV", "provisional terms: fixed-strike delta until the strike close"));
      tr.appendChild(id);
      tr.appendChild(cell("td", p.product_type, "dim txt"));
      tr.appendChild(cell("td", signed(p.quantity, dec("quantity"))));
      var c = p.contribution || {};
      GREEKS.forEach(function (g) {
        tr.appendChild(cell("td", g[0] === "pv" ? num(c.pv, dec("pv")) : signed(c[g[0]], dec(g[0]))));
      });
      var st = cell("td", null, "txt");
      st.appendChild(stateSwitch(name, p));
      tr.appendChild(st);
      t.body.appendChild(tr);
    });
    wrap.appendChild(scroll(t.table));
    if (sel.uncovered.length) {
      var note = el("div", "note");
      note.appendChild(el("b", null, "Uncovered: "));
      note.appendChild(document.createTextNode(sel.uncovered.map(function (x) {
        return x.position_id + " \u00B7 " + x.product_type + " \u00B7 " + x.reason;
      }).join("; ")));
      wrap.appendChild(note);
    }
    return wrap;
  }

  /* ---- layouts ------------------------------------------------------------------------------------------- */
  function pane(node, cls) { var p = el("div", "sg-pane" + (cls ? " " + cls : "")); p.appendChild(node); return p; }
  function row() { var r = el("div", "sg-row"); Array.prototype.forEach.call(arguments, function (n) { r.appendChild(n); }); return r; }
  function stack() { var s = el("div"); Array.prototype.forEach.call(arguments, function (n) { s.appendChild(n); }); return s; }
  function tabs() {
    var box = el("div", "sg-tabs");
    data.underlyings.forEach(function (u) {
      var label = u.name + " " + (u.price.price === null ? DASH : num(u.price.price, dec("spot")));
      var b = button(u.name === data.view.selected ? "on" : "", label, function () {
        change(function (v) { v.selected = u.name; });
      });
      b.appendChild(el("span", tone(u.change_pct, 4), " " + pct(u.change_pct)));
      box.appendChild(b);
    });
    return box;
  }
  function panelView() {
    var name = data.view.selected;
    var src = "/panel/scenario-grid/" + encodeURIComponent(name) + "/" + panel + "?theme=" + api.theme();
    if (src === iframeSrc && ui.frame && ui.frame.isConnected) return null;      /* unchanged: keep the document */
    iframeSrc = src;
    var wrap = el("div");
    var label = PANELS.filter(function (p) { return p[0] === panel; })[0][1];
    wrap.appendChild(heading(name + " \u00B7 " + label, "the report's drawing of this underlying (static)"));
    ui.frame = el("iframe", "sg-panel");
    ui.frame.title = name + " " + label;
    ui.frame.src = src;
    wrap.appendChild(ui.frame);
    return wrap;
  }
  function draw() {
    if (!data) return;
    paintBar();
    var main = api.main(), content;
    if (panel !== "main") {
      content = panelView();
      if (content === null) return;
    } else {
      iframeSrc = null;
      var layout = data.view.layout;
      if (layout === "blotter") content = stack(pane(book(true)), pane(strip(), "sg-below"));
      else if (layout === "ladder") content = stack(tabs(), row(pane(ladder(), "sg-wide"), pane(positions())));
      else content = row(pane(book(false), "sg-book"), pane(stack(ladder(), positions())));
    }
    if (main.replaceChildren) main.replaceChildren(content);
    else { api.clear(main); main.appendChild(content); }
  }

  QA.register("scenario-grid", {
    mount: function (a) {
      api = a;
      ui = {};
      panel = "main";
      iframeSrc = null;
      mountBar();
      api.main().appendChild(el("p", "note", "Waiting for the scenario grid\u2026"));
      api.onTheme(function () { if (panel !== "main") draw(); });
    },
    render: function (m, a) {
      api = a;
      msg = m;
      if (!m.data) return;
      data = m.data;
      if (!layoutRestored) {
        layoutRestored = true;
        var stored = api.store.get("sg-layout");
        if (stored && stored !== data.view.layout && ["split", "blotter", "ladder"].indexOf(stored) >= 0) {
          change(function (v) { v.layout = stored; });
        }
      }
      paintFields();
      draw();
    }
  });
})();
