/* HEDGE screen. Draws the snapshot the server sends; BOOK posts a screen action. It computes no hedge figure: every
   number on it is from the snapshot, formatted. All text goes through textContent.
   Layout A: the blotter (one row per underlying, built once and updated in place so a lots box being edited keeps its
   focus), then the selected row's ladder beside its hedge log and P&L. */
(function () {
  "use strict";
  var MINUS = "\u2212", DASH = "\u2013";
  var REASONS = { "in band": "IN BAND", "no fresh futures price": "NO FUTURES PRICE",
                  "no fresh index price": "NO INDEX PRICE" };

  var api = null, msg = null, data = null, ui = null;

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
  function tone(v, d) {                      /* green/red only on a signed change, by the sign as SHOWN */
    if (!finite(v)) return "";
    var shown = Number(v.toFixed(d));
    return shown > 0 ? "up" : shown < 0 ? "dn" : "";
  }
  function hhmm(iso) { var m = /T(\d\d:\d\d)/.exec(iso || ""); return m ? m[1] : (iso || ""); }
  function trade(lots, contract) {
    if (!finite(lots) || lots === 0) return DASH;
    return (lots > 0 ? "BUY " : "SELL ") + Math.abs(lots) + (contract ? " " + contract : "");
  }
  function reason(text) {
    if (!text) return "";
    if (REASONS[text]) return REASONS[text];
    return text.indexOf("outside the grid") === 0 ? "OUTSIDE GRID" : text.toUpperCase();
  }
  function bookingId() {
    var c = window.crypto || null;
    if (c && c.randomUUID) return c.randomUUID();
    return "b-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 10);
  }

  /* ---- DOM helpers -------------------------------------------------------------------------------------- */
  function el(tag, cls, text) { return api.el(tag, cls, text); }
  function set(node, text, cls) {
    node.textContent = text;
    if (cls !== undefined) node.className = cls;
    return node;
  }
  function heading(title, detail) {
    var h = el("div", "h", title);
    if (detail) h.appendChild(el("i", null, detail));
    return h;
  }
  function table(headers) {
    var t = el("table"), head = el("thead"), tr = el("tr");
    headers.forEach(function (h) { tr.appendChild(el("th", null, h)); });
    head.appendChild(tr);
    t.appendChild(head);
    var body = el("tbody");
    t.appendChild(body);
    return { table: t, body: body };
  }
  function scroll(node) { var w = el("div", "hg-scroll"); w.appendChild(node); return w; }

  /* ---- the blotter: built once per set of underlyings, updated in place ---------------------------------- */
  var COLS = ["UNDERLYING", "SPOT", "FUTURE", "BASIS", "\u0394 BASIS", "BOOK \u0394 LOTS", "HELD", "NET",
              "\u0393 LOTS/1%", "TARGET", "TICKET", ""];

  var KEYS = ["name", "spot", "future", "basis", "dbasis", "book", "held", "net", "gamma", "target", "ticket"];
  /* hidden on a phone: what is left (underlying, held, net, ticket, BOOK) is the action and fits 390 px */
  var NARROW = { spot: 1, future: 1, basis: 1, dbasis: 1, book: 1, gamma: 1, target: 1 };

  function buildBlotter(rows) {
    var t = table(COLS);
    [].forEach.call(t.table.querySelectorAll("th"), function (th, i) {
      if (NARROW[KEYS[i]]) th.className = "hide-narrow";
    });
    ui.rows = {};
    rows.forEach(function (r) {
      var tr = el("tr", "click"), cells = {};
      KEYS.forEach(function (k) {
        cells[k] = el("td", k === "name" ? "txt" : NARROW[k] ? "hide-narrow" : null);
        tr.appendChild(cells[k]);
      });
      var act = el("td", "hg-act");
      var lots = el("input", "hg-lots");
      lots.type = "number";
      lots.step = "1";
      lots.setAttribute("aria-label", r.name + " lots to book");
      lots.addEventListener("click", function (e) { e.stopPropagation(); });
      lots.addEventListener("input", function () { ui.rows[r.name].edited = true; });
      var go = el("button", "hg-book", "BOOK");
      go.type = "button";
      go.addEventListener("click", function (e) { e.stopPropagation(); book(r.name); });
      act.appendChild(lots);
      act.appendChild(go);
      tr.appendChild(act);
      tr.addEventListener("click", function () {
        if (data && data.selected !== r.name) api.postView({ underlying: r.name }).catch(function () {});
      });
      t.body.appendChild(tr);
      ui.rows[r.name] = { tr: tr, cells: cells, lots: lots, go: go, edited: false, ticket: null, heldShown: null,
                          pending: null };
    });
    ui.blotterKey = rows.map(function (r) { return r.name; }).join("|");
    return t.table;
  }

  function paintBlotter() {
    data.rows.forEach(function (r) {
      var row = ui.rows[r.name], c = row.cells;
      row.tr.className = "click" + (r.name === data.selected ? " sel" : "");
      set(c.name, r.name + " ");
      c.name.appendChild(el("span", "dim", r.contract));
      set(c.spot, num(r.spot, 2));
      set(c.future, num(r.future, 1));
      set(c.basis, signed(r.basis, 1));
      set(c.dbasis, signed(r.basis_change, 1));       /* since the grid's build point; its P&L is under the log */
      c.dbasis.title = finite(r.basis_ref)
        ? "basis at the build point " + signed(r.basis_ref, 1) + "; moved " + signed(r.basis_change_bp, 0) +
          " bp of the index; basis part of the futures P&L " + signed(r.basis_pnl, 0)
        : "no reference: needs an opening price for the contract and a grid from the ledger's session";
      set(c.book, signed(r.book_lots, 1));
      set(c.held, signed(r.held, 0));
      set(c.net, signed(r.net_lots, 1));
      set(c.gamma, signed(r.gamma_lots_1pct, 1));
      set(c.target, finite(r.target) ? signed(r.target, 0) : DASH);
      if (finite(r.ticket)) {
        set(c.ticket, trade(r.ticket), "am");
        c.ticket.appendChild(el("span", "hide-narrow", " " + r.contract));   /* the name cell shows it on a phone */
      }
      else set(c.ticket, reason(r.ticket_reason), "dim");
      c.ticket.title = r.ticket_reason || "";
      if (row.ticket !== r.ticket) {          /* a new ticket replaces an override typed for the old one */
        row.ticket = r.ticket;
        row.edited = false;
      }
      if (row.heldShown !== r.held) {
        /* the holding moved (a fill from this or another tab): whatever is in the box was sized against the old
           holding, so it is replaced even while focused, and BOOK sends the holding the box now refers to */
        row.heldShown = r.held;
        row.edited = false;
        row.lots.value = finite(r.ticket) ? String(r.ticket) : "";
      }
      else if (!row.edited && document.activeElement !== row.lots) {
        row.lots.value = finite(r.ticket) ? String(r.ticket) : "";
      }
      var bookable = finite(r.future) && row.pending === null;
      row.go.disabled = !bookable;
      row.lots.disabled = !finite(r.future);
      row.go.title = bookable ? "Record a fill of these lots at " + num(r.future, 1) + " (" + r.contract +
        "); nothing is sent to the market" : (row.pending ? "booking\u2026" : "no fresh futures price");
    });
  }

  function book(name) {
    var row = ui.rows[name], r = data.rows.filter(function (x) { return x.name === name; })[0];
    if (!row || !r || row.pending !== null) return;
    var lots = Number(row.lots.value);
    if (!isFinite(lots) || lots === 0 || Math.round(lots) !== lots) {
      row.lots.setCustomValidity("a non-zero whole number of lots");
      row.lots.reportValidity();
      return;
    }
    row.lots.setCustomValidity("");
    row.pending = bookingId();
    row.go.disabled = true;
    api.postAction("book", { id: row.pending, underlying: name, lots: lots, expected_held: row.heldShown })
      .then(function () { row.edited = false; })
      .catch(function () { /* the frame shows the refusal as an alert */ })
      .then(function () { row.pending = null; if (data) paintBlotter(); });
  }

  /* ---- detail: ladder, barriers, log, P&L ---------------------------------------------------------------- */
  function markerText(m) {
    var kind = m.kind === "event" ? "EVENT" : "CONT";
    return kind + " " + num(m.level, 2) + (m.at ? " @" + hhmm(m.at) : "");
  }

  function ladder(row) {
    var box = el("div", "hg-pane");
    box.appendChild(heading(row.name + " \u00B7 lots needed if spot moves",
                            "grid nodes; futures at F\u00B7S\u2032/S (frozen basis ratio)"));
    if (!data.ladder.length) {
      box.appendChild(el("p", "note", "No ladder: " + (row.ticket_reason || "no price")));
      return box;
    }
    var t = table(["SPOT", "MOVE", "BOOK \u0394 LOTS", "TARGET", "TRADE vs HELD", "BARRIER"]);
    t.table.querySelector("th:last-child").className = "txt";   /* the barrier text reads left to right */
    t.table.className = "hg-ladder";
    data.ladder.forEach(function (s) {
      var tr = el("tr", s.label === "LAST" ? "now" : null);
      if (s.outside) {
        tr.appendChild(el("td", "txt dim", s.label));
        tr.appendChild(el("td", "dim", "outside grid"));
        ["", "", "", ""].forEach(function () { tr.appendChild(el("td", "dim", DASH)); });
      } else {
        tr.appendChild(el("td", "txt", num(s.node, 2) + (s.label === "LAST" ? " LAST" : "")));
        tr.appendChild(el("td", null, s.label === "LAST" ? "0" : pct(s.move)));
        tr.appendChild(el("td", null, signed(s.book_lots, 1)));
        tr.appendChild(el("td", null, finite(s.target) ? signed(s.target, 0) : DASH));
        tr.appendChild(el("td", finite(s.trade) && s.trade !== 0 ? "am" : null, trade(s.trade)));
        tr.appendChild(el("td", "txt am", s.markers.map(markerText).join(" \u00B7 ")));
      }
      t.body.appendChild(tr);
    });
    box.appendChild(scroll(t.table));
    if (data.markers.length) {
      var line = el("p", "note", "Barriers in the grid: ");
      line.appendChild(document.createTextNode(data.markers.map(function (m) {
        return markerText(m) + " (" + pct(m.distance) + ")";
      }).join(" \u00B7 ")));
      box.appendChild(line);
    }
    return box;
  }

  function log(row) {
    var box = el("div", "hg-pane");
    box.appendChild(heading("Hedge log", row.contract + " \u00B7 fills booked on this screen"));
    if (!data.log.length) box.appendChild(el("p", "note", "No fills booked yet."));
    else {
      var t = table(["TIME", "QTY", "PRICE", "HELD AFTER", "NET BEFORE", "NET AFTER"]);
      data.log.slice().reverse().forEach(function (f) {
        var tr = el("tr");
        tr.appendChild(el("td", "txt", hhmm(f.at)));
        tr.appendChild(el("td", null, signed(f.lots, 0)));
        tr.appendChild(el("td", null, num(f.price, 1)));
        tr.appendChild(el("td", null, signed(f.held_after, 0)));
        tr.appendChild(el("td", null, signed(f.net_before, 1)));
        tr.appendChild(el("td", null, finite(f.net_before) ? signed(f.net_before + f.lots, 1) : DASH));
        t.body.appendChild(tr);
      });
      box.appendChild(scroll(t.table));
    }
    var p = data.pnl, line = el("p", "hg-pnl");
    [["OPTIONS", p.options], ["FUTURES", p.futures], ["NET", p.net]].forEach(function (pair, i) {
      if (i) line.appendChild(document.createTextNode("  \u00B7  "));
      line.appendChild(el("span", "lab2", pair[0] + " "));
      line.appendChild(el("span", tone(pair[1], 0), signed(pair[1], 0)));
    });
    box.appendChild(heading("P&L since the grid's build point", "both legs from the previous close"));
    box.appendChild(line);
    if (p.reason) box.appendChild(el("p", "note", "Options P&L withheld: " + p.reason));
    var sel = data.rows.filter(function (x) { return x.name === data.selected; })[0];
    if (sel && finite(sel.basis_pnl)) {
      /* the part of FUTURES a delta hedge cannot remove: the future moved apart from the index */
      var b = el("p", "note", "of FUTURES, ");
      b.appendChild(el("span", tone(sel.basis_pnl, 0), signed(sel.basis_pnl, 0)));
      b.appendChild(document.createTextNode(" is basis: it moved " + signed(sel.basis_change, 1) +
        " pts since the build point (each lot from the basis it was entered at; tickets fix delta, not basis)"));
      box.appendChild(b);
    }
    if (p.cash_events_between) box.appendChild(el("p", "note", "A fixing passed since the build: cash it fixed is not in the options P&L."));
    var s = data.strategy, params = s.parameters || {};
    box.appendChild(el("p", "note", s.name + " \u00B7 band \u00B1" + num(params.delta_threshold, 1) + " lots \u00B7 hedge ratio " +
      num(params.hedge_ratio, 2) + " \u00B7 target \u0394 " + num(params.target_delta, 0)));
    return box;
  }

  function paintFields() {
    var f = api.clear(api.fields()), sel = data.strategy.parameters || {};
    var band = el("span", "hide-narrow", "BAND");
    band.appendChild(el("b", null, "\u00B1" + num(sel.delta_threshold, 1) + " LOTS"));
    f.appendChild(band);
    var pnl = el("span", null, "P&L");
    pnl.appendChild(el("b", tone(data.pnl.net, 0), signed(data.pnl.net, 0)));
    f.appendChild(pnl);
    var led = el("span", "hide-narrow", "LEDGER");
    led.appendChild(el("b", data.ledger.error ? "am" : null, data.ledger.name + (data.ledger.error ? " NOT SAVED" : "")));
    f.appendChild(led);
  }

  function draw() {
    var key = data.rows.map(function (r) { return r.name; }).join("|");
    if (!ui.blotter || ui.blotterKey !== key) {
      ui.blotter = el("div");
      ui.blotter.appendChild(heading("Futures hedge", "BOOK records a fill you made; no order is sent"));
      ui.blotter.appendChild(scroll(buildBlotter(data.rows)));
      ui.detail = el("div", "hg-row");
      var main = api.clear(api.main());
      main.appendChild(ui.blotter);
      main.appendChild(ui.detail);
    }
    paintBlotter();
    var row = data.rows.filter(function (r) { return r.name === data.selected; })[0] || data.rows[0];
    var parts = [ladder(row), log(row)];
    if (ui.detail.replaceChildren) ui.detail.replaceChildren.apply(ui.detail, parts);
    else { api.clear(ui.detail); parts.forEach(function (p) { ui.detail.appendChild(p); }); }
  }

  QA.register("hedge", {
    mount: function (a) {
      api = a;
      ui = {};
      api.main().appendChild(el("p", "note", "Waiting for the hedge blotter\u2026"));
    },
    render: function (m, a) {
      api = a;
      msg = m;
      if (!m.data) return;
      data = m.data;
      paintFields();
      draw();
    }
  });
})();
