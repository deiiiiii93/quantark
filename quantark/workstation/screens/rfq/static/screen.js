/* RFQ screen. The form is built from the product catalog (POST /action catalog); SOLVE posts one RFQ, UPLOAD sends a
   filled template, and the blotter shows every RFQ the server holds. The page computes no quote: every number is
   from the snapshot, formatted. All text goes through textContent. */
(function () {
  "use strict";
  var MINUS = "\u2212", DASH = "\u2013", MAX_UPLOAD = 8 * 1024 * 1024;
  var GROUPS = [["quote", "QUOTE"], ["market", "MARKET"], ["solve", "SOLVE"], ["dates", "DATES"],
                ["contract", "CONTRACT"], ["schedule", "SCHEDULE"], ["engine", "ENGINE"]];
  var STATE_LABEL = { queued: "QUEUED", solving: "SOLVING", solved: "SOLVED", failed: "FAILED" };

  var api = null, data = null, catalog = null, ui = null;
  var drafts = {};                 /* product_type -> {column: text}: what the trader typed, kept per product */
  var current = null;              /* product_type on the form */
  var lastUnderlying = null;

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
  function sci(v) {
    if (!finite(v)) return DASH;
    if (v === 0) return "0";
    return v.toExponential(1).replace(/-/g, MINUS).replace("e+", "e");
  }
  function hms(iso) { var m = /T(\d\d:\d\d:\d\d)/.exec(iso || ""); return m ? m[1] : (iso || ""); }
  function solved(r) {
    var q = r.quote;
    if (!q || !finite(q.solved_value)) return DASH;
    if (r.unit === "fraction") return num(q.solved_value * 100, 4) + "%";
    if (r.unit && r.unit.indexOf("%") === 0) return num(q.solved_value, 4) + "%";
    return num(q.solved_value, 4);
  }
  function price(v) { return num(v, finite(v) && Math.abs(v) >= 100 ? 2 : 4); }
  function unitLabel(r) {
    if (!r.unit) return "";
    if (r.unit === "fraction") return "";                /* the value already reads as a percent */
    if (r.unit.indexOf("%") === 0) return r.unit.replace("% of ", "% ").toUpperCase();
    return "ABS";
  }

  /* ---- DOM helpers -------------------------------------------------------------------------------------- */
  function el(tag, cls, text) { return api.el(tag, cls, text); }
  function heading(title, detail) {
    var h = el("div", "h", title);
    if (detail) h.appendChild(el("i", null, detail));
    return h;
  }
  function button(text, cls, onClick) {
    var b = el("button", cls || "btn", text);
    b.type = "button";
    b.addEventListener("click", onClick);
    return b;
  }
  function note(node, text, cls) { node.textContent = text || ""; node.className = "rq-msg" + (cls ? " " + cls : ""); }

  /* ---- the top strip: template, upload, batches ---------------------------------------------------------- */
  function buildTop() {
    var top = api.clear(api.top());
    var bar = el("div", "hbar rq-bar");
    bar.appendChild(el("span", "lab", "RFQ"));
    bar.appendChild(button("TEMPLATE \u2193", "btn", function () {
      api.download("template.xlsx").catch(function (e) { note(ui.topMsg, "template: " + e.message, "am"); });
    }));
    var file = el("input");
    file.type = "file";
    file.accept = ".xlsx,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
    file.hidden = true;
    file.addEventListener("change", function () {
      var f = file.files && file.files[0];
      file.value = "";
      if (!f) return;
      if (f.size > MAX_UPLOAD) {                     /* the server would drop the connection without an answer */
        note(ui.topMsg, f.name + " is over 8 MiB: split it into smaller workbooks", "am");
        return;
      }
      note(ui.topMsg, "uploading " + f.name + "\u2026");
      api.upload(f).then(function (res) {
        var text = f.name + ": " + res.rows + " RFQ" + (res.rows === 1 ? "" : "s") + ", " + res.queued + " queued";
        if (res.failed) text += ", " + res.failed + " failed at once";
        if (res.warning) text += " \u00B7 " + res.warning;
        note(ui.topMsg, text, res.failed ? "am" : "");
        api.postView(viewWith({ batch: res.batch, selected: null })).catch(function () {});
      }).catch(function (e) { note(ui.topMsg, "upload refused: " + e.message, "am"); });
    });
    bar.appendChild(file);
    bar.appendChild(button("UPLOAD \u2191", "btn", function () { file.click(); }));
    ui.batchSel = el("select", "inp rq-batch");
    ui.batchSel.setAttribute("aria-label", "batch");
    ui.batchSel.addEventListener("change", function () {
      api.postView(viewWith({ batch: ui.batchSel.value || null, selected: null })).catch(function () {});
    });
    var lab = el("span", "lab hide-narrow", "BATCH");
    bar.appendChild(lab);
    bar.appendChild(ui.batchSel);
    ui.batchDl = button("XLSX \u2193", "btn", function () {
      var b = ui.batchSel.value;
      if (!b) return;
      api.download("batch/" + b + ".xlsx").catch(function (e) { note(ui.topMsg, "download: " + e.message, "am"); });
    });
    bar.appendChild(ui.batchDl);
    ui.topMsg = el("span", "rq-msg");
    bar.appendChild(ui.topMsg);
    top.appendChild(bar);
  }

  function viewWith(change) {
    var v = api.view() || {};
    var out = { batch: v.batch || null, selected: v.selected || null, underlying: v.underlying || null };
    Object.keys(change).forEach(function (k) { out[k] = change[k]; });
    return out;
  }

  function paintBatches() {
    var sel = ui.batchSel, want = (data.view && data.view.batch) || "";
    var key = data.batches.map(function (b) { return b.id + ":" + b.total; }).join("|");
    if (ui.batchKey !== key) {
      api.clear(sel);
      var all = el("option", null, "ALL (" + data.total + ")");
      all.value = "";
      sel.appendChild(all);
      data.batches.forEach(function (b) {
        var label = hms(b.submitted_at) + " " + (b.source === "upload" ? (b.file || "upload") : "form") +
          " (" + b.total + ")";
        var o = el("option", null, label);
        o.value = b.id;
        sel.appendChild(o);
      });
      ui.batchKey = key;
    }
    sel.value = want;
    ui.batchDl.disabled = !want;
  }

  /* ---- the form ------------------------------------------------------------------------------------------ */
  function spec(productType) {
    return catalog.products.filter(function (p) { return p.product_type === productType; })[0];
  }
  function exampleText(v) {
    if (v === null || v === undefined) return "";
    if (typeof v === "boolean") return v ? "yes" : "no";
    return String(v);
  }
  function draft(productType) {
    if (!drafts[productType]) {
      var s = spec(productType), d = {};
      s.columns.forEach(function (c) { d[c.name] = exampleText(s.example[c.name]); });
      drafts[productType] = d;
    }
    return drafts[productType];
  }

  function fieldInput(column, value, productType) {
    var node;
    if (column.kind === "choice" || column.kind === "bool") {
      node = el("select", "rq-in");
      var choices = column.kind === "bool" ? ["yes", "no"] : column.choices;
      if (!column.required || column.kind === "bool") {
        var blank = el("option", null, column.default === null || column.default === undefined ? "" :
          "(" + exampleText(column.default) + ")");
        blank.value = "";
        node.appendChild(blank);
      }
      choices.forEach(function (c) { var o = el("option", null, c); o.value = c; node.appendChild(o); });
      node.value = value;
    } else {
      node = el("input", "rq-in");
      node.type = "text";
      node.value = value;
      node.autocomplete = "off";
      node.spellcheck = false;
      if (column.default !== null && column.default !== undefined) node.placeholder = exampleText(column.default);
      if (column.kind === "date") node.placeholder = "YYYY-MM-DD";
      if (column.kind === "dates") node.placeholder = "YYYY-MM-DD; YYYY-MM-DD";
      if (column.kind === "tenor") node.placeholder = node.placeholder || "1Y";
      if (column.name === "engine" && column.choices.length) {      /* suggestions only: any name is allowed */
        var list = el("datalist");
        list.id = "rq-engines-" + productType;
        column.choices.forEach(function (c) { var o = el("option"); o.value = c; list.appendChild(o); });
        ui.lists.appendChild(list);
        node.setAttribute("list", list.id);
        node.placeholder = column.choices[0];
      }
    }
    node.name = column.name;
    node.title = column.help || column.name;
    node.setAttribute("aria-label", column.name);
    node.addEventListener("input", function () {
      draft(productType)[column.name] = node.value;
      if (column.name === "underlying") askSpot(node.value);
      if (column.name === "spot") paintSpot();
    });
    node.addEventListener("change", function () { draft(productType)[column.name] = node.value; });
    return node;
  }

  function askSpot(name) {
    name = (name || "").trim();
    if (name === lastUnderlying) return;
    lastUnderlying = name;
    api.postView(viewWith({ underlying: name || null })).catch(function () {});
  }

  function buildForm() {
    var s = spec(current), d = draft(current);
    var form = api.clear(ui.form);
    api.clear(ui.lists);
    form.appendChild(ui.lists);
    var pick = el("div", "rq-pick");
    pick.appendChild(el("span", "rq-lab", "PRODUCT"));
    var sel = el("select", "rq-in");
    sel.setAttribute("aria-label", "product");
    catalog.products.forEach(function (p) {
      var o = el("option", null, p.title);
      o.value = p.product_type;
      sel.appendChild(o);
    });
    sel.value = current;
    sel.addEventListener("change", function () {
      current = sel.value;
      try { api.store.set("rfq-product", current); } catch (e) { /* off */ }
      buildForm();
    });
    pick.appendChild(sel);
    form.appendChild(pick);
    ui.inputs = {};
    GROUPS.forEach(function (g) {
      var cols = s.columns.filter(function (c) { return c.group === g[0]; });
      if (!cols.length) return;
      var box = el("div", "rq-group");
      box.appendChild(el("div", "rq-gh", g[1]));
      var grid = el("div", "rq-grid");
      cols.forEach(function (c) {
        var lab = el("label", "rq-field");
        var name = el("span", "rq-lab" + (c.required ? " req" : ""), c.name.replace(/_/g, " ").toUpperCase());
        lab.appendChild(name);
        var input = fieldInput(c, d[c.name] || "", current);
        ui.inputs[c.name] = input;
        lab.appendChild(input);
        if (c.name === "spot") { ui.spotHint = el("span", "rq-hint"); lab.appendChild(ui.spotHint); }
        grid.appendChild(lab);
      });
      box.appendChild(grid);
      form.appendChild(box);
    });
    var actions = el("div", "rq-actions");
    ui.solve = button("SOLVE", "rq-solve", submit);
    actions.appendChild(ui.solve);
    actions.appendChild(button("RESET", "rq-btn", function () { delete drafts[current]; buildForm(); }));
    ui.formMsg = el("span", "rq-msg");
    actions.appendChild(ui.formMsg);
    form.appendChild(actions);
    askSpot(d.underlying);
    paintSpot();
  }

  function paintSpot() {
    if (!ui.spotHint || !data) return;
    var s = data.spot, input = ui.inputs && ui.inputs.spot;
    if (!s || !input) { ui.spotHint.textContent = ""; return; }
    if (input.value.trim()) {
      ui.spotHint.textContent = "TYPED";
      ui.spotHint.className = "rq-hint";
    } else if (s.simulated) {
      ui.spotHint.textContent = "SIM \u2014 TYPE SPOT";
      ui.spotHint.className = "rq-hint am";
      input.placeholder = "type spot";
    } else if (s.state === "live") {
      ui.spotHint.textContent = "LIVE";
      ui.spotHint.className = "rq-hint";
      input.placeholder = num(s.price, 2);
    } else {
      ui.spotHint.textContent = s.state === "stale" ? "STALE \u2014 TYPE SPOT" : "NO PRICE \u2014 TYPE SPOT";
      ui.spotHint.className = "rq-hint am";
      input.placeholder = "type spot";
    }
  }

  function submit() {
    var values = {};
    Object.keys(ui.inputs).forEach(function (k) { values[k] = ui.inputs[k].value; });
    ui.solve.disabled = true;
    note(ui.formMsg, "submitting\u2026");
    api.postAction("submit", { product_type: current, values: values }).then(function (res) {
      note(ui.formMsg, "queued " + res.id);
      api.postView(viewWith({ batch: res.batch, selected: res.id })).catch(function () {});
    }).catch(function (e) {
      note(ui.formMsg, e.message, "am");
    }).then(function () { ui.solve.disabled = false; });
  }

  /* ---- the blotter --------------------------------------------------------------------------------------- */
  var COLS = [["TIME", "txt"], ["STATE", "txt"], ["REF", "txt hide-narrow"], ["PRODUCT", "txt"],
              ["UNDERLYING", "txt hide-narrow rq-wide"], ["UNKNOWN", "txt"], ["TARGET", ""], ["SOLVED", ""],
              ["UNIT", "txt hide-narrow"], ["ACHIEVED", "hide-narrow"], ["RESID", "hide-narrow"]];
  var STATE_COL = 1, SOLVED_COL = 7;

  function blotterRow(r, selectedId) {
    var tr = el("tr", "click" + (r.id === selectedId ? " sel" : "") + (r.state === "failed" ? " rq-failed" : ""));
    var cells = [hms(r.submitted_at), STATE_LABEL[r.state] || r.state,
                 r.rfq_ref || (r.sheet ? r.sheet + "!" + r.row : DASH), r.title, r.underlying || DASH,
                 r.unknown || DASH, finite(r.target_value) ? price(r.target_value) : DASH, solved(r), unitLabel(r),
                 r.quote ? price(r.quote.achieved_price) : DASH, r.quote ? sci(r.quote.residual) : DASH];
    cells.forEach(function (text, i) {
      var td = el("td", COLS[i][1] || null, text);
      if (i === STATE_COL) td.className = "txt rq-state rq-" + r.state;
      if (i === SOLVED_COL && r.state === "solved") td.className = "am";
      tr.appendChild(td);
    });
    if (r.error) tr.title = r.error;
    tr.addEventListener("click", function () {
      api.postView(viewWith({ selected: r.id === selectedId ? null : r.id })).catch(function () {});
    });
    return tr;
  }

  function paintBlotter() {
    /* a snapshot arrives every second: repaint only when what the blotter shows changed, and keep its scroll */
    var key = JSON.stringify([data.records, data.worker, data.total, data.view && data.view.selected,
                              data.view && data.view.batch]);
    if (ui.blotterKey === key) return;
    ui.blotterKey = key;
    var old = ui.blotter.querySelector(".rq-scroll");
    var top = old ? old.scrollTop : 0, left = old ? old.scrollLeft : 0;
    var box = api.clear(ui.blotter);
    var w = data.worker || {};
    var status = w.solving ? "SOLVING " + w.solving + (w.queued ? " \u00B7 " + w.queued + " QUEUED" : "")
      : (w.queued ? w.queued + " QUEUED" : "IDLE");
    box.appendChild(heading("Quote blotter", status));
    if (!data.records.length) {
      box.appendChild(el("p", "note", "No RFQ yet. Fill the form and SOLVE, or download the TEMPLATE, fill rows " +
        "and UPLOAD it."));
      return;
    }
    var t = el("table", "rq-table"), head = el("thead"), hr = el("tr");
    COLS.forEach(function (c) { hr.appendChild(el("th", c[1] || null, c[0])); });
    head.appendChild(hr);
    t.appendChild(head);
    var body = el("tbody"), selectedId = data.view && data.view.selected;
    data.records.forEach(function (r) { body.appendChild(blotterRow(r, selectedId)); });
    t.appendChild(body);
    var scroll = el("div", "rq-scroll");
    scroll.appendChild(t);
    box.appendChild(scroll);
    scroll.scrollTop = top;
    scroll.scrollLeft = left;
    if (data.total > data.records.length && !(data.view && data.view.batch)) {
      box.appendChild(el("p", "note", "Showing the newest " + data.records.length + " of " + data.total + "."));
    }
  }

  function paintDetail() {
    var key = JSON.stringify(data.selected || null);
    if (ui.detailKey === key) return;                  /* unchanged: keep a selection the trader is copying */
    ui.detailKey = key;
    var box = api.clear(ui.detail), r = data.selected;
    if (!r) return;
    box.appendChild(heading("RFQ " + r.id, (r.title || "") + (r.file ? " \u00B7 " + r.file + " " + r.sheet + "!" +
      r.row : "")));
    var dl = el("div", "rq-kv");
    function kv(k, v, cls) {
      dl.appendChild(el("span", "rq-lab", k));
      dl.appendChild(el("span", cls || null, v === null || v === undefined || v === "" ? DASH : String(v)));
    }
    kv("STATE", STATE_LABEL[r.state] || r.state, r.state === "failed" ? "am" : null);
    if (r.error) kv("ERROR", r.error, "am");
    if (r.quote) {
      kv("SOLVED", solved(r) + " " + unitLabel(r), "am");
      kv("SOLVED ABS", num(r.quote.solved_abs, 6));
      kv("ACHIEVED", num(r.quote.achieved_price, 6));
      kv("RESIDUAL", sci(r.quote.residual));
      kv("BRACKET", (r.quote.bracket || "").toUpperCase());
      kv("QUOTE ID", r.quote.quote_id);
    }
    kv("SPOT", finite(r.spot) ? num(r.spot, 4) + " (" + (r.spot_source || "") + ")" : DASH);
    kv("VALUATION", r.valuation_date);
    kv("ENGINE", r.engine);
    kv("SUBMITTED", r.submitted_at);
    kv("FINISHED", r.finished_at);
    box.appendChild(dl);
    var inputs = r.inputs || {};
    var keys = Object.keys(inputs);
    if (keys.length) {
      box.appendChild(el("div", "rq-gh", "INPUTS"));
      var t = el("div", "rq-kv");
      keys.forEach(function (k) {
        t.appendChild(el("span", "rq-lab", k.replace(/_/g, " ").toUpperCase()));
        t.appendChild(el("span", null, String(inputs[k])));
      });
      box.appendChild(t);
      var again = button("LOAD INTO FORM", "rq-btn", function () {
        if (!spec(r.product_type)) return;
        var d = {};
        spec(r.product_type).columns.forEach(function (c) { d[c.name] = exampleText(inputs[c.name]); });
        drafts[r.product_type] = d;
        current = r.product_type;
        buildForm();
      });
      box.appendChild(again);
    }
  }

  function paintFields() {
    var f = api.clear(api.fields());
    var w = data.worker || {};
    var worker = el("span", "hide-narrow", "WORKER");
    worker.appendChild(el("b", w.solving ? "am" : null, w.solving ? "SOLVING" : (w.queued ? "QUEUED " + w.queued : "IDLE")));
    f.appendChild(worker);
    var spot = el("span", "hide-narrow", "SPOT");
    spot.appendChild(el("b", data.simulated ? "am" : null, data.simulated ? "TYPED ONLY (SIM FEED)" : "FEED OR TYPED"));
    f.appendChild(spot);
  }

  function layout() {
    var main = api.clear(api.main());
    var row = el("div", "rq-row");
    var left = el("div", "rq-pane rq-left"), right = el("div", "rq-pane");
    left.appendChild(heading("New RFQ", "solve one term to a target price"));
    ui.form = el("div", "rq-form");
    ui.lists = el("div");
    ui.lists.hidden = true;
    left.appendChild(ui.form);
    ui.blotter = el("div");
    ui.detail = el("div", "rq-detail");
    right.appendChild(ui.blotter);
    right.appendChild(ui.detail);
    row.appendChild(left);
    row.appendChild(right);
    main.appendChild(row);
  }

  function loadCatalog() {
    var form = ui.form;
    api.postAction("catalog", {}).then(function (c) {
      catalog = c;
      if (!document.body.contains(form)) return;      /* the trader moved to another screen: build on next mount */
      var stored = null;
      try { stored = api.store.get("rfq-product"); } catch (e) { stored = null; }
      current = (stored && spec(stored)) ? stored : catalog.products[0].product_type;
      buildForm();
    }).catch(function (e) {
      if (!document.body.contains(form)) return;
      api.clear(form).appendChild(el("p", "note am", "catalog not loaded: " + e.message));
    });
  }

  QA.register("rfq", {
    mount: function (a) {
      api = a;
      ui = {};
      lastUnderlying = null;
      buildTop();
      layout();
      api.main().appendChild(el("p", "note", "Waiting for the RFQ blotter\u2026"));
      if (catalog) buildForm(); else loadCatalog();
    },
    render: function (m, a) {
      api = a;
      if (!m.data) return;
      data = m.data;
      if (ui.waiting !== false) {
        var w = api.main().querySelector("p.note");
        if (w && w.parentNode === api.main()) api.main().removeChild(w);
        ui.waiting = false;
      }
      paintFields();
      paintBatches();
      /* a paint that throws forgets its key, so the next snapshot paints again instead of keeping a half table */
      try { paintBlotter(); } catch (e) { ui.blotterKey = null; throw e; }
      try { paintDetail(); } catch (e) { ui.detailKey = null; throw e; }
      paintSpot();
    }
  });
})();
