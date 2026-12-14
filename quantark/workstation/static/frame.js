/* QuantArk workstation frame: stream, chrome, alerts, theme, and the API screens draw through.
   Every dynamic text is set with textContent; nothing is parsed as markup. */
(function () {
  "use strict";
  var boot = JSON.parse(document.getElementById("boot").textContent);
  var root = document.documentElement;
  var screens = {};
  var active = boot.screens[0].name;
  var lastMessage = null;
  var views = {};
  var themeListeners = [];

  function randomTab() {
    var bytes = new Uint8Array(12);
    (window.crypto || window.msCrypto).getRandomValues(bytes);
    return Array.prototype.map.call(bytes, function (b) { return ("0" + b.toString(16)).slice(-2); }).join("");
  }
  var tab = randomTab();

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); return node; }
  function $(id) { return document.getElementById(id); }

  /* ---- theme ------------------------------------------------------------------------------------------- */
  function currentTheme() {
    var set = root.getAttribute("data-theme");
    if (set === "light" || set === "dark") return set;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }
  function paintThemeButton() {
    $("theme").textContent = currentTheme() === "dark" ? "LIGHT" : "DARK";   /* the theme it switches TO */
    $("theme").title = "Switch theme";
  }
  $("theme").addEventListener("click", function () {
    var next = currentTheme() === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("qa-ws-theme", next); } catch (e) { /* storage may be off */ }
    paintThemeButton();
    themeListeners.forEach(function (f) { f(next); });
  });
  if (window.matchMedia) {
    var mq = window.matchMedia("(prefers-color-scheme: light)");
    var onChange = function () { paintThemeButton(); themeListeners.forEach(function (f) { f(currentTheme()); }); };
    if (mq.addEventListener) mq.addEventListener("change", onChange);
  }
  paintThemeButton();

  /* ---- posting ----------------------------------------------------------------------------------------- */
  function post(path, body) {
    return fetch(path, {
      method: "POST", headers: { "Content-Type": "application/json", "X-Workstation-Token": boot.token },
      body: JSON.stringify(body), credentials: "same-origin", cache: "no-store"
    }).then(function (r) {
      return r.text().then(function (t) {
        var data = null;
        try { data = t ? JSON.parse(t) : null; } catch (e) { data = null; }
        if (!r.ok) throw new Error((data && data.error) || ("HTTP " + r.status));
        return data;
      });
    });
  }
  function postView(view) {
    views[active] = view;
    return post("/view", { tab: tab, screen: active, view: view }).then(function (d) {
      views[active] = d.view; return d.view;
    }).catch(function (e) { showLocalAlert(e.message); throw e; });
  }
  /* a screen action (POST /action): a side effect such as booking a fill; resolves with the screen's result */
  function postAction(action, payload) {
    return post("/action", { screen: active, action: action, payload: payload || {} }).then(function (d) {
      return d.result;
    }).catch(function (e) { showLocalAlert(e.message); throw e; });
  }

  /* a file for the active screen (POST /upload/<screen>?name=): the raw bytes; resolves with the screen's result */
  function upload(file) {
    return fetch("/upload/" + encodeURIComponent(active) + "?name=" + encodeURIComponent(file.name), {
      method: "POST", headers: { "Content-Type": "application/octet-stream", "X-Workstation-Token": boot.token },
      body: file, credentials: "same-origin", cache: "no-store"
    }).then(function (r) {
      return r.text().then(function (t) {
        var data = null;
        try { data = t ? JSON.parse(t) : null; } catch (e) { data = null; }
        if (!r.ok) throw new Error((data && data.error) || ("HTTP " + r.status));
        return data.result;
      });
    });
  }
  /* a file from the active screen (GET /download/<screen>/<path>): fetched with the token header, then saved from a
     blob, so the token never enters a URL; resolves with the file name */
  function download(path) {
    return fetch("/download/" + encodeURIComponent(active) + "/" + path, {
      method: "GET", headers: { "X-Workstation-Token": boot.token }, credentials: "same-origin", cache: "no-store"
    }).then(function (r) {
      if (!r.ok) {
        return r.text().then(function (t) {
          var data = null;
          try { data = t ? JSON.parse(t) : null; } catch (e) { data = null; }
          throw new Error((data && data.error) || ("HTTP " + r.status));
        });
      }
      var m = /filename="([^"]+)"/.exec(r.headers.get("Content-Disposition") || "");
      var name = m ? m[1] : "download";
      return r.blob().then(function (blob) {
        var url = URL.createObjectURL(blob), a = el("a");
        a.href = url;
        a.download = name;
        a.hidden = true;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        setTimeout(function () { URL.revokeObjectURL(url); }, 30000);
        return name;
      });
    });
  }

  /* ---- chrome ------------------------------------------------------------------------------------------ */
  function paintScreens() {
    var box = clear($("screens"));
    boot.screens.forEach(function (s) {
      var b = el("button", s.name === active ? "on" : "", s.mnemonic);
      b.type = "button";
      b.addEventListener("click", function () {
        if (s.name === active) return;
        active = s.name; paintScreens(); mountActive();
        post("/view", { tab: tab, screen: active, view: views[active] || null }).catch(function () {});
      });
      box.appendChild(b);
    });
    var current = boot.screens.filter(function (s) { return s.name === active; })[0];
    $("go").textContent = current.mnemonic + " <GO>";
  }

  function hhmmss(iso) {
    if (!iso) return "";
    var m = /T(\d\d:\d\d:\d\d)/.exec(iso);
    return m ? m[1] : iso;
  }
  /* The bar says where prices and time come from: only a live feed on the real clock reads "FEED LIVE" in ink;
     typed prices, a replayed or simulated series, and a demo clock are each named and shown for attention. */
  var SOURCES = { live: "FEED LIVE", manual: "FEED MANUAL", replay: "FEED REPLAY \u00B7 NOT LIVE PRICES" };
  function paintFeed(msg) {
    var f = msg.feed || {}, node = $("feed");
    var label = SOURCES[f.source] || SOURCES.live;
    var flagged = (f.source && f.source !== "live") || f.simulated_clock;
    node.className = "feed " + (!f.ok ? "bad" : flagged ? "sim" : "hide-narrow ok");   /* warnings show at any width */
    node.textContent = f.ok
      ? ("\u25CF " + label + (f.simulated_clock ? " \u00B7 SIM CLOCK " : " ") + hhmmss(msg.now))
      : ("\u25CF FEED ERROR: " + (f.error || "unknown"));
    node.title = (f.last_ok ? ("last good poll " + f.last_ok) : "no good poll yet") +
      (f.simulated_clock ? " \u00B7 the clock is a demo clock, not the real time" : "");
    $("pricebox").hidden = !f.manual;
  }

  var localAlert = null;
  function showLocalAlert(text) { localAlert = { key: "page", severity: "error", text: text }; paintAlerts(); }
  function paintAlerts() {
    var list = ((lastMessage && lastMessage.alerts) || []).slice();
    if (lastMessage && lastMessage.error) list.unshift({ key: "snapshot", severity: "error", text: lastMessage.error });
    if (localAlert) list.unshift(localAlert);
    var chip = $("alert-chip"), box = $("alerts");
    if (!list.length) { chip.hidden = true; box.hidden = true; return; }
    var counts = { error: 0, warn: 0, info: 0 };
    list.forEach(function (a) { counts[a.severity] = (counts[a.severity] || 0) + 1; });
    clear(chip);
    var parts = [];
    if (counts.error) parts.push(counts.error + " ERR");
    if (counts.warn) parts.push(counts.warn + " WARN");
    if (counts.info) parts.push(counts.info + " INFO");
    chip.appendChild(document.createTextNode("\u26A0 " + parts.join(" \u00B7 ")));
    chip.appendChild(el("i", null, list[0].text));
    chip.className = "alert-chip" + (counts.error ? " error" : "");
    chip.hidden = false;
    clear(box);
    list.forEach(function (a) {
      var row = el("div");
      row.appendChild(el("span", "sev " + a.severity, a.severity.toUpperCase()));
      row.appendChild(document.createTextNode(a.text));
      box.appendChild(row);
    });
  }
  function toggleAlerts() { $("alerts").hidden = !$("alerts").hidden; }
  $("alert-chip").addEventListener("click", toggleAlerts);
  $("alert-chip").addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") toggleAlerts(); });
  $("alerts").addEventListener("click", function () { localAlert = null; paintAlerts(); });

  $("px-set").addEventListener("click", function () {
    var name = $("px-name").value.trim(), value = parseFloat($("px-value").value);
    post("/price", { name: name, price: value }).then(function () { localAlert = null; paintAlerts(); })
      .catch(function (e) { showLocalAlert("price not set: " + e.message); });
  });

  /* ---- screens ----------------------------------------------------------------------------------------- */
  var api = {
    el: el, clear: clear, postView: postView, postAction: postAction, upload: upload, download: download,
    fields: function () { return $("screen-fields"); },
    top: function () { return $("screen-top"); },
    main: function () { return $("screen-main"); },
    theme: currentTheme,
    onTheme: function (f) { themeListeners.push(f); },
    store: {
      get: function (k) { try { return localStorage.getItem("qa-ws-" + k); } catch (e) { return null; } },
      set: function (k, v) { try { localStorage.setItem("qa-ws-" + k, v); } catch (e) { /* off */ } }
    },
    view: function () { return views[active] || null; }
  };
  window.QA = {
    register: function (name, impl) { screens[name] = impl; if (name === active) mountActive(); }
  };
  function mountActive() {
    clear($("screen-fields")); clear($("screen-top")); clear($("screen-main"));
    var impl = screens[active];
    if (impl && impl.mount) impl.mount(api);
  }

  /* ---- stream ------------------------------------------------------------------------------------------ */
  var connectedOnce = false;
  function connect() {
    var source = new EventSource("/stream?tab=" + tab);
    source.addEventListener("open", function () {
      $("feed").classList.remove("disconnected");
      if (connectedOnce && views[active]) {       /* a reconnect starts a fresh tab on the server: restore it */
        post("/view", { tab: tab, screen: active, view: views[active] }).catch(function () {});
      }
      connectedOnce = true;
    });
    source.addEventListener("snapshot", function (e) {
      var msg = JSON.parse(e.data);
      lastMessage = msg;
      /* keep the view as the screen last applied it (data.view, re-checked against a new grid) when it gives one:
         that is the view a reconnect re-posts, so it never refers to what a swapped-in grid dropped */
      if (msg.screen === active) {
        var applied = msg.data && msg.data.view && typeof msg.data.view === "object" ? msg.data.view : msg.view;
        if (applied) views[active] = applied;
      }
      paintFeed(msg);
      paintAlerts();
      var impl = screens[msg.screen];
      if (msg.screen === active && impl && impl.render) impl.render(msg, api);
    });
    source.addEventListener("error", function () {
      var node = $("feed");
      node.className = "feed hide-narrow bad disconnected";
      node.textContent = "\u25CF DISCONNECTED \u2014 retrying";
    });
  }
  paintScreens();
  connect();
})();
