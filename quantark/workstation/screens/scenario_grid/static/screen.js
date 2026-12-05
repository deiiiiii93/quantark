/* Scenario-grid screen (SGRID). Draws the snapshot the server sends; computes no exposure. */
(function () {
  "use strict";
  QA.register("scenario-grid", {
    mount: function (api) { api.main().appendChild(api.el("p", "note", "Waiting for the scenario grid…")); },
    render: function (msg, api) { /* drawn in full by the page task (T8) */ }
  });
})();
