/* Copy a dashboard card's current chart grid as one clipboard-ready PNG.
   This uses event delegation because the chart/card contents are replaced by
   Dash callbacks. A direct listener on the button would disappear on refresh. */
(function () {
  const buttonPrefix = "copy-charts-";
  const statusPrefix = "copy-status-";
  const chartPrefix = "card-charts-";

  function pngBlobNow(canvas) {
    // toBlob() is async. Some browsers revoke the trusted-click permission
    // before its callback runs, then reject navigator.clipboard.write().
    // Data URLs are synchronous, so this keeps the clipboard call inside the
    // original button event.
    const encoded = canvas.toDataURL("image/png").split(",", 2)[1];
    const binary = atob(encoded);
    const bytes = new Uint8Array(binary.length);
    for (let index = 0; index < binary.length; index += 1) {
      bytes[index] = binary.charCodeAt(index);
    }
    return new Blob([bytes], { type: "image/png" });
  }

  function legacyCopyImage(canvas) {
    // Firefox and a few embedded browsers still lack ClipboardItem for image
    // data. Their legacy copy implementation can copy an image selected from
    // an editable DOM fragment, provided it runs in the original click event.
    const holder = document.createElement("div");
    holder.contentEditable = "true";
    holder.style.cssText = "position:fixed;left:-10000px;top:0;width:1px;height:1px;overflow:hidden;";
    const image = document.createElement("img");
    image.src = canvas.toDataURL("image/png");
    holder.appendChild(image);
    document.body.appendChild(holder);

    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(holder);
    selection.removeAllRanges();
    selection.addRange(range);
    const copied = document.execCommand("copy");
    selection.removeAllRanges();
    holder.remove();
    return copied;
  }

  document.addEventListener("click", (event) => {
    const button = event.target.closest(".copy-charts-btn");
    if (!button || !button.id.startsWith(buttonPrefix)) return;

    const suffix = button.id.slice(buttonPrefix.length);
    const status = document.getElementById(statusPrefix + suffix);
    const charts = document.getElementById(chartPrefix + suffix);
    const images = charts ? Array.from(charts.querySelectorAll("img"))
      .filter((image) => !charts.closest(".sd-card") || image.getClientRects().length > 0) : [];
    if (!images.length) {
      if (status) status.textContent = "No charts";
      return;
    }

    if (!images.every((image) => image.complete && image.naturalWidth)) {
      if (status) status.textContent = "Charts still loading";
      return;
    }

    button.disabled = true;
    if (status) status.textContent = "Copying…";
    try {
      const padding = 20;
      // the Oven's grid is two charts to a row; a container can say otherwise
      const columns = Number(charts.dataset.copyColumns) || 2;
      const cellWidth = Math.max(...images.map((image) => image.naturalWidth));
      const rows = [];
      for (let i = 0; i < images.length; i += columns) {
        rows.push(images.slice(i, i + columns));
      }
      const rowHeights = rows.map((row) => Math.max(
        ...row.map((image) => image.naturalHeight),
      ));
      const canvas = document.createElement("canvas");
      canvas.width = columns * cellWidth + (columns + 1) * padding;
      canvas.height = rowHeights.reduce((total, height) => total + height, 0)
        + (rows.length + 1) * padding;
      const context = canvas.getContext("2d");
      const page = getComputedStyle(document.documentElement).getPropertyValue("--theme-page").trim();
      context.fillStyle = charts.closest(".themed") && document.documentElement.dataset.theme === "dark" && page
        ? page : "#ffffff";
      context.fillRect(0, 0, canvas.width, canvas.height);

      let y = padding;
      rows.forEach((row, rowIndex) => {
        row.forEach((image, columnIndex) => {
          const x = padding + columnIndex * (cellWidth + padding);
          context.drawImage(image, x, y, image.naturalWidth, image.naturalHeight);
        });
        y += rowHeights[rowIndex] + padding;
      });

      const blob = pngBlobNow(canvas);
      // Do not await before this line: Chromium/Firefox require a direct
      // user gesture for an image clipboard write.
      if (navigator.clipboard && window.ClipboardItem) {
        navigator.clipboard.write([
          new ClipboardItem({ "image/png": blob }),
        ]).then(() => {
          if (status) status.textContent = "Copied";
        }).catch((error) => {
          console.error("Could not copy dashboard charts", error);
          if (status) {
            status.textContent = error.name === "NotAllowedError"
              ? "Allow clipboard"
              : "Copy failed";
          }
        }).finally(() => {
          button.disabled = false;
        });
      } else {
        if (status) status.textContent = legacyCopyImage(canvas)
          ? "Copied"
          : "Copy unsupported";
        button.disabled = false;
      }
    } catch (error) {
      console.error("Could not copy dashboard charts", error);
      if (status) status.textContent = "Copy failed";
      button.disabled = false;
    }
  });

  /* Click-to-sort on tables from utils.viz.table_div(sortable=True). Pure DOM
     reordering -- no Dash round trip -- so it works on any such table without
     per-table wiring, and survives the table being replaced by a callback
     since the listener is delegated on document rather than attached to the
     header cells themselves.

     Each <td> carries a data-sort attribute (see table_div's _sort_value)
     holding either a numeric literal or a plain string; empty string means
     "missing" and always sorts to the bottom regardless of direction. */
  /* A board-scope button (data-board-scope + data-board-store) asks the server
     for the same board over a different set of cells, e.g. regime gates only. */
  document.addEventListener("click", (event) => {
    const button = event.target.closest("[data-board-scope]");
    if (!button || !window.dash_clientside || !window.dash_clientside.set_props) return;
    window.dash_clientside.set_props(button.dataset.boardStore, { data: { scope: button.dataset.boardScope, at: Date.now() } });
  });

  document.addEventListener("click", (event) => {
    const th = event.target.closest(".viz-th-sortable");
    if (!th) return;
    const table = th.closest(".viz-table--sortable");
    if (!table) return;
    /* A header with data-board-rule (and data-board-store, the Store to write)
       has its own saved top rows on the server: the first click asks for those
       rows, best first, instead of reordering the rows already shown. Clicks
       on the column once it is the server's descending order toggle locally. */
    const rule = th.dataset.boardRule;
    if (rule && th.dataset.sortDir !== "desc" && window.dash_clientside && window.dash_clientside.set_props) {
      const arrow = th.querySelector(".viz-sort-arrow");
      if (arrow) arrow.textContent = " …";
      window.dash_clientside.set_props(th.dataset.boardStore, { data: { rule: rule, at: Date.now() } });
      return;
    }
    const headerRow = th.parentElement;
    const colIndex = Array.prototype.indexOf.call(headerRow.children, th);
    const tbody = table.querySelector("tbody");
    if (!tbody) return;

    const ascending = th.dataset.sortDir !== "asc";
    Array.from(headerRow.children).forEach((cell) => {
      if (cell !== th) delete cell.dataset.sortDir;
      const arrow = cell.querySelector(".viz-sort-arrow");
      if (arrow) arrow.textContent = cell === th ? (ascending ? " ▲" : " ▼") : "";
    });
    th.dataset.sortDir = ascending ? "asc" : "desc";

    const rows = Array.from(tbody.children);
    const valueOf = (row) => {
      const cell = row.children[colIndex];
      return cell ? cell.dataset.sort : "";
    };
    rows.sort((rowA, rowB) => {
      const a = valueOf(rowA);
      const b = valueOf(rowB);
      if (a === "" && b === "") return 0;
      if (a === "") return 1;
      if (b === "") return -1;
      const numA = Number(a);
      const numB = Number(b);
      const bothNumeric = a.trim() !== "" && b.trim() !== "" && !Number.isNaN(numA) && !Number.isNaN(numB);
      const cmp = bothNumeric ? numA - numB : String(a).localeCompare(String(b));
      return ascending ? cmp : -cmp;
    });
    rows.forEach((row) => tbody.appendChild(row));
  });
}());

/* Every research tab's left inputs panel (.research-controls) gets a hide/show button at
   its top. One switch for all of them, html.controls-hidden, remembered in localStorage;
   until it is first used, a touch screen or a window under 900px starts with it hidden.
   The panel's grid is marked .controls-grid so the CSS can collapse it. The panels are
   drawn by Dash as tabs open, so the buttons are added as they appear; the label and the
   layout come from research_app.css. The page loads this file twice, so it sets up once. */
(function () {
  if (window.controlsToggleReady) return;
  window.controlsToggleReady = true;
  const root = document.documentElement;
  const saved = localStorage.getItem("research-controls-hidden");
  const hideFirst = saved === null ? window.matchMedia("(max-width: 900px), (pointer: coarse)").matches : saved === "1";
  root.classList.toggle("controls-hidden", hideFirst);

  function addToggles() {
    document.querySelectorAll(".research-controls:not([data-controls-toggle])").forEach((panel) => {
      panel.dataset.controlsToggle = "1";
      panel.parentElement.classList.add("controls-grid");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "controls-toggle";
      button.setAttribute("aria-expanded", String(!root.classList.contains("controls-hidden")));
      panel.prepend(button);
    });
  }

  document.addEventListener("click", (event) => {
    if (!event.target.closest(".controls-toggle")) return;
    const hidden = root.classList.toggle("controls-hidden");
    localStorage.setItem("research-controls-hidden", hidden ? "1" : "0");
    document.querySelectorAll(".controls-toggle").forEach((b) => b.setAttribute("aria-expanded", String(!hidden)));
  });

  new MutationObserver(addToggles).observe(document.body, { childList: true, subtree: true });
  addToggles();
}());

/* Phones, Macs and some Windows setups draw scrollbars over the content instead of beside it,
   so a scrolling table's bar would cover its last row or column. Mark the page when they do;
   research_app.css then pads the tables' scroll boxes so the bar sits just outside the table.
   Every app loads this file. */
(function () {
  if (window.overlayScrollbarsChecked) return;
  window.overlayScrollbarsChecked = true;
  const probe = document.createElement("div");
  probe.style.cssText = "position:absolute;top:-200px;width:100px;height:100px;overflow:scroll;";
  document.documentElement.appendChild(probe);
  document.documentElement.classList.toggle("overlay-scrollbars", probe.offsetWidth - probe.clientWidth === 0);
  probe.remove();
}());
