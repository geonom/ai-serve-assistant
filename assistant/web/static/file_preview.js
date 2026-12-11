// File preview: a click on a file name opens a file tab through tabs.js::openTab() (no longer a <dialog> as before
// the tab rebuild). renderFilePreview() is a pure render function that fills a given container with a view fitting
// the type -- tabs.js calls it when the tab pane is actually created. JSON/CSV/text are fetched with fetch() and
// inserted only through textContent (never innerHTML with file content) -- files come from people, their content
// must never run as HTML/JS in the app's context.

document.addEventListener("click", (event) => {
  const link = event.target.closest("a.file-name");
  if (!link) return;
  event.preventDefault();
  openTab(
    "file-" + link.dataset.fileId, link.dataset.fileName, "file", null,
    { id: link.dataset.fileId, mime: link.dataset.fileMime, name: link.dataset.fileName },
    link.dataset.projectId,
  );
});

function renderFilePreview(id, mime, name, container) {
  container.innerHTML = "";

  const url = `/files/${id}/content`;
  const extension = (name.split(".").pop() || "").toLowerCase();

  if (mime === "application/pdf" || extension === "pdf") {
    const embed = document.createElement("embed");
    embed.src = url;
    embed.type = "application/pdf";
    embed.className = "preview-pdf";
    container.appendChild(embed);
  } else if ((mime && mime.startsWith("image/")) || ["png", "jpg", "jpeg", "gif", "webp", "svg"].includes(extension)) {
    const img = document.createElement("img");
    img.src = url;
    img.alt = name;
    img.className = "preview-image";
    container.appendChild(img);
  } else if ((mime && mime.startsWith("audio/")) || ["mp3", "wav", "ogg", "flac", "m4a", "webm"].includes(extension)) {
    const audio = document.createElement("audio");
    audio.src = url;
    audio.controls = true;
    audio.className = "preview-audio";
    container.appendChild(audio);
  } else if (mime === "text/html" || extension === "html" || extension === "htm") {
    // sandbox="" without allow-scripts/allow-same-origin: the file is rendered, but can neither run scripts nor reach
    // this app's cookies/session -- uploaded HTML is not trustworthy.
    const iframe = document.createElement("iframe");
    iframe.src = url;
    iframe.sandbox = "";
    iframe.className = "preview-iframe";
    container.appendChild(iframe);
  } else if (mime === "application/json" || extension === "json") {
    container.appendChild(_loadingNote());
    fetch(url).then((r) => r.text()).then((text) => {
      let pretty = text;
      try {
        pretty = JSON.stringify(JSON.parse(text), null, 2);
      } catch (e) {
        // not valid JSON -- show the raw text instead of failing
      }
      container.innerHTML = "";
      const pre = document.createElement("pre");
      pre.className = "preview-text";
      pre.textContent = pretty;
      container.appendChild(pre);
    });
  } else if (mime === "text/csv" || extension === "csv") {
    container.appendChild(_loadingNote());
    fetch(url).then((r) => r.text()).then((text) => {
      container.innerHTML = "";
      container.appendChild(_csvAsTable(text));
    });
  } else if ((mime && mime.startsWith("text/")) || ["md", "markdown", "txt", "log"].includes(extension)) {
    container.appendChild(_loadingNote());
    fetch(url).then((r) => r.text()).then((text) => {
      container.innerHTML = "";
      const pre = document.createElement("pre");
      pre.className = "preview-text";
      pre.textContent = text;
      container.appendChild(pre);
    });
  } else {
    const p = document.createElement("p");
    p.textContent = tx("There is no preview for this file type.");
    const a = document.createElement("a");
    a.href = url;
    a.setAttribute("download", "");
    a.textContent = tx("Download");
    container.appendChild(p);
    container.appendChild(a);
  }

  if (mime && (mime.startsWith("audio/") || mime.startsWith("video/"))) {
    container.appendChild(_transcriptSection(id));
  }
}

function _transcriptSection(id) {
  const source = document.getElementById("transcript-source-" + id);
  const wrapper = document.createElement("div");
  wrapper.className = "preview-transcript";

  const heading = document.createElement("h3");
  heading.textContent = tx("Transcript");
  wrapper.appendChild(heading);

  const form = document.createElement("form");
  form.method = "post";
  form.action = `/files/${id}/transcript`;

  const textarea = document.createElement("textarea");
  textarea.name = "text";
  textarea.rows = 8;
  textarea.placeholder = tx("No transcript yet.");
  textarea.value = source ? source.value : "";
  form.appendChild(textarea);

  const button = document.createElement("button");
  button.type = "submit";
  button.textContent = tx("Save transcript");
  form.appendChild(button);

  wrapper.appendChild(form);
  return wrapper;
}

function _loadingNote() {
  const p = document.createElement("p");
  p.className = "preview-loading";
  p.textContent = tx("Loading …");
  return p;
}

function _csvAsTable(text) {
  const rows = text.trim().split(/\r?\n/).map((row) => row.split(","));
  const table = document.createElement("table");
  table.className = "preview-csv";
  rows.forEach((row, i) => {
    const tr = document.createElement("tr");
    row.forEach((cell) => {
      const cellElement = document.createElement(i === 0 ? "th" : "td");
      cellElement.textContent = cell;
      tr.appendChild(cellElement);
    });
    table.appendChild(tr);
  });
  return table;
}
