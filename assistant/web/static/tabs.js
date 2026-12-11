// Tab system: conversations/descriptions are loaded via htmx.ajax() into a lasting tab pane (stays in the DOM, only
// hidden via CSS while not active -- otherwise every running SSE connection would be cut when clicking away). Files
// are filled directly on the client through renderFilePreview(), no server round trip for the shell.
// Closing goes through htmx.remove(), not element.remove() -- only then does htmx:beforeCleanupElement fire, to
// which sse.js attaches the clean-up of open EventSource connections.
//
// Tabs belong to exactly one project (projectId) -- conversation/description/file are all bound to a project, only
// dashboard/settings no longer are (they run as an overlay, see below, no tab type any more). The tab bar groups by
// projectId: the project whose sidebar is currently visible on the left, every other open project to the right of
// it, in a fixed order by their position in the icon rail (not by activity -- no jumping positions while working).

let tabs = [];
let activeTabId = null;

document.addEventListener("DOMContentLoaded", () => {
  const existingTab = document.querySelector("#tab-bar .tab");
  if (existingTab) {
    const tab = {
      id: existingTab.dataset.tabId,
      title: existingTab.dataset.tabTitle,
      type: existingTab.dataset.tabType,
      projectId: existingTab.dataset.tabProjectId || undefined,
      url: window.location.pathname,
    };
    tabs.push(tab);
    _takeOverTabColor(existingTab, tab.projectId);
    _wireTabBarEntry(existingTab, tab);
    // Instead of only setting activeTabId: call selectTab(), so that the active marking is also set correctly on a
    // direct page request/reload, not only on a JS-driven tab change.
    selectTab(tab.id);
  }
});

document.addEventListener("click", (event) => {
  const link = event.target.closest("a[data-tab-id]");
  if (link && !link.classList.contains("file-name")) {
    event.preventDefault();
    openTab(
      link.dataset.tabId, link.dataset.tabTitle, link.dataset.tabType, link.getAttribute("href"),
      undefined, link.dataset.tabProjectId,
    );
    return;
  }
  const contextButton = event.target.closest(".context-tab-button");
  if (contextButton) {
    const context = contextButton.dataset.context;
    contextButton.closest(".project-sidebar").querySelectorAll(".context-tab-button").forEach((b) => {
      b.classList.toggle("active", b === contextButton);
    });
    contextButton.closest(".project-sidebar").querySelectorAll(".context-list").forEach((el) => {
      el.hidden = el.dataset.contextList !== context;
    });
  }
});

// The home icon takes over the close button's role while the overlay is open -- it becomes "←"/"Back to the
// workspace", a click closes purely on the client (no round trip, the overlay content stays as it is for the next
// visit). Deliberately NO hx-get on this element any more (see icon_rail_content.html) -- depending on the state the
// click must trigger either "open the dashboard" OR "close", which this one listener controls entirely by itself
// instead of competing with a declarative hx-get over the order of execution. The script sits at the end of <body>,
// the element exists already.
document.querySelector(".icon-home").addEventListener("click", (event) => {
  event.preventDefault();
  const overlayOpen = !document.getElementById("overlay-area").hidden;
  if (overlayOpen) {
    _closeOverlay();
  } else {
    htmx.ajax("GET", "/", { target: "#overlay-content", swap: "innerHTML" });
  }
});

window.addEventListener("popstate", (event) => {
  // Project icon clicks push a history entry too (hx-push-url), but without `tabId` (htmx manages its own
  // {htmx:true} state shape through its own popstate handler, see hx-history-elt/htmx-config in base.html). A Back
  // onto such a plain sidebar entry therefore deliberately leaves the tab area alone -- tabs are independent of
  // navigation on purpose (they stay open until closed explicitly with ×), not a bug.
  const tabId = event.state && event.state.tabId;
  if (tabId && tabs.find((t) => t.id === tabId)) {
    selectTab(tabId);
  }
});

// "New conversation" used to open the thread automatically through a full redirect -- that got lost in the switch
// to htmx sidebar fragments. The server marks the newly created target with data-new-tab-* attributes on the root
// element of the swapped fragment, this catches up on it here.
document.body.addEventListener("htmx:afterSwap", (event) => {
  // htmx fires this event directly on the swapped element (see htmx.min.js::he()) -- event.target is therefore
  // reliably the new element, event.detail.target however is not guaranteed (with outerHTML swaps it can still point
  // to the old target that has been removed in the meantime).
  const el = event.target;
  if (el && el.dataset && el.dataset.newTabId) {
    openTab(
      el.dataset.newTabId, el.dataset.newTabTitle, el.dataset.newTabType, el.dataset.newTabUrl,
      undefined, el.dataset.newTabProjectId,
    );
  }
  if (el && el.id === "project-sidebar-area") {
    // The first successful sidebar swap of this session (a click on a project icon, a newly created project, or an
    // htmx history restore after Back/Forward -- all three run through the same swap path) enables the third grid
    // column. Never has to be removed again in this session, since opening the overlay deliberately doesn't empty
    // the sidebar (it keeps showing the last active project) -- so a simple, idempotent classList.add without a
    // counterpart is enough.
    document.querySelector(".app-body").classList.add("has-project-sidebar");
    // Project switched (or newly created) -- close the overlay if open (covers both the icon click and "New
    // project" from inside the dashboard overlay, no extra marker attribute needed, since both run through the same
    // swap target path) and re-sort the tab groups, because the "current project" may have changed.
    _closeOverlay();
    _groupAndSortTabBar();
  }
  if (el && el.id === "overlay-content") {
    _openOverlay();
  }
});

function _openOverlay() {
  document.getElementById("overlay-area").hidden = false;
  _showHomeIconAsBack(true);
}

function _closeOverlay() {
  document.getElementById("overlay-area").hidden = true;
  _showHomeIconAsBack(false);
}

function _showHomeIconAsBack(back) {
  const homeIcon = document.querySelector(".icon-home");
  if (!homeIcon) return;
  homeIcon.textContent = back ? "←" : "🏠";
  homeIcon.title = back ? tx("Back to the workspace") : tx("Overview");
}

function openTab(id, title, type, url, fileMeta, projectId) {
  let tab = tabs.find((t) => t.id === id);
  if (!tab) {
    tab = { id, title, type, url, fileMeta, projectId };
    tabs.push(tab);
    const tabEl = _createTabBarEntry(tab);
    _wireTabBarEntry(tabEl, tab);
    _createTabPane(tab);
    _groupAndSortTabBar();
  }
  selectTab(id);
  if (url && window.history && window.history.pushState) {
    window.history.pushState({ tabId: id }, "", url);
  }
}

function selectTab(id) {
  activeTabId = id;
  document.querySelectorAll("#tab-bar .tab").forEach((el) => {
    el.classList.toggle("active", el.dataset.tabId === id);
  });
  document.querySelectorAll("#tab-content-area .tab-pane").forEach((el) => {
    el.classList.toggle("active", el.dataset.tabId === id);
  });
}

function closeTab(id) {
  const tabEl = document.querySelector(`#tab-bar .tab[data-tab-id="${id}"]`);
  const paneEl = document.querySelector(`#tab-content-area .tab-pane[data-tab-id="${id}"]`);
  // Find the successor BEFORE removing -- a spatial neighbour of the SAME group if there is one, instead of blindly
  // the last array entry (which after grouping need not have anything to do with "spatially adjacent").
  let nextId = null;
  if (tabEl && activeTabId === id) nextId = _nextSelectionAfterClose(tabEl);
  if (tabEl) htmx.remove(tabEl);
  if (paneEl) htmx.remove(paneEl);
  tabs = tabs.filter((t) => t.id !== id);

  if (activeTabId !== id) return;
  const next = nextId
    ? tabs.find((t) => t.id === nextId)
    : tabs[tabs.length - 1];
  if (next) {
    selectTab(next.id);
    if (next.url && window.history && window.history.pushState) {
      window.history.pushState({ tabId: next.id }, "", next.url);
    }
  } else {
    activeTabId = null;
    _showEmptyState();
  }
}

function _nextSelectionAfterClose(tabEl) {
  const group = tabEl.dataset.tabProjectId;
  const findInDirection = (direction) => {
    let sib = tabEl[direction];
    while (sib) {
      if (sib.classList && sib.classList.contains("tab")) return sib;
      sib = sib[direction];
    }
    return null;
  };
  const before = findInDirection("previousElementSibling");
  const after = findInDirection("nextElementSibling");
  const sameGroup = [before, after].find((el) => el && el.dataset.tabProjectId === group);
  const hit = sameGroup || before || after;
  return hit ? hit.dataset.tabId : null;
}

function _createTabBarEntry(tab) {
  const bar = document.getElementById("tab-bar");
  const el = document.createElement("div");
  el.className = "tab";
  el.dataset.tabId = tab.id;
  if (tab.projectId) {
    el.dataset.tabProjectId = tab.projectId;
    _takeOverTabColor(el, tab.projectId);
  }

  const titleSpan = document.createElement("span");
  titleSpan.className = "tab-title";
  titleSpan.textContent = tab.title;
  el.appendChild(titleSpan);

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "tab-close";
  closeBtn.title = tx("Close");
  closeBtn.textContent = "×";
  el.appendChild(closeBtn);

  bar.appendChild(el);
  return el;
}

function _takeOverTabColor(tabEl, projectId) {
  // No colour copy of its own in the JS state that could go stale -- the icon rail is the only source of the project
  // colour (--icon-color), only transferred to the tab once here at creation time.
  if (!projectId) return;
  const rail = document.querySelector(`#icon-rail .icon-project[data-project-id="${projectId}"]`);
  if (rail) tabEl.style.setProperty("--icon-color", rail.style.getPropertyValue("--icon-color"));
}

function _groupAndSortTabBar() {
  const bar = document.getElementById("tab-bar");
  if (!bar) return;
  const activeProjectId = _currentProjectIdFromRail();
  // Fixed order of the "other" groups = order in the icon rail, not activity -- no jumping positions while working.
  const otherOrder = Array.from(
    document.querySelectorAll("#icon-rail .icon-project[data-project-id]"),
  ).map((a) => a.dataset.projectId).filter((pid) => pid !== activeProjectId);

  const rank = (pid) => {
    if (pid === activeProjectId) return 0;
    const i = otherOrder.indexOf(pid);
    return i === -1 ? otherOrder.length + 1 : i + 1;
  };

  const tabEls = Array.from(bar.querySelectorAll(".tab"));
  // Array.prototype.sort is stable by specification since ES2019 -- the order WITHIN a group is kept when sorting.
  tabEls.sort((a, b) => rank(a.dataset.tabProjectId) - rank(b.dataset.tabProjectId));

  bar.querySelectorAll(".tab-group-divider").forEach((t) => t.remove());
  let previousGroup = null;
  tabEls.forEach((el) => {
    if (previousGroup !== null && previousGroup !== el.dataset.tabProjectId) {
      const divider = document.createElement("span");
      divider.className = "tab-group-divider";
      bar.appendChild(divider);
    }
    bar.appendChild(el); // appendChild on an existing child moves it to the end
    previousGroup = el.dataset.tabProjectId;
  });
}

function _currentProjectIdFromRail() {
  const active = document.querySelector("#icon-rail .icon-project.active");
  return active ? active.dataset.projectId : null;
}

function _wireTabBarEntry(tabEl, tab) {
  tabEl.addEventListener("click", () => {
    selectTab(tab.id);
    if (tab.url && window.history && window.history.pushState) {
      window.history.pushState({ tabId: tab.id }, "", tab.url);
    }
  });
  const closeBtn = tabEl.querySelector(".tab-close");
  closeBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    closeTab(tab.id);
  });
}

function _showEmptyState() {
  const area = document.getElementById("tab-content-area");
  const placeholder = document.createElement("div");
  placeholder.className = "main-block";
  placeholder.innerHTML = '<div class="tab-empty-state"><p></p></div>';
  placeholder.querySelector("p").textContent = tx("No tab open. Pick a conversation or a file on the left.");
  area.appendChild(placeholder);
}

function _createTabPane(tab) {
  const area = document.getElementById("tab-content-area");
  const placeholder = area.querySelector(".main-block");
  if (placeholder) placeholder.remove();

  const pane = document.createElement("div");
  pane.className = tab.type === "file" ? "tab-pane wide" : "tab-pane";
  pane.dataset.tabId = tab.id;
  area.appendChild(pane);

  if (tab.type === "file") {
    renderFilePreview(tab.fileMeta.id, tab.fileMeta.mime, tab.fileMeta.name, pane);
  } else if (tab.url) {
    htmx.ajax("GET", tab.url, { target: pane, swap: "innerHTML" });
  }
}
