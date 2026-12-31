// Each cell is a recorded answer pair. The URL identifies the question being inspected.
(() => {
  const byId = id => document.getElementById(id)
  const names = { regressed: "Regressed", fixed: "Fixed", missed: "Still wrong", kept: "Still right" }
  function outcome({ before, after, expected }) {
    if (before === expected) return after === expected ? "kept" : "regressed"
    return after === expected ? "fixed" : "missed"
  }

  function start(data) {
    const grid = byId("map")
    const filters = byId("outcomes")
    const sets = document.querySelectorAll("[data-set]")
    let rows, group, current, linkTimer

    function show(row, focus = false) {
      current = row
      const change = outcome(row)
      for (const cell of grid.children) {
        const active = cell.dataset.id === row.id
        cell.tabIndex = active ? 0 : -1
        cell.setAttribute("aria-pressed", active)
        if (active && focus) cell.focus({ preventScroll: true })
      }
      const i = group.indexOf(row)
      byId("position").textContent = "Question " + (i + 1) + " of " + group.length + " in this group"
      for (const id of ["previous", "next"]) byId(id).disabled = group.length < 2
      byId("change").textContent = names[change]
      byId("change").className = change
      byId("prompt").textContent = row.prompt
      for (const key of ["before", "after", "expected"]) {
        const answer = byId(key)
        answer.textContent = row[key]
        if (key === "expected") continue
        answer.className = row[key] === row.expected ? "correct" : "wrong"
        const path = document.createElement("small")
        path.textContent = row[key + "Call"] ? "Qwen" : "Search"
        answer.append(path)
      }
      byId("control").textContent = "Qwen on its own returned " + row.model + "."
      const url = "?case=" + encodeURIComponent(row.id) + "#cases"
      byId("permalink").href = url
      byId("permalink").textContent = row.id + " ↗"
      // Keep a copied browser URL in sync without adding a history entry for each click.
      if (!byId("explorer").hidden) {
        clearTimeout(linkTimer)
        linkTimer = setTimeout(() => history.replaceState(null, "", url), 160)
      }
    }

    function select(row, focus) {
      const change = outcome(row)
      group = rows.filter(item => outcome(item) === change)
      for (const button of filters.children) {
        button.setAttribute("aria-pressed", button.className === change)
      }
      show(row, focus)
    }

    function load(set, first) {
      rows = data[set]
      for (const button of sets) button.setAttribute("aria-pressed", button.dataset.set === set)
      const score = key => rows.filter(r => r[key] === r.expected).length
      const calls = key => rows.filter(r => r[key + "Call"]).length
      byId("result").textContent = score("before") + " → " + score("after") + " correct"
      byId("calls").textContent = calls("before") + " → " + calls("after") + " Qwen calls"
      filters.replaceChildren()
      for (const [change, title] of Object.entries(names)) {
        const subset = rows.filter(r => outcome(r) === change)
        if (!subset.length) continue
        const button = document.createElement("button")
        button.textContent = title + " " + subset.length
        button.className = change
        button.onclick = () => select(subset[0])
        filters.append(button)
      }
      grid.replaceChildren()
      for (const row of rows) {
        const cell = document.createElement("button")
        cell.className = outcome(row)
        cell.dataset.id = row.id
        cell.setAttribute("aria-label", row.id + " · " + names[cell.className])
        cell.title = row.prompt
        cell.onclick = () => select(row)
        grid.append(cell)
      }
      select(first || rows.find(r => outcome(r) === (set === "fresh" ? "regressed" : "fixed")))
    }
    for (const button of sets) button.onclick = () => load(button.dataset.set)
    grid.onkeydown = event => {
      const columns = getComputedStyle(grid).gridTemplateColumns.split(" ").length
      const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -columns, ArrowDown: columns }[event.key]
      if (!step) return
      event.preventDefault()
      const index = Array.from(grid.children).indexOf(event.target)
      select(rows[(index + step + rows.length) % rows.length], true)
    }
    for (const [id, step] of [["previous", -1], ["next", 1]]) {
      byId(id).onclick = () => show(group[(group.indexOf(current) + step + group.length) % group.length])
    }
    const id = new URLSearchParams(location.search).get("case")
    const set = data.known.some(r => r.id === id) ? "known" : "fresh"
    load(set, data[set].find(r => r.id === id))
    byId("fallback").hidden = true
    byId("explorer").hidden = false
  }

  fetch(document.querySelector("a[download]").href)
    .then(response => response.json())
    .then(start)
    .catch(() => { /* The verdict, both regressions and links are also in the static article. */ })
})()
