// Enhance the static experiment summaries using the same files visitors can download.
(() => {
  const tabs = document.querySelectorAll(".run-switch a")
  document.querySelector(".run-switch").setAttribute("role", "tablist")
  function select(tab) {
    for (const item of tabs) {
      const active = item === tab
      item.setAttribute("aria-selected", String(active))
      item.tabIndex = active ? 0 : -1
      document.getElementById(item.getAttribute("aria-controls")).hidden = !active
    }
  }
  for (const tab of tabs) {
    tab.setAttribute("role", "tab")
    const panel = document.getElementById(tab.getAttribute("aria-controls"))
    panel.setAttribute("role", "tabpanel")
    panel.setAttribute("aria-labelledby", tab.id)
    tab.addEventListener("click", event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
      event.preventDefault()
      select(tab)
    })
    tab.addEventListener("keydown", event => {
      if (!["ArrowRight", "ArrowLeft", "Home", "End", " "].includes(event.key)) return
      event.preventDefault()
      const other = tabs[0] === tab ? tabs[1] : tabs[0]
      const target = { Home: tabs[0], End: tabs[1], " ": tab }[event.key] || other
      select(target)
      target.focus()
    })
  }
  select(tabs[0])

  function inspect(plot, cases, first, describe) {
    const controls = document.getElementById("inspect-case").content.firstElementChild.cloneNode(true)
    const [back, next] = controls.querySelectorAll("button")
    let current = -1
    function show(index) {
      if (current === index) return
      if (current >= 0) plot.children[current].classList.remove("active")
      current = index
      plot.children[current].classList.add("active")
      const [title, detail] = describe(cases[current])
      controls.querySelector("strong").textContent = title
      controls.querySelector("p").textContent = detail
    }
    for (const [button, step] of [[back, -1], [next, 1]]) {
      button.onclick = () => {
        button.focus({ preventScroll: true })
        show((current + cases.length + step) % cases.length)
      }
    }
    controls.onkeydown = event => {
      if (!["ArrowRight", "ArrowLeft"].includes(event.key)) return
      event.preventDefault()
      show((current + cases.length + (event.key === "ArrowLeft" ? -1 : 1)) % cases.length)
    }
    Array.from(plot.children).forEach((item, i) => {
      item.onclick = () => show(i)
      item.onpointerenter = event => {
        if (event.pointerType === "mouse") show(i)
      }
    })
    show(first)
    plot.parentElement.append(controls)
    plot.parentElement.hidden = false
  }

  function tickets({ cases }) {
    const plot = document.querySelector(".tiles")
    const labels = { DELIVERY: "Card delivery", PIN: "PIN change", CANCEL: "Cancel transfer", REFUND: "Refund" }
    for (const ticket of cases) {
      const cell = document.createElement("i")
      cell.className = ticket.outcome
      plot.append(cell)
    }
    inspect(plot, cases, cases.findIndex(ticket => ticket.outcome === "regressed"), ticket => [
      "Ticket " + ticket.id + " · " + labels[ticket.expected],
      "12 steps · " + labels[ticket.before] + "  →  24 steps · " + labels[ticket.after],
    ])
  }

  function commands({ rows }) {
    const plot = document.querySelector(".timings")
    const median = times => [...times].sort((a, b) => a - b)[Math.floor(times.length / 2)]
    const results = rows.map(row => ({ ...row, full: median(row.full_ms), cache: median(row.reuse_ms) }))
    const scale = Math.max(...results.flatMap(row => [row.full, row.cache]))
    for (const row of results) {
      const pair = document.createElement("i")
      for (const value of [row.full, row.cache]) {
        const bar = document.createElement("span")
        bar.style.height = 100 * value / scale + "%"
        pair.append(bar)
      }
      plot.append(pair)
    }
    inspect(plot, results, 7, row => [
      row.id + " · " + row.prompt,
      row.full.toFixed(1) + " → " + row.cache.toFixed(1) + " ms · Both returned " + row.full_answer +
        (row.full_answer === row.expected ? " ✓" : " · Expected " + row.expected),
    ])
  }

  async function load(source, render) {
    try {
      const result = await fetch(document.querySelector(source + " a[download]").href)
      if (result.ok) render(await result.json())
    } catch {
      // The verdicts and links to both projects still work offline.
    }
  }
  load("#banking77", tickets)
  load("#docs-assistant", commands)
})()
