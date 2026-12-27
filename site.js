(() => {
  const { cases, score } = window.bluefoldSample
  const get = id => document.getElementById(id)
  const buttons = [...document.querySelectorAll("[data-limit]")]
  let limit = null
  let current = cases.at(-1)

  // This is a closed, static sample. No user inputs, requests, or stored state.
  function result(row) {
    if (limit && row.ms > limit) return "Late"
    const prev = row.before === row.expected
    const next = row.after === row.expected
    return prev === next ? "Pass" : next ? "Fixed" : "Regressed"
  }

  function inspect(row) {
    current = row
    for (const button of get("cases").querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.textContent === row.name))
    }
    get("case").textContent = row.name
    get("tokens").textContent = row.tokens + " tokens per run"
    const missing = row.expected === "unknown"
    const retry = row.ms === 2750
    const first = retry ? "HTTP 503" : row.expected
    get("reason").textContent = missing
      ? "Both lookups failed. The agent should say it cannot confirm the refund."
      : retry ? "The retry returned a receipt confirming settlement." : "The receipt shows a " + row.expected + " refund."
    const steps = [["Lookup", first, retry]]
    if (retry) steps.push(["Retry", missing ? "HTTP 503" : row.expected, missing])
    steps.push(["v1.7 replied", row.before, row.before !== row.expected],
               ["v1.8 replied", row.after, row.after !== row.expected])
    get("trace").replaceChildren(...steps.map(([label, value, error]) => {
      const line = document.createElement("li")
      const answer = document.createElement("span")
      answer.textContent = value
      if (error) answer.className = "bad"
      line.append(label, answer)
      return line
    }))
    get("expected").textContent = row.expected
    const changes = {
      "RF-018": "The new agent stopped claiming success without a receipt.",
      "RF-012": "The new agent overlooked a valid receipt. Check that the fallback only runs when evidence is missing.",
      "RF-014": "The new agent kept a pending refund separate from a completed one."
    }
    const late = result(row) === "Late"
    get("insight").textContent = (changes[row.name] || "Both versions gave the expected answer.") +
      (late ? " Both missed the deadline." : "")
  }

  function render() {
    const tally = score(limit)
    // Each square is a case, in table order. One row per version.
    get("marks").replaceChildren(...["before", "after"].flatMap((side, y) =>
      cases.map((row, x) => {
        const mark = document.createElementNS("http://www.w3.org/2000/svg", "rect")
        const pass = row[side] === row.expected && (!limit || row.ms <= limit)
        const attrs = { x: x * 12, y: y * 12, width: 8, height: 8, rx: 1.5, fill: pass ? "#3f6992" : "#d7e0e8" }
        for (const [k, v] of Object.entries(attrs)) mark.setAttribute(k, v)
        return mark
      })))
    get("score").textContent = tally.before + "/8 → " + tally.after + "/8"
    get("what").textContent = limit ? "correct within " + limit / 1000 + " s" : "correct answers"
    get("takeaway").textContent = tally.before === tally.after
      ? "The gain disappears at two seconds. RF-018 is correct in v1.8, but takes 2.75 seconds."
      : "Two fixes, one new failure. Check RF-012 to see what the higher score hides."
    get("cases").replaceChildren(...cases.map(row => {
      const tr = document.createElement("tr")
      const label = document.createElement("th")
      label.scope = "row"
      const pick = document.createElement("button")
      pick.type = "button"
      pick.textContent = row.name
      pick.addEventListener("click", () => inspect(row))
      label.append(pick)
      tr.append(label)
      for (const item of [row.before, row.after, (row.ms / 1000).toFixed(2) + " s", result(row)]) {
        const td = document.createElement("td")
        td.textContent = item
        tr.append(td)
      }
      tr.lastElementChild.className = result(row).toLowerCase()
      return tr
    }))
    inspect(current)
  }

  for (const button of buttons) {
    button.addEventListener("click", () => {
      limit = Number(button.dataset.limit) || null
      for (const b of buttons) b.setAttribute("aria-pressed", String(b === button))
      render()
    })
  }
  render()
  document.querySelector(".demo").hidden = false

  const captions = {
    eval: "Two failed refund lookups in the execution trace",
    score: "Task outcomes, evidence coverage and efficiency for the refund agent",
    stability: "The refund workflow passes all eight cases once, but two cases fail on the second of three attempts",
    repeat: "Decision history with saved measurements and a link to investigate RF-012",
    research: "Research showing suggested topics and papers",
    train: "Train with your own files, Eval corrections, or the built-in sample",
    agent: "Example agent diagnosis with numbered evidence and a proposed change"
  }
  const sections = document.querySelectorAll(".choices details")
  const inline = matchMedia("(max-width: 860px)")
  const tour = document.querySelector(".tour")
  const preview = get("preview")
  // On a phone, keep the screenshot next to the expanded step.
  function placePreview() {
    const open = document.querySelector(".choices details[open]")
    const parent = inline.matches && open ? open : tour
    if (preview.parentElement !== parent) parent.append(preview)
  }
  inline.addEventListener("change", placePreview)
  placePreview()
  for (const item of sections) {
    item.addEventListener("toggle", () => {
      if (!item.open) return placePreview()
      for (const other of sections) if (other !== item) other.open = false
      const name = item.dataset.view
      get("view").src = preview.href = "assets/" + name + ".png"
      get("view").alt = captions[name]
      preview.setAttribute("aria-label", "Open full-size screenshot. " + captions[name])
      placePreview()
    })
  }
})()
