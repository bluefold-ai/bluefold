(() => {
  const get = id => document.getElementById(id)
  const example = window.bluefoldRecording
  let recording = example
  const { score, show, report, readRecording, compareOrder } = window.bluefoldExperiment
  const numbers = { 3: "three", 5: "five", 7: "seven" }
  const format = n => n.toLocaleString("en-US")
  const link = (mime, contents) => "data:" + mime + ";charset=utf-8," + encodeURIComponent(contents)
  let study
  let selected
  let changes
  let orderIndex
  let resetShare
  let syncURL

  function draw(text, className = "") {
    const el = document.createElement("span")
    el.textContent = text
    el.className = className
    return el
  }

  const buttons = example.cases.map((_, index) => {
    const button = document.createElement("button")
    button.addEventListener("click", () => inspect(index))
    button.addEventListener("keydown", e => {
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault()
        inspect(index + (e.key === "ArrowRight" ? 1 : -1))
        buttons[selected].focus()
      }
    })
    return button
  })
  get("questions").replaceChildren(...buttons)

  function explain(row) {
    const missing = row.draws.filter(d => d.answer === null).length
    if (missing === study.k) return "No sample ended with a readable answer. The vote counts as a miss."
    const reason = row.tied
      ? `The vote tied. ${row.answer} appeared first among the tied answers.`
      : `${row.count} of ${study.k} samples gave ${row.answer}.`
    return reason + (missing ? ` The parser skipped ${missing} ${missing === 1 ? "answer" : "answers"} (–).` : "")
  }

  function showDraws(list, draws, winner) {
    list.classList.toggle("long", draws.some(d => d.answer !== null && String(d.answer).length > 3))
    list.replaceChildren(...draws.map(({ answer }, i) => {
      const cell = draw(answer ?? "–", answer === null ? "absent" : answer === winner ? "winner" : "")
      cell.setAttribute("aria-label", `Sample ${i + 1}, ${show(answer)}`)
      cell.setAttribute("role", "img")
      return cell
    }))
  }

  function renderOrder() {
    const { k, after, rows } = study
    const comparison = compareOrder(study)
    changes = comparison.changes
    get("order-k").textContent = numbers[k]
    get("recorded-score").textContent = `${after.pass}/${rows.length}`
    get("reversed-score").textContent = `${comparison.pass}/${rows.length}`
    get("order-tokens").textContent = format(after.totalTokens) + " tokens in either order"
    const flips = changes.filter(c => c.flipped).length
    get("order-finding").textContent = changes.length
      ? `The winner changes on ${changes.length} ${changes.length === 1 ? "question" : "questions"}. ` +
        (flips ? `${flips} ${flips === 1 ? "switches" : "switch"} between correct and missed. ` : "All still miss. ") +
        "Select a question to inspect the tie."
      : "Reversing the samples left every winning answer unchanged."
    get("order-changes").hidden = !changes.length
    get("order-rows").replaceChildren(...changes.map(({ index, reversed, flipped }) => {
      const row = rows[index]
      const tr = document.createElement("tr")
      const label = document.createElement("th")
      label.scope = "row"
      const button = document.createElement("button")
      button.textContent = row.id
      button.setAttribute("aria-controls", "order-case")
      button.onclick = () => inspect(index, true, true)
      label.append(button)
      tr.append(label)
      for (const value of [row.answer, reversed, flipped ? row.after ? "Regressed" : "Fixed" : "Still missed"]) {
        const cell = document.createElement("td")
        cell.textContent = value
        tr.append(cell)
      }
      if (flipped) tr.lastChild.className = row.after ? "regressed" : "fixed"
      return tr
    }))
  }

  function orderCase(index) {
    return changes.find(c => c.index === index) || changes.find(c => c.flipped) || changes[0]
  }

  function inspectOrder(index) {
    const active = orderCase(index)
    orderIndex = active?.index ?? index
    if (!active) return
    const row = study.rows[orderIndex]
    const { reversed, flipped } = active
    for (const [i, button] of get("order-rows").querySelectorAll("button").entries()) {
      button.setAttribute("aria-pressed", String(changes[i] === active))
    }
    get("order-case").textContent = `${row.id} · Expected ${row.expected}`
    showDraws(get("recorded-draws"), row.draws, row.answer)
    showDraws(get("reversed-draws"), [...row.draws].reverse(), reversed)
    get("order-explain").textContent = `${row.answer} wins in recorded order. ${reversed} wins in reverse.` +
      (flipped ? "" : " Both are wrong.") + (row.draws.some(d => d.answer === null) ? " Dashes mark unparsed answers, which skip the vote." : "")
  }

  function inspect(index, updateLink = true, fromOrder = false) {
    const { rows, k } = study
    selected = (index + rows.length) % rows.length
    const row = rows[selected]
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(selected === i)))
    get("case-title").textContent = `Question ${selected + 1}`
    get("change").textContent = row.change
    get("change").className = row.after ? "hit" : "miss"
    get("question").textContent = row.question
    showDraws(get("draws"), row.draws, row.answer)
    get("outcomes").replaceChildren(...[
      ["Greedy", show(row.greedy.answer)], ["Vote", show(row.answer)], ["Expected", row.expected],
    ].map(([label, value]) => {
      const item = draw(label + " ")
      item.append(draw(value))
      return item
    }))
    get("explain").textContent = explain(row)
    inspectOrder(selected)
    clearTimeout(resetShare)
    get("share").textContent = "Copy link"
    get("order-share").textContent = "Copy comparison link"
    get("notice").textContent = ""
    // Batch rapid arrow-key navigation to stay below WebKit’s history update limit.
    clearTimeout(syncURL)
    if (updateLink && recording === example && location.protocol !== "file:") {
      const url = new URL(location.href)
      url.search = new URLSearchParams({ k, q: fromOrder ? rows[orderIndex].id : row.id })
      url.hash = fromOrder ? "order" : ""
      syncURL = setTimeout(() => history.replaceState(null, "", url), 160)
    }
  }

  function compare(k, index, updateLink = true, fromOrder = false) {
    study = score(recording, k)
    renderOrder()
    if (fromOrder) index = orderCase(index)?.index ?? index
    const { rows, before, after, fixed, regressed, recovered, met } = study
    get("number").textContent = numbers[k]
    for (const button of document.querySelectorAll("[data-k]")) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.k) === k))
    }
    for (const button of document.querySelectorAll("[data-order-k]")) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.orderK) === k))
    }
    get("baseline").textContent = `${before.pass}/${rows.length}`
    get("candidate").textContent = `${after.pass}/${rows.length}`
    get("voted").textContent = `Vote of ${k}`
    get("base-tokens").textContent = format(before.totalTokens) + " tokens"
    get("vote-tokens").textContent = format(after.totalTokens) + " tokens"
    get("multiplier").textContent = before.totalTokens ? (after.totalTokens / before.totalTokens).toFixed(1) + "× the tokens" : ""
    get("verdict").textContent = `${met ? "Goal met" : "Goal missed"} · ${fixed} fixed, ${regressed} ${regressed === 1 ? "regression" : "regressions"}`
    get("finding").textContent = `The vote got ${after.pass} of ${rows.length} right.` +
      (recovered ? ` The parser couldn’t read the greedy answer in ${recovered} of the ${fixed} ${fixed === 1 ? "fix" : "fixes"}.` : "")
    buttons.forEach((button, i) => {
      const row = rows[i]
      const mark = hit => draw(hit ? "✓" : "×", hit ? "hit" : "miss")
      button.replaceChildren(mark(row.before), mark(row.after), draw(i + 1, "index"))
      button.setAttribute("aria-label", `Question ${i + 1}, ${row.change}. Greedy ${show(row.greedy.answer)}, vote ${show(row.answer)}, expected ${row.expected}`)
    })
    get("save").href = link("text/markdown", report(recording, study))
    get("save").download = `bluefold-vote-${k}.md`
    inspect(index, updateLink, fromOrder)
  }

  function load(record) {
    recording = record
    const imported = record !== example
    get("model").textContent = record.model
    for (const id of ["share", "order-share", "data", "compare", "example-summary", "example-method", "example-budget"]) get(id).hidden = imported
    for (const id of ["reset", "custom-summary", "custom-method"]) get(id).hidden = !imported
    if (imported) {
      const counts = [3, 5, 7].map(k => score(recording, k).after.pass)
      get("custom-summary").textContent = `Three samples scored ${counts[0]}/16, five scored ${counts[1]}/16 and seven scored ${counts[2]}/16 on your recording.`
      if (location.protocol !== "file:") history.replaceState(null, "", location.pathname)
      compare(study.k, selected, false)
    } else {
      restore()
    }
    get("feedback").textContent = imported ? "Recording loaded. The file stays on this device." : ""
  }

  get("load").onclick = () => get("recording").click()
  get("recording").onchange = async event => {
    const file = event.target.files[0]
    if (!file) return
    event.target.value = ""
    get("load").disabled = get("reset").disabled = true
    try {
      if (file.size > 1024 * 1024) throw new Error("Choose a JSON recording up to 1 MiB.")
      load(readRecording(await file.text()))
    } catch (error) {
      get("feedback").textContent = error instanceof DOMException ? "Couldn’t open the recording." : error.message
    } finally {
      get("load").disabled = get("reset").disabled = false
    }
  }
  get("reset").onclick = () => {
    load(example)
    get("load").focus()
  }

  get("previous").onclick = () => inspect(selected - 1)
  get("next").onclick = () => inspect(selected + 1)
  get("data").href = link("application/json", JSON.stringify(recording, null, 2) + "\n")
  async function copyLink(button, index, hash) {
    if (recording !== example) return
    const label = button.id === "share" ? "Copy link" : "Copy comparison link"
    const query = new URLSearchParams({ k: study.k, q: study.rows[index].id })
    const url = "https://bluefold-ai.github.io/bluefold/paper/?" + query + hash
    try {
      await navigator.clipboard.writeText(url)
      get("order-share").textContent = "Copy comparison link"
      get("share").textContent = "Copy link"
      button.textContent = "Copied"
      get("notice").textContent = "Link to this comparison copied."
      clearTimeout(resetShare)
      resetShare = setTimeout(() => { button.textContent = label }, 2000)
    } catch {
      window.prompt("Copy this link to share the current question.", url)
    }
  }
  for (const button of document.querySelectorAll("[data-k]")) {
    button.onclick = () => compare(Number(button.dataset.k), selected)
  }
  get("share").onclick = () => copyLink(get("share"), selected, "")
  get("order-share").onclick = () => copyLink(get("order-share"), orderIndex, "#order")
  for (const button of document.querySelectorAll("[data-order-k]")) {
    button.onclick = () => compare(Number(button.dataset.orderK), orderIndex, true, true)
  }
  get("compare").onclick = e => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
    e.preventDefault()
    compare(7, 6)
    buttons[selected].focus({ preventScroll: true })
    document.querySelector(".notebook").scrollIntoView({ block: "center" })
  }

  function restore() {
    if (recording !== example) return
    const params = new URLSearchParams(location.search)
    const count = Number(params.get("k"))
    const index = recording.cases.findIndex(c => c.id === params.get("q"))
    compare([3, 5, 7].includes(count) ? count : 5, index < 0 ? 1 : index, false)
  }
  window.addEventListener("popstate", restore)
  restore()
  document.querySelector(".settings").hidden = false
  document.querySelector(".notebook").hidden = false
  get("order").hidden = false
})()
