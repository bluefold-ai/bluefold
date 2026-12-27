(() => {
  const get = id => document.getElementById(id)
  const recording = window.bluefoldRecording
  const { score, show, report } = window.bluefoldExperiment
  const numbers = { 3: "three", 5: "five", 7: "seven" }
  const format = n => n.toLocaleString("en-US")
  const link = (mime, contents) => "data:" + mime + ";charset=utf-8," + encodeURIComponent(contents)
  let study
  let selected
  let resetShare
  let syncURL

  function draw(text, className = "") {
    const el = document.createElement("span")
    el.textContent = text
    el.className = className
    return el
  }

  const buttons = recording.cases.map(({ id }, index) => {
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

  function inspect(index, updateLink = true) {
    const { rows, k } = study
    selected = (index + rows.length) % rows.length
    const row = rows[selected]
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(selected === i)))
    get("case-title").textContent = `Question ${selected + 1}`
    get("change").textContent = row.change
    get("change").className = row.after ? "hit" : "miss"
    get("question").textContent = row.question
    get("draws").replaceChildren(...row.draws.map(({ answer }, i) => {
      const cell = draw(answer ?? "–", answer === null ? "absent" : answer === row.answer ? "winner" : "")
      cell.setAttribute("aria-label", `Sample ${i + 1}, ${show(answer)}`)
      cell.setAttribute("role", "img")
      return cell
    }))
    get("outcomes").replaceChildren(...[
      ["Greedy", show(row.greedy.answer)], ["Vote", show(row.answer)], ["Expected", row.expected],
    ].map(([label, value]) => {
      const item = draw(label + " ")
      item.append(draw(value))
      return item
    }))
    get("explain").textContent = explain(row)
    clearTimeout(resetShare)
    get("share").textContent = "Copy link"
    get("notice").textContent = ""
    // Batch rapid arrow-key navigation to stay below WebKit’s history update limit.
    clearTimeout(syncURL)
    if (updateLink && location.protocol !== "file:") {
      const url = new URL(location.href)
      url.search = new URLSearchParams({ k, q: row.id })
      url.hash = ""
      syncURL = setTimeout(() => history.replaceState(null, "", url), 160)
    }
  }

  function compare(k, index, updateLink = true) {
    study = score(recording, k)
    const { rows, before, after, fixed, regressed, recovered, met } = study
    get("number").textContent = numbers[k]
    for (const button of document.querySelectorAll("[data-k]")) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.k) === k))
    }
    get("baseline").textContent = `${before.pass}/${rows.length}`
    get("candidate").textContent = `${after.pass}/${rows.length}`
    get("voted").textContent = `Vote of ${k}`
    get("base-tokens").textContent = format(before.totalTokens) + " tokens"
    get("vote-tokens").textContent = format(after.totalTokens) + " tokens"
    get("multiplier").textContent = (after.totalTokens / before.totalTokens).toFixed(1) + "× the tokens"
    get("verdict").textContent = `${met ? "Goal met" : "Goal missed"} · ${fixed} fixed, ${regressed} regressions`
    get("finding").textContent = `The vote got ${after.pass} of ${rows.length} right. In ${recovered} of the ${fixed} fixes, the parser couldn’t read the greedy answer.`
    buttons.forEach((button, i) => {
      const row = rows[i]
      const mark = hit => draw(hit ? "✓" : "×", hit ? "hit" : "miss")
      button.replaceChildren(mark(row.before), mark(row.after), draw(i + 1, "index"))
      button.setAttribute("aria-label", `Question ${i + 1}, ${row.change}. Greedy ${show(row.greedy.answer)}, vote ${show(row.answer)}, expected ${row.expected}`)
    })
    get("save").href = link("text/markdown", report(recording, study))
    get("save").download = `bluefold-vote-${k}.md`
    inspect(index, updateLink)
  }

  get("previous").onclick = () => inspect(selected - 1)
  get("next").onclick = () => inspect(selected + 1)
  get("data").href = link("application/json", JSON.stringify(recording, null, 2) + "\n")
  get("share").onclick = async () => {
    const query = new URLSearchParams({ k: study.k, q: study.rows[selected].id })
    const url = "https://bluefold-ai.github.io/bluefold/paper/?" + query
    try {
      await navigator.clipboard.writeText(url)
      get("share").textContent = "Copied"
      get("notice").textContent = "Link to this comparison copied."
      clearTimeout(resetShare)
      resetShare = setTimeout(() => { get("share").textContent = "Copy link" }, 2000)
    } catch {
      window.prompt("Copy this link to share the current question.", url)
    }
  }
  for (const button of document.querySelectorAll("[data-k]")) {
    button.onclick = () => compare(Number(button.dataset.k), selected)
  }
  get("compare").onclick = e => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
    e.preventDefault()
    compare(7, 6)
    buttons[selected].focus({ preventScroll: true })
    document.querySelector(".notebook").scrollIntoView({ block: "center" })
  }

  function restore() {
    const params = new URLSearchParams(location.search)
    const count = Number(params.get("k"))
    const index = recording.cases.findIndex(c => c.id === params.get("q"))
    compare([3, 5, 7].includes(count) ? count : 5, index < 0 ? 1 : index, false)
  }
  window.addEventListener("popstate", restore)
  restore()
  document.querySelector(".settings").hidden = false
  document.querySelector(".notebook").hidden = false
})()
