(() => {
  const get = id => document.getElementById(id)
  const example = window.bluefoldRecording
  let recording = example
  const { score, show, report, readRecording } = window.bluefoldExperiment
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

  function inspect(index, updateLink = true) {
    const { rows, k } = study
    selected = (index + rows.length) % rows.length
    const row = rows[selected]
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(selected === i)))
    get("case-title").textContent = `Question ${selected + 1}`
    get("change").textContent = row.change
    get("change").className = row.after ? "hit" : "miss"
    get("question").textContent = row.question
    get("draws").classList.toggle("long", row.draws.some(d => d.answer !== null && String(d.answer).length > 3))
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
    if (updateLink && recording === example && location.protocol !== "file:") {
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
    inspect(index, updateLink)
  }

  function load(record) {
    recording = record
    const imported = record !== example
    get("model").textContent = record.model
    for (const id of ["share", "data", "compare", "example-summary", "example-method"]) get(id).hidden = imported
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
  get("share").onclick = async () => {
    if (recording !== example) return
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
})()
