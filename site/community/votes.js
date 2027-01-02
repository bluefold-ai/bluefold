// Only reorder the three recorded samples that participate in each vote.
(() => {
  const recording = window.bluefoldRecording
  const scorer = window.bluefoldExperiment
  if (!recording || !scorer) return

  const field = id => document.getElementById(id)
  const replay = field("vote-replay")
  const labels = { Fixed: "fixed", Regressed: "new errors", Correct: "still right", Missed: "still wrong" }

  function render() {
    const order = replay.querySelector("input:checked").value
    const cases = recording.cases.map(row => ({
      ...row, samples: Array.from(order, n => row.samples[Number(n) - 1])
    }))
    const { rows, after, met } = scorer.score({ cases }, 3)
    field("total").textContent = after.pass + "/" + rows.length + " correct"
    field("goal").textContent = met ? "Goal met" : "Goal missed"
    field("goal").className = met ? "fixed" : "regressed"
    field("marks").replaceChildren(...rows.map(row => {
      const mark = document.createElement("span")
      mark.className = row.change.toLowerCase()
      mark.textContent = row.id.slice(1)
      return mark
    }))
    field("changes").replaceChildren(...Object.entries(labels).map(([change, label]) => {
      const count = rows.filter(row => row.change === change).length
      const item = document.createElement("span")
      item.className = change.toLowerCase()
      item.textContent = count + " " + (change === "Regressed" && count === 1 ? "new error" : label)
      return item
    }))
    field("tokens").textContent = after.totalTokens.toLocaleString("en-US")

    const jacket = rows.find(row => row.id === "Q08")
    const draws = jacket.draws.map(draw => draw.answer ?? "unparsed")
    field("tie-detail").textContent = `Votes in order — ${draws.join(", ")}. ` +
      `${jacket.answer} won the tie because it appeared first. The baseline answered ${jacket.greedy.answer}.`
  }
  render()
  replay.addEventListener("change", render)
  field("fallback").hidden = true
  replay.hidden = false
})()
