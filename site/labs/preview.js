// These previews use the same recorded samples and labelled prompts as the full Labs pages.
(() => {
  const get = id => document.getElementById(id)
  const number = value => value.toLocaleString("en-US")

  function segmented(panel, update) {
    const group = get(panel).querySelector(".knob")
    const buttons = group.querySelectorAll("button")
    for (const button of buttons) {
      button.addEventListener("click", () => {
        for (const item of buttons) item.setAttribute("aria-pressed", String(item === button))
        update(button)
      })
    }
    update(buttons[0])
    group.hidden = false
  }

  // One Tab stop per chart. Arrow keys follow the rendered columns on each screen.
  function keyboardGrid(grid) {
    grid.addEventListener("keydown", event => {
      if (!event.target.matches("button") || event.altKey || event.metaKey || event.ctrlKey) return
      const cells = [...grid.children]
      const columns = getComputedStyle(grid).gridTemplateColumns.split(" ").length
      const i = cells.indexOf(event.target)
      const next = {
        ArrowLeft: i - 1, ArrowRight: i + 1, ArrowUp: i - columns, ArrowDown: i + columns,
        Home: 0, End: cells.length - 1
      }[event.key]
      if (!Number.isInteger(next)) return
      event.preventDefault()
      const cell = cells[(next + cells.length) % cells.length]
      cell.focus()
      cell.click()
    })
  }

  function inference(study, experiment) {
    let k = 3
    let reverse = false
    let index = 7
    let result
    const chart = get("token-chart")
    const bars = study.cases.map((item, i) => {
      const button = document.createElement("button")
      button.innerHTML = '<i></i><i></i><span></span>'
      button.lastElementChild.textContent = item.id.slice(1)
      button.addEventListener("click", () => select(i))
      chart.append(button)
      return button
    })
    keyboardGrid(chart)
    function select(next) {
      index = (next + bars.length) % bars.length
      bars.forEach((button, i) => {
        button.tabIndex = i === index ? 0 : -1
        button.setAttribute("aria-pressed", String(i === index))
      })
      for (const line of get("accuracy-grid").children) {
        line.querySelectorAll("i").forEach((cell, i) => cell.classList.toggle("active", i === index))
      }
      const row = result.rows[index]
      const answer = experiment.show(row.answer)
      get("question-id").textContent = row.id
      get("vote-question").textContent = row.question
      get("vote-answers").textContent = [
        number(row.tokens) + " tokens",
        "Samples " + row.answers.map(experiment.show).join(", "),
        "Vote " + answer + (row.tied ? " (tie)" : ""),
        "Expected " + row.expected
      ].join("  ·  ")
      // The order table only lists questions whose winning answer changes.
      const anchor = reverse && row.orderChanged ? "#order" : ""
      get("open-vote").href = "paper/?k=" + k + "&q=" + row.id + anchor
    }

    function render() {
      result = experiment.compareBudget(study, k, reverse)
      const { rows, total, baseline, correct, original } = result
      const pct = 100 * (total / baseline - 1)
      get("vote-tokens").textContent = number(total)
      get("vote-delta").textContent = pct === 0 ? "Baseline" :
        Math.abs(pct).toFixed(1) + "% " + (pct < 0 ? "fewer" : "more")
      get("vote-delta").className = pct < 0 ? "fixed" : ""
      get("vote-key").textContent = k + " samples · " + number(total) + " tokens"
      get("vote-key").hidden = k === 5
      get("vote-score").textContent = correct + "/" + rows.length
      const gain = correct - original
      get("vote-change").textContent = gain === 0 ? (k === 5 ? "Baseline" : "Same score")
        : Math.abs(gain) + (gain > 0 ? " more correct" : " fewer correct")
      get("vote-change").className = gain < 0 ? "bad" : gain > 0 ? "fixed" : ""
      const max = Math.max(...rows.flatMap(row => [row.tokens, row.baseline]))
      bars.forEach((bar, i) => {
        const row = rows[i]
        bar.firstElementChild.style.height = 100 * row.baseline / max + "%"
        bar.children[1].hidden = k === 5
        bar.children[1].style.height = 100 * row.tokens / max + "%"
        bar.title = row.id + " · " + number(row.tokens) + " tokens vs. " + number(row.baseline) + " at 5 samples"
        bar.setAttribute("aria-label", bar.title)
      })
      const series = k === 5 ? [true] : [true, false]
      get("accuracy-grid").replaceChildren(...series.map(base => {
        const group = document.createElement("div")
        const label = document.createElement("span")
        label.textContent = (base ? 5 : k) + " samples"
        group.append(label)
        for (const row of rows) {
          const cell = document.createElement("i")
          const pass = base ? row.baselineCorrect : row.correct
          cell.className = pass ? "hit" : "miss"
          cell.textContent = pass ? "✓" : "–"
          cell.title = row.id + (pass ? " correct" : " missed")
          cell.setAttribute("aria-hidden", "true")
          group.append(cell)
        }
        const count = document.createElement("strong")
        count.textContent = (base ? original : correct) + "/" + rows.length
        group.append(count)
        return group
      }))
      get("vote-note").textContent = reverse
        ? "Only the order changed. The first tied answer wins. Reversing the votes costs no extra tokens."
        : k === 3 ? "Both budgets got the same eight questions right. Reverse the sample order to test how much depends on ties."
        : k === 5 ? "Five samples per question is the baseline. Try three to cut token use or seven to see what the extra samples fix."
        : "Two extra samples per question recovered Q07. Check whether that gain survives a change in voting order."
      select(index)
    }

    get("reverse").addEventListener("click", () => {
      reverse = !reverse
      get("reverse").setAttribute("aria-pressed", String(reverse))
      render()
    })
    get("prev-question").addEventListener("click", () => select(index - 1))
    get("next-question").addEventListener("click", () => select(index + 1))
    segmented("vote-preview", button => {
      k = Number(button.dataset.samples)
      render()
    })
    get("reverse").hidden = false
    get("vote-preview").querySelector(".inspect-vote").hidden = false
  }

  function models({ train, test, exactCount, templateCount }) {
    let index = 1
    let masked = false
    function message(id, item) {
      const product = document.createElement("mark")
      product.textContent = masked ? "{item}" : item.product
      get(id).replaceChildren(item.before, product, item.after)
    }
    function render() {
      const example = test[index]
      const count = masked ? templateCount : exactCount
      get("prompt-number").textContent = "Test prompt " + (index + 1) + " of " + test.length
      message("preview-train", train[example.rows[0]])
      message("preview-test", example)
      get("overlap-label").textContent = masked ? "Test prompts sharing a template" : "Exact prompt matches"
      get("overlap-count").textContent = count + "/" + test.length
      get("preview-overlap").textContent = masked
        ? "Every test prompt shares a template with the training set. Try a fresh split with unseen wording."
        : "None of the test prompts match the " + train.length + " training messages exactly. Hide the product names to check for repeated wording."
      get("open-overlap").href = "labs/template-overlap/?row=" + (index + 1) + "&mask=" + Number(masked)
      buttons.forEach((button, i) => {
        const match = masked ? test[i].rows.length > 0 : test[i].exact
        button.tabIndex = index === i ? 0 : -1
        button.classList.toggle("matched", match)
        button.setAttribute("aria-pressed", String(index === i))
        button.setAttribute("aria-label", "Test prompt " + (i + 1) + (match ? ", match" : ", no match"))
      })
    }
    const buttons = test.map((item, i) => {
      const button = document.createElement("button")
      button.textContent = String(i + 1)
      button.addEventListener("click", () => {
        index = i
        render()
      })
      get("split-grid").append(button)
      return button
    })
    keyboardGrid(get("split-grid"))
    segmented("overlap-preview", button => {
      masked = button.dataset.mask === "1"
      render()
    })
  }

  if (window.bluefoldExperiment && window.bluefoldRecording) inference(window.bluefoldRecording, window.bluefoldExperiment)
  if (window.bluefoldTemplateAudit) models(window.bluefoldTemplateAudit)
})()
