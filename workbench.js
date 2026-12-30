// The same simulated SFT run as Post-training → Analyze training → Explore example.
(() => {
  const training = [2.25, 1.86, 1.55, 1.31, 1.15, 1.02, 0.91, 0.84, 0.76, 0.70, 0.61, 0.55, 0.48]
  const validation = [2.30, 1.45, 1.07, 1.12, 1.26]
  const notes = [
    "This is the starting point for both losses.",
    "Both losses are falling. Check the next reading.",
    "Validation loss reaches its low at step 60.",
    "Training loss falls, but validation loss rises.",
    "Validation loss rose from 1.07 to 1.26 after step 60.",
  ]
  const get = id => document.getElementById(id)
  const plot = get("loss-plot")
  const input = plot.querySelector("input")
  const chart = plot.querySelector("svg")
  function draw(tag, attrs) {
    const item = document.createElementNS(chart.namespaceURI, tag)
    for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, value)
    chart.append(item)
    return item
  }
  const x = step => 40 + step * 3.8
  const y = value => 181 - value * 72
  for (const value of [0.5, 1, 1.5, 2]) {
    draw("line", { x1: 40, x2: 496, y1: y(value), y2: y(value), stroke: "#2b343d" })
    draw("text", { x: 0, y: y(value) + 4 }).textContent = value.toFixed(1)
  }
  const points = (values, stride) => values.map((value, i) => x(i * stride) + "," + y(value))
  const train = points(training, 10)
  const valid = points(validation, 30)
  draw("polygon", { points: [...train, "496,168", "40,168"].join(" "), fill: "url(#under-loss)" })
  // Only shade the gap AFTER the lowest measured validation loss.
  draw("polygon", { points: valid.slice(2).concat(train.slice(6).reverse()).join(" "), fill: "url(#loss-gap)" })
  const marker = draw("line", { y1: 4, y2: 171, stroke: "#aabaca", "stroke-dasharray": "4 4" })
  function series(line, color) {
    draw("polyline", { points: line.join(" "), fill: "none", stroke: color, "stroke-width": 2.6, "stroke-linejoin": "round" })
    for (const [index, position] of line.entries()) {
      if (line === train && index % 3 !== 0) continue
      const [cx, cy] = position.split(",")
      draw("circle", { cx, cy, r: 3.5, fill: "var(--chart)", stroke: color, "stroke-width": 2 })
    }
  }
  series(train, "var(--blue)")
  series(valid, "var(--good)")
  const dots = ["var(--blue)", "var(--good)"].map(fill => draw("circle", {
    r: 5.8, fill, stroke: "var(--chart)", "stroke-width": 1.8,
  }))
  function finding(title, note) {
    get("finding-title").textContent = title
    get("loss-note").textContent = note
  }
  function inspect() {
    const step = Number(input.value)
    const index = step / 30
    const values = [training[step / 10], validation[index]]
    marker.setAttribute("x1", x(step))
    marker.setAttribute("x2", x(step))
    input.setAttribute("aria-valuetext", "Step " + step + ", training loss " + values[0] + ", validation loss " + values[1])
    dots.forEach((dot, i) => {
      dot.setAttribute("cx", x(step))
      dot.setAttribute("cy", y(values[i]))
    })
    get("loss-train").textContent = values[0].toFixed(2)
    get("loss-valid").textContent = values[1].toFixed(2)
    finding(index < 2 ? "Keep tracking both losses" : "Try a shorter run", notes[index])
    Array.from(get("loss-ticks").children).forEach((tick, i) => tick.classList.toggle("selected", i === index))
  }
  input.addEventListener("input", inspect)
  plot.hidden = false
  inspect()

  // training_comparison_example, in RF-001…RF-040 order. These are independent
  // training schedules on practice cases, not checkpoints of the curve above.
  const receipts = {
    120: "1111111111111111111111111111110000000000",
    60: "1111111111111111111111111111101111100000",
    90: "1111111111111111111111111111111110000000",
  }
  const results = get("trial-results")
  const next = get("trial-next")
  const nextText = next.querySelector("span")
  function row(steps) {
    const values = receipts[steps]
    const matches = Array.from(values).filter(pass => pass === "1").length
    const label = document.createElement("div")
    const title = document.createElement("strong")
    const score = document.createElement("b")
    title.textContent = steps + " steps" + (steps === 120 ? " · baseline" : "")
    score.textContent = matches + " / " + values.length
    label.append(title, score)
    const strip = document.createElement("div")
    strip.className = "receipts"
    strip.setAttribute("aria-hidden", "true")
    for (const [i, pass] of Array.from(values).entries()) {
      const cell = document.createElement("i")
      const previous = receipts[120][i]
      if (pass === "1") cell.className = previous === "1" ? "correct" : "fixed"
      else if (previous === "1") cell.className = "regressed"
      strip.append(cell)
    }
    results.append(label, strip)
  }
  let trial = 0
  next.addEventListener("click", () => {
    trial = (trial + 1) % 3
    get("curve-panel").hidden = trial !== 0
    get("trial-panel").hidden = trial === 0
    get("trial-panel").classList.toggle("complete", trial === 2)
    results.replaceChildren()
    if (!trial) {
      input.value = 60
      inspect()
      nextText.textContent = "Compare runs"
      return
    }
    row(120)
    row(60)
    if (trial === 2) row(90)
    if (trial === 1) {
      get("trial-case").textContent = "RF-030 was pending. The 60-step run called it settled."
      finding("5 fixes, 1 new error", "Try 90 steps on the same receipts.")
      nextText.textContent = "Try 90 steps"
    } else {
      get("trial-case").textContent = "The 90-step run kept all 30 correct answers, including RF-030."
      finding("3 fixes, no new errors", "Verify 90 steps on fresh receipts.")
      nextText.textContent = "Replay"
    }
  })
  next.hidden = false

  // Illustrative totals, not a new measurement of end-to-end serving time.
  const requests = get("requests")
  const timings = requests.closest(".timings")
  const { prefill, reuse, build } = timings.dataset
  const display = ms => ms.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + " ms"
  function compare() {
    const n = Number(requests.value)
    const full = n * prefill
    const cached = Number(build) + n * reuse
    const scale = 100 / Math.max(full, cached)
    get("count").value = String(n)
    get("full-time").textContent = display(full)
    get("cache-time").textContent = display(cached)
    get("full-bar").style.width = full * scale + "%"
    get("build-bar").style.width = build * scale + "%"
    get("reuse-bar").style.width = n * reuse * scale + "%"
    get("estimate").textContent = "With " + n + (n === 1 ? " request" : " requests") +
      ", caching " + (full > cached ? "saves " : "adds ") + display(Math.abs(full - cached)) + "."
  }
  requests.addEventListener("input", compare)
  compare()
  timings.hidden = false
})()
