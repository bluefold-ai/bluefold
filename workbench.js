// The same simulated SFT run as Post-training → Analyze training → Explore example.
(() => {
  const training = [2.25, 1.86, 1.55, 1.31, 1.15, 1.02, 0.91, 0.84, 0.76, 0.70, 0.61, 0.55, 0.48]
  const validation = [2.30, 1.45, 1.07, 1.12, 1.26]
  const notes = [
    "The first readings give you a baseline.",
    "Both losses are falling. Check the next evaluation.",
    "Validation loss reaches its minimum at step 60.",
    "Training loss falls, but validation loss starts rising.",
    "Check answers against step 60 before training longer.",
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
  const y = value => 182 - value * 72
  for (const value of [0.5, 1, 1.5, 2]) {
    draw("line", { x1: 40, x2: 496, y1: y(value), y2: y(value), stroke: "#2a323b" })
    draw("text", { x: 1, y: y(value) + 4 }).textContent = value.toFixed(1)
  }
  function series(values, stride, color) {
    const points = values.map((value, i) => x(i * stride) + "," + y(value)).join(" ")
    draw("polyline", { points, fill: "none", stroke: color, "stroke-width": 2.5, "stroke-linejoin": "round" })
    values.forEach((value, i) => draw("circle", {
      cx: x(i * stride), cy: y(value), r: stride === 30 ? 4 : 2.8,
      fill: "var(--paper)", stroke: color, "stroke-width": 1.8,
    }))
  }
  const marker = draw("line", { y1: 4, y2: 171, stroke: "#94a7bb", "stroke-dasharray": "4 4" })
  series(training, 10, "var(--blue)")
  series(validation, 30, "var(--good)")
  const dots = ["var(--blue)", "var(--good)"].map(fill => draw("circle", {
    r: 5.5, fill, stroke: "var(--paper)", "stroke-width": 1.8,
  }))
  function inspect() {
    const step = Number(input.value)
    const index = step / 30
    const values = [training[step / 10], validation[index]]
    marker.setAttribute("x1", x(step))
    marker.setAttribute("x2", x(step))
    input.setAttribute("aria-valuetext", "Step " + step)
    dots.forEach((dot, i) => {
      dot.setAttribute("cx", x(step))
      dot.setAttribute("cy", y(values[i]))
    })
    get("loss-train").textContent = values[0].toFixed(2)
    get("loss-valid").textContent = values[1].toFixed(2)
    get("loss-note").textContent = notes[index]
    Array.from(get("loss-ticks").children).forEach((tick, i) => tick.classList.toggle("selected", i === index))
  }
  input.addEventListener("input", inspect)
  plot.hidden = false
  inspect()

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
