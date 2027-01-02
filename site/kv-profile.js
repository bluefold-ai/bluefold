// All measurements and the recorded token-12 example are also readable without JavaScript.
(() => {
  const study = document.querySelector("#cuda-profile")
  const path = study.querySelector(".gpu-path")
  const stages = [...path.querySelectorAll("button")]
  const panels = stages.map(button => document.getElementById(button.getAttribute("aria-controls")))
  const next = study.querySelector(".trace-next")
  let current = 0

  function show(index, advance) {
    current = index
    stages.forEach((button, i) => {
      if (index === i) button.setAttribute("aria-current", "step")
      else button.removeAttribute("aria-current")
      panels[i].hidden = i !== index
    })
    next.textContent = index === stages.length - 1 ? "Back to framework" : "Next · " + stages[index + 1].textContent
    if (advance) {
      const title = panels[index].querySelector("h3")
      title.tabIndex = -1
      title.focus({ preventScroll: true })
      if (title.getBoundingClientRect().top < 70 || title.getBoundingClientRect().top > innerHeight * 0.6) {
        study.querySelector(".gpu-inspector").scrollIntoView({ block: "start" })
      }
    }
  }

  stages.forEach((button, i) => button.addEventListener("click", () => show(i, true)))
  next.addEventListener("click", () => show((current + 1) % stages.length, true))
  show(0, false)
  path.hidden = next.hidden = false

  const ids = ["copy-one", "copy-two", "attn-us"]
  const token = study.querySelector("#kv-token")
  const capture = JSON.parse(token.dataset.trace)
  const update = () => {
    const n = token.valueAsNumber
    const durations = capture[n - 2]
    study.querySelector("#token-value").value = n
    study.querySelector("#kv-shape").textContent = "[4, 2, 6, " + (4096 + n - 1) + ", 128]"
    ids.forEach((id, i) => {
      document.getElementById(id).textContent = (durations[i] / 1000).toFixed(3) + " µs"
    })
  }
  token.addEventListener("input", update)
  update()
  token.parentElement.hidden = false
})()
