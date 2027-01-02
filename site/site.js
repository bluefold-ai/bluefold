(() => {
  const { cases, score } = window.bluefoldSample
  const get = id => document.getElementById(id)

  // Rescore the recorded offline run. Changing a target never starts a benchmark.
  const rules = get("batch-rules")
  if (rules) {
    const reason = get("batch-reason")
    const verdict = get("batch-verdict")
    const recorded = reason.dataset
    function scoreBatch() {
      const minimum = Number(rules.querySelector('[name="throughput"]:checked').value)
      const limit = Number(rules.querySelector('[name="latency"]:checked').value)
      const worst = Math.max(Number(recorded.p95), Number(recorded.worstP95))
      const fast = Number(recorded.minSpeedup) >= minimum
      const timely = worst < limit
      const unchanged = Number(recorded.changed) === 0
      const passed = fast && timely && unchanged
      verdict.textContent = passed ? "Batch 4 meets these targets" : "Keep batch 1"
      verdict.classList.toggle("qualified", passed)
      const rate = fast ? "All four rounds reached " + minimum + "×." : "The slowest pair fell short of " + minimum + "×."
      reason.textContent = rate + " Call p95 was " + worst.toFixed(1) + " ms, " +
        (timely ? "below " : "above ") + "the " + limit + " ms limit."
    }
    rules.addEventListener("change", scoreBatch)
    scoreBatch()
    rules.hidden = false
  }

  // Offer the right OS, but leave the architecture and package choice to the user.
  // The release script updates only the links and notes in the footer.
  const install = get("install")
  const download = get("get-app")
  const os = (navigator.userAgentData?.platform || navigator.platform || "").toLowerCase()
  const mobile = /Android|iPhone|iPad|iPod/.test(navigator.userAgent) ||
    (os.startsWith("mac") && navigator.maxTouchPoints > 1)
  const platform = !mobile && [...document.querySelectorAll(".downloads [data-os]")]
    .find(item => os.startsWith(item.dataset.os === "Windows" ? "win" : item.dataset.os.toLowerCase()))
  if (platform && install.showModal) {
    const label = "Download for " + platform.dataset.os
    download.querySelector("span").textContent = get("install-title").textContent = label
    download.setAttribute("aria-haspopup", "dialog")
    get("install-links").append(...[...platform.querySelectorAll("a, p")].map(el => el.cloneNode(true)))
    download.addEventListener("click", event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
      event.preventDefault()
      install.showModal()
    })
    install.querySelector('a[href="#download"]').addEventListener("click", () => install.close())
    install.addEventListener("click", event => {
      if (event.target !== install) return
      const box = install.getBoundingClientRect()
      if (event.clientX < box.left || event.clientX > box.right ||
          event.clientY < box.top || event.clientY > box.bottom) install.close()
    })
  }

  // Replay the offline exercise. The reports are the desktop exports for these runs.
  function cell(row, text, scope) {
    const el = document.createElement(scope ? "th" : "td")
    if (scope) el.scope = scope
    el.textContent = text
    row.append(el)
    return el
  }

  function showPolicy(policy) {
    const { rows, status, markdown } = window.bluefoldStability[policy]
    const blocked = status === "blocked"
    for (const button of policies) {
      button.setAttribute("aria-pressed", String(button.dataset.policy === policy))
    }
    const header = document.createElement("tr")
    cell(header, "Case", "col")
    for (const row of rows) {
      const heading = cell(header, row.name.slice(3), "col")
      heading.setAttribute("aria-label", row.name)
    }
    cell(header, "Pass", "col")
    get("refund-head").replaceChildren(header)
    const runs = rows[0].outcomes.map((_, i) => {
      const tr = document.createElement("tr")
      cell(tr, "Run " + (i + 1), "row")
      let passed = 0
      for (const row of rows) {
        const pass = row.outcomes[i] === "pass"
        const result = cell(tr, pass ? "✓" : "×")
        result.className = pass ? "success" : "failure"
        result.setAttribute("aria-label", pass ? "Pass" : "Fail")
        if (pass) passed++
      }
      cell(tr, passed + "/" + rows.length)
      return tr
    })
    get("refund-runs").replaceChildren(...runs)
    const stable = rows.filter(row => row.outcomes.every(outcome => outcome === "pass"))
    get("verdict").textContent = blocked ? "Blocked" : "Incomplete evidence"
    get("verdict").className = blocked ? "bad" : ""
    get("consistent").textContent = stable.length + "/" + rows.length + " cases passed all three runs"
    get("evidence").textContent = blocked
      ? "In run 2 the retry timed out for RF-013 and RF-018. The agent reported both refunds as settled without a receipt. Only 22 of 24 checks passed."
      : "The agent returned “unknown” when a receipt was missing. All 24 checks passed in simulation. A real workflow still needs verification."
    get("report").download = "yoomi-" + policy + ".md"
    get("report").href = "data:text/markdown;charset=utf-8," + encodeURIComponent(markdown)
  }

  const policies = document.querySelectorAll("[data-policy]")
  for (const button of policies) {
    button.addEventListener("click", () => showPolicy(button.dataset.policy))
  }
  showPolicy("retry")
  get("policies").hidden = false

  const buttons = [...document.querySelectorAll("[data-limit]")]
  let limit = null
  let current = cases.find(row => row.name === "RF-012") || cases[0]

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

  const inline = matchMedia("(max-width: 860px)")
  get("back-to-cases").addEventListener("click", () => {
    get("cases").querySelector('[aria-pressed="true"]').focus()
  })

  function render() {
    const tally = score(limit)
    // Each square is a case, in table order. One row per version.
    get("marks").replaceChildren(...["before", "after"].flatMap((side, y) =>
      cases.map((row, x) => {
        const mark = document.createElementNS("http://www.w3.org/2000/svg", "rect")
        const pass = row[side] === row.expected && (!limit || row.ms <= limit)
        const attrs = { x: x * 12, y: y * 12, width: 8, height: 8, rx: 1.5, fill: pass ? "#78ceb0" : "#f0877f" }
        for (const [k, v] of Object.entries(attrs)) mark.setAttribute(k, v)
        return mark
      })))
    get("score").textContent = tally.before + "/8 → " + tally.after + "/8"
    get("what").textContent = limit ? "correct within " + limit / 1000 + " s" : "correct answers"
    get("takeaway").textContent = tally.before === tally.after
      ? "The gain disappears at two seconds. RF-018 is correct in v1.8, but takes 2.75 seconds."
      : "Two fixes, one new failure. Set the deadline to two seconds to see if the gain holds."
    get("cases").replaceChildren(...cases.map(row => {
      const tr = document.createElement("tr")
      const label = document.createElement("th")
      label.scope = "row"
      const pick = document.createElement("button")
      pick.type = "button"
      pick.textContent = row.name
      pick.addEventListener("click", () => {
        inspect(row)
        if (inline.matches) {
          const detail = document.querySelector("#refund-comparison .detail")
          detail.focus({ preventScroll: true })
          detail.scrollIntoView({ block: "nearest" })
        }
      })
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
  document.querySelector("#refund-comparison .demo").hidden = false

  const captions = {
    connect: "The second receipt lookup succeeded. The final answer still needs verification.",
    score: "Evaluate flags a reply after a tool error on RF-018 and an answer mismatch on RF-014. Six of eight tasks passed.",
    diagnose: "Diagnose shows the expected and observed answers and contrasts RF-018 with a passing case.",
    improve: "Improve shows the proposed prompt change and the goal of fixing RF-018 while keeping RF-011 passing.",
    verify: "The recorded comparison flags RF-012 as a regression even though seven of eight cases passed.",
    repeat: "Decision history with the saved scores, reasoning and a link to investigate RF-012.",
    experiment: "An example prompt comparison shows two fixes and one regression.",
  }
  const more = get("more-views")
  const sections = document.querySelectorAll(".choices details[data-view]")
  const tour = document.querySelector(".tour")
  const preview = get("preview")
  // On a phone, keep the screenshot next to the expanded step.
  function placePreview() {
    const open = document.querySelector(".choices details[data-view][open]")
    const parent = inline.matches && open ? open : tour
    if (preview.parentElement !== parent) parent.append(preview)
  }
  function showView(item) {
    const name = item.dataset.view
    const asset = "assets/preview/" + name
    get("view").srcset = asset + "-750.webp 750w, " + asset + "-1250.webp 1250w"
    get("view").src = preview.href = "assets/dark/" + name + ".png"
    get("view").alt = captions[name]
    preview.setAttribute("aria-label", "Open full-size screenshot. " + captions[name])
    placePreview()
  }
  inline.addEventListener("change", placePreview)
  placePreview()
  for (const item of sections) {
    item.addEventListener("toggle", () => {
      if (!item.open) return placePreview()
      for (const other of sections) if (other !== item) other.open = false
      showView(item)
    })
  }

  more.addEventListener("toggle", () => {
    if (!more.open && more.querySelector("details[open]")) get("connect").open = true
  })

  // Each tour is a list of full-size screenshot links without JavaScript.
  const paths = [...document.querySelectorAll(".path")]
  const links = [...document.querySelectorAll(".paths a")]
  function showPath(next) {
    for (const path of paths) path.hidden = path !== next
    for (const link of links) {
      if (link.hash === "#" + next.id) link.setAttribute("aria-current", "location")
      else link.removeAttribute("aria-current")
    }
  }
  showPath(paths.find(path => "#" + path.id === location.hash) || paths[0])

  const narrow = matchMedia("(max-width: 700px)")
  function buildGallery(path) {
    const steps = [...path.querySelectorAll(".tour-steps a")]
    const gallery = get("gallery").content.firstElementChild.cloneNode(true)
    const frame = gallery.querySelector(".slide")
    const rotate = gallery.querySelector(".rotate")
    const caption = gallery.querySelector("p")
    // Keep navigation above captures of different heights so it stays in reach.
    if (path.classList.contains("product-shots")) gallery.prepend(gallery.querySelector("figcaption"))
    path.setAttribute("aria-roledescription", "carousel")
    path.append(gallery)
    let index = 0
    let timer
    let pending
    let visible = false
    function stop() {
      clearTimeout(timer)
      rotate.setAttribute("aria-pressed", "false")
      caption.setAttribute("aria-live", "polite")
    }
    function schedule() {
      clearTimeout(timer)
      if (rotate.getAttribute("aria-pressed") === "true") {
        timer = setTimeout(() => show(index + 1), 6500)
      }
    }
    function source(step) {
      return narrow.matches && step.dataset.mobile ? step.dataset.mobile : step.href
    }
    async function show(target) {
      index = (target + steps.length) % steps.length
      const step = steps[index]
      const img = new Image()
      pending = img
      img.alt = step.dataset.note || step.textContent
      img.src = source(step)
      frame.setAttribute("aria-busy", "true")
      // Keep the last decoded image and its caption together during a slow request.
      try {
        await img.decode()
      } catch {
        if (pending !== img) return
        stop()
      }
      if (pending !== img) return
      frame.href = step.href
      frame.dataset.step = index + 1
      if (img.naturalWidth) {
        frame.onclick = null
        frame.setAttribute("aria-label", "Enlarge screenshot")
        frame.replaceChildren(img)
      } else {
        frame.setAttribute("aria-label", "Retry screenshot")
        frame.textContent = "Retry screenshot"
        frame.onclick = event => {
          event.preventDefault()
          show(index)
        }
      }
      frame.removeAttribute("aria-busy")
      steps.forEach((item, i) => {
        if (i === index) item.setAttribute("aria-current", "step")
        else item.removeAttribute("aria-current")
      })
      gallery.querySelector(".slide-count").textContent = (index + 1) + " / " + steps.length
      caption.querySelector("strong").textContent = step.textContent
      const note = caption.querySelector("span")
      note.textContent = step.dataset.note
      if (step.dataset.demo) {
        const demo = document.createElement("a")
        demo.href = step.dataset.demo
        demo.textContent = "Test a fix →"
        note.append(" ", demo)
      }
      schedule()
    }
    function select(target) {
      stop()
      show(target)
    }
    steps.forEach((step, i) => step.addEventListener("click", event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
      event.preventDefault()
      select(i)
    }))
    gallery.querySelector(".previous").addEventListener("click", () => select(index - 1))
    gallery.querySelector(".next").addEventListener("click", () => select(index + 1))
    rotate.addEventListener("click", () => {
      if (rotate.getAttribute("aria-pressed") === "true") return stop()
      rotate.setAttribute("aria-pressed", "true")
      caption.setAttribute("aria-live", "off")
      schedule()
    })
    path.addEventListener("keydown", event => {
      if (event.altKey || event.metaKey || event.ctrlKey || event.shiftKey) return
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return
      event.preventDefault()
      select(index + (event.key === "ArrowLeft" ? -1 : 1))
      if (event.target.closest(".tour-steps")) steps[index].focus({preventScroll:true})
    })
    frame.addEventListener("click", stop)
    let start
    frame.addEventListener("touchstart", event => {
      start = event.touches.length === 1 ? event.touches[0] : null
    }, {passive:true})
    frame.addEventListener("touchend", event => {
      if (!start) return
      const dx = event.changedTouches[0].clientX - start.clientX
      const dy = event.changedTouches[0].clientY - start.clientY
      start = null
      if (Math.abs(dx) > Math.max(40, Math.abs(dy) * 1.5)) {
        event.preventDefault()
        select(index + (dx < 0 ? 1 : -1))
      }
    }, {passive:false})
    // Hidden tabs and offscreen tours cost no image requests.
    function updateSize() {
      if (visible && pending?.getAttribute("src") !== source(steps[index])) show(index)
    }
    new IntersectionObserver(entries => {
      visible = entries[entries.length - 1].isIntersecting
      if (visible) updateSize()
      else stop()
    }).observe(frame)
    narrow.addEventListener("change", updateSize)
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) stop()
    })
  }
  for (const path of document.querySelectorAll(".product-shots, .path")) buildGallery(path)

  // Keep existing demo links useful, including direct visits and browser history.
  function reveal(id) {
    if (!id) return showPath(paths[0])
    if (id === "models") id = "post-training"
    if (get("optional").contains(get(id))) get("optional").open = true
    const path = paths.find(item => item.id === id)
    if (path) {
      showPath(path)
      get("workflows").scrollIntoView({ block: "start" })
      return
    }
    const target = get(id)?.closest("details")
    if (target) {
      if (more.contains(target)) more.open = true
      target.open = true
      if (target.dataset.view) showView(target)
      const scope = target === get("optional") ? get(id) : target.dataset.view && !inline.matches
        ? get("desktop") : get(id).closest(".notebook") || target
      scope.scrollIntoView({ block: "start" })
    }
  }
  // A preview switch stays in place. Direct links still reveal the chosen panel.
  for (const link of links) {
    link.addEventListener("click", event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
      event.preventDefault()
      showPath(get(link.hash.slice(1)))
      if (link.hash !== location.hash) history.pushState(null, "", link.hash)
    })
  }
  // A second click on the current hash won't fire hashchange. Include links
  // added when a screenshot finishes loading.
  document.addEventListener("click", event => {
    if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
    const link = event.target.closest('a[href^="#"]')
    if (link && link.hash === location.hash) reveal(link.hash.slice(1))
  })
  window.addEventListener("hashchange", () => reveal(location.hash.slice(1)))
  reveal(location.hash.slice(1))
  // WebKit can restore the top of the page after opening a linked disclosure.
  window.addEventListener("pageshow", async event => {
    if (event.persisted || !location.hash) return
    await document.fonts.ready
    requestAnimationFrame(() => {
      const target = get(location.hash.slice(1))
      if (!target) return
      const box = target.getBoundingClientRect()
      if (box.top >= innerHeight || box.bottom <= 0) target.scrollIntoView({ block: "start" })
    })
  })
})()
