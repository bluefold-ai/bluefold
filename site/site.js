(() => {
  const { cases, score } = window.bluefoldSample
  const get = id => document.getElementById(id)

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

  const paths = [...document.querySelectorAll(".path")]
  const links = [...document.querySelectorAll(".paths a")]
  const playback = get("playback")
  const motion = matchMedia("(prefers-reduced-motion: reduce)")
  const narration = {
    inference: [
      [0, "Compare serving speeds", "Yoomi compares BF16 and INT4 on eight simulated refunds."],
      [4, "Find the wrong answer", "INT4 is faster, but it calls a completed refund “pending.”"],
      [8.6, "Trace late replies", "Two BF16 replies miss 250 ms. Most of that time goes into waiting for the first token."],
      [13.3, "Test concurrency 3", "BF16 meets the deadline at concurrency 2 and misses twice at 4. Yoomi tests 3."],
      [17, "Verify all eight replies", "All eight answers are correct and on time. Goodput rises from 12.50 to 14.29 per second."],
    ],
    "post-training": [
      [0, "Inspect the training run", "Yoomi inspects a simulated fine-tuning run for signs of overfitting."],
      [3.1, "Compare loss curves", "From step 60 to 120, training loss falls while validation loss climbs."],
      [9.1, "Check step 60", "Yoomi checks both readings at the same steps. Step 60 has the lower validation loss."],
    ],
    profiling: [
      [0, "Open a vLLM report", "Inspect four simulated requests from a detailed vLLM benchmark export."],
      [5, "Set two timing limits", "Only one request is confirmed within both limits of 400 ms total and 70 ms per output token."],
      [10, "Check the first token", "Request 4 took 350 ms to produce its only token. Time per subsequent token is unavailable."],
      [15, "Trace the server queue", "The server reports 280 ms in its queue. This timing report alone cannot tell you whether the answer was correct."],
    ],
    example: [
      [0, "Replay both lookups", "Yoomi replays a simulated refund. Both lookups fail, yet the agent reports success."],
      [6.5, "Test a fallback rule", "Yoomi tests a rule to return “unknown” when the receipt is missing."],
      [10.8, "Rerun the same cases", "The revised agent faces the same eight cases in three simulated rounds."],
      [13.6, "Review the evidence", "All 24 checks pass. Yoomi still flags the limited evidence."],
    ],
  }
  // Keep the chapter controls and captions on the same timeline.
  const chapters = new Map()
  const pickers = new Map()
  function markChapter(path, index) {
    pickers.get(path).selectedIndex = index
    chapters.get(path).forEach((button, i) => {
      if (index === i) button.setAttribute("aria-current", "step")
      else button.removeAttribute("aria-current")
    })
  }
  function buildChapters(path, video) {
    const picker = document.createElement("select")
    picker.className = "chapter-picker"
    picker.setAttribute("aria-label", "Jump to a demo step")
    pickers.set(path, picker)
    const list = document.createElement("ol")
    list.className = "chapters"
    list.setAttribute("aria-label", "Jump to a step in the demo")
    chapters.set(path, narration[path.id].map(([start, label]) => {
      const item = document.createElement("li")
      const button = document.createElement("button")
      button.type = "button"
      const time = document.createElement("span")
      time.textContent = "0:" + String(Math.floor(start)).padStart(2, "0")
      button.append(time, label)
      picker.add(new Option(time.textContent + "  " + label))
      button.addEventListener("click", () => {
        // A reduced-motion visitor may seek before the first frame has loaded.
        if (!video.readyState) video.preload = "auto"
        video.currentTime = start
        if (path.id === "example") return updateAgentFrame()
        updateFrame(path)
        // Respect a paused recording when someone is inspecting individual frames.
        syncPlayback()
      })
      item.append(button)
      list.append(item)
      return button
    }))
    path.querySelector(".case-copy").append(list)
    picker.addEventListener("change", () => chapters.get(path)[picker.selectedIndex].click())
    path.querySelector(".screen").after(picker)
  }
  function loadPoster(video) {
    if (!video.poster) video.poster = video.dataset.poster
  }
  // The optional Agent walkthrough loads only when its section is open.
  const agent = get("example")
  const agentVideo = agent.querySelector("video")
  const agentCaption = document.createElement("p")
  function updateAgentFrame() {
    const index = narration.example.findLastIndex(([start]) => start <= agentVideo.currentTime)
    agentCaption.textContent = narration.example[index][2]
    markChapter(agent, index)
  }
  buildChapters(agent, agentVideo)
  agent.querySelector(".screen").append(agentCaption)
  agentVideo.addEventListener("timeupdate", updateAgentFrame)
  function syncAgent() {
    if (get("optional").open) loadPoster(agentVideo)
    else agentVideo.pause()
  }
  get("optional").addEventListener("toggle", syncAgent)
  syncAgent()
  updateAgentFrame()
  const connection = navigator.connection
  let savingData = connection?.saveData
  let active, visible = false, paused = motion.matches || !!savingData
  function syncPlayback() {
    const video = active.querySelector("video")
    const playing = !paused && visible && !document.hidden && !video.ended && !video.error
    const label = video.ended ? "Replay" : playing ? "Pause" : "Play demo"
    playback.setAttribute("aria-label", label)
    playback.querySelector("span").textContent = label
    playback.querySelector("path").setAttribute("d", playing ? "M4 2h3v12H4zM10 2h3v12h-3z" : "M4 2v12l10-6z")
    if (!playing) return video.pause()
    video.play().catch(() => {
      if (active.querySelector("video") !== video || !visible || document.hidden || !video.paused) return
      paused = true
      syncPlayback()
    })
  }
  // The tabs can be in view while the entire recording is below the fold.
  const screenObserver = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.target !== active.querySelector(".screen")) continue
      visible = entry.intersectionRatio >= 0.4
      syncPlayback()
    }
  }, { threshold: 0.4 })
  function updateFrame(path) {
    if (path !== active) return
    const video = path.querySelector("video")
    // Start phone playback on the task, then bring the evidence pane into view.
    if (path.id === "inference") path.classList.toggle("task", !motion.matches && video.currentTime < 1.9)
    const cues = narration[path.id]
    const index = cues.findLastIndex(([start]) => start <= video.currentTime)
    const caption = cues[index][2]
    if (get("commentary").textContent !== caption) {
      get("commentary").textContent = caption
      markChapter(path, index)
    }
    const value = video.duration ? video.currentTime / video.duration : 0
    links[paths.indexOf(path)].style.setProperty("--played", value * 100 + "%")
  }
  function showPath(next) {
    for (const path of paths) {
      path.hidden = path !== next
      if (path.hidden) path.querySelector("video").pause()
    }
    for (const link of links) {
      if (link.hash === "#" + next.id) link.setAttribute("aria-current", "location")
      else link.removeAttribute("aria-current")
    }
    const video = next.querySelector("video")
    loadPoster(video)
    if (video.currentTime) video.currentTime = 0
    if (active !== next) {
      active = next
      visible = false
      screenObserver.disconnect()
      screenObserver.observe(next.querySelector(".screen"))
    }
    get("film-link").href = video.src
    get("film-link").setAttribute("aria-label", "Open " + links[paths.indexOf(next)].textContent + " recording")
    updateFrame(next)
    syncPlayback()
  }
  for (const path of paths) {
    const video = path.querySelector("video")
    buildChapters(path, video)
    video.addEventListener("timeupdate", () => updateFrame(path))
    for (const event of ["ended", "error"]) {
      video.addEventListener(event, () => {
        if (path === active) syncPlayback()
      })
    }
  }
  showPath(paths.find(path => "#" + path.id === location.hash) || paths[0])
  playback.hidden = false
  playback.addEventListener("click", () => {
    const video = active.querySelector("video")
    paused = !video.paused && !video.error
    if (!paused) {
      if (video.error) video.load()
      if (video.ended) video.currentTime = 0
      if (!visible) active.querySelector(".screen").scrollIntoView({ block: "center" })
    }
    syncPlayback()
  })
  function updatePreferences() {
    paused = motion.matches || !!savingData
    updateFrame(active)
    syncPlayback()
  }
  motion.addEventListener("change", updatePreferences)
  connection?.addEventListener?.("change", () => {
    // A network speed change must not undo a manual pause.
    if (savingData === connection.saveData) return
    savingData = connection.saveData
    updatePreferences()
  })
  document.addEventListener("visibilitychange", syncPlayback)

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
  document.querySelector(".watch").addEventListener("click", event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
    paused = false
  })
  // A preview switch stays in place. Direct links still reveal the chosen panel.
  for (const link of links) {
    link.addEventListener("click", event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
      event.preventDefault()
      showPath(get(link.hash.slice(1)))
      if (link.hash !== location.hash) history.pushState(null, "", link.hash)
    })
  }
  for (const link of document.querySelectorAll('a[href^="#"]')) {
    if (links.includes(link)) continue
    link.addEventListener("click", () => {
      if (link.hash === location.hash) reveal(link.hash.slice(1))
    })
  }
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
