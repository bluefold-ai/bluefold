(() => {
  const { train, test, patternCount, exactCount, templateCount } = window.bluefoldTemplateAudit
  const get = id => document.getElementById(id)
  const mask = get("mask")
  const row = get("row")

  function message(id, item) {
    const product = document.createElement("mark")
    product.textContent = mask.checked ? "{item}" : item.product
    get(id).replaceChildren(item.before, product, item.after)
  }

  function inspect(index) {
    row.selectedIndex = index
    const { rows } = test[index]
    get("train-index").textContent = rows[0] + 1
    get("test-index").textContent = index + 1
    message("train-prompt", train[rows[0]])
    message("test-prompt", test[index])
    const team = test[index].response
    get("team").textContent = team[0] + team.slice(1).toLowerCase()
    get("copies").textContent = rows.length + " training rows use this pattern."

    const hits = test.map(item => mask.checked ? item.rows.length > 0 : item.exact)
    get("overlap").textContent = (mask.checked ? templateCount : exactCount) + "/" + test.length
    get("measure").textContent = mask.checked
      ? "test prompts match a training template"
      : "test prompts match a training prompt exactly"
    get("marks").replaceChildren(...hits.map(hit => {
      const mark = document.createElement("span")
      if (hit) mark.className = "hit"
      return mark
    }))
  }

  function select(index) {
    inspect((index + test.length) % test.length)
    if (location.protocol === "file:") return
    const url = new URL(location.href)
    url.searchParams.set("row", row.value)
    if (mask.checked) url.searchParams.set("mask", "1")
    else url.searchParams.delete("mask")
    history.replaceState(null, "", url)
  }

  get("pattern-count").textContent = patternCount
  test.forEach((_, i) => row.add(new Option((i + 1) + " of " + test.length, i + 1)))
  get("previous").onclick = () => select(row.selectedIndex - 1)
  get("next").onclick = () => select(row.selectedIndex + 1)
  row.onchange = mask.onchange = () => select(row.selectedIndex)

  const params = new URLSearchParams(location.search)
  const index = Number(params.get("row")) - 1
  mask.checked = params.get("mask") === "1"
  inspect(test[index] ? index : 1)
  for (const el of document.querySelectorAll(".lab [hidden]")) el.hidden = false
})()
