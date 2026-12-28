// Use the same recording and audit as the full experiments. Keep a static result
// and a working link for each preview if its data is unavailable.
(() => {
  const get = id => document.getElementById(id)

  function controls(id, update) {
    const group = get(id).querySelector(".lab-controls")
    const buttons = group.querySelectorAll("button")
    for (const button of buttons) {
      button.onclick = () => {
        update(button)
        for (const item of buttons) item.setAttribute("aria-pressed", String(item === button))
      }
    }
    update(buttons[0])
    group.hidden = false
  }

  if (window.bluefoldExperiment && window.bluefoldRecording) {
    const study = window.bluefoldRecording
    const notes = {
      3: "Three samples got the same eight questions right as five, using 6,947 fewer tokens.",
      5: "Five samples got the same eight questions right as three, using 6,947 more tokens.",
      7: "Seven samples fixed Q07, using 6,947 more tokens than five."
    }
    controls("vote-preview", button => {
      const k = Number(button.dataset.samples)
      const { after, rows } = window.bluefoldExperiment.score(study, k)
      get("vote-tokens").textContent = after.totalTokens.toLocaleString("en-US")
      get("vote-score").textContent = after.pass + "/" + rows.length
      get("vote-grid").replaceChildren(...rows.map(row => {
        const mark = document.createElement("span")
        if (row.after) mark.className = "correct"
        mark.title = row.id + (row.after ? " correct" : " missed")
        return mark
      }))
      get("vote-note").textContent = notes[k]
      get("open-vote").href = "paper/?k=" + k + (k === 7 ? "&q=Q07" : "&q=Q08")
    })
  }

  if (window.bluefoldTemplateAudit) {
    const { train, test, exactCount, templateCount } = window.bluefoldTemplateAudit
    const example = test[1]
    controls("overlap-preview", button => {
      const masked = button.dataset.mask === "1"
      function message(id, item) {
        const product = document.createElement("mark")
        product.textContent = masked ? "{item}" : item.product
        get(id).replaceChildren(item.before, product, item.after)
      }
      message("preview-train", train[example.rows[0]])
      message("preview-test", example)
      const count = masked ? templateCount : exactCount
      const finding = masked ? " match a training template." : " match a training prompt word for word."
      get("preview-overlap").textContent = count + "/" + test.length + " test prompts" + finding
      get("open-overlap").href = "labs/template-overlap/" + (masked ? "?row=2&mask=1" : "")
    })
  }
})()
