// Generated messages contain exactly one product name. Compare the entire sentence around it.
window.bluefoldTemplateAudit = (() => {
  const sample = window.bluefoldTemplateSample

  function split(row) {
    const product = sample.items.find(name => row.prompt.includes(name))
    const [before, after] = row.prompt.split(product)
    return { ...row, product, before, after, pattern: before + "{item}" + after }
  }

  const train = sample.train.map(split)
  const prompts = new Set(train.map(item => item.prompt))
  const test = sample.test.map(split).map(item => ({
    ...item,
    exact: prompts.has(item.prompt),
    rows: train.flatMap((example, i) => example.pattern === item.pattern ? [i] : [])
  }))

  return {
    train, test,
    exactCount: test.filter(item => item.exact).length,
    templateCount: test.filter(item => item.rows.length > 0).length,
    patternCount: new Set(test.map(item => item.pattern)).size
  }
})()
