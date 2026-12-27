// One greedy completion and seven independent draws per question. Smaller
// comparisons reuse prefixes of the same recording, in generation order.
window.bluefoldExperiment = (() => {
  const tokens = draw => draw.input + draw.output
  const sum = (rows, value) => rows.reduce((total, row) => total + value(row), 0)

  function vote(samples) {
    const counts = new Map()
    for (const { answer } of samples) {
      if (answer !== null) counts.set(answer, (counts.get(answer) || 0) + 1)
    }
    // Map iteration preserves the first appearance of each answer on a tie.
    const high = Math.max(0, ...counts.values())
    const leaders = [...counts.keys()].filter(answer => counts.get(answer) === high)
    return { answer: leaders[0] ?? null, count: high, tied: leaders.length > 1 }
  }

  function score(recording, k) {
    if (![3, 5, 7].includes(k)) throw new RangeError("Choose 3, 5 or 7 samples.")
    const rows = recording.cases.map(({ id, question, expected, greedy, samples }) => {
      const draws = samples.slice(0, k)
      const result = vote(draws)
      const before = greedy.answer === expected
      const after = result.answer === expected
      const change = before === after ? (before ? "Correct" : "Missed") : (after ? "Fixed" : "Regressed")
      return { id, question, expected, greedy, draws, ...result, before, after, change }
    })
    const before = { pass: sum(rows, r => r.before), totalTokens: sum(rows, r => tokens(r.greedy)) }
    const after = { pass: sum(rows, r => r.after), totalTokens: sum(rows, r => sum(r.draws, tokens)) }
    const fixed = sum(rows, r => r.change === "Fixed")
    const regressed = sum(rows, r => r.change === "Regressed")
    const recovered = sum(rows, r => r.greedy.answer === null && r.after)
    const met = after.pass > before.pass && regressed === 0
    return { k, rows, before, after, fixed, regressed, recovered, met }
  }

  const show = answer => answer === null ? "Unparsed" : String(answer)

  function report(recording, result) {
    const { k, rows, before, after, fixed, regressed, recovered, met } = result
    return [
      "# Bluefold · From paper to experiment",
      "",
      "Inspired by [Wang et al., Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171v4), ICLR 2023.",
      "",
      "Can voting improve exact matches over greedy decoding without breaking any correct answers?",
      "",
      `[Replay this comparison](https://bluefold-ai.github.io/bluefold/paper/?k=${k}) · [Code and method](https://github.com/bluefold-ai/bluefold/tree/main/examples/paper-to-experiment)`,
      "",
      `**Goal ${met ? "met" : "missed"}.** The vote fixed ${fixed} cases and introduced ${regressed} regressions. Of the fixes, ${recovered} had an unparsed greedy answer.`,
      "",
      "| Method | Exact matches | Input + output tokens |",
      "| --- | ---: | ---: |",
      `| Greedy | ${before.pass}/${rows.length} | ${before.totalTokens} |`,
      `| Vote of ${k} | ${after.pass}/${rows.length} | ${after.totalTokens} |`,
      "",
      "## Method",
      "",
      `We used ${recording.model} (Q4_K_M), ${recording.runtime}. The GGUF file has SHA-256 digest \`${recording.sha256}\`.`,
      "",
      `One greedy answer at temperature 0 vs. the first ${k} of seven draws at 0.7, using identical prompts. Five is the primary comparison. Three and seven reuse the same draws for exploration.`,
      "",
      "The most frequent parsed integer wins. The first tied answer wins a tie. Unparsed answers abstain but still consume tokens. No parsed answer counts as a miss. This small exercise measures formatting as well as arithmetic. It cannot establish a general effect or reproduce the paper’s benchmark scores.",
      "",
      "| Case | Expected | Greedy | Samples in order | Vote | Outcome |",
      "| --- | ---: | ---: | --- | ---: | --- |",
      ...rows.map(r => `| ${r.id} | ${r.expected} | ${show(r.greedy.answer)} | ${r.draws.map(s => show(s.answer)).join(", ")} | ${show(r.answer)}${r.tied ? " (tie)" : ""} | ${r.change} |`),
      "",
      "## Questions",
      "",
      ...rows.map(r => `- **${r.id}** ${r.question}`),
      "",
    ].join("\n")
  }

  return { score, vote, report, show }
})()
