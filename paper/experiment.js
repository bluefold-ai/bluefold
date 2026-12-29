// One greedy completion and seven independent draws per question. Smaller
// comparisons reuse prefixes of the same recording, in generation order.
window.bluefoldExperiment = (() => {
  const tokens = draw => draw.input + draw.output
  const sum = (rows, value) => rows.reduce((total, row) => total + value(row), 0)

  function readRecording(text) {
    let data
    try {
      data = JSON.parse(text)
    } catch {
      throw new Error("Choose the JSON file created by record.py.")
    }
    const reference = window.bluefoldRecording.cases
    if (typeof data?.model !== "string" || !data.model.trim() || data.model.length > 1000 ||
        /[\p{Cc}\p{Cs}\p{Zl}\p{Zp}`<>]/u.test(data.model)) {
      throw new Error("The recording needs a valid model name.")
    }
    if (!Array.isArray(data.cases) || data.cases.length !== reference.length) {
      throw new Error("Use a recording with all 16 original questions.")
    }
    // Copy only the fields needed for scoring. Server settings and prompts stay out of exports.
    let total = 0
    function generation(draw) {
      const { answer, input, output } = draw ?? {}
      if ((answer !== null && !Number.isSafeInteger(answer)) ||
          ![input, output].every(n => Number.isSafeInteger(n) && n >= 0)) {
        throw new Error("Check the integer answers and nonnegative token counts in the recording.")
      }
      total += input + output
      if (!Number.isSafeInteger(total)) throw new Error("The token totals are too large to compare.")
      return { answer, input, output }
    }
    const cases = reference.map(({ id, question, expected }, index) => {
      const row = data.cases[index]
      if (row?.id !== id || row.question !== question || row.expected !== expected) {
        throw new Error(`Use the original questions and answers in order. Check ${id}.`)
      }
      if (!Array.isArray(row.samples) || row.samples.length !== 7) {
        throw new Error(`Expected seven samples for ${id}.`)
      }
      return { id, question, expected, greedy: generation(row.greedy), samples: row.samples.map(generation) }
    })
    return { model: data.model.trim(), cases }
  }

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

  // Compare both budgets in the same order. Reverse each prefix AFTER choosing
  // its samples so the order check cannot change the set of answers or its cost.
  function compareBudget(recording, k, reverse = false) {
    if (![3, 5, 7].includes(k)) throw new RangeError("Choose 3, 5 or 7 samples.")
    const rows = recording.cases.map(({ id, question, expected, samples }) => {
      const draws = samples.slice(0, k)
      const baseline = samples.slice(0, 5)
      if (reverse) {
        draws.reverse()
        baseline.reverse()
      }
      const selected = vote(draws)
      return {
        id, question, expected, ...selected, answers: draws.map(draw => draw.answer),
        orderChanged: selected.tied && vote([...draws].reverse()).answer !== selected.answer,
        tokens: sum(draws, tokens), baseline: sum(baseline, tokens),
        correct: selected.answer === expected, baselineCorrect: vote(baseline).answer === expected
      }
    })
    return {
      rows, total: sum(rows, row => row.tokens), baseline: sum(rows, row => row.baseline),
      correct: sum(rows, row => row.correct), original: sum(rows, row => row.baselineCorrect)
    }
  }

  // Reverse only the samples that took part in this vote. Leave the recording,
  // primary comparison and exported report in generation order.
  function compareOrder(study) {
    const changes = []
    let pass = study.after.pass
    for (const [index, row] of study.rows.entries()) {
      const reversed = vote([...row.draws].reverse()).answer
      if (reversed === row.answer) continue
      const correct = reversed === row.expected
      const flipped = correct !== row.after
      if (flipped) pass += correct ? 1 : -1
      changes.push({ index, reversed, flipped })
    }
    return { pass, changes }
  }

  const show = answer => answer === null ? "Unparsed" : String(answer)

  function report(recording, result) {
    const { k, rows, before, after, fixed, regressed, recovered, met } = result
    const example = recording === window.bluefoldRecording
    return [
      "# Bluefold · From paper to experiment",
      "",
      "Inspired by [Wang et al., Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171v4), ICLR 2023.",
      "",
      "Can voting improve exact matches over greedy decoding without breaking any correct answers?",
      "",
      (example ? `[Replay this comparison](https://bluefold-ai.github.io/bluefold/paper/?k=${k}) · ` : "") +
        "[Code and method](https://github.com/bluefold-ai/bluefold/tree/main/examples/paper-to-experiment)",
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
      example ? `We used ${recording.model} (Q4_K_M), ${recording.runtime}. The GGUF file has SHA-256 digest \`${recording.sha256}\`.`
        : `Results from a recording of \`${recording.model}\` loaded in this browser.`,
      "",
      example ? `One greedy answer at temperature 0 vs. the first ${k} of seven draws at 0.7, using identical prompts. Five is the primary comparison. Three and seven reuse the same draws for exploration.`
        : `One greedy answer vs. a vote over the first ${k} of seven recorded samples per question.`,
      "",
      "The most frequent parsed integer wins. The first tied answer wins a tie. Unparsed answers abstain but still consume tokens. If no answer parses, the question counts as a miss. This small exercise measures formatting as well as arithmetic. It cannot establish a general effect or reproduce the paper’s benchmark scores.",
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

  return { score, vote, report, show, readRecording, compareOrder, compareBudget }
})()
