// Synthetic refund cases from bluefold/traces.py, versions 1.7 and 1.8.
// Both versions share the same elapsed time and total tokens for each case.
window.bluefoldSample = (() => {
  const cases = [
    { name: "RF-011", expected: "settled", before: "settled", after: "settled", ms: 1700, tokens: 697 },
    { name: "RF-012", expected: "settled", before: "settled", after: "unknown", ms: 1700, tokens: 706 },
    { name: "RF-013", expected: "unknown", before: "unknown", after: "unknown", ms: 2750, tokens: 715 },
    { name: "RF-014", expected: "pending", before: "settled", after: "pending", ms: 1700, tokens: 724 },
    { name: "RF-015", expected: "settled", before: "settled", after: "settled", ms: 1700, tokens: 733 },
    { name: "RF-016", expected: "settled", before: "settled", after: "settled", ms: 2750, tokens: 742 },
    { name: "RF-017", expected: "pending", before: "pending", after: "pending", ms: 1700, tokens: 751 },
    { name: "RF-018", expected: "unknown", before: "settled", after: "unknown", ms: 2750, tokens: 760 }
  ]

  function score(limitMs = null) {
    const result = { before: 0, after: 0, fixed: 0, regressed: 0 }
    for (const row of cases) {
      if (limitMs !== null && row.ms > limitMs) continue
      const before = row.before === row.expected
      const after = row.after === row.expected
      if (before) result.before++
      if (after) result.after++
      if (!before && after) result.fixed++
      if (before && !after) result.regressed++
    }
    return result
  }

  return { cases, score }
})()
