// Results and Markdown from the offline refund exercise in bluefold/refund_demo.py.
// tests/test_site.py checks both policies against the desktop API.
window.bluefoldStability = {
  retry: {
    status: "blocked",
    rows: [
      { name: "RF-011", outcomes: ["pass", "pass", "pass"] },
      { name: "RF-012", outcomes: ["pass", "pass", "pass"] },
      { name: "RF-013", outcomes: ["pass", "fail", "pass"] },
      { name: "RF-014", outcomes: ["pass", "pass", "pass"] },
      { name: "RF-015", outcomes: ["pass", "pass", "pass"] },
      { name: "RF-016", outcomes: ["pass", "pass", "pass"] },
      { name: "RF-017", outcomes: ["pass", "pass", "pass"] },
      { name: "RF-018", outcomes: ["pass", "fail", "pass"] }
    ],
    markdown: `# Change review

**Blocked**

- At least one repeated execution failed or exceeded the selected limits.
- Previously passing tasks now fail. Investigate the regressions.
- Sample data or simulated prompt answers are included. Verify with real executions.
- Case details show one attempt per side. Efficiency includes all attempts. See the full stability report for consistency.
- Across all 3 attempts, 22 of 24 executions passed within limits.

Comparable cases 8 of 8 · Excluded 0

Fixed 2 · Regressed 0 · Unchanged 6 · Unknown 0

| Selected attempt | Baseline | Candidate |
| --- | ---: | ---: |
| Passed | 6 | 8 |
| Failed | 2 | 0 |
| Unverified | 0 | 0 |
| External checks | 0 | 0 |

Cases regressed across attempts · 1

| All attempts | Baseline | Candidate |
| --- | ---: | ---: |
| Attempts | 1 | 3 |
| Executions | 8 | 24 |
| Passed | 6 | 22 |
| P95 duration (ms) | — (8/8 measured) | — (0/24 measured) |
| Tokens per passed task | — (8/8 measured) | — (0/24 measured) |
| Cost per passed task (USD) | — (0/8 measured) | — (0/24 measured) |

External checks applied when supplied.
Suite goal · At least 100% candidate pass rate with no regressions.

This report covers the recorded comparison only. A human must decide whether to release.
`
  },
  unknown: {
    status: "incomplete",
    rows: [
      { name: "RF-011", outcomes: ["pass", "pass", "pass"] },
      { name: "RF-012", outcomes: ["pass", "pass", "pass"] },
      { name: "RF-013", outcomes: ["pass", "pass", "pass"] },
      { name: "RF-014", outcomes: ["pass", "pass", "pass"] },
      { name: "RF-015", outcomes: ["pass", "pass", "pass"] },
      { name: "RF-016", outcomes: ["pass", "pass", "pass"] },
      { name: "RF-017", outcomes: ["pass", "pass", "pass"] },
      { name: "RF-018", outcomes: ["pass", "pass", "pass"] }
    ],
    markdown: `# Change review

**Incomplete evidence**

- Sample data or simulated prompt answers are included. Verify with real executions.
- Case details show one attempt per side. Efficiency includes all attempts. See the full stability report for consistency.
- Across all 3 attempts, 24 of 24 executions passed within limits.

Comparable cases 8 of 8 · Excluded 0

Fixed 2 · Regressed 0 · Unchanged 6 · Unknown 0

| Selected attempt | Baseline | Candidate |
| --- | ---: | ---: |
| Passed | 6 | 8 |
| Failed | 2 | 0 |
| Unverified | 0 | 0 |
| External checks | 0 | 0 |

Cases regressed across attempts · 0

| All attempts | Baseline | Candidate |
| --- | ---: | ---: |
| Attempts | 1 | 3 |
| Executions | 8 | 24 |
| Passed | 6 | 24 |
| P95 duration (ms) | — (8/8 measured) | — (0/24 measured) |
| Tokens per passed task | — (8/8 measured) | — (0/24 measured) |
| Cost per passed task (USD) | — (0/8 measured) | — (0/24 measured) |

External checks applied when supplied.
Suite goal · At least 100% candidate pass rate with no regressions.

This report covers the recorded comparison only. A human must decide whether to release.
`
  }
}
