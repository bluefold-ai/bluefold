export type ReadingLane = "agent" | "inference" | "training"

// Only choose which controls to show. A quote is never a command or a source of settings.
const signals: Record<ReadingLane, RegExp> = {
  agent: /\b(?:retr(?:y|ies|ying)|back[- ]?off)\b|\u91cd\u8bd5|\u9000\u907f/i,
  inference: /\b(?:concurren(?:t|cy|tly)|parallel requests|in[- ]flight requests)\b|\u5e76\u53d1|\u5e76\u884c\u8bf7\u6c42/i,
  training: /\b(?:(?:train(?:ing)?|fine[- ]?tuning|optimizer|gradient|update|max)[- _]steps?|(?:train|fine[- ]?tune)\w* (?:for )?[\d,]+ steps?|early stopping)\b|\u8bad\u7ec3\u6b65\u6570|\u8bad\u7ec3.{0,8}\d+\s*\u6b65|\u66f4\u65b0\u6b65\u6570|\u65e9\u505c|\u63d0\u524d\u505c\u6b62/i,
}

export function suggestReadingLane(quote: string): ReadingLane | null {
  const matches = (Object.keys(signals) as ReadingLane[]).filter(lane => signals[lane].test(quote))
  return matches.length === 1 ? matches[0] : null
}
