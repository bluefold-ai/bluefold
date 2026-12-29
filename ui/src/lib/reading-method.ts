export type ReadingLane = "agent" | "inference" | "training"

// Only choose which controls to show. A quote is never a command or a source of settings.
const signals: Record<ReadingLane, RegExp> = {
  agent: /\b(?:retr(?:y|ies|ying)|back[- ]?off)\b|重试|退避/i,
  inference: /\b(?:concurren(?:t|cy|tly)|parallel requests|in[- ]flight requests)\b|并发|并行请求/i,
  training: /\b(?:(?:train(?:ing)?|fine[- ]?tuning|optimizer|gradient|update|max)[- _]steps?|(?:train|fine[- ]?tune)\w* (?:for )?[\d,]+ steps?|early stopping)\b|训练步数|训练.{0,8}\d+\s*步|更新步数|早停|提前停止/i,
}

export function suggestReadingLane(quote: string): ReadingLane | null {
  const matches = (Object.keys(signals) as ReadingLane[]).filter(lane => signals[lane].test(quote))
  return matches.length === 1 ? matches[0] : null
}
