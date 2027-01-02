import { createContext } from "react"

// Only local identifiers travel with the editable question and search terms.
// Deep research resolves public summaries again before offering them for review.
export type ReaderStudy = { topic: string; terms: string; refs: string[] }
export const InvestigateReading = createContext<((next: ReaderStudy) => void) | null>(null)
