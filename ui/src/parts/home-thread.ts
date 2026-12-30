import { useLayoutEffect, useRef, useState } from "react"

// Reserve space for a full exchange in the log. Anchor the question once, when
// it is sent. Replacing the progress row with an answer must never scroll it.
function position(log: HTMLElement) {
  const turn = log.firstElementChild?.lastElementChild
  if (!turn) return 0
  const question = turn.firstElementChild?.clientHeight ?? 0
  // A very long prompt should still leave room to see the response start.
  const clamp = question > log.clientHeight * 0.6 ? question - Math.floor(log.clientHeight * 0.35) : 0
  const remaining = log.scrollHeight - log.clientHeight - log.scrollTop
  return Math.min(remaining, turn.getBoundingClientRect().top - log.getBoundingClientRect().top - 8 + clamp)
}

export function useHomeThread(visible: boolean, restored: number, request?: string, reply?: string) {
  const thread = useRef<HTMLDivElement>(null)
  const [away, setAway] = useState(false)
  const [unread, setUnread] = useState(false)
  const pinned = useRef(false)
  const lastRestore = useRef(0)

  function goToTurn(index: number) {
    const log = thread.current
    const turn = log?.firstElementChild?.children[index]
    if (log && turn) log.scrollTop += turn.getBoundingClientRect().top - log.getBoundingClientRect().top - 8
  }

  function jump() {
    const log = thread.current
    if (!log) return
    const distance = position(log)
    log.scrollTop = distance > 16 ? log.scrollTop + distance : log.scrollHeight
    setUnread(false)
  }

  useLayoutEffect(() => {
    const log = thread.current
    if (!log) {
      setAway(false)
      setUnread(false)
      return
    }
    // A restored thread opens at its most recent exchange. Incoming replies
    // to a live request never move someone reading earlier messages.
    if (request || lastRestore.current !== restored) log.scrollTop += position(log)
    lastRestore.current = restored
    const measure = () => {
      const distance = position(log)
      pinned.current = Math.abs(distance) < 2
      if (distance <= 16) setUnread(false)
      setAway(distance > 16 || log.scrollHeight - log.scrollTop - log.clientHeight > 48)
    }
    let width = log.clientWidth
    const observer = new ResizeObserver(() => {
      const selection = document.getSelection()
      if (width !== log.clientWidth && pinned.current && (!selection || selection.isCollapsed)) {
        log.scrollTop += position(log)
      }
      width = log.clientWidth
      measure()
    })
    observer.observe(log)
    if (log.firstElementChild) observer.observe(log.firstElementChild)
    log.addEventListener("scroll", measure)
    measure()
    return () => { observer.disconnect(); log.removeEventListener("scroll", measure) }
  }, [visible, restored, request, reply])

  useLayoutEffect(() => {
    if (reply && thread.current && position(thread.current) > 16) setUnread(true)
  }, [reply])

  return { thread, away, unread, jump, goToTurn }
}
