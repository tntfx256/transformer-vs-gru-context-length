import { Children, isValidElement, useCallback, useEffect, useLayoutEffect, useState, type ReactElement, type ReactNode } from "react"
import { Moon, Sun } from "lucide-react"

import { Button } from "@/components/ui/button"
import { SLIDE_H, SLIDE_W, SlideContext } from "./context"
import { Slide } from "./components"

type Theme = "dark" | "light"

/** Query flags: ?theme=light|dark forces a theme; ?print=1 lays every slide out for PDF export. */
const params = new URLSearchParams(window.location.search)
const forcedTheme = params.get("theme") as Theme | null
const printMode = params.has("print")

function initialIndex(total: number) {
  const m = window.location.hash.match(/^#slide-(\d+)$/)
  const n = m ? Number(m[1]) : 1
  return Math.min(Math.max(n, 1), total) - 1
}

type SlideElement = ReactElement<{ section?: string; title?: ReactNode; number?: boolean | number }>

/**
 * Whether a slide takes the next running number. Layouts that never show one carry
 * `unnumbered = true`; give the same flag to a wrapper of your own that hides its number.
 */
function takesNumber(s: SlideElement) {
  if (typeof s.type !== "string" && (s.type as { unnumbered?: boolean }).unnumbered) return false
  if (s.props.number === false || typeof s.props.number === "number") return false
  if (s.type === Slide && !s.props.title) return false
  return true
}

function runningNumbers(numbered: boolean[]) {
  let n = 0
  return numbered.map((yes) => (yes ? ++n : null))
}

/**
 * Print mode only: measure every slide once fonts and images are in, and leave the result on <html>
 * as `data-deck-report` (URI-encoded JSON) for scripts/export.mjs. A slide overflows when its body
 * holds more than fits, or anything reaches past the 1600 x 900 frame. Fonts are checked in the PDF.
 */
function usePrintReport(labelKey: string) {
  useEffect(() => {
    if (!printMode) return
    let cancelled = false
    const measure = () => {
      if (cancelled) return
      const labels = labelKey.split(",")
      const frames = [...document.querySelectorAll<HTMLElement>("[data-slide-frame]")]
      const report = frames.map((frame, i) => {
        let over = Math.max(frame.scrollHeight - SLIDE_H, frame.scrollWidth - SLIDE_W, 0)
        for (const body of frame.querySelectorAll<HTMLElement>("[data-slide-body]")) {
          over = Math.max(over, body.scrollHeight - body.clientHeight, body.scrollWidth - body.clientWidth)
        }
        const heading = frame.querySelector("h1, h2")?.textContent?.trim().slice(0, 60) ?? ""
        return { slide: i + 1, label: labels[i] ? Number(labels[i]) : null, heading, overflow: over > 1 ? Math.round(over) : 0 }
      })
      document.documentElement.setAttribute("data-deck-report", encodeURIComponent(JSON.stringify(report)))
    }
    const images = [...document.images].map((img) => img.decode().catch(() => undefined))
    Promise.all([document.fonts.ready, ...images]).then(() => setTimeout(measure, 0))
    return () => {
      cancelled = true
    }
  }, [labelKey])
}

function useScale() {
  const [scale, setScale] = useState(1)
  useLayoutEffect(() => {
    const fit = () => setScale(Math.min(window.innerWidth / SLIDE_W, window.innerHeight / SLIDE_H))
    fit()
    window.addEventListener("resize", fit)
    return () => window.removeEventListener("resize", fit)
  }, [])
  return scale
}

export function Deck({ children, storageKey = "deck-theme" }: { children: ReactNode; storageKey?: string }) {
  const slides = Children.toArray(children).filter(isValidElement) as SlideElement[]
  const total = slides.length
  // Running heading numbers: only slides that show one take one, so dividers leave no gap.
  const labels = runningNumbers(slides.map(takesNumber))
  usePrintReport(labels.join())
  const [index, setIndex] = useState(() => initialIndex(total))
  const [theme, setTheme] = useState<Theme>(
    () => forcedTheme ?? (localStorage.getItem(storageKey) as Theme | null) ?? "dark",
  )
  const scale = useScale()

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark")
    if (!forcedTheme) localStorage.setItem(storageKey, theme)
  }, [theme, storageKey])

  const go = useCallback(
    (i: number) => {
      const next = Math.min(Math.max(i, 0), total - 1)
      setIndex(next)
      history.replaceState(null, "", `#slide-${next + 1}`)
    },
    [total],
  )

  // Section starts, for Up / Down jumps.
  const sectionStarts = slides.reduce<number[]>((acc, s, i) => {
    if (i === 0 || s.props.section !== slides[i - 1].props.section) acc.push(i)
    return acc
  }, [])

  useEffect(() => {
    if (printMode) return
    const onKey = (e: KeyboardEvent) => {
      switch (e.key) {
        case "ArrowRight":
        case "PageDown":
        case " ":
          e.preventDefault()
          go(index + 1)
          break
        case "ArrowLeft":
        case "PageUp":
          e.preventDefault()
          go(index - 1)
          break
        case "ArrowDown": {
          e.preventDefault()
          const n = sectionStarts.find((s) => s > index)
          go(n ?? total - 1)
          break
        }
        case "ArrowUp": {
          e.preventDefault()
          const cur = [...sectionStarts].reverse().find((s) => s <= index) ?? 0
          const prev = [...sectionStarts].reverse().find((s) => s < cur) ?? 0
          go(index > cur ? cur : prev)
          break
        }
        case "Home":
          go(0)
          break
        case "End":
          go(total - 1)
          break
        case "t":
        case "T":
          setTheme((t) => (t === "dark" ? "light" : "dark"))
          break
        case "f":
        case "F":
          if (document.fullscreenElement) document.exitFullscreen()
          else document.documentElement.requestFullscreen()
          break
      }
    }
    const onHash = () => setIndex(initialIndex(total))
    window.addEventListener("keydown", onKey)
    window.addEventListener("hashchange", onHash)
    return () => {
      window.removeEventListener("keydown", onKey)
      window.removeEventListener("hashchange", onHash)
    }
  }, [go, index, sectionStarts, total])

  if (printMode) {
    return (
      <div>
        {slides.map((s, i) => (
          <SlideContext.Provider key={i} value={{ number: i + 1, total, label: labels[i] }}>
            <div data-slide-frame className="break-after-page overflow-hidden" style={{ width: SLIDE_W, height: SLIDE_H }}>
              {s}
            </div>
          </SlideContext.Provider>
        ))}
      </div>
    )
  }

  return (
    <div className="relative grid h-full w-full place-items-center overflow-hidden bg-background">
      <div
        className="overflow-hidden shadow-2xl"
        style={{ width: SLIDE_W * scale, height: SLIDE_H * scale }}
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect()
          go(e.clientX - rect.left > rect.width / 3 ? index + 1 : index - 1)
        }}
      >
        <div style={{ width: SLIDE_W, height: SLIDE_H, transform: `scale(${scale})`, transformOrigin: "top left" }}>
          <SlideContext.Provider value={{ number: index + 1, total, label: labels[index] }}>{slides[index]}</SlideContext.Provider>
        </div>
      </div>
      <Button
        variant="outline"
        size="icon-lg"
        className="fixed top-5 right-6 rounded-full bg-surface shadow-lg"
        title="Toggle theme (T)"
        onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
      >
        {theme === "dark" ? <Sun /> : <Moon />}
      </Button>
      <div className="fixed right-6 bottom-4 font-heading text-sm text-muted-foreground tabular-nums">
        {index + 1} / {total}
      </div>
    </div>
  )
}
