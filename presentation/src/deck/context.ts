import { createContext, useContext } from "react"

/** Slide canvas size in CSS pixels (16:9). Layouts are designed for this size. */
export const SLIDE_W = 1600
export const SLIDE_H = 900

/** `number` is the slide's position in the deck; `label` is its running heading number, or null when it has none. */
export const SlideContext = createContext<{ number: number; total: number; label: number | null }>({
  number: 1,
  total: 1,
  label: null,
})
export const useSlide = () => useContext(SlideContext)
