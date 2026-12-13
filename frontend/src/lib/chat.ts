// Types and client for the backend's /api/chat event stream (see backend/app/api.py).

export type Transform = 'none' | 'rewrite' | 'multi' | 'hyde'
export type Step = 'transform' | 'retrieve' | 'rerank' | 'generate'

export interface Options {
  transform: Transform
  rerank: boolean
}

export interface Source {
  number: number
  doc_id: string
  title: string
  text: string
  score: number
  ranks: Record<string, number | null>
  retrieval_rank: number | null
  rerank_score: number | null
}

export interface SearchQuery {
  text: string
  dense_text: string | null
}

export type ChatEvent =
  | { type: 'step'; name: Step; ms: number }
  | { type: 'queries'; queries: SearchQuery[] }
  | { type: 'sources'; sources: Source[] }
  | { type: 'token'; text: string }
  | { type: 'done'; answer: string; citations: number[]; ms: number }
  | { type: 'error'; message: string }

export interface Turn {
  id: string
  question: string
  options: Options
  status: 'running' | 'done' | 'stopped' | 'error'
  steps: Partial<Record<Step, number>>
  queries: SearchQuery[]
  sources: Source[]
  answer: string
  citations: number[]
  ms?: number
  error?: string
}

export function applyEvent(turn: Turn, event: ChatEvent): Turn {
  switch (event.type) {
    case 'step':
      return { ...turn, steps: { ...turn.steps, [event.name]: event.ms } }
    case 'queries':
      return { ...turn, queries: event.queries }
    case 'sources':
      return { ...turn, sources: event.sources }
    case 'token':
      return { ...turn, answer: turn.answer + event.text }
    case 'done':
      return { ...turn, status: 'done', answer: event.answer, citations: event.citations, ms: event.ms }
    case 'error':
      return { ...turn, status: 'error', error: event.message }
  }
}

/** Streams one answer. EventSource can't send a POST body, so the SSE frames are parsed here. */
export async function streamChat(
  body: { question: string } & Options,
  onEvent: (event: ChatEvent) => void,
  signal: AbortSignal,
) {
  const res = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!res.ok || !res.body) throw new Error(`Request failed (${res.status})`)

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  let finished = false
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += value
    const frames = buffer.split('\n\n')
    buffer = frames.pop()!
    for (const frame of frames) {
      const type = frame.match(/^event: (.+)$/m)?.[1]
      const data = frame.match(/^data: (.+)$/m)?.[1]
      if (!type || !data) continue // keep-alive comment
      finished ||= type === 'done' || type === 'error'
      onEvent({ type, ...JSON.parse(data) } as ChatEvent)
    }
  }
  if (!finished) throw new Error('The connection closed early')
}
