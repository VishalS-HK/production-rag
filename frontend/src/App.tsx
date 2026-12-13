import { useRef, useState } from 'react'
import { Composer } from '@/components/composer'
import { TurnView } from '@/components/turn-view'
import { applyEvent, streamChat, type Options, type Turn } from '@/lib/chat'

const EXAMPLES = [
  'Does aspirin reduce cancer risk?',
  'How common is abnormal prion protein in the UK?',
  'Is vitamin D deficiency linked to multiple sclerosis?',
]

export default function App() {
  const [turns, setTurns] = useState<Turn[]>([])
  const [options, setOptions] = useState<Options>({ transform: 'multi', rerank: false })
  const request = useRef<AbortController>(null)
  const running = turns.at(-1)?.status === 'running'

  const ask = async (question: string) => {
    const id = crypto.randomUUID()
    const update = (fn: (turn: Turn) => Turn) =>
      setTurns((all) => all.map((turn) => (turn.id === id ? fn(turn) : turn)))
    const controller = new AbortController()
    request.current = controller
    setTurns((all) => [
      ...all,
      { id, question, options, status: 'running', steps: {}, queries: [], sources: [], answer: '', citations: [] },
    ])
    requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ block: 'start' }))
    try {
      await streamChat({ question, ...options }, (e) => update((t) => applyEvent(t, e)), controller.signal)
    } catch {
      update((t) =>
        controller.signal.aborted
          ? { ...t, status: 'stopped' }
          : { ...t, status: 'error', error: "Couldn't get an answer. Check that the backend is running, then ask again." },
      )
    }
  }

  return (
    <div className="mx-auto flex min-h-dvh max-w-3xl flex-col px-4">
      <header className="sticky top-0 z-10 flex items-baseline justify-between gap-4 bg-background py-4">
        <h1 className="font-semibold">Production RAG</h1>
        <p className="text-sm text-muted-foreground">5,183 SciFact abstracts</p>
      </header>
      <main className="flex flex-1 flex-col gap-12 py-6">
        {turns.length === 0 ? (
          <div className="my-auto space-y-6">
            <div className="space-y-2">
              <h2 className="text-3xl font-semibold tracking-tight text-balance">Ask the research, check the sources</h2>
              <p className="max-w-prose text-muted-foreground">
                Answers come only from the retrieved papers, with a citation you can open for each claim. Every question
                is answered on its own, without memory of earlier ones.
              </p>
            </div>
            <ul className="divide-y rounded-xl border">
              {EXAMPLES.map((q) => (
                <li key={q}>
                  <button type="button" onClick={() => ask(q)} className="w-full px-4 py-3 text-left hover:bg-muted/60">
                    {q}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ) : (
          turns.map((turn) => <TurnView key={turn.id} turn={turn} />)
        )}
      </main>
      <footer className="sticky bottom-0 bg-background pt-2 pb-4">
        <Composer
          options={options}
          onOptions={setOptions}
          running={running}
          onAsk={ask}
          onStop={() => request.current?.abort()}
        />
      </footer>
    </div>
  )
}
