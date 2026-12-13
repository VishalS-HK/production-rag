import { useState } from 'react'
import { Check, ChevronDown, LoaderCircle } from 'lucide-react'
import { Inspector } from '@/components/inspector'
import type { Source, Step, Turn } from '@/lib/chat'
import { cn } from '@/lib/utils'

const STEP_LABELS: Record<Step, string> = {
  transform: 'Transform query',
  retrieve: 'Search',
  rerank: 'Rerank',
  generate: 'Write answer',
}

const seconds = (ms: number) => (ms < 100 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`)

function Progress({ turn }: { turn: Turn }) {
  const steps = (Object.keys(STEP_LABELS) as Step[]).filter(
    (s) => (s !== 'transform' || turn.options.transform !== 'none') && (s !== 'rerank' || turn.options.rerank),
  )
  const current = turn.status === 'running' ? steps.find((s) => turn.steps[s] === undefined) : undefined
  return (
    <ol className="flex flex-wrap gap-x-5 gap-y-1 text-sm text-muted-foreground">
      {steps.map((step) => {
        const ms = turn.steps[step]
        return (
          <li key={step} className={cn('flex items-center gap-1.5', ms === undefined && step !== current && 'opacity-50')}>
            {step === current && <LoaderCircle className="size-3.5 animate-spin text-primary" aria-label="In progress" />}
            {ms !== undefined && <Check className="size-3.5 text-primary" aria-label="Done" />}
            {STEP_LABELS[step]}
            {ms !== undefined && <span className="tabular-nums opacity-70">{seconds(ms)}</span>}
          </li>
        )
      })}
    </ol>
  )
}

/** The answer text, with each [n] that matches a source turned into a button. */
function Answer({ turn, onCite }: { turn: Turn; onCite: (n: number) => void }) {
  return (
    <p className="leading-7 whitespace-pre-wrap">
      {turn.answer.split(/(\[\d+\][.,;:)]*)/).map((part, i) => {
        const [, digits, punctuation] = part.match(/^\[(\d+)\](.*)$/) ?? []
        const n = Number(digits)
        const source = turn.sources[n - 1]
        if (!source) return part
        return (
          <span key={i} className="whitespace-nowrap">
            <button
              type="button"
              title={source.title}
              aria-label={`Source ${n}: ${source.title}`}
              onClick={() => onCite(n)}
              className="mr-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded-md bg-primary/10 px-1 align-[1px] text-xs font-medium text-primary tabular-nums hover:bg-primary hover:text-primary-foreground"
            >
              {n}
            </button>
            {punctuation}
          </span>
        )
      })}
    </p>
  )
}

interface SourceRowProps {
  id: string
  source: Source
  dimmed: boolean
  open: boolean
  onToggle: () => void
}

function SourceRow({ id, source, dimmed, open, onToggle }: SourceRowProps) {
  return (
    <li id={id} className="scroll-mt-20">
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        className="flex w-full items-start gap-3 px-3 py-2.5 text-left text-sm hover:bg-muted/60"
      >
        <span className={cn('w-4 shrink-0 font-medium tabular-nums', dimmed ? 'text-muted-foreground' : 'text-primary')}>
          {source.number}
        </span>
        <span className={cn('flex-1', dimmed && 'text-muted-foreground')}>{source.title}</span>
        <ChevronDown className={cn('mt-0.5 size-4 shrink-0 text-muted-foreground transition-transform', open && 'rotate-180')} />
      </button>
      {open && (
        <p className="px-3 pb-4 pl-10 text-sm leading-6 whitespace-pre-line text-muted-foreground">{source.text}</p>
      )}
    </li>
  )
}

export function TurnView({ turn }: { turn: Turn }) {
  const [openSource, setOpenSource] = useState<number | null>(null)
  const rowId = (n: number) => `${turn.id}-source-${n}`
  const cite = (n: number) => {
    setOpenSource(n)
    requestAnimationFrame(() => document.getElementById(rowId(n))?.scrollIntoView({ block: 'nearest' }))
  }
  return (
    <article id={turn.id} className="scroll-mt-20 space-y-4 last:min-h-[calc(100dvh-14rem)]">
      <h2 className="text-xl font-semibold text-balance">{turn.question}</h2>
      <Progress turn={turn} />
      {turn.answer && <Answer turn={turn} onCite={cite} />}
      {turn.status === 'error' && <p role="alert" className="text-sm text-destructive">{turn.error}</p>}
      {turn.status === 'stopped' && <p className="text-sm text-muted-foreground">Stopped.</p>}
      {turn.sources.length > 0 && (
        <section aria-label="Sources">
          <h3 className="mb-2 text-sm font-medium">
            Sources
            {turn.status === 'done' && (
              <span className="font-normal text-muted-foreground"> · {turn.citations.length} of {turn.sources.length} cited</span>
            )}
          </h3>
          <ul className="divide-y overflow-hidden rounded-xl border">
            {turn.sources.map((source) => (
              <SourceRow
                key={source.doc_id}
                id={rowId(source.number)}
                source={source}
                dimmed={turn.status === 'done' && !turn.citations.includes(source.number)}
                open={openSource === source.number}
                onToggle={() => setOpenSource(openSource === source.number ? null : source.number)}
              />
            ))}
          </ul>
        </section>
      )}
      {turn.sources.length > 0 && <Inspector turn={turn} />}
    </article>
  )
}
