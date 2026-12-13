import { useEffect, useState } from 'react'
import { cn } from '@/lib/utils'

interface Result {
  config: string
  n_queries: number
  metrics: Record<string, number>
  latency_ms: { p50: number }
}

const NAMES: Record<string, string> = {
  bm25: 'BM25',
  dense: 'Dense',
  hybrid: 'Hybrid',
  'rewrite+hybrid': 'Rewrite + hybrid',
  'multi+hybrid': 'Multi-query + hybrid',
  'hyde+hybrid': 'HyDE + hybrid',
  'hybrid+minilm@20': 'Hybrid + MiniLM, top 20',
  'hybrid+minilm@50': 'Hybrid + MiniLM, top 50',
  'hybrid+bge@20': 'Hybrid + BGE, top 20',
}
const METRICS = { 'mrr@10': 'MRR@10', 'recall@5': 'Recall@5', 'recall@10': 'Recall@10' }
const CHAT_DEFAULT = 'multi+hybrid'

const latency = (ms: number) => (ms < 100 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`)

export function Benchmark() {
  const [results, setResults] = useState<Result[]>()
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    fetch('/api/eval')
      .then((res) => (res.ok ? res.json() : Promise.reject(res.status)))
      .then(setResults)
      .catch(() => setFailed(true))
  }, [])

  if (failed) return <p role="alert" className="text-sm text-destructive">Couldn't load the results. Check that the backend is running, then reload.</p>
  if (!results) return <p className="text-sm text-muted-foreground">Loading results…</p>
  if (!results.length) return <p className="text-muted-foreground">No results yet. Run <code>python -m app.eval.run</code> in the backend.</p>

  const best = (metric: string) => Math.max(...results.map((r) => r.metrics[metric]))
  return (
    <div className="space-y-6">
      <div className="space-y-2">
        <h2 className="text-2xl font-semibold tracking-tight">Retrieval benchmark</h2>
        <p className="max-w-prose text-muted-foreground">
          How well each method finds the right papers for {results[0].n_queries} SciFact test claims. Higher is better,
          and 1 is perfect. Small gaps between methods may be noise.
        </p>
      </div>
      <div className="overflow-x-auto rounded-xl border">
        <table className="w-full text-sm tabular-nums">
          <thead className="text-left text-muted-foreground">
            <tr className="border-b *:px-3 *:py-2.5 *:font-normal *:whitespace-nowrap">
              <th scope="col">Method</th>
              <th scope="col">nDCG@10</th>
              {Object.values(METRICS).map((label) => <th key={label} scope="col" className="text-right">{label}</th>)}
              <th scope="col" className="text-right">Median time</th>
            </tr>
          </thead>
          <tbody className="divide-y">
            {results.map((r) => {
              const ndcg = r.metrics['ndcg@10']
              return (
                <tr key={r.config} className="*:px-3 *:py-2.5 *:whitespace-nowrap">
                  <th scope="row" className="text-left font-medium">
                    {NAMES[r.config] ?? r.config}
                    {r.config === CHAT_DEFAULT && <span className="block text-xs font-normal text-muted-foreground">Chat default</span>}
                  </th>
                  <td>
                    <div className="flex items-center gap-2">
                      <div className="h-2 w-12 rounded-r-sm sm:w-28 bg-muted" aria-hidden>
                        <div className="h-full rounded-r-sm bg-primary" style={{ width: `${ndcg * 100}%` }} />
                      </div>
                      <span className={cn(ndcg === best('ndcg@10') && 'font-semibold')}>{ndcg.toFixed(3)}</span>
                    </div>
                  </td>
                  {Object.keys(METRICS).map((m) => (
                    <td key={m} className={cn('text-right', r.metrics[m] === best(m) && 'font-semibold')}>{r.metrics[m].toFixed(3)}</td>
                  ))}
                  <td className="text-right">{latency(r.latency_ms.p50)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <p className="text-sm text-muted-foreground">
        The best score in each column is bold. Times are for retrieval only, measured on an Apple M1. They include the
        Claude call for rewrite, multi-query and HyDE.
      </p>
    </div>
  )
}
