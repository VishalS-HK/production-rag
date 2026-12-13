import { ChevronRight } from 'lucide-react'
import type { Turn } from '@/lib/chat'
import { cn } from '@/lib/utils'

const METHODS: Record<string, string> = { dense: 'Meaning (dense)', bm25: 'Keywords (BM25)' }

/** Explains a turn's retrieval: what was searched, and where each search ranked each paper. */
export function Inspector({ turn }: { turn: Turn }) {
  const searches = Object.keys(turn.sources[0].ranks)
  const multi = turn.queries.length > 1
  const reranked = turn.sources.some((s) => s.rerank_score !== null)
  const [first] = turn.queries
  return (
    <details className="group text-sm">
      <summary className="flex w-fit cursor-pointer list-none items-center gap-1 rounded-md text-muted-foreground hover:text-foreground [&::-webkit-details-marker]:hidden">
        <ChevronRight className="size-4 transition-transform group-open:rotate-90" />
        How these papers were found
      </summary>
      <div className="mt-3 space-y-4 rounded-xl border p-4">
        {multi ? (
          <ol className="space-y-1">
            {turn.queries.map((q, i) => (
              <li key={q.text} className="flex gap-3">
                <span className="w-6 shrink-0 font-medium text-muted-foreground">Q{i + 1}</span>
                <span>{q.text}{i === 0 && <span className="text-muted-foreground"> (your question)</span>}</span>
              </li>
            ))}
          </ol>
        ) : (
          <p><span className="text-muted-foreground">Searched for: </span>{first?.text}</p>
        )}
        {first?.dense_text && first.dense_text !== first.text && (
          <p className="leading-6">
            <span className="text-muted-foreground">Hypothetical passage, used only for the meaning search: </span>
            {first.dense_text.slice(first.text.length).trim()}
          </p>
        )}
        <div className="overflow-x-auto">
          <table className="w-full tabular-nums">
            <thead className="text-left text-muted-foreground">
              <tr className="border-b *:px-2 *:pb-2 *:font-normal *:whitespace-nowrap">
                <th scope="col" className="pl-0!">Paper</th>
                {searches.map((key, i) => (
                  <th key={key} scope="col" className="text-right">{multi ? `Q${i + 1}` : METHODS[key]}</th>
                ))}
                {reranked && <th scope="col" className="text-right">Before rerank</th>}
                {reranked && <th scope="col" className="text-right">Rerank score</th>}
              </tr>
            </thead>
            <tbody>
              {turn.sources.map((source) => (
                <tr key={source.doc_id} className="*:px-2 *:py-1.5">
                  <th scope="row" className="max-w-56 min-w-32 truncate pl-0! text-left font-normal" title={source.title}>
                    <span className="mr-2 font-medium text-primary">{source.number}</span>{source.title}
                  </th>
                  {searches.map((key) => {
                    const rank = source.ranks[key]
                    return (
                      <td key={key} className="text-right">
                        <span className={cn('rounded-md px-1.5 py-0.5', rank ? rank <= 5 && 'bg-primary/10 font-medium text-primary' : 'text-muted-foreground')}>
                          {rank ?? '–'}
                        </span>
                      </td>
                    )
                  })}
                  {reranked && <td className="text-right">{source.retrieval_rank}</td>}
                  {reranked && <td className="text-right">{source.rerank_score?.toFixed(2) ?? '–'}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-muted-foreground">
          Rank of each paper's best passage in each search. Top 5 is shaded, and – means that search didn't return it.
          {reranked && ' Before rerank is its place in the combined list.'}
        </p>
      </div>
    </details>
  )
}
