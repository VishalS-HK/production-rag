import { useState } from 'react'
import { ArrowUp, Square } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { Textarea } from '@/components/ui/textarea'
import type { Options, Transform } from '@/lib/chat'

const TRANSFORMS: Record<Transform, string> = {
  multi: 'Multi-query',
  hyde: 'HyDE',
  rewrite: 'Rewrite',
  none: 'None',
}

interface Props {
  options: Options
  onOptions: (options: Options) => void
  running: boolean
  onAsk: (question: string) => void
  onStop: () => void
}

export function Composer({ options, onOptions, running, onAsk, onStop }: Props) {
  const [text, setText] = useState('')
  const submit = () => {
    if (running || !text.trim()) return
    onAsk(text.trim())
    setText('')
  }
  return (
    <form
      onSubmit={(e) => (e.preventDefault(), submit())}
      className="rounded-2xl border bg-card p-2 shadow-sm focus-within:border-ring"
    >
      <Textarea
        autoFocus
        value={text}
        maxLength={1000}
        rows={1}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key !== 'Enter' || e.shiftKey || e.nativeEvent.isComposing) return
          e.preventDefault()
          submit()
        }}
        aria-label="Question"
        placeholder="Ask about the research…"
        className="max-h-40 min-h-10 resize-none border-0 bg-transparent text-base shadow-none focus-visible:ring-0 dark:bg-transparent"
      />
      <div className="flex items-center gap-4 pl-2">
        <div className="flex items-center gap-2">
          <Label htmlFor="transform" className="font-normal text-muted-foreground max-sm:sr-only">
            Query transform
          </Label>
          <Select
            value={options.transform}
            onValueChange={(v) => onOptions({ ...options, transform: v as Transform })}
          >
            <SelectTrigger id="transform" size="sm">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {Object.entries(TRANSFORMS).map(([value, label]) => (
                <SelectItem key={value} value={value}>{label}</SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        <div className="flex items-center gap-2">
          <Switch
            id="rerank"
            size="sm"
            checked={options.rerank}
            onCheckedChange={(rerank) => onOptions({ ...options, rerank })}
          />
          <Label htmlFor="rerank" className="font-normal text-muted-foreground">Rerank</Label>
        </div>
        {running ? (
          <Button key="stop" type="button" size="icon" variant="secondary" className="ml-auto rounded-full" onClick={onStop} aria-label="Stop">
            <Square className="fill-current" />
          </Button>
        ) : (
          <Button key="ask" type="submit" size="icon" className="ml-auto rounded-full" disabled={!text.trim()} aria-label="Ask">
            <ArrowUp />
          </Button>
        )}
      </div>
    </form>
  )
}
