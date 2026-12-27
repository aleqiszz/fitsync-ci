// Talks to the FitSync AI service (ai/service/main.py).
export const AI_URL: string = import.meta.env.VITE_AI_URL ?? 'http://localhost:8000'

export interface Embedding { embedding: number[]; color_feat: number[] }

export async function embedImage(image: Blob): Promise<Embedding> {
  const body = new FormData()
  body.append('file', image, 'item.png')
  const res = await fetch(`${AI_URL}/embed`, { method: 'POST', body })
  if (!res.ok) throw new Error('AI service could not read the photo.')
  return res.json() as Promise<Embedding>
}

export interface TagSuggestion {
  source: string
  fields: Record<string, unknown>
  confidence: Record<string, number>
  embedding: number[]
  trained: boolean
}

// Reads one clothing photo and returns suggested tags. Nothing is saved.
export async function suggestTags(photo: Blob): Promise<TagSuggestion> {
  const body = new FormData()
  body.append('photo', photo, 'item.jpg')
  const res = await fetch(`${AI_URL}/tag`, { method: 'POST', body })
  if (!res.ok) throw new Error('AI service could not read the photo.')
  return res.json() as Promise<TagSuggestion>
}
