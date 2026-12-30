// Word search (BM25) over the part of the book that has been read.

const PASSAGE = 900
const COMMON = new Set('a an and are as at be been but by did do does for from had has have he her him his how i if in into is it its me my no not of on or our she so that the their them then there they this to up us was we were what when where which who whom whose why will with would you your'.split(' '))

/** Cuts text into passages at paragraph ends, or at sentence ends when a paragraph is long. */
export function passages(text) {
  const out = []
  let start = 0
  while (start < text.length) {
    let end = Math.min(text.length, start + PASSAGE)
    if (end < text.length) {
      const piece = text.slice(start, end)
      const half = PASSAGE / 2
      const paragraph = piece.lastIndexOf('\n\n')
      const sentence = [...piece.matchAll(/[.!?…۔؟।。]["'”’»)]*\s/g)].at(-1)
      const space = piece.lastIndexOf(' ')
      if (paragraph > half) end = start + paragraph
      else if (sentence && sentence.index > half) end = start + sentence.index + sentence[0].length
      else if (space > half) end = start + space + 1
    }
    const body = text.slice(start, end)
    if (body.trim()) out.push({ text: body.trim(), start: start + body.length - body.trimStart().length })
    start = end
  }
  return out
}

function terms(text) {
  return (text.toLowerCase().replace(/['’]s\b/g, '').match(/[\p{L}\p{N}\p{M}]+/gu) ?? [])
    .filter((word) => !COMMON.has(word))
    .map((word) => (/^[a-z]{4,}$/.test(word) ? word.replace(/(?:ing|ied|ies|ed|es|s|e)$/, '') : word))
}

/**
 * The passages of `readSoFar` that best match the query, in reading order.
 * It is given only the text that has been read, so it has nothing later to find.
 */
export function search(readSoFar, query, limit) {
  const wanted = [...new Set(terms(query))]
  const all = passages(readSoFar).map((p) => ({ ...p, terms: terms(p.text) }))
  const average = all.reduce((sum, p) => sum + p.terms.length, 0) / (all.length || 1)
  const weight = new Map(wanted.map((term) => {
    const having = all.filter((p) => p.terms.includes(term)).length
    return [term, Math.log(1 + (all.length - having + 0.5) / (having + 0.5))]
  }))
  return all
    .map((p) => {
      let score = 0
      for (const term of wanted) {
        const count = p.terms.filter((t) => t === term).length
        score += (weight.get(term) * count * 2.2) / (count + 1.2 * (0.25 + (0.75 * p.terms.length) / average))
      }
      return { text: p.text, start: p.start, score }
    })
    .filter((p) => p.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, limit)
    .sort((a, b) => a.start - b.start)
}
