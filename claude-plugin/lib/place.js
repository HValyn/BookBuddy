// Works out how far the reader has got, as a position in the book's text.
// Every message here may be read by the reader, so none of them may mention later text or chapter titles.

const NUMBERS = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(' ')
const TENS = 'twenty thirty forty fifty sixty seventy eighty ninety'.split(' ')
const MIN_QUOTE_WORDS = 4

/** Lower-case words with their end positions. Apostrophes are dropped so that don't, don’t and dont match. */
function words(text) {
  return [...text.matchAll(/[\p{L}\p{N}\p{M}]+(?:['’][\p{L}\p{N}\p{M}]+)*/gu)].map((m) => ({
    word: m[0].toLowerCase().replace(/['’]/g, ''), end: m.index + m[0].length,
  }))
}

export function placeFromQuote(book, quote) {
  const wanted = words(quote).map((w) => w.word)
  if (wanted.length < MIN_QUOTE_WORDS) throw new Error(`Give at least ${MIN_QUOTE_WORDS} words of the last sentence read.`)
  book.words ??= words(book.text)
  const ends = []
  for (let i = 0; i + wanted.length <= book.words.length; i++) {
    if (wanted.every((word, j) => book.words[i + j].word === word)) ends.push(book.words[i + wanted.length - 1].end)
  }
  if (!ends.length) throw new Error('Those words were not found in the book. Check the wording, or try another sentence.')
  if (ends.length > 1) throw new Error('Those words appear more than once in the book. Give a longer quote.')
  return ends[0]
}

export function placeFromPercent(book, percent) {
  if (!(percent >= 0 && percent <= 100)) throw new Error('The percentage must be from 0 to 100.')
  if (percent === 100) return book.text.length
  const at = Math.floor((book.text.length * percent) / 100)
  return Math.max(0, book.text.lastIndexOf(' ', at)) // never stop inside a word
}

/** "Chapter Twenty-One", "CHAPTER 21" and "21" all become comparable. */
function simplify(title) {
  return words(title).map((w) => w.word).join(' ')
    .replace(new RegExp(`\\b(${TENS.join('|')})(?: (${NUMBERS.slice(1, 10).join('|')}))?\\b`, 'g'),
      (_, ten, one) => String((TENS.indexOf(ten) + 2) * 10 + (one ? NUMBERS.indexOf(one) : 0)))
    .replace(new RegExp(`\\b(${NUMBERS.join('|')})\\b`, 'g'), (word) => String(NUMBERS.indexOf(word)))
}

export function placeFromChapter(book, chapter) {
  const wanted = simplify(chapter)
  if (!wanted) throw new Error('Give the number or title of the last chapter finished.')
  const number = wanted.match(/^(?:chapter )?(\d+)$/)?.[1]
  const titles = book.chapters.map((c) => simplify(c.title))
  let found = titles.flatMap((t, i) => (t === wanted ? [i] : []))
  if (!found.length) {
    const start = number ? new RegExp(`^(?:chapter )?${number}(?: |$)`) : null
    found = titles.flatMap((t, i) => (start ? start.test(t) : t.includes(wanted)) ? [i] : [])
  }
  if (found.length !== 1) {
    throw new Error(`${found.length ? 'More than one chapter matches that.' : 'No chapter matches that.'} Use the last sentence read instead.`)
  }
  return book.chapters[found[0] + 1]?.start ?? book.text.length
}

export function describePlace(book, place) {
  if (!place) return 'not started'
  const chapter = chapterAt(book, place - 1)
  const percent = place === book.text.length ? 100 : Math.floor((place / book.text.length) * 1000) / 10
  return `${percent}%${chapter ? `, in "${chapter}"` : ''}`
}

export const chapterAt = (book, position) => book.chapters.findLast((c) => c.start <= position)?.title ?? ''
