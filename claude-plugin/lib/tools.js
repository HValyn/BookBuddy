// What Claude can do with a book. Every tool that returns book text cuts it at the reader's place first.
import { basename } from 'node:path'
import { chapterAt, describePlace, placeFromChapter, placeFromPercent, placeFromQuote } from './place.js'
import { search } from './search.js'

const book = { type: 'string', description: 'The book’s file name, or a distinctive part of it, as shown by list_books.' }
const reading = { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false }

async function readSoFar(library, name) {
  const found = await library.book(name)
  const place = await library.place(found)
  if (!place) {
    throw new Error(`The reader's place in "${found.title}" isn't set. Ask how far they have read, then use set_place.`)
  }
  return { found, place, text: found.text.slice(0, place) }
}

const label = (found, position) => {
  const chapter = chapterAt(found, position)
  return `[${Math.floor((position / found.text.length) * 100)}%${chapter ? `, ${chapter}` : ''}]`
}

export const tools = [
  {
    name: 'list_books',
    title: 'List books',
    description: 'Lists the EPUB and TXT books in the reader’s books folder.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    annotations: { title: 'List books', ...reading },
    async run(library) {
      const files = await library.files()
      if (!files.length) return `No EPUB or TXT books are in ${library.folder} yet.`
      const shown = files.slice(0, 200).map((f) => `- ${basename(f)}`).join('\n')
      return files.length > 200 ? `${shown}\n…and ${files.length - 200} more. Ask the reader for the title.` : shown
    },
  },
  {
    name: 'get_place',
    title: 'Check reading place',
    description: 'Tells how far the reader has read in a book.',
    inputSchema: { type: 'object', properties: { book }, required: ['book'], additionalProperties: false },
    annotations: { title: 'Check reading place', ...reading },
    async run(library, args) {
      const found = await library.book(args.book)
      return `"${found.title}": ${describePlace(found, await library.place(found))}.`
    },
  },
  {
    name: 'set_place',
    title: 'Set reading place',
    description: 'Saves how far the reader has read, which decides how much of the book the other tools can see. Use it only with a place the reader has stated themselves, never to look ahead. Give exactly one of last_sentence (the most exact), finished_chapter or percent.',
    inputSchema: {
      type: 'object',
      properties: {
        book,
        last_sentence: { type: 'string', description: 'At least four words copied from the last sentence the reader has read.' },
        finished_chapter: { type: 'string', description: 'Number or title of the last chapter the reader has finished.' },
        percent: { type: 'number', minimum: 0, maximum: 100, description: 'Percentage shown by the reader’s e-reader. Approximate.' },
      },
      required: ['book'],
      additionalProperties: false,
    },
    annotations: { title: 'Set reading place', readOnlyHint: false, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    async run(library, args) {
      const given = ['last_sentence', 'finished_chapter', 'percent'].filter((key) => args[key] !== undefined)
      if (given.length !== 1) throw new Error('Give exactly one of last_sentence, finished_chapter or percent.')
      const found = await library.book(args.book)
      const place = {
        last_sentence: () => placeFromQuote(found, args.last_sentence),
        finished_chapter: () => placeFromChapter(found, args.finished_chapter),
        percent: () => placeFromPercent(found, args.percent),
      }[given[0]]()
      await library.savePlace(found, place)
      return `Place saved in "${found.title}": ${describePlace(found, place)}.`
    },
  },
  {
    name: 'search_book',
    title: 'Search what has been read',
    description: 'Finds passages about a person, place, object or event in the part of the book the reader has already read. It matches words, so use names and words likely to appear in the text, and try other words if nothing useful comes back.',
    inputSchema: {
      type: 'object',
      properties: {
        book,
        query: { type: 'string', description: 'Names and key words to look for.' },
        limit: { type: 'integer', minimum: 1, maximum: 10, description: 'How many passages to return. 5 if left out.' },
      },
      required: ['book', 'query'],
      additionalProperties: false,
    },
    annotations: { title: 'Search what has been read', ...reading },
    async run(library, args) {
      const { found, place, text } = await readSoFar(library, args.book)
      const results = search(text, args.query, args.limit ?? 5)
      const read = `"${found.title}", read to ${describePlace(found, place)}.`
      if (!results.length) return `${read} Nothing in that part matches.`
      return `${read}\n\n${results.map((r) => `${label(found, r.start)}\n${r.text}`).join('\n\n')}`
    },
  },
  {
    name: 'read_recent',
    title: 'Read the latest pages',
    description: 'Returns the text just before the reader’s place. Use it for questions about what has just happened, or for a quick recap before reading on.',
    inputSchema: {
      type: 'object',
      properties: {
        book,
        characters: { type: 'integer', minimum: 500, maximum: 8000, description: 'How much text to return. 3000, about two pages, if left out.' },
      },
      required: ['book'],
      additionalProperties: false,
    },
    annotations: { title: 'Read the latest pages', ...reading },
    async run(library, args) {
      const { found, place, text } = await readSoFar(library, args.book)
      const from = Math.max(0, text.length - (args.characters ?? 3000))
      const start = from && text.indexOf(' ', from) !== -1 ? text.indexOf(' ', from) + 1 : from
      return `"${found.title}", read to ${describePlace(found, place)}.\n\n${label(found, start)}\n${text.slice(start)}`
    },
  },
]

/** Checks arguments against a tool's schema. Covers the few kinds of rule used above. */
export function checkArguments(tool, args) {
  const { properties, required = [] } = tool.inputSchema
  for (const name of required) if (args[name] === undefined) throw new Error(`${name} is missing.`)
  for (const [name, value] of Object.entries(args)) {
    const rule = Object.hasOwn(properties, name) ? properties[name] : null
    if (!rule) throw new Error(`${name} is not an option of ${tool.name}.`)
    const right = rule.type === 'string' ? typeof value === 'string'
      : rule.type === 'integer' ? Number.isInteger(value) : Number.isFinite(value)
    if (!right) throw new Error(`${name} must be ${rule.type === 'string' ? 'text' : 'a number'}.`)
    if (value < rule.minimum || value > rule.maximum) throw new Error(`${name} must be from ${rule.minimum} to ${rule.maximum}.`)
  }
}
