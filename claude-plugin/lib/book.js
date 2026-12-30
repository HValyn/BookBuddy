// Turns an EPUB or TXT file into plain text plus a list of where its chapters start.
import { posix } from 'node:path'
import { openZip } from './zip.js'

const TAG = /<(?:"[^"]*"|'[^']*'|[^'">])*>/g
const BLOCK = /<\/?(?:p|div|h[1-6]|li|ul|ol|blockquote|section|article|tr|table|pre|hr)\b(?:"[^"]*"|'[^']*'|[^'">])*>/gi
const ENTITIES = {
  amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', shy: '', mdash: '—', ndash: '–', hellip: '…',
  lsquo: '‘', rsquo: '’', ldquo: '“', rdquo: '”', laquo: '«', raquo: '»', copy: '©', deg: '°', middot: '·',
  eacute: 'é', egrave: 'è', ecirc: 'ê', agrave: 'à', aacute: 'á', acirc: 'â', auml: 'ä', ouml: 'ö', uuml: 'ü',
  ccedil: 'ç', ntilde: 'ñ', oacute: 'ó', iacute: 'í', uacute: 'ú', iuml: 'ï', ocirc: 'ô', szlig: 'ß', aelig: 'æ',
}
// Marks around headings while the text is being built. Removed from the book's own text first.
const HEADING_START = '\u0001'
const HEADING_END = '\u0002'

const decode = (text) => text.replace(/&(#x[\da-f]+|#\d+|\w+);/gi, (whole, code) => {
  if (code[0] !== '#') return ENTITIES[code] ?? whole
  const value = /^#x/i.test(code) ? parseInt(code.slice(2), 16) : Number(code.slice(1))
  return value > 0 && value <= 0x10ffff ? String.fromCodePoint(value) : ''
})

const tidy = (text) => text
  .replace(/[^\S\n]+/g, ' ').replace(/ ?\n ?/g, '\n').replace(/\n{3,}/g, '\n\n').trim()

const plain = (html) => tidy(decode(html.replace(TAG, ' ')).replace(/\s+/g, ' '))

function htmlToText(html) {
  return tidy(decode(html
    .replace(/[\u0001\u0002]/g, '')
    .replace(/<!--[\s\S]*?-->/g, '')
    .replace(/<(head|script|style)\b[\s\S]*?<\/\1>/gi, '')
    .replace(/\s+/g, ' ')
    .replace(/<h[1-3]\b(?:"[^"]*"|'[^']*'|[^'">])*>/gi, (tag) => tag + HEADING_START)
    .replace(/<\/h[1-3]>/gi, (tag) => HEADING_END + tag)
    .replace(/<br\b[^>]*>/gi, '\n')
    .replace(BLOCK, '\n\n')
    .replace(TAG, '')))
}

/** Takes the heading marks out of the text and notes where each heading was. */
function collectHeadings(marked) {
  let text = ''
  const chapters = []
  for (const part of marked.split(HEADING_START)) {
    const end = part.indexOf(HEADING_END)
    if (end !== -1) {
      const title = part.slice(0, end).replace(/\s+/g, ' ').trim()
      if (title) chapters.push({ title, start: text.length })
    }
    text += part.replaceAll(HEADING_END, '')
  }
  return { text, chapters }
}

const attribute = (tag, name) => {
  const found = tag.match(new RegExp(`\\s${name}\\s*=\\s*(?:"([^"]*)"|'([^']*)')`, 'i'))
  return found ? decode(found[1] ?? found[2]) : ''
}

function parseEpub(data) {
  const read = openZip(data)
  const text = (name) => read(name)?.toString('utf8') ?? ''
  const root = attribute(text('META-INF/container.xml').match(/<(?:\w+:)?rootfile\b[^>]*>/i)?.[0] ?? '', 'full-path')
  const packageFile = text(root)
  if (!packageFile) throw new Error('This EPUB is damaged: its contents list is missing.')
  const resolve = (href, from = root) => {
    const clean = href.split('#')[0]
    let path = clean
    try { path = decodeURIComponent(clean) } catch { /* a stray % in a file name */ }
    return posix.normalize(posix.join(posix.dirname(from), path))
  }

  const items = new Map()
  for (const [tag] of packageFile.matchAll(/<(?:\w+:)?item\b[^>]*>/gi)) {
    items.set(attribute(tag, 'id'), {
      path: resolve(attribute(tag, 'href')), type: attribute(tag, 'media-type'), use: attribute(tag, 'properties'),
    })
  }
  // The spine is the reading order. The item list is not.
  const order = [...packageFile.matchAll(/<(?:\w+:)?itemref\b[^>]*>/gi)]
    .map(([tag]) => items.get(attribute(tag, 'idref')))
    .filter((item) => item && /html/i.test(item.type) && !/\bnav\b/.test(item.use))
  if (order.some((item) => text('META-INF/encryption.xml').includes(encodeURI(item.path)))) {
    throw new Error('This book is copy-protected (DRM), so it cannot be read.')
  }

  // Many books style chapter titles without heading tags, so the table of contents fills those in.
  const contents = new Map()
  for (const { path, type, use } of items.values()) {
    const links = /\bnav\b/.test(use) ? [...text(path).matchAll(/<a\b[^>]*>[\s\S]*?<\/a>/gi)].map(([a]) => [attribute(a, 'href'), plain(a)])
      : type === 'application/x-dtbncx+xml' ? [...text(path).matchAll(/<text>([\s\S]*?)<\/text>\s*<\/navLabel>\s*(<content\b[^>]*>)/gi)].map(([, t, c]) => [attribute(c, 'src'), plain(t)])
        : []
    for (const [href, title] of links) {
      const target = resolve(href, path)
      if (title && !contents.has(target)) contents.set(target, title)
    }
  }

  let book = ''
  const chapters = []
  for (const { path } of order) {
    const section = collectHeadings(htmlToText(text(path)))
    if (!section.text) continue
    if (book) book += '\n\n'
    if (!section.chapters.length && contents.has(path)) section.chapters = [{ title: contents.get(path), start: 0 }]
    for (const c of section.chapters) chapters.push({ title: c.title, start: book.length + c.start })
    book += section.text
  }
  return { text: book, chapters }
}

function parseTxt(data) {
  const text = tidy(data.toString('utf8').replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n')
    .replace(/[^\S\n]+\n/g, '\n').replace(/(?<!\n)\n(?!\n)/g, ' '))
  const chapters = []
  for (const line of text.matchAll(/(?<=^|\n\n)[^\n]{1,80}(?=\n\n)/g)) {
    const title = line[0]
    const isHeading = /^(chapter|part|book|prologue|epilogue)\b/i.test(title) || (/\p{Lu}/u.test(title) && !/\p{Ll}/u.test(title))
    if (isHeading && !/["“”]/.test(title)) chapters.push({ title, start: line.index })
  }
  return { text, chapters }
}

export function parseBook(data, fileName) {
  const book = /\.epub$/i.test(fileName) ? parseEpub(data) : parseTxt(data)
  if (!book.text) throw new Error('No text was found in this book.')
  return book
}
