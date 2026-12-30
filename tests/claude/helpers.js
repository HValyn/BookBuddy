import { deflateRawSync } from 'node:zlib'
import { cp, mkdir, mkdtemp, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { Library } from '../../claude-plugin/lib/library.js'
import { checkArguments, tools } from '../../claude-plugin/lib/tools.js'

export const STORY = fileURLToPath(new URL('../../examples/the-lamp-at-corran-head.txt', import.meta.url))

/** A zip archive. Checksums are left at 0 because the reader doesn't use them. */
export function zip(files) {
  const local = [], central = []
  let offset = 0
  Object.entries(files).forEach(([name, text], i) => {
    const raw = Buffer.from(text), method = i % 2 ? 8 : 0 // both kinds
    const body = method ? deflateRawSync(raw) : raw, title = Buffer.from(name)
    const head = Buffer.alloc(30)
    head.writeUInt32LE(0x04034b50, 0); head.writeUInt16LE(method, 8)
    head.writeUInt32LE(body.length, 18); head.writeUInt32LE(raw.length, 22); head.writeUInt16LE(title.length, 26)
    const entry = Buffer.alloc(46)
    entry.writeUInt32LE(0x02014b50, 0); entry.writeUInt16LE(method, 10)
    entry.writeUInt32LE(body.length, 20); entry.writeUInt32LE(raw.length, 24); entry.writeUInt16LE(title.length, 28)
    entry.writeUInt32LE(offset, 42)
    local.push(head, title, body); central.push(entry, title)
    offset += 30 + title.length + body.length
  })
  const directory = Buffer.concat(central), end = Buffer.alloc(22)
  end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(Object.keys(files).length, 10)
  end.writeUInt32LE(directory.length, 12); end.writeUInt32LE(offset, 16)
  return Buffer.concat([...local, directory, end])
}

/** An EPUB whose file list is in a different order from its reading order. */
export function epub(sections, extra = {}) {
  const ids = sections.map((_, i) => `s${i}`)
  return zip({
    'META-INF/container.xml': '<container><rootfiles><rootfile full-path="OPS/book.opf"/></rootfiles></container>',
    'OPS/book.opf': `<package><manifest>${[...ids].reverse().map((id) => `<item id="${id}" href="text/${id}%20x.xhtml" media-type="application/xhtml+xml"/>`).join('')}
      <item id="toc" href="toc.ncx" media-type="application/x-dtbncx+xml"/></manifest>
      <spine>${ids.map((id) => `<itemref idref="${id}"/>`).join('')}</spine></package>`,
    ...Object.fromEntries(sections.map((body, i) => [`OPS/text/s${i} x.xhtml`, `<html><head><title>no</title></head><body>${body}</body></html>`])),
    ...extra,
  })
}

/** A books folder holding the given files and the sample story, with a way to call the tools. */
export async function shelf(files = {}) {
  const root = await mkdtemp(join(tmpdir(), 'bookbuddy-'))
  const folder = join(root, 'books')
  await mkdir(folder)
  await cp(STORY, join(folder, 'the-lamp-at-corran-head.txt'))
  for (const [name, data] of Object.entries(files)) await writeFile(join(folder, name), data)
  const library = new Library(folder, join(root, 'state', 'places.json'))
  const call = (name, args = {}) => {
    const tool = tools.find((t) => t.name === name)
    checkArguments(tool, args)
    return tool.run(library, args)
  }
  return { root, folder, library, call }
}
