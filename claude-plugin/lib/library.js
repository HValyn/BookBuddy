// Finds books in the reader's folder and remembers the reader's place in each.
import { createHash } from 'node:crypto'
import { mkdir, readFile, readdir, rename, stat, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { basename, dirname, join, resolve } from 'node:path'
import { parseBook } from './book.js'

const MAX_BOOK_BYTES = 200_000_000
const MAX_DEPTH = 4 // enough for Author/Series/Book folders
const MAX_BOOKS = 2000

const expandHome = (path) => resolve(path.replace(/^~(?=$|[\\/])/, homedir()))
const simple = (text) => text.toLowerCase().replace(/\.(epub|txt)$/, '').replace(/[^\p{L}\p{N}\p{M}]+/gu, ' ').trim()

export class Library {
  constructor(folder, placesFile = join(homedir(), '.bookbuddy', 'places.json')) {
    this.folder = expandHome(folder)
    this.placesFile = placesFile
    this.open = null // the last book read, so that it isn't parsed again for every question
  }

  /** Paths of the EPUB and TXT files in the books folder. Links are not followed. */
  async files() {
    const found = []
    const look = async (folder, depth) => {
      const entries = await readdir(folder, { withFileTypes: true })
      for (const entry of entries.sort((a, b) => a.name.localeCompare(b.name))) {
        if (entry.name.startsWith('.') || found.length >= MAX_BOOKS) continue
        const path = join(folder, entry.name)
        if (entry.isDirectory() && depth < MAX_DEPTH) await look(path, depth + 1).catch(() => {})
        else if (entry.isFile() && /\.(epub|txt)$/i.test(entry.name)) found.push(path)
      }
    }
    try {
      await look(this.folder, 1)
    } catch {
      throw new Error(`The books folder ${this.folder} can't be opened. Create it, or choose another folder in the BookBuddy settings.`)
    }
    return found
  }

  /** Opens a book by its name or part of it. Only files in the books folder can be opened. */
  async book(name) {
    const files = await this.files()
    const wanted = simple(name)
    let matches = files.filter((f) => simple(basename(f)) === wanted)
    if (!matches.length && wanted) matches = files.filter((f) => simple(basename(f)).includes(wanted))
    if (!matches.length) throw new Error(`No book called "${name}" is in ${this.folder}. Use list_books to see what is there.`)
    if (matches.length > 1) {
      throw new Error(`More than one book matches "${name}": ${matches.slice(0, 10).map((f) => basename(f)).join('; ')}`)
    }
    const [path] = matches
    const { size, mtimeMs } = await stat(path)
    if (size > MAX_BOOK_BYTES) throw new Error('This file is too large to be a book.')
    if (this.open?.path !== path || this.open.mtimeMs !== mtimeMs) {
      const data = await readFile(path)
      this.open = {
        ...parseBook(data, path), path, mtimeMs, title: basename(path).replace(/\.(epub|txt)$/i, ''),
      }
      // Places are kept by the text itself, so renaming or moving a book doesn't lose them.
      this.open.id = createHash('sha256').update(this.open.text).digest('hex').slice(0, 32)
    }
    return this.open
  }

  async places() {
    try {
      return JSON.parse(await readFile(this.placesFile, 'utf8'))
    } catch (error) {
      if (error.code === 'ENOENT') return {}
      throw new Error(`The saved places in ${this.placesFile} can't be read. Fix or remove that file.`)
    }
  }

  async place(book) {
    const place = (await this.places())[book.id]?.place
    return Number.isInteger(place) ? Math.min(Math.max(place, 0), book.text.length) : 0
  }

  async savePlace(book, place) {
    const places = await this.places()
    places[book.id] = { title: book.title, place }
    await mkdir(dirname(this.placesFile), { recursive: true })
    const draft = `${this.placesFile}.${process.pid}.tmp`
    await writeFile(draft, JSON.stringify(places, null, 2))
    await rename(draft, this.placesFile) // replaced in one step, so a crash can't leave half a file
  }
}
