import assert from 'node:assert/strict'
import { mkdir, readFile, symlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { test } from 'node:test'
import { parseBook } from '../../claude-plugin/lib/book.js'
import { passages, search } from '../../claude-plugin/lib/search.js'
import { epub, shelf } from './helpers.js'

test('an EPUB is read in its reading order, with whole words and its chapters', () => {
  const book = parseBook(epub([
    '<h1>Chapter\n One</h1><p>Don&#8217;t <i>st</i>op &mdash; she said.</p><!-- no --><p>Line<br/>two</p>',
    '<p class="title">Second</p><p>Middle.</p>',
    '<h2 title="a > b">Chapter 3</h2><p>Last.</p>',
  ], {
    'OPS/toc.ncx': '<ncx><navMap><navPoint><navLabel><text>The Second</text></navLabel><content src="text/s1%20x.xhtml#a"/></navPoint></navMap></ncx>',
  }), 'b.epub')
  assert.equal(book.text, 'Chapter One\n\nDon’t stop — she said.\n\nLine\ntwo\n\nSecond\n\nMiddle.\n\nChapter 3\n\nLast.')
  assert.deepEqual(book.chapters.map((c) => [c.title, book.text.slice(c.start, c.start + 6)]),
    [['Chapter One', 'Chapte'], ['The Second', 'Second'], ['Chapter 3', 'Chapte']])
})

test('copy-protected and damaged books are explained', () => {
  const locked = epub(['<p>x</p>'], { 'META-INF/encryption.xml': '<CipherReference URI="OPS/text/s0%20x.xhtml"/>' })
  assert.throws(() => parseBook(locked, 'b.epub'), /copy-protected/)
  assert.throws(() => parseBook(Buffer.from('not a zip'), 'b.epub'), /damaged/)
  assert.throws(() => parseBook(Buffer.from('  '), 'b.txt'), /No text/)
})

test('a place can be set by quote, chapter or percentage', async () => {
  const { call } = await shelf()
  const set = (args) => call('set_place', { book: 'corran', ...args })
  assert.match(await set({ last_sentence: 'IT DID NOT CARRY fish' }).catch((e) => e.message), /not found/)
  assert.match(await set({ last_sentence: 'in, or worn through. The valve' }).catch((e) => e.message), /not found/)
  assert.match(await set({ last_sentence: 'clogged or worn through, the valve' }), /1\d(\.\d)?%, in "ONE"/)
  assert.match(await set({ finished_chapter: 'Chapter Two' }), /in "TWO"/)
  assert.match(await set({ percent: 100 }), /100%/)
  await assert.rejects(set({ last_sentence: 'too short' }), /at least 4/)
  await assert.rejects(set({ last_sentence: 'hundred and twelve steps' }), /more than once/)
  await assert.rejects(set({ percent: 5, finished_chapter: '1' }), /exactly one/)
  await assert.rejects(set({}), /exactly one/)
})

test('places are remembered, and survive renaming the book', async () => {
  const { call, folder, library } = await shelf()
  await call('set_place', { book: 'corran', finished_chapter: '2' })
  await writeFile(join(folder, 'renamed.txt'), await readFile(join(folder, 'the-lamp-at-corran-head.txt')))
  assert.match(await call('get_place', { book: 'renamed' }), /in "TWO"/)
  await writeFile(library.placesFile, '{broken')
  await assert.rejects(call('get_place', { book: 'corran' }), /can't be read/)
})

test('only books inside the folder can be opened', async () => {
  const { root, folder, call } = await shelf()
  await writeFile(join(root, 'secret.txt'), 'secret words here now')
  await symlink(join(root, 'secret.txt'), join(folder, 'link.txt'))
  await writeFile(join(folder, 'notes.md'), 'x')
  await mkdir(join(folder, 'Author'))
  await writeFile(join(folder, 'Author', 'Deep.txt'), 'deep')
  assert.equal(await call('list_books'), '- Deep.txt\n- the-lamp-at-corran-head.txt')
  for (const book of ['../secret', join(root, 'secret.txt'), 'link', 'notes', '']) {
    await assert.rejects(call('get_place', { book }), /No book called/)
  }
})

test('wrong arguments are refused with a reason', async () => {
  const { call } = await shelf()
  assert.throws(() => call('search_book', { book: 'x' }), /query is missing/)
  assert.throws(() => call('search_book', { book: 'x', query: 'y', limit: 99 }), /from 1 to 10/)
  assert.throws(() => call('get_place', { book: 'x', constructor: 1 }), /not an option/)
  assert.throws(() => call('get_place', { book: 5 }), /must be text/)
})

test('passages cover the text once, and search puts the best ones in reading order', () => {
  const text = Array.from({ length: 900 }, (_, i) => `Sentence ${i} is here.${i % 7 ? '' : '\n\n'}`).join(' ')
  const squash = (s) => s.replace(/\s/g, '')
  assert.equal(squash(passages(text).map((p) => p.text).join('')), squash(text))
  for (const p of passages(text)) assert.equal(text.slice(p.start, p.start + p.text.length), p.text)
  const found = search(text, 'sentences 800 and 20', 2)
  assert.match(found[0].text, /Sentence 20 /)
  assert.match(found[1].text, /Sentence 800 /)
  assert.deepEqual(search(text, 'the of', 5), [])
})
