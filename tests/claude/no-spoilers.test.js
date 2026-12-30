// The promise: no tool ever returns text from after the reader's place.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { shelf } from './helpers.js'

test('no tool returns a later word, wherever the reader is', async () => {
  // Every word is numbered, so a leak shows up as a number that is too high.
  const count = 20_000
  const text = Array.from({ length: count }, (_, i) => `w${i} lamp${i % 40 ? '' : '.\n\n'}`).join(' ')
  const { call, library } = await shelf({ 'numbers.txt': text })
  const book = 'numbers'
  for (const last of [3, 4, 57, 999, 5000, 12_345, count - 2]) {
    await call('set_place', { book, last_sentence: `w${last - 1} lamp w${last} lamp` })
    const answers = await Promise.all([
      call('search_book', { book, query: 'lamp', limit: 10 }),
      call('search_book', { book, query: `w${last} w${last + 1} w${last + 2} w${count - 1}`, limit: 10 }),
      call('read_recent', { book, characters: 8000 }),
      call('get_place', { book }),
    ])
    const highest = Math.max(...answers.join(' ').match(/\bw\d+/g).map((w) => Number(w.slice(1))))
    assert.equal(highest, last)
  }
  for (const percent of [0.1, 1, 33.3, 50, 99.9]) {
    await call('set_place', { book, percent })
    const place = await library.place(await library.book(book))
    const allowed = text.replace(/\s+/g, ' ').slice(0, place + 200).match(/w\d+/g).length
    const seen = (await call('read_recent', { book })).match(/\bw\d+/g).map((w) => Number(w.slice(1)))
    assert.ok(Math.max(...seen) <= allowed)
  }
})

test('the answer to the mystery appears only once it has been read', async () => {
  const { call } = await shelf()
  const book = 'corran head'
  const ask = () => call('search_book', { book, query: 'Petra closed the valve', limit: 10 })
  await call('set_place', { book, finished_chapter: '3' })
  assert.doesNotMatch(await ask(), /I closed the valve/)
  await call('set_place', { book, finished_chapter: 'four' })
  assert.match(await ask(), /I closed the valve/)
  await call('set_place', { book, finished_chapter: 'One' }) // going back hides it again
  assert.doesNotMatch(await ask(), /I closed the valve/)
})

test('nothing can be read until a place is set', async () => {
  const { call } = await shelf()
  await assert.rejects(call('search_book', { book: 'corran', query: 'valve' }), /isn't set/)
  await assert.rejects(call('read_recent', { book: 'corran' }), /isn't set/)
  assert.match(await call('get_place', { book: 'corran' }), /not started/)
})

test('messages about a place never name a chapter the reader has not reached', async () => {
  const text = '# x\n\nCHAPTER 1\n\nOne two three four.\n\nTHE DEATH OF ANNA\n\nShe dies. She dies in the snow at night.\n\nTHE DEATH OF ANNA\n\nEnd.'
  const { call } = await shelf({ 'anna.txt': text })
  const messages = [await call('set_place', { book: 'anna', finished_chapter: '1' }), await call('get_place', { book: 'anna' })]
  for (const args of [{ finished_chapter: 'death' }, { finished_chapter: '9' }, { last_sentence: 'words that are not there' }]) {
    messages.push(await call('set_place', { book: 'anna', ...args }).catch((e) => e.message))
  }
  assert.doesNotMatch(messages.join('\n'), /anna\b(?=.*snow)|DEATH|dies/)
})
