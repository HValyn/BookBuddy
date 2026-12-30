// Starts the real server and talks to it the way Claude does.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { readFile } from 'node:fs/promises'
import { createInterface } from 'node:readline'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { tools } from '../../claude-plugin/lib/tools.js'
import { shelf } from './helpers.js'

const SERVER = fileURLToPath(new URL('../../claude-plugin/server.js', import.meta.url))

test('the server speaks MCP and answers in order', async () => {
  const { root, folder } = await shelf()
  const child = spawn(process.execPath, [SERVER], { env: { ...process.env, HOME: root, USERPROFILE: root, BOOKS_FOLDER: folder } })
  const replies = []
  createInterface({ input: child.stdout }).on('line', (line) => replies.push(JSON.parse(line)))
  const call = (id, name, args) => ({ id, method: 'tools/call', params: { name, arguments: args } })
  const messages = [
    { id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18' } },
    { method: 'notifications/initialized' },
    { id: 2, method: 'tools/list' },
    call(3, 'search_book', { book: 'corran', query: 'valve' }),
    call(4, 'set_place', { book: 'corran', finished_chapter: '1' }),
    call(5, 'search_book', { book: 'corran', query: 'valve' }),
    call(6, 'nothing', {}),
    { id: 7, method: 'constructor' },
    { id: 8, method: 'ping' },
  ]
  child.stdin.write(messages.map((m) => JSON.stringify({ jsonrpc: '2.0', ...m })).join('\n') + '\n{oops\n')
  child.stdin.end()
  await new Promise((done) => child.on('close', done))
  assert.deepEqual(replies.map((r) => r.id), [1, 2, 3, 4, 5, 6, 7, 8, null])
  assert.equal(replies[0].result.protocolVersion, '2025-06-18')
  for (const tool of replies[1].result.tools) {
    assert.ok(tool.title && tool.description && tool.annotations.title && !('run' in tool))
    assert.equal(tool.annotations.readOnlyHint, tool.name !== 'set_place')
  }
  assert.equal(replies[2].result.isError, true)
  assert.match(replies[4].result.content[0].text, /closed by hand/)
  assert.equal(replies[5].error.code, -32602)
  assert.equal(replies[6].error.code, -32601)
  assert.deepEqual(replies[7].result, {})
})

test('every package file gives the same version, and lists the same tools', async () => {
  const load = async (path) => JSON.parse(await readFile(new URL(`../../claude-plugin/${path}`, import.meta.url), 'utf8'))
  const manifest = await load('manifest.json')
  assert.equal((await load('.claude-plugin/plugin.json')).version, manifest.version)
  assert.ok((await readFile(SERVER, 'utf8')).includes(`VERSION = '${manifest.version}'`))
  assert.deepEqual(manifest.tools.map((t) => t.name), tools.map((t) => t.name))
})
