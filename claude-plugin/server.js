#!/usr/bin/env node
// BookBuddy's MCP server. Claude starts it on the reader's computer and talks to it over standard
// input and output, one JSON message per line. It makes no network requests.
import { createInterface } from 'node:readline'
import { Library } from './lib/library.js'
import { checkArguments, tools } from './lib/tools.js'

const VERSION = '0.1.0'
const PROTOCOLS = ['2025-11-25', '2025-06-18', '2025-03-26', '2024-11-05']
const INSTRUCTIONS = `BookBuddy lets you discuss a book with someone who is still reading it, without spoilers.
Before discussing a book, check the reader's place with get_place. If it isn't set, ask how far they have read. Move it only when they tell you they have read further.
Answer from what the tools return. If you know the book from elsewhere, don't use or hint at anything beyond the reader's place, including whether a guess of theirs is right.
If the answer isn't in what they have read, say so.`

// A setting left unfilled can arrive as the literal "${...}" text.
const setting = process.env.BOOKS_FOLDER
const library = new Library(setting && !setting.startsWith('${') ? setting : '~/Books')

const handlers = {
  initialize: ({ protocolVersion }) => ({
    protocolVersion: PROTOCOLS.includes(protocolVersion) ? protocolVersion : PROTOCOLS[0],
    capabilities: { tools: {} },
    serverInfo: { name: 'bookbuddy', title: 'BookBuddy', version: VERSION },
    instructions: INSTRUCTIONS,
  }),
  ping: () => ({}),
  'tools/list': () => ({ tools: tools.map(({ run, ...description }) => description) }),
  'tools/call': async ({ name, arguments: args = {} }) => {
    const tool = tools.find((t) => t.name === name)
    if (!tool) throw Object.assign(new Error(`Unknown tool: ${name}`), { code: -32602 })
    try {
      checkArguments(tool, args)
      return { content: [{ type: 'text', text: await tool.run(library, args) }] }
    } catch (error) {
      return { content: [{ type: 'text', text: error.message }], isError: true }
    }
  },
}

const send = (message) => process.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', ...message })}\n`)

async function answer(line) {
  let message
  try {
    message = JSON.parse(line)
  } catch {
    return send({ id: null, error: { code: -32700, message: 'Not valid JSON.' } })
  }
  if (message?.id === undefined || !message.method) return // notifications need no answer
  const handler = Object.hasOwn(handlers, message.method) ? handlers[message.method] : null
  if (!handler) return send({ id: message.id, error: { code: -32601, message: `Unknown method: ${message.method}` } })
  try {
    send({ id: message.id, result: await handler(message.params ?? {}) })
  } catch (error) {
    send({ id: message.id, error: { code: error.code ?? -32603, message: error.message } })
  }
}

// One at a time, so that a question sent right after set_place sees the new place.
let queue = Promise.resolve()
createInterface({ input: process.stdin }).on('line', (line) => {
  if (line.trim()) queue = queue.then(() => answer(line))
})
