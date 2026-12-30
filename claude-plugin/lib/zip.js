// Reads files from a zip archive, which is what an EPUB is.
import { inflateRawSync } from 'node:zlib'

const MAX_FILE_BYTES = 50_000_000 // stops a damaged or hostile archive from filling memory

/** Returns a function that gives a named file's bytes, or null if the archive doesn't have it. */
export function openZip(data) {
  const end = data.lastIndexOf(Buffer.from([0x50, 0x4b, 5, 6]))
  if (end === -1) throw new Error('This file is damaged, or is not an EPUB.')
  const files = new Map()
  let at = data.readUInt32LE(end + 16)
  for (let left = data.readUInt16LE(end + 10); left > 0; left--) {
    if (data.readUInt32LE(at) !== 0x02014b50) throw new Error('This EPUB is damaged.')
    const nameLength = data.readUInt16LE(at + 28)
    files.set(data.toString('utf8', at + 46, at + 46 + nameLength), {
      method: data.readUInt16LE(at + 10),
      size: data.readUInt32LE(at + 20),
      header: data.readUInt32LE(at + 42),
    })
    at += 46 + nameLength + data.readUInt16LE(at + 30) + data.readUInt16LE(at + 32)
  }
  return (name) => {
    const file = files.get(name)
    if (!file) return null
    const start = file.header + 30 + data.readUInt16LE(file.header + 26) + data.readUInt16LE(file.header + 28)
    const bytes = data.subarray(start, start + file.size)
    if (file.method === 0) return bytes
    if (file.method === 8) return inflateRawSync(bytes, { maxOutputLength: MAX_FILE_BYTES })
    throw new Error('This EPUB uses a kind of compression that is not supported.')
  }
}
