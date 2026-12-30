# BookBuddy for Claude

Discuss a book with Claude while you're still reading it. You say how far you've got, and Claude can only look up the part before that. Later chapters are never sent to it.

## Try asking

- "I'm reading *The Lamp at Corran Head* and I've just finished chapter two. Who do you think put out the lamp?"
- "Remind me who Joss Hanley is."
- "I haven't picked this up in a month. Give me a quick recap of where I was."

## Install

You need EPUB or TXT books in one folder on your computer. The default is a folder called `Books` in your home folder.

**Claude desktop app on Mac or Windows:** download `bookbuddy.mcpb` from the [latest release](https://github.com/HValyn/BookBuddy/releases/latest) and double-click it, or open **Settings > Extensions > Advanced settings > Install Extension** and choose the file. Then pick your books folder. This version is new and hasn't been tried in the app on Mac or Windows yet, so please [report](https://github.com/HValyn/BookBuddy/issues) anything that goes wrong.

**Claude Code on Mac, Windows or Linux** (needs [Node.js](https://nodejs.org) 18 or newer). Change the folder to where your books are:

```bash
claude plugin marketplace add HValyn/BookBuddy
claude plugin install bookbuddy@bookbuddy --config books_folder="$HOME/Books"
```

The desktop app has no extension settings on Linux, so use Claude Code there. BookBuddy doesn't work on Claude's website or phone apps, because it runs on your own computer.

## Telling it where you are

| You say | How exact |
|---|---|
| The last sentence you read, or at least four words of it | Exact |
| The last chapter you finished | Exact, if the book's chapters are labelled |
| The percentage on your e-reader | Approximate: e-readers count differently, so it may be slightly ahead or behind |

Your place is remembered between conversations. If you say you're further back, the later part is hidden again, but anything already said in the same conversation stays there.

## What it can't promise

- **Claude may know a famous book from its training.** BookBuddy tells it not to use that, but can't make it forget.
- Claude is told to move your place only when you say so. You can check this, because Claude shows each use of **Set reading place**.
- Search matches words, not meaning, so Claude can miss a passage that uses different words.
- PDF, MOBI and copy-protected books can't be opened.

## Privacy

- BookBuddy runs on your computer, makes no network requests and collects nothing.
- The passages Claude looks up become part of your conversation with Claude. The rest of the book stays on your computer.
- It reads books only from the folder you chose. It saves your place in each book, with the book's title, in `.bookbuddy/places.json` in your home folder. Delete that file to clear it.

## Help

Report a problem in [GitHub Issues](https://github.com/HValyn/BookBuddy/issues). If no books are found, check that the folder in BookBuddy's settings exists and holds `.epub` or `.txt` files.

MIT licence. The code is plain JavaScript with no dependencies.
