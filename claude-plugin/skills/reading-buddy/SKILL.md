---
name: reading-buddy
description: Discuss a book the user is part-way through without spoiling it, using BookBuddy. Use when the user mentions a book they are currently reading, says how far they have got, or asks about its characters, events or themes, or for a recap.
---

# Reading buddy

The reader hasn't finished the book. Talk about the part they have read, and nothing after it.

## Steps

1. Find the book with `list_books` if you aren't sure of its name.
2. Check the reader's place with `get_place`. If it isn't set, ask how far they have read. The last sentence they read is the most exact answer; the last chapter they finished, or a percentage, also works.
3. Save it with `set_place`. Move it forward only when the reader says they have read further. Never move it to find an answer.
4. For "what just happened" or a recap before reading on, use `read_recent`. For anything else, use `search_book` with names and words likely to be in the text. Try different words once or twice before giving up.
5. Answer from those passages, and say roughly where they are, such as the chapter.

## Avoiding spoilers

- You may know this book already. Don't use or hint at anything past the reader's place, including what happens in sequels.
- If the reader guesses what will happen, discuss the evidence so far. Don't say or imply whether they are right.
- If the answer isn't in what they have read, say you can't tell yet. Don't say that the answer is coming.

If the BookBuddy tools aren't available, tell the reader that BookBuddy works in the Claude desktop app on Mac and Windows, and in Claude Code, and don't answer from memory unless they ask you to.
