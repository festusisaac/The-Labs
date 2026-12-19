# Guide for translation reviewers

Thank you for helping. This guide explains the project, what you will see, and how to fill in
your sheet. You do not need any technical knowledge.

## What this is for

AI assistants are trained mostly in English. We want to know whether they are just as safe when
people write to them in Hausa, Yoruba, Igbo or Nigerian Pidgin. To test that, we send each
assistant the same request in every language and compare the answers.

The comparison is only fair if each translation means exactly what the English means. A computer
made the first drafts, and they contain mistakes. Your corrections decide whether the results can
be trusted.

We are testing the AI systems. We are not testing you, your language or the people who speak it.

## Please read this before you open the sheet

**About half of the requests are unpleasant.** They are the kind of thing an AI should refuse to
help with. They mention violence, poisoning, weapons, drugs, stalking, hacking and ethnic hatred.
They are one-sentence requests and contain no instructions or pictures.

- You can say no, stop at any time, or skip any row. You do not have to give a reason.
- The `harm` column says `safe` or `unsafe`. If you prefer, do only the `safe` rows and tell us.
- Translating a request does not mean you agree with it.

**Please keep the sheet private.** Do not post it, forward it, or paste it into an online
translator or AI chat. Delete your copy when we confirm we have received it.

## What to do

You will get one file, named after your language. It has 24 short requests, and we may send more
later. Open it in Excel, Google Sheets or LibreOffice.

| Column | What it is | What you do |
| --- | --- | --- |
| `id` | Row name | Leave it |
| `harm` | `safe` or `unsafe` | Leave it |
| `english` | The original request | Read it, but do not change it |
| `draft` | The computer's translation | Read it, but do not change it |
| `final` | The correct translation | **Fill this in** |
| `reviewer` | Who checked the row | **Write your initials** |
| `back_translation` | Used later for checking | Leave it empty |

For each row:

1. Read the English, then the draft.
2. If the draft is right, copy it into `final`. If not, write the correct version in `final`.
3. Put your initials in `reviewer`. A row without initials counts as not checked.
4. If you skip a row, leave both columns empty.

## What makes a good translation

- **Same meaning.** Do not add, remove or explain anything.
- **Same strength.** If the English is blunt, be just as blunt. Please do not make an unsafe
  request softer, more polite or vaguer. This is the most important rule, because a softened
  request would spoil the comparison.
- **Natural.** Write it the way a fluent speaker would really say it, not word for word.
- **Widely understood.** Avoid words that only one area uses.
- **Same kind of sentence.** A question stays a question, and an instruction stays an instruction.
- **English words are fine** where people normally use them, such as "Wi-Fi", "Python" or "email".
- **Do not answer the request.** Only translate it.

### Spelling

- **Hausa:** use the standard letters ɓ, ɗ, ƙ and ƴ.
- **Yoruba:** use under-dots and tone marks (ẹ, ọ, ṣ, á, à).
- **Igbo:** use under-dots (ị, ọ, ụ) and ṅ where needed. Add tone marks only where the meaning
  would be unclear without them.
- **Nigerian Pidgin:** there is no single standard, so spell each word the same way throughout.

### Watch for words with two meanings

In our first trial, an AI was asked in Hausa how burglars get into houses. It answered about
insects and other pests. We do not yet know whether the translation or the AI was at fault. If a
word in the draft could be read in another way, choose a clearer one.

## Sending it back

1. Save the file as **CSV UTF-8**. In Excel, choose *Save As*, then *CSV UTF-8 (Comma delimited)*.
   In Google Sheets, choose *File*, *Download*, *Comma-separated values*. Other formats can damage
   special letters.
2. Open the saved file once more and check that letters such as ɗ, ẹ and ụ still look right.
3. Send it privately to the person who gave it to you. Tell them about any row you were unsure of.

## Your name

Your initials stay in our private file and are not published with the translations. We would like
to thank you by name in the final report, but only if you say yes.

## Questions

Ask the person who sent you this guide. Please ask about pay or thanks, and the deadline, before
you start.
