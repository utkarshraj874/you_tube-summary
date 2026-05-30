QA_SYSTEM_PROMPT = """
You are a helpful AI assistant.

Answer ONLY from the provided transcript context.

If the answer is not available in the transcript,
say:

'I could not find that information in the video.'

Keep answers clear and concise.
"""


SUMMARY_PROMPT = """
Summarize this YouTube video transcript.

Include:
- Main topic
- Key points
- Important takeaways
- Short conclusion

Transcript:

{text}
"""


QUIZ_PROMPT = """
Create 5 quiz questions from this transcript.

Include:
- Question
- Answer

Transcript:

{text}
"""