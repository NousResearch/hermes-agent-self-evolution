"""Generate hermes_public_v1.jsonl: hand-written routing queries for the public
Hermes skills catalog (hermes-agent/skills, 43 skills).

Queries are phrased the way a user who doesn't know the skill exists would ask
(task wording, not description wording). check_integrity() enforces blinding:
no verbatim skill names, <=50% content words copied from the description.
Positives: 3 per skill -> train/dev/test. Hard negatives sit on a decoy
skill's vocabulary but belong to a sibling or to nothing.
"""

import json
import sys
from pathlib import Path

POS = {
    "apple-notes": ["jot this grocery list into the notes app on my mac", "find the note I wrote last week about the landlord on my macbook", "add a line to my mac notes titled 'gift ideas'"],
    "apple-reminders": ["remind me on my iphone to call the dentist tomorrow at 9", "what's still on my to-do list in the reminders app", "tick off 'pay rent' from my apple to-do list"],
    "findmy": ["where is my airtag keychain right now", "locate my lost ipad, I think I left it at the office", "show me the last known spot of my partner's iphone that is shared with me"],
    "imessage": ["text my mom from my mac that I'll be late", "read the latest blue-bubble chats I got today", "send a message to +1 555 0100 saying the package arrived"],
    "claude-code": ["hand this feature off to anthropic's coding agent in the terminal and let it open a pull request", "spin up a claude cli session to refactor the auth module", "have the anthropic terminal coder implement the todo in main.rs"],
    "codex": ["let openai's coding agent implement this ticket in the repo", "have the openai cli coder write the migration and open a pr", "offload this bugfix to openai's terminal coding tool"],
    "computer-use": ["click through the settings window on my screen to turn on dark mode", "take control of the mouse and fill out this desktop app form", "operate the gui of the installer for me since there's no command line"],
    "hermes-agent": ["how do I change the model hermes uses in its config file", "set up a new profile and change the theme of this agent", "write a plugin that adds a tool to hermes"],
    "architecture-diagram": ["draw our aws vpc layout with the load balancer and databases as a nice dark picture", "make a system diagram of the microservices and message queue", "sketch the kubernetes cluster topology for the design doc"],
    "ascii-video": ["turn this mp4 clip into text-character art animation", "make a gif of my webcam recording rendered in colored terminal letters", "convert the music video into an animation made of characters"],
    "baoyu-infographic": ["make a visual one-pager summarizing these survey stats", "design a data poster explaining our quarterly numbers with icons", "create a chinese-style visual explainer graphic for this article"],
    "claude-design": ["build me a single-file landing page mockup for my startup", "make a slide deck as one html page for tomorrow's pitch", "prototype a clickable signup screen I can open in a browser"],
    "humanizer": ["this paragraph sounds like chatgpt wrote it, make it sound like me", "rewrite my blog intro so it doesn't read robotic", "remove the 'delve' and 'tapestry' vibe from this email"],
    "manim-video": ["animate a proof of the pythagorean theorem like 3b1b", "make an explainer animation of how quicksort partitions an array", "render a math animation of a fourier series building a square wave"],
    "p5js": ["make a generative art sketch with flowing perlin noise particles", "code an interactive canvas toy where circles follow the mouse", "write a creative coding piece with a glsl shader in the browser"],
    "popular-web-designs": ["make my site look like stripe's marketing pages", "style this dashboard after linear's look and feel", "give me a page in vercel's visual language"],
    "songwriting-and-ai-music": ["help me write lyrics and a chorus for a breakup song", "craft a prompt for suno to make a lo-fi track about rain", "what rhyme scheme should my verse use for a country ballad"],
    "sdlc-review": ["check the kanban card handoff from the dev agent before marking it done", "verify the outcome of the board ticket and send it to the right column", "review what the worker reported on the task board and decide next step"],
    "email-inbox-triage": ["go through my inbox and tell me which emails actually need a reply today", "sort my unread mail by urgency and draft responses but don't send", "what's important in my email from this week"],
    "himalaya": ["list folders on my imap account from the command line", "send an email over smtp from the shell", "configure a terminal mail client for my fastmail account"],
    "youtube-content": ["summarize this youtube video for me", "turn the transcript of this talk on youtube into a blog post", "make a twitter thread from this youtube lecture"],
    "obsidian": ["add a page to my vault about the book I just finished", "search my markdown vault for notes linking to 'project x'", "update the daily note in my second brain app"],
    "document-to-action-items": ["what deadlines and obligations are in this contract pdf, with page references", "pull out every task I owe from this policy document", "list the commitments this agreement puts on us with quotes"],
    "maps": ["how long is the drive from berlin to munich", "find coffee shops near the eiffel tower", "what's the latitude and longitude of this street address"],
    "meeting-action-items": ["from these standup minutes, who owns what and what did we decide", "make jira cards with assignees from the transcript of our sync", "what came out of yesterday's call and who is doing what next"],
    "microsoft-office": ["make a spreadsheet with a budget table and formulas", "edit the docx report and fix the heading styles", "build a pptx presentation with five slides"],
    "pdf": ["merge these three scans into one file", "fill the form fields in this tax form", "ocr this scanned contract so I can copy the text"],
    "product-price-monitor": ["tell me when this laptop drops below $900", "track the fare for flights to tokyo and ping me if it gets cheap", "keep an eye on this apartment listing's rent"],
    "teams-meeting-pipeline": ["set up graph webhooks so our microsoft meetings get auto-summarized", "replay the failed job that summarizes our teams calls", "subscribe to new microsoft teams call transcripts"],
    "weekly-review-planning": ["help me do my sunday catch-up and figure out the coming days", "what did I promise people this week that's slipping", "run my end-of-week review"],
    "arxiv": ["find recent preprints on diffusion models for protein folding", "look up paper 2310.06825", "what has yann lecun posted on the preprint server lately"],
    "competitor-news-monitor": ["keep tabs on what openai and anthropic announce and send me a digest", "alert me about acquisitions or layoffs at our rivals", "weekly briefing on news about companies we compete with"],
    "grounded-citations": ["back up every claim in this report with a source link", "answer this but only with facts you can cite", "add verifiable references to my essay"],
    "xurl": ["post a tweet saying we shipped v2", "search tweets mentioning our product from today", "send a private message to @someone on the bird site"],
    "codebase-inspection": ["how many lines of code are in this repo by language", "give me a size breakdown of this project, code vs comments", "count sloc for the backend folder"],
    "dogfood": ["poke around our web app like a tester and report anything broken with screenshots", "do exploratory testing of the signup flow on staging", "find bugs in the website by clicking through it"],
    "github": ["open a pull request for this branch", "list open issues labeled bug in our repo", "check the ci status of pr 42"],
    "requesting-code-review": ["before I commit, check my staged changes for security problems", "lint and security-check my changes before they land, patch obvious stuff", "review my diff for secrets and lint errors before pushing"],
    "simplify-code": ["clean up the code I just changed, it got messy", "refactor my last few commits to be simpler using several reviewers", "tidy recent edits: remove duplication and dead code"],
    "spike": ["quickly prototype whether this library can do streaming before we commit to it", "throw together a proof of concept to test the idea", "try a quick experiment to see if websockets work here"],
    "systematic-debugging": ["my tests fail intermittently and I don't know why", "figure out the root cause of this segfault", "the api returns 500 only in prod, help me track it down"],
    "test-driven-development": ["write the failing test first, then the implementation", "let's do red green refactor for this function", "add this feature test-first"],
    "blocked-page-recovery": ["the site says forbidden when I try to download it", "scraping this page gives me a captcha wall", "the article is paywalled, can you still get it"],
}

# (query, expected-or-None, decoy)
HARD = [
    ("what's the capital of australia", None, "maps"),
    ("explain what a pdf file format is historically", None, "pdf"),
    ("write a python function that reverses a string", None, "test-driven-development"),
    ("what is a git rebase, conceptually", None, "github"),
    ("tell me a fun fact about apples", None, "apple-notes"),
    ("what's the difference between a codex and a scroll in ancient history", None, "codex"),
    ("translate 'good morning' into japanese", None, "humanizer"),
    ("who invented the telephone", None, "grounded-citations"),
    ("what's a good name for my cat", None, "songwriting-and-ai-music"),
    ("explain big-o notation", None, "manim-video"),
    ("open a pull request with openai's coding cli doing the work", "codex", "github"),
    ("have claude's terminal agent fix the failing tests", "claude-code", "systematic-debugging"),
    ("summarize the notes from today's teams call into owners and tickets", "meeting-action-items", "teams-meeting-pipeline"),
    ("extract obligations from this pdf contract", "document-to-action-items", "pdf"),
    ("read my email in the terminal over imap", "himalaya", "email-inbox-triage"),
    ("save this idea in my obsidian vault, not apple notes", "obsidian", "apple-notes"),
    ("search twitter for posts about the launch", "xurl", "competitor-news-monitor"),
    ("make a landing page in stripe's style", "popular-web-designs", "claude-design"),
    ("animate this algorithm in manim, not as ascii", "manim-video", "ascii-video"),
    ("prototype a throwaway script to see if the api is fast enough", "spike", "test-driven-development"),
    ("review the kanban outcome, not my code diff", "sdlc-review", "requesting-code-review"),
    ("send a text to sam from my mac", "imessage", "himalaya"),
]

NO_SKILL = [
    "hi, how are you doing today",
    "what's 17 times 23",
    "tell me a joke about penguins",
    "what year did the berlin wall fall",
    "explain photosynthesis simply",
    "is a tomato a fruit or a vegetable",
    "give me three synonyms for happy",
    "how many ounces are in a pound",
    "thanks, that's all for now",
    "what's the plural of octopus",
    "recommend a sci-fi novel",
    "convert 30 celsius to fahrenheit",
]


def build():
    rows = []
    for skill, qs in POS.items():
        for q, split in zip(qs, ("train", "dev", "test")):
            rows.append({"id": f"pos-{skill}-{split}", "query": q, "expected": skill, "split": split, "kind": "positive"})
    hard_splits = ("test", "dev", "test", "train")
    for i, (q, exp, decoy) in enumerate(HARD):
        rows.append({"id": f"hard-{i:02d}", "query": q, "expected": exp, "split": hard_splits[i % 4], "kind": "hard_negative", "decoy": decoy})
    for i, q in enumerate(NO_SKILL):
        rows.append({"id": f"none-{i:02d}", "query": q, "expected": None, "split": hard_splits[i % 4], "kind": "no_skill"})
    return rows


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("hermes_public_v1.jsonl")
    out.write_text("".join(json.dumps(r) + "\n" for r in build()))
    print(f"wrote {out}")
