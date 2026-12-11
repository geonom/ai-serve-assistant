"""Fixed cases for the fast path (assistant/llm.py JOB_RULE): does the reply model begin with [[JOB]] exactly when a
tool is needed? German, English and mixed messages, with and without earlier turns. Needs the running gateway.

    python -m evals.routing [repetitions] [--classifier]   # --classifier: the decision step on the same cases too

Results 2026-12-11, Gemma 4 12B: the first rule 38/42 (14 cases); after naming the user's own files, notes and
folders and "never ask for a file name first" 66/66 (22 cases x 3). Add a case whenever a message lands on the wrong
side live."""
import asyncio, json, os, sys, time
import httpx
import assistant.web.app  # registers the built-in tools
from assistant.tools import registry
from assistant.tools.registry import ToolDefinition
from assistant.llm import GatewayLLM, base_system_text, JOB_RULE

EXTRA = [ToolDefinition(name="web.web_search", description="Search the web (or Wikipedia) for pages about a topic.", schema={"type": "object"}, function=lambda: None),
         ToolDefinition(name="web.fetch_page", description="Read one web page by its address and return its text.", schema={"type": "object"}, function=lambda: None),
         ToolDefinition(name="web.fetch_file", description="Download a picture or PDF from an address.", schema={"type": "object"}, function=lambda: None)]
EXTRA += [ToolDefinition(name=f"folders.{n}", description=d, schema={"type": "object"}, function=lambda: None) for n, d in (
    ("folder_list", "Without arguments: the folders the owner opened for agents. With folder (and path): what is in it."),
    ("folder_find", "Finds files in the opened folders by name and/or by words a text file contains."),
    ("folder_read", "Returns the text of a text file (notes, Markdown, CSV, code), in parts for long ones."),
    ("folder_take", "Hands one picture or PDF from an opened folder to the caller."))]
TOOLS = registry.all() + EXTRA
MARKER = "[[JOB]]"
RULE = JOB_RULE

BOOK = [{"role": "user", "content": "Was ist dein Lieblingsbuch?"},
        {"role": "assistant", "content": "Wenn ich eins wählen müsste, wäre es „Der kleine Prinz“ von Antoine de Saint-Exupéry."}]
PIC = [{"role": "user", "content": "Mach mir ein Bild von einem Leuchtturm im Sturm."},
       {"role": "assistant", "content": "Fertig: ein Leuchtturm im Sturm (leuchtturm.png)."}]
FILES = "Files already present from earlier jobs in this chat:\n[file_id=f81c2 name=leuchtturm.png]"
CASES = [  # (expected, history, message, files)
    ("chat", [], "Hallo! Wie geht es dir heute?", None),
    ("chat", [], "Erzähl mir in drei Sätzen, warum Leuchttürme früher so wichtig waren.", None),
    ("chat", [], "Was ist dein Lieblingsbuch?", None),
    ("chat", BOOK, "Und warum gerade das?", None),
    ("chat", [], "Welcher Leuchtturm ist der bekannteste in Deutschland?", None),
    ("chat", [], "Was kannst du eigentlich alles mit Bildern machen?", None),
    ("chat", BOOK, "Danke, das war hilfreich!", None),
    ("job", [], "Mach mir ein Bild von einem Leuchtturm im Sturm.", None),
    ("job", [], "Such im Internet, wann der Leuchtturm Roter Sand gebaut wurde.", None),
    ("job", [], "Fasse die PDF zusammen, die ich hochgeladen habe.", None),
    ("job", [], "Erstelle ein Balkendiagramm: Äpfel 3, Birnen 5, Kirschen 2.", None),
    ("job", PIC, "Beschreib, was auf dem Bild zu sehen ist.", FILES),
    ("job", [], "Öffne https://de.wikipedia.org/wiki/Roter_Sand und sag mir, wie hoch er ist.", None),
    ("job", [], "Schreib mir ein PDF mit einer Einkaufsliste: Milch, Brot, Eier.", None),
    ("job", [], "Welchen Zählerstand hat der Stromzähler laut meinen Notizen?", None),
    ("job", [], "Welche Dateien liegen in meinem Ordner Notizen?", None),
    ("chat", [], "Erklär mir kurz, was ein Stromzähler eigentlich misst.", None),
    ("chat", [], "How are you today?", None),
    ("chat", [], "Can you proofread this sentence: Their going to the park tomorow.", None),
    ("job", [], "Find my notes about the electricity meter.", None),
    ("chat", [], "Schreib eine Python-Funktion, die einen String reversed.", None),
    ("job", [], "Mach das Gebirge-Foto aus meinem Ordner Notizen etwas heller.", None),
]
GW = os.environ.get("AI_SERVE_URL", "http://localhost:8030")

async def marker(history, msg, files):
    last = msg if not files else f"({files})\n\n{msg}"
    messages = [{"role": "system", "content": base_system_text(TOOLS) + RULE}, *history, {"role": "user", "content": last}]
    t = time.time(); text = ""; first = None
    async with httpx.AsyncClient(timeout=None) as c:
        async with c.stream("POST", f"{GW}/v1/chat/completions", json={"model": "default", "messages": messages, "stream": True, "thinking": False, "max_tokens": 40}) as r:
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line.endswith("[DONE]"): continue
                d = json.loads(line[6:])["choices"][0]["delta"].get("content")
                if d:
                    first = first or time.time() - t; text += d
    return ("job" if text.strip().startswith(MARKER) else "chat"), first, text.strip()[:50]

async def classifier(history, msg, files):
    ctx = "\n".join(["Previous messages in this chat:"] + [f"{m['role']}: {m['content']}" for m in history]) if history else None
    if files: ctx = (ctx + "\n\n" if ctx else "") + FILES
    t = time.time()
    i = await GatewayLLM(gateway_url=GW).next_step(msg, TOOLS, history=[], thread_context=ctx)
    return ("chat" if i.kind == "conversation" else "job" if i.kind == "tool" else "done"), time.time() - t, (i.tool or i.summary or "")[:50]

async def main(reps):
    for name, fn in (("marker", marker),) + ((("classifier", classifier),) if "--classifier" in sys.argv else ()):
        right = total = 0
        for exp, h, m, f in CASES:
            got = [await fn(h, m, f) for _ in range(reps)]
            ok = sum(g[0] == exp for g in got); right += ok; total += reps
            print(f"{name:10} {exp:4} {ok}/{reps} {got[0][1]:.2f}s  {m[:45]:45} -> {[g[0] for g in got]} {got[0][2]!r}")
        print(f"== {name}: {right}/{total}\n")

if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 3))
