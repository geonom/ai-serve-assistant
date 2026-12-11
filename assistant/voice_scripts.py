"""Sentences to read aloud on /voice-cases, so the owner only reads and doesn't type. Each has what it is (kind,
language), what should happen, and for follow-ups the turn before. Stage directions in `how` (a pause, breaking off).
Tests: tests/test_voice_cases.py. Add sentences at the end; never change the id of one already recorded."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Script:
    id: str
    text: str
    kind: str              # chat | job | followup | interrupt | other (voice_cases.KINDS)
    language: str          # de | en | mixed
    expected: str          # what should happen: "answer" or the tool(s)
    before: str = ""       # follow-ups: the turn they follow
    how: str = ""          # how to say it (a pause, breaking off ...)


SCRIPTS = (
    # --- small talk and knowledge, German
    Script("de-chat-1", "Hallo! Wie geht's dir heute?", "chat", "de", "answer"),
    Script("de-chat-2", "Warum waren Leuchttürme früher eigentlich so wichtig?", "chat", "de", "answer"),
    Script("de-chat-3", "Erklär mir kurz, was ein Stromzähler misst.", "chat", "de", "answer"),
    Script("de-chat-4", "Was ist der Unterschied zwischen Wetter und Klima?", "chat", "de", "answer"),
    Script("de-chat-5", "Hast du einen Tipp, wie ich abends besser einschlafe?", "chat", "de", "answer"),
    Script("de-chat-6", "Danke, das hat mir geholfen.", "chat", "de", "answer"),
    # --- jobs, German
    Script("de-job-1", "Mach mir ein Bild von einem Leuchtturm im Sturm.", "job", "de", "image.generate"),
    Script("de-job-2", "Welchen Zählerstand hat der Stromzähler laut meinen Notizen?", "job", "de",
           "folders.folder_find / folder_read"),
    Script("de-job-3", "Was steht morgen in meinem Kalender?", "job", "de", "calendar (Nextcloud)"),
    Script("de-job-4", "Fasse mir die PDF zusammen, die ich vorhin hochgeladen habe.", "job", "de",
           "files.list + document.ocr / text.summarize"),
    Script("de-job-5", "Such im Internet, wann der Leuchtturm Roter Sand gebaut wurde.", "job", "de",
           "web.web_search + fetch_page"),
    Script("de-job-6", "Erstell mir ein Balkendiagramm: Äpfel drei, Birnen fünf, Kirschen zwei.", "job", "de",
           "chart.bar"),
    Script("de-job-7", "Schreib mir eine Einkaufsliste als PDF: Milch, Brot, Eier und Kaffee.", "job", "de",
           "document.create_pdf"),
    Script("de-job-8", "Lies mir die Notiz Haushalt aus meinem Ordner vor.", "job", "de",
           "folders.folder_read + text.read_aloud"),
    Script("de-job-9", "Trag mir für Freitag um zehn Uhr einen Zahnarzttermin ein.", "job", "de",
           "calendar create (Nextcloud, asks first)"),
    # --- follow-ups, German
    Script("de-follow-1", "Und warum gerade das?", "followup", "de", "answer",
           before="Was ist dein Lieblingsbuch? -- „Der kleine Prinz“."),
    Script("de-follow-2", "Mach's bitte kürzer.", "followup", "de", "answer (shorter)",
           before="a long answer about lighthouses"),
    Script("de-follow-3", "Und jetzt das gleiche Bild, aber bei Nacht.", "followup", "de", "image.generate / edit",
           before="Mach mir ein Bild von einem Leuchtturm im Sturm."),
    Script("de-follow-4", "Beschreib mal, was auf dem Bild zu sehen ist.", "followup", "de", "image.analyze",
           before="a picture made earlier in this chat"),
    # --- interruptions and pauses, German
    Script("de-int-1", "Erzähl mir die Geschichte der Leuchttürme an der Nordsee … halt, warte, lieber nur in drei Sätzen.",
           "interrupt", "de", "answer, three sentences", how="nach „Nordsee“ kurz absetzen, dann schneller weiter"),
    Script("de-int-2", "Mach mir ein Bild von … ähm … einem Fuchs im Schnee.", "job", "de", "image.generate",
           how="beim „ähm“ zwei Sekunden Pause"),
    Script("de-int-3", "Nee, stopp, das meinte ich nicht.", "interrupt", "de", "stop the reply, ask what was meant",
           how="so, als würdest du mitten in eine Antwort reden"),
    Script("de-int-4", "Was steht in meinen Notizen über … ach, egal, wie spät ist es eigentlich?", "interrupt", "de",
           "answer the second question", how="mittendrin abbrechen und neu ansetzen"),
    # --- English
    Script("en-chat-1", "Hi there, how are you doing today?", "chat", "en", "answer"),
    Script("en-chat-2", "Can you explain in two sentences what a heat pump does?", "chat", "en", "answer"),
    Script("en-chat-3", "Can you proofread this sentence: Their going to the park tomorow.", "chat", "en", "answer"),
    Script("en-job-1", "Find my notes about the electricity meter.", "job", "en", "folders.folder_find"),
    Script("en-job-2", "Translate the summary of my uploaded report into English.", "job", "en",
           "files.list + text.summarize"),
    Script("en-job-3", "Make me a picture of a red bicycle leaning against a brick wall.", "job", "en", "image.generate"),
    Script("en-job-4", "What's on my calendar this week?", "job", "en", "calendar (Nextcloud)"),
    Script("en-follow-1", "Make it more formal, please.", "followup", "en", "answer (rewrite)",
           before="a short English email draft"),
    Script("en-int-1", "Write me a long story about … no wait, just a short poem about the sea.", "interrupt", "en",
           "answer: short poem", how="break off after “about”"),
    # --- mixed, as when coding or editing English texts in German
    Script("mix-1", "Schreib eine Funktion, die das JSON parsed und die Exceptions handled.", "chat", "mixed",
           "answer (code)"),
    Script("mix-2", "Mach die Commit-Message kürzer und schreib sie auf Englisch.", "followup", "mixed",
           "answer (rewrite)", before="a commit message written earlier"),
    Script("mix-3", "Lass die Tests laufen und sag mir, welcher Test failed.", "job", "mixed", "code.run_python"),
    Script("mix-4", "Kannst du den Abstract von meinem Paper proofreaden? Der liegt im Ordner Notizen.", "job", "mixed",
           "folders.folder_read"),
    Script("mix-5", "Was ist der Unterschied zwischen einem Merge und einem Rebase?", "chat", "mixed", "answer"),
    Script("mix-6", "Check mal, ob in meinen Notizen irgendwo ein TODO für das Deployment steht.", "job", "mixed",
           "folders.folder_find (contains)"),
    Script("mix-7", "Übersetz mir den Satz: The meeting has been moved to next Thursday.", "chat", "mixed", "answer"),
    Script("mix-8", "Mach daraus ein Bullet-Point-Summary mit maximal fünf Punkten.", "followup", "mixed",
           "answer (summary)", before="a long text pasted earlier"),
    # --- bigger creative jobs (several media at once)
    Script("de-create-1", "Hey, mach mir ein schönes Geburtstagsvideo für meine Mutter, sie mag Eulen.", "job", "de",
           "asks back first, warmly, e.g. „Magst du verraten, wie deine Mutter heißt und wie alt sie wird? Dann "
           "könnte ich beides ins Video einbauen.“ -- then pictures/video + music + text"),
    Script("de-create-2", "Komponier mir ein kurzes, fröhliches Lied für die Geburtstagsfeier von meinem Neffen.", "job",
           "de", "music (ai-serve audio)"),
    Script("de-create-3", "Mach mir ein Plakat für unseren Flohmarkt am Samstag, mit Bild und den Uhrzeiten zehn bis "
           "sechzehn Uhr.", "job", "de", "image.generate + document.create_pdf"),
    Script("de-create-4", "Erstell eine kleine Präsentation über Eulen mit fünf Folien und Bildern.", "job", "de",
           "slides (LibreOffice Impress) or document + image.generate"),
    Script("de-create-5", "Schreib eine Gute-Nacht-Geschichte über einen Igel und lies sie mir vor.", "job", "de",
           "text + text.read_aloud"),
    Script("en-create-1", "Make a short birthday song for my dad, he loves fishing.", "job", "en", "music"),
    Script("en-create-2", "Turn the three holiday photos in my Pictures folder into a little slideshow video with "
           "music.", "job", "en", "folders.folder_take + video.create_slideshow + music"),
    Script("mix-create-1", "Mach mir ein Spreadsheet mit unseren monatlichen Kosten und einem Chart dazu, die Zahlen "
           "stehen in meinen Notizen.", "job", "mixed", "folders.folder_read + table + chart (LibreOffice Calc)"),
)

BY_ID = {s.id: s for s in SCRIPTS}
