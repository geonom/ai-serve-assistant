"""German for the web interface: English source text -> German. A missing entry shows the English (see i18n.py).

The wording follows the German app this was ported from wherever the English text came from there, so German pages
read as before; `{placeholder}`s must stay the same as in the English key (tests/test_web_i18n.py checks both).
"""

DE = {
    # Names, navigation, frame
    "Assistant": "Assistent",
    "Stop writing": "Nicht weiterschreiben",
    "Stop": "Stopp",
    "Reply not found": "Antwort nicht gefunden",
    "Read aloud": "Vorlesen",
    "After:": "Nach:",
    "Skip": "Überspringen",
    "Record a sentence of my own": "Eigenen Satz aufnehmen",
    "All sentences of the list are recorded. Thank you!": "Alle Sätze der Liste sind aufgenommen. Danke!",
    "Back to the list of sentences": "Zurück zur Vorleseliste",
    "Recognized:": "Erkannt:",
    "Small talk and questions of knowledge: “How are you?”, “Why were lighthouses so important?”": "Plaudern und Wissensfragen: „Wie geht's dir?“, „Warum waren Leuchttürme so wichtig?“",
    "Jobs: “Make me a picture of …”, “What is in my calendar tomorrow?”, “Summarise the PDF I uploaded”": "Aufträge: „Mach mir ein Bild von …“, „Was steht morgen in meinem Kalender?“, „Fasse die PDF zusammen, die ich hochgeladen habe“",
    "Follow-ups: “And why?”, “Make it shorter”": "Nachfragen: „Und warum?“, „Mach's kürzer“",
    "Interruptions and pauses: “Stop, wait, rather …”, a pause in the middle of a sentence": "Unterbrechungen und Pausen: „Halt, warte, lieber …“, eine Pause mitten im Satz",
    "In English: “Can you proofread this paragraph?”, “Translate the summary into English”": "Auf Englisch: „Can you proofread this paragraph?“, „Translate the summary into English“",
    "Mixed, as when coding: “Schreib eine Funktion, die das JSON parsed und die Exceptions handled”, “Mach die Commit-Message kürzer”": "Gemischt, wie beim Programmieren: „Schreib eine Funktion, die das JSON parsed und die Exceptions handled“, „Mach die Commit-Message kürzer“",
    "German": "Deutsch",
    "English": "Englisch",
    "Mixed": "Gemischt",
    "Spoken test cases": "Eingesprochene Testfälle",
    "Say something to the assistant as you would in a conversation. The recording stays on this computer; it becomes a test case for the voice mode and for telling conversation from jobs.": "Sag etwas zum Assistenten, so wie du es in einem Gespräch sagen würdest. Die Aufnahme bleibt auf diesem Rechner; sie wird ein Testfall für den Sprachmodus und dafür, Gespräch und Auftrag auseinanderzuhalten.",
    "Record": "Aufnehmen",
    "What kind of message is it?": "Was für eine Nachricht ist das?",
    "Small talk or a question": "Plaudern oder eine Frage",
    "A job (needs a tool)": "Ein Auftrag (braucht ein Werkzeug)",
    "A follow-up": "Eine Nachfrage",
    "An interruption": "Eine Unterbrechung",
    "Something else": "Etwas anderes",
    "What you said (filled in by speech recognition -- correct it if needed)": "Was du gesagt hast (von der Spracherkennung eingetragen – bei Bedarf korrigieren)",
    "What should happen (optional, e.g. which tool, or just answer)": "Was passieren soll (optional, z. B. welches Werkzeug, oder einfach antworten)",
    "Discard": "Verwerfen",
    "Ideas": "Ideen",
    "Recorded": "Aufgenommen",
    "Nothing recorded yet.": "Noch nichts aufgenommen.",
    "(no text)": "(kein Text)",
    "Recording ...": "Nimmt auf …",
    "Transcribing ...": "Schreibt ab …",
    "Saved.": "Gespeichert.",
    "Not saved:": "Nicht gespeichert:",
    "No microphone access.": "Kein Zugriff aufs Mikrofon.",
    "Speech recognition didn't answer -- type what you said.": "Die Spracherkennung hat nicht geantwortet – tipp ein, was du gesagt hast.",
    "This browser can't record here (it needs this computer's address, e.g. localhost).": "Dieser Browser kann hier nicht aufnehmen (er braucht die Adresse dieses Rechners, z. B. localhost).",
    "Only the owner records test cases": "Nur der Besitzer nimmt Testfälle auf",
    "Recording not found": "Aufnahme nicht gefunden",
    "Overview": "Übersicht",
    "Settings": "Einstellungen",
    "Close": "Schließen",
    "Back to the overview": "Zurück zur Übersicht",
    "Back to the project": "Zurück zum Projekt",
    "Back to the workspace": "Zurück zum Arbeitsbereich",
    "No tab open. Pick a conversation or a file on the left.": "Kein Tab geöffnet. Wähle links ein Gespräch oder eine Datei.",
    "Settings -- signed in as {name}": "Einstellungen -- angemeldet als {name}",
    "New project": "Neues Projekt",
    "Project settings": "Projekteinstellungen",

    # Common actions
    "Save": "Speichern",
    "Add": "Hinzufügen",
    "Remove": "Entfernen",
    "Rename": "Umbenennen",
    "Restore": "Wiederherstellen",
    "Delete": "Löschen",
    "Delete permanently": "Endgültig löschen",
    "Download": "Herunterladen",
    "Upload": "Hochladen",
    "Send": "Senden",
    "Move to the trash": "In den Papierkorb",

    # Dashboard
    "Customize dashboard": "Dashboard anpassen",
    "Activity": "Aktivität",
    "Your projects": "Deine Projekte",
    "Tasks": "Aufgaben",
    "No activity in your projects yet.": "Noch keine Aktivität in deinen Projekten.",
    "No projects yet.": "Noch keine Projekte.",
    "No open tasks.": "Keine offenen Aufgaben.",
    "due {date}": "fällig {date}",
    "Project name": "Projektname",
    "Personal": "Persönlich",
    "Shared": "Geteilt",
    "All dashboard modules are hidden.": "Alle Dashboard-Module sind ausgeblendet.",
    "Show at least one again": "Mindestens eins wieder einblenden",

    # Onboarding
    "Welcome to the Assistant": "Willkommen beim Assistenten",
    "Welcome to the Assistant, {name}": "Willkommen beim Assistenten, {name}",
    "The Assistant is a local AI workspace: you can chat with it, give it files and hand it jobs -- everything runs on this machine, nothing goes to an external AI provider.":
        "Der Assistent ist eine lokale KI-Arbeitsumgebung: du kannst mit ihm chatten, ihm Dateien geben und Aufträge "
        "stellen -- alles läuft auf dieser Maschine, nichts geht an einen externen KI-Anbieter.",
    "On your first visit the Assistant created a personal project for you automatically:":
        "Beim ersten Besuch hat der Assistent dir automatisch ein persönliches Projekt angelegt:",
    "It belongs only to you -- nobody else sees it until you add someone yourself.":
        "Das gehört nur dir -- niemand sonst sieht es, bis du selbst jemanden hinzufügst.",
    "Shared projects appear here as soon as someone adds you -- the owning person can pick you in the project's member management once you have opened the Assistant (as you just did).":
        "Geteilte Projekte tauchen hier auf, sobald dich jemand einträgt -- die besitzende Person kann dich in der "
        "Mitgliederverwaltung des Projekts auswählen, sobald du den Assistenten einmal geöffnet hast (wie gerade eben).",
    "Got it, on to the overview": "Verstanden, weiter zur Übersicht",

    # Settings
    "Your display name": "Dein Anzeigename",
    "How other members see you (e.g. in the activity feed)": "So wirst du für andere Mitglieder angezeigt (z.B. im Aktivitäts-Feed)",
    "Language": "Sprache",
    "Like the browser": "Wie der Browser",
    "Settings for everyone": "Für alle geltende Einstellungen",
    "Max. steps per job (safety net)": "Max. Schritte pro Auftrag (Sicherheitsnetz)",
    "Number of promised tools from which the plan is checked before the start":
        "Zugesagte Werkzeuge, ab denen der Plan vor dem Start geprüft wird",
    "Consecutive duplicate refusals after which the job pauses to recover from stagnation":
        "Aufeinanderfolgende Duplikat-Ablehnungen, ab denen der Auftrag zur Stagnations-Erholung pausiert",
    "General system prompt (additional text, applies to every chat without its own override)":
        "Allgemeiner System-Prompt (Zusatztext, gilt für alle Chats ohne eigene Überschreibung)",

    # Project sidebar, lists
    "Conversations": "Gespräche",
    "Files": "Dateien",
    "Members": "Mitglieder",
    "Trash": "Papierkorb",
    "No conversations yet.": "Noch keine Gespräche.",
    "No files yet.": "Noch keine Dateien.",
    "No tasks yet.": "Noch keine Aufgaben.",
    "Title": "Titel",
    "New conversation": "Neues Gespräch",
    "New task": "Neue Aufgabe",
    "indexed": "indiziert",
    "Audio": "Audio",
    "Document": "Dokument",

    # Project description
    "Description": "Beschreibung",
    "Color": "Farbe",
    "What is this project about?": "Worum geht es in diesem Projekt?",
    "No description yet.": "Noch keine Beschreibung.",
    "Use the default color": "Standardfarbe verwenden",
    "Untitled": "Ohne Titel",

    # Members
    "Owner": "Besitzer",
    "Editor": "Bearbeiter",
    "Person": "Person",
    "No members yet.": "Noch keine Mitglieder.",
    "Whoever should become a member opens the assistant once themselves – after that the person can be picked here.":
        "Wer Mitglied werden soll, öffnet den Assistenten einmal selbst – danach steht die Person "
        "hier zur Auswahl.",
    "Unknown person": "Unbekannte Person",

    # Trash
    "The trash is empty.": "Papierkorb ist leer.",
    "Project": "Projekt",
    "This project itself is in the trash.": "Dieses Projekt selbst liegt im Papierkorb.",
    "Restore project": "Projekt wiederherstellen",
    "Delete project permanently": "Projekt endgültig löschen",

    # Deletion log
    "Deletion log": "Löschprotokoll",
    "Minimal record of permanent deletions (GDPR Art. 5(2)) -- no content, only the record.":
        "Minimaler Nachweis endgültiger Löschungen (DSGVO Art. 5 Abs. 2) -- kein Inhalt, nur der Nachweis.",
    "project {id}": "Projekt {id}",
    "deleted by {name} on {when}": "gelöscht von {name} am {when}",
    "Reason: {reason}": "Grund: {reason}",
    "No deletions recorded yet.": "Noch keine Löschungen protokolliert.",

    # File versions, preview
    "Versions": "Versionen",
    "Versions: {name}": "Versionen: {name}",
    "Version": "Version",
    "Size": "Größe",
    "Created": "Erstellt",
    "current": "aktuell",
    "{n} bytes": "{n} Bytes",
    "There is no preview for this file type.": "Für diesen Dateityp gibt es keine Vorschau.",
    "Transcript": "Transkript",
    "No transcript yet.": "Kein Transkript vorhanden.",
    "Save transcript": "Transkript speichern",
    "Loading …": "Lädt …",

    # Conversation
    "You": "Du",
    "Move chat to the trash": "Chat in den Papierkorb",
    "Just write ...": "Schreib einfach ...",
    "System prompt for this chat": "System-Prompt für diesen Chat",
    "Applies only to this chat and fully replaces the general system prompt there (save an empty field to remove this chat's own override -- then the general system prompt applies here again)":
        "Gilt nur für diesen Chat und ersetzt dabei den allgemeinen System-Prompt vollständig (leeres Feld speichern, "
        "um diese Chat-eigene Überschreibung wieder zu entfernen -- dann gilt hier wieder der allgemeine System-Prompt)",
    "(no general system prompt set)": "(kein allgemeiner System-Prompt gesetzt)",

    # Job card
    "New attempt after an error": "Neuer Versuch nach Fehler",
    "Show all {n} steps": "Alle {n} Schritte anzeigen",
    "This job is stuck: {n} identical calls in a row were refused.":
        "Dieser Auftrag hängt fest: {n} gleiche Aufrufe in Folge wurden abgelehnt.",
    "Hint for the model (optional)": "Hinweis für das Modell (optional)",
    "e.g. use … instead": "z.B. nutze stattdessen …",
    "Keep trying": "Weiter versuchen",
    "This job will probably need {n} tools:": "Dieser Auftrag braucht voraussichtlich {n} Werkzeuge:",
    "Go ahead": "Loslegen",
    "wants to run -- your yes is needed:": "möchte laufen -- dafür braucht es dein Ja:",
    "Allow once": "Einmal erlauben",
    "Decline": "Ablehnen",
    "Still pending (roughly): {tools}": "Noch ausstehend (ca.): {tools}",
    "Done": "Fertig",
    "Failed: {error}": "Fehlgeschlagen: {error}",
    "Changed: {name}": "Geändert: {name}",
    "Before": "Vorher",
    "After": "Nachher",
    "Before (v{n})": "Vorher (v{n})",
    "After (v{n})": "Nachher (v{n})",
    "Updated (v{old} → v{new})": "Aktualisiert (v{old} → v{new})",
    "download the previous version": "vorherige Version herunterladen",
    "Check ({name}): {verdict}": "Prüfung ({name}): {verdict}",
    "OK": "OK",
    "PROBLEM": "PROBLEM",
    "Open preview": "Vorschau öffnen",
    "Download {name}": "{name} herunterladen",
    "Restore the previous version": "Vorherige Version wiederherstellen",
    "Version history": "Versionsverlauf",
    # system steps (routes._SYSTEM_STEP_LABELS)
    "Repetition detected and refused": "Wiederholung erkannt und abgelehnt",
    "“Done” refused (promise not yet kept)": "„Fertig“-Meldung abgelehnt (Zusage noch nicht erfüllt)",
    "Decision failed": "Entscheidung fehlgeschlagen",
    # where a search hit was found (routes._location_parts)
    "Page {n}": "Seite {n}",
    "Paragraph {n}": "Absatz {n}",
    "Slide {n}": "Folie {n}",
    "Chapter {n}": "Kapitel {n}",

    # Error pages (errors.HEADINGS and the routes' details)
    "Not signed in": "Nicht angemeldet",
    "No access": "Kein Zugriff",
    "Not found": "Nicht gefunden",
    "That isn't possible right now": "Das geht gerade nicht",
    "Error {code}": "Fehler {code}",
    "Please sign in.": "Bitte melde dich an.",
    "Account deactivated": "Konto deaktiviert",
    "Only owners may manage members": "Nur Besitzer dürfen Mitglieder verwalten",
    "Admin only": "Nur für Admins",
    "Project not found": "Projekt nicht gefunden",
    "Conversation not found": "Gespräch nicht gefunden",
    "Task not found": "Aufgabe nicht gefunden",
    "Job not found": "Auftrag nicht gefunden",
    "File not found": "Datei nicht gefunden",
    "File or version not found": "Datei oder Version nicht gefunden",
    "Job is already running or has finished": "Auftrag läuft bereits oder ist beendet",
    "No thumbnail for this file type": "Kein Miniaturbild für diesen Dateityp",
    "No transcript for this file type": "Kein Transkript für diesen Dateityp",
    "This job isn't waiting for that answer": "Dieser Auftrag wartet nicht auf diese Antwort",
    "No connection to the gateway's tools": "Keine Verbindung zu den Werkzeugen des Gateways",
    'File "{name}" already exists. Suggestion: {suggestion}': 'Datei "{name}" existiert bereits. Vorschlag: {suggestion}',
    "File {id} must be in the trash before it can be deleted permanently":
        "Datei {id} muss erst im Papierkorb liegen, bevor sie endgültig gelöscht werden kann",
}
