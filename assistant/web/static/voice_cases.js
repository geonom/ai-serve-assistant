// The recorder on /voice-cases (templates/voice_cases.html): record, transcribe, save. Texts through tx() (i18n.JS_STRINGS).
(() => {
  const rec = document.getElementById("voice-rec"), status = document.getElementById("voice-status");
  const preview = document.getElementById("voice-preview"), form = document.getElementById("voice-form");
  let recorder = null, chunks = [], blob = null;
  const type = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4"]
    .find(t => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || "";
  const say = (text) => { status.textContent = text; };
  const fromList = form.dataset.script === "1";   // a sentence of the list: the text is given, recognition goes to `heard`
  const reset = () => { blob = null; form.reset(); form.hidden = true; preview.hidden = true; preview.src = ""; say(""); };

  if (!window.MediaRecorder || !navigator.mediaDevices) {
    rec.disabled = true; say(tx("This browser can't record here (it needs this computer's address, e.g. localhost)."));
    return;
  }
  rec.addEventListener("click", async () => {
    if (recorder && recorder.state === "recording") { recorder.stop(); return; }
    reset();
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
    catch (e) { say(tx("No microphone access.")); return; }
    recorder = new MediaRecorder(stream, type ? { mimeType: type } : {});
    chunks = [];
    recorder.ondataavailable = e => chunks.push(e.data);
    recorder.onstop = async () => {
      stream.getTracks().forEach(t => t.stop());
      rec.textContent = "● " + tx("Record");
      blob = new Blob(chunks, { type: recorder.mimeType || type });
      preview.src = URL.createObjectURL(blob); preview.hidden = false; form.hidden = false;
      say(tx("Transcribing ..."));
      const fd = new FormData(); fd.append("audio", blob, "case");
      try {
        const r = await fetch("/voice-cases/transcribe", { method: "POST", body: fd });
        if (!r.ok) throw new Error();
        const heard = (await r.json()).text;
        form.elements.heard.value = heard;
        if (!fromList) form.elements.said.value = heard;
        say(fromList ? tx("Recognized:") + " " + heard : "");
      } catch (e) { say(tx("Speech recognition didn't answer -- type what you said.")); }
    };
    recorder.start();
    rec.textContent = "■ " + tx("Stop");
    say(tx("Recording ..."));
  });
  document.getElementById("voice-discard").addEventListener("click", reset);
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!blob) return;
    const fd = new FormData(form); fd.append("audio", blob, "case");
    const r = await fetch("/voice-cases", { method: "POST", body: fd });
    if (!r.ok) { say(tx("Not saved:") + " " + ((await r.json()).detail || r.status)); return; }
    if (fromList) { window.location.reload(); return; }   // the next sentence of the list
    document.getElementById("voice-case-list").outerHTML = await r.text();
    htmx.process(document.getElementById("voice-case-list"));
    reset(); say(tx("Saved."));
  });
})();
