// The page only handles the camera and drawing. All decisions are made in Python (door.py, checkpoint.py).
const $ = (id) => document.getElementById(id);
const PY_FILES = ["checkpoint.py", "door.py"];
const MODEL_FILES = [
  "models/face_detection_yunet_2023mar.onnx",
  "models/image_classification_mobilenetv2_2022apr.onnx",
  "models/mask_head.npz",
];

// Python calls this to say the result out loud with the browser's built-in voice.
window.speakText = (text, lang) => {
  const synth = window.speechSynthesis;
  if (!synth || typeof SpeechSynthesisUtterance === "undefined") return;
  synth.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = lang || "en-US";
  synth.speak(u);
};

let py = null, door = null, stream = null, mode = "cam", uploaded = null;

function setLoading(text) { $("loadText").textContent = text; }

// The page is usable right away (camera, upload); Python, OpenCV and the models load in the background,
// all at the same time, and a check started before they are ready waits for them.
async function startPython() {
  try {
    const files = Promise.all([...PY_FILES, ...MODEL_FILES].map(async (f) => {
      const r = await fetch(f);
      if (!r.ok) throw new Error(`Could not load ${f}`);
      return [f, new Uint8Array(await r.arrayBuffer())];
    }));
    files.catch(() => {}); // reported below
    py = await loadPyodideFast();
    setLoading("Loading OpenCV and NumPy…");
    await py.loadPackage(["numpy", "opencv-python"]);
    setLoading("Loading the face and mask models…");
    py.FS.mkdirTree("/home/pyodide/models");
    for (const [f, bytes] of await files) py.FS.writeFile(`/home/pyodide/${f}`, bytes);
    setLoading("Getting the checkpoint ready…");
    door = py.pyimport("door");
    $("loading").classList.add("done");
    document.documentElement.dataset.py = "ready";
    updateReady();
  } catch (e) {
    console.error(e);
    $("loading").classList.add("error");
    setLoading("Sorry, Python could not start in this browser. Try Chrome, Edge or Firefox. (" + e.message + ")");
    document.querySelector(".spinner").style.display = "none";
  }
  // Keeps Python saved on this device so the next visit starts without downloading it (see sw.js).
  if ("serviceWorker" in navigator && isSecureContext) navigator.serviceWorker.register("sw.js").catch(() => {});
}

function updateReady() {
  const haveImage = mode === "cam" ? !!stream : !!uploaded;
  $("checkBtn").disabled = !haveImage || $("loading").classList.contains("error");
}

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    $("video").srcObject = stream;
    await $("video").play();
    $("camHint").hidden = true;
    $("startCam").textContent = "Camera on";
    $("startCam").disabled = true;
  } catch (e) {
    $("camHint").innerHTML = "Couldn't open the camera. Allow camera access, or upload a photo instead.";
  }
  updateReady();
}

function setMode(m) {
  mode = m;
  $("tabCam").classList.toggle("active", m === "cam");
  $("tabUpload").classList.toggle("active", m === "upload");
  $("video").hidden = m !== "cam";
  $("preview").hidden = m !== "upload" || !uploaded;
  $("startCam").hidden = m !== "cam";
  $("camHint").hidden = m === "cam" ? !!stream : !!uploaded;
  if (m === "upload") {
    $("camHint").innerHTML = "Choose a photo of the people at the door.";
    if (!uploaded) $("file").click();
  } else if (!stream) {
    $("camHint").innerHTML = "Press <b>Start camera</b>, or upload a photo.";
  }
  updateReady();
}

function grabFrame() {
  const src = mode === "cam" ? $("video") : $("preview");
  const w0 = mode === "cam" ? src.videoWidth : src.naturalWidth;
  const h0 = mode === "cam" ? src.videoHeight : src.naturalHeight;
  const scale = Math.min(1, 1280 / Math.max(w0, h0));
  const w = Math.round(w0 * scale), h = Math.round(h0 * scale);
  const c = $("grab");
  c.width = w; c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(src, 0, 0, w, h);
  return { data: ctx.getImageData(0, 0, w, h).data, w, h };
}

const PERSON = '<svg viewBox="0 0 24 24"><circle cx="12" cy="5" r="3"/><path d="M8 10h8l-1 7h-2l-.5 6h-1L11 17H9z"/></svg>';
let insideNow = 0;

// The occupancy plaque: one little person per space when it fits, a bar for big rooms.
function showOccupancy(inside) {
  insideNow = inside;
  const cap = Math.max(1, parseInt($("capacity").value) || 1);
  $("inside").textContent = inside;
  $("cap").textContent = cap;
  const pct = Math.min(100, Math.round((100 * inside) / cap));
  const people = $("people");
  if (cap <= 40) {
    if (people.childElementCount !== cap) people.innerHTML = PERSON.repeat(cap);
    [...people.children].forEach((el, i) => el.classList.toggle("in", i < inside));
    people.classList.toggle("full", inside >= cap);
    people.hidden = false;
    $("bar").hidden = true;
  } else {
    people.hidden = true;
    $("bar").hidden = false;
    $("barFill").style.width = pct + "%";
    $("barFill").style.background = pct < 80 ? "var(--ok)" : pct < 100 ? "var(--warn)" : "var(--bad)";
  }
}

// The door sign: idle (ready), ok (come in) or bad (please wait).
function setSign(state, tag, headline, speech) {
  $("sign").className = "sign " + state;
  $("signTag").textContent = tag;
  $("banner").textContent = headline;
  $("speech").innerHTML = speech;
}

function showLive() {
  $("out").hidden = true;
  $("outTag").hidden = true;
}

function showLog(rows) {
  if (!rows.length) {
    $("log").innerHTML = '<tr><td colspan="5" class="small">No one checked yet.</td></tr>';
    return;
  }
  $("log").innerHTML = rows.map((r) =>
    `<tr><td>${r.time}</td><td>${r.people}</td><td>${r.masks}</td>` +
    `<td class="${r.result === "Allowed" ? "ok" : "bad"}">${r.result}</td><td>${r.inside}</td></tr>`).join("");
}

async function checkEntry() {
  $("checkBtn").disabled = true;
  $("checkBtn").textContent = door ? "Checking…" : "Getting the checkpoint ready…";
  await new Promise((r) => setTimeout(r, 30)); // let the button repaint
  try {
    await pyReady;
    if (!door) throw new Error("Python could not start");
    $("checkBtn").textContent = "Checking…";
    await new Promise((r) => setTimeout(r, 30));
    const { data, w, h } = grabFrame();
    const res = door.check(data, w, h, parseInt($("capacity").value) || 1, $("maskReq").checked, $("voice").checked);
    const [pixels, json] = res.toJs();
    res.destroy();
    const result = JSON.parse(json);
    const out = $("out");
    out.width = w; out.height = h;
    out.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(pixels.buffer, pixels.byteOffset, w * h * 4), w, h), 0, 0);
    out.hidden = false;
    $("outTag").hidden = false;
    setSign(result.allowed ? "ok" : "bad", result.allowed ? "Please come in" : "Please wait", result.headline, "");
    $("speech").textContent = "🔊 “" + result.speech + "”";
    showOccupancy(result.inside);
    showLog(result.log);
    window.lastResult = result; // handy for testing
  } catch (e) {
    console.error(e);
    setSign("bad", "Please wait", "Something went wrong", "");
    $("speech").textContent = e.message;
  }
  $("checkBtn").textContent = "Check entry";
  updateReady();
}

$("startCam").onclick = startCamera;
$("tabCam").onclick = () => { showLive(); setMode("cam"); };
$("tabUpload").onclick = () => { showLive(); setMode("upload"); };
$("out").onclick = showLive;
$("file").onchange = () => {
  const f = $("file").files[0];
  if (!f) return;
  const img = $("preview");
  img.onload = () => { uploaded = true; showLive(); setMode("upload"); };
  img.src = URL.createObjectURL(f);
};
$("checkBtn").onclick = checkEntry;
$("preview").onclick = () => $("file").click();
$("leftBtn").onclick = () => { if (door) showOccupancy(door.someone_left()); };
$("resetBtn").onclick = () => {
  if (!door) return;
  showOccupancy(door.reset());
  showLog([]);
  setSign("idle", "Ready", "Step up to the door", "Start the camera or upload a photo, then press <b>Check entry</b>.");
  showLive();
};
$("capacity").oninput = () => showOccupancy(insideNow);
showOccupancy(0);

const pyReady = startPython();
document.documentElement.dataset.ui = "ready";
