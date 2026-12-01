"use strict";
const byId = (id) => document.getElementById(id);
const bridge = "http://127.0.0.1:8765";
const hosted = location.origin !== bridge;
byId("token-field").hidden = !hosted;
byId("token").required = hosted;
byId("local").hidden = !hosted;

let session = null;
let audio = null;
let sound = false;
let latestEvent = null;
let firstSample = true;

function beep() {
  if (!sound || audio.state !== "running") return;
  for (let i = 0; i < 3; i += 1) {
    const oscillator = audio.createOscillator();
    const gain = audio.createGain();
    oscillator.frequency.value = 880;
    gain.gain.value = 0.13;
    oscillator.connect(gain).connect(audio.destination);
    oscillator.start(audio.currentTime + i * 0.27);
    oscillator.stop(audio.currentTime + i * 0.27 + 0.19);
  }
}

byId("sound").addEventListener("click", async () => {
  if (!sound) {
    audio ??= new AudioContext();
    await audio.resume();
  }
  sound = !sound;
  byId("sound").setAttribute("aria-pressed", String(sound));
  byId("sound").textContent = sound ? "Tắt còi" : "Bật còi";
  if (sound) beep();
});

function showFrame(image) {
  const frame = byId("frame");
  frame.hidden = !image;
  byId("placeholder").hidden = Boolean(image);
  if (image) frame.src = "data:image/jpeg;base64," + image;
  else frame.removeAttribute("src");
}

function render(data) {
  byId("status").textContent = data.status;
  byId("count").textContent = data.image ? `${data.people} người` : "";
  showFrame(data.image);
  const newest = data.events[0]?.id ?? null;
  if (firstSample || newest !== latestEvent) {
    const entries = data.events.map((event) => {
      const item = document.createElement("li");
      const time = new Date(event.time).toLocaleTimeString("vi-VN");
      item.textContent = `${time} · ${data.demo ? "Mô phỏng" : "Nghi té ngã"} · ID ${event.track}`;
      return item;
    });
    byId("empty").hidden = entries.length > 0;
    byId("events").replaceChildren(...entries);
    if (!firstSample && newest) beep();
  }
  firstSample = false;
  latestEvent = newest;
}

async function poll(current) {
  if (current !== session) return;
  try {
    const headers = hosted ? {Authorization: "Bearer " + current.token} : {};
    const signal = AbortSignal.any([current.abort.signal, AbortSignal.timeout(4500)]);
    const response = await fetch(bridge + "/api/frame", {headers, signal, cache: "no-store"});
    if (!response.ok) throw new Error("Bridge unavailable");
    const data = await response.json();
    if (current !== session) return;
    render(data);
  } catch {
    if (current !== session) return;
    byId("status").textContent = "Không kết nối được";
    byId("count").textContent = "";
    showFrame(null);
    setTimeout(() => poll(current), 1500);
    return;
  }
  setTimeout(() => poll(current), 125);
}

byId("controls").addEventListener("submit", (event) => {
  event.preventDefault();
  session?.abort.abort();
  session = {abort: new AbortController(), token: byId("token").value};
  firstSample = true;
  byId("stop").disabled = false;
  byId("status").textContent = "Đang kết nối";
  poll(session);
});

byId("stop").addEventListener("click", () => {
  session?.abort.abort();
  session = null;
  byId("stop").disabled = true;
  byId("status").textContent = "Đã ngắt giao diện";
  byId("count").textContent = "";
  showFrame(null);
});
