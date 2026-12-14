// Calls the backend in api.py. API_URL comes from config.js (written at deploy time).
const API_URL = (window.API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

const form = document.getElementById("ask-form");
const urlInput = document.getElementById("video-url");
const questionInput = document.getElementById("question");
const submitButton = document.getElementById("submit");
const statusBox = document.getElementById("status");
const errorBox = document.getElementById("error");
const answerCard = document.getElementById("answer-card");
const details = document.getElementById("details");

function show(element, text) {
  if (text !== undefined) element.textContent = text;
  element.hidden = false;
}

async function ask(videoUrl, question) {
  let response;
  try {
    response = await fetch(`${API_URL}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_url: videoUrl, question }),
    });
  } catch {
    throw new Error("Could not reach the server. Check your connection and try again.");
  }

  let body = null;
  try {
    body = await response.json();
  } catch {
    // Non-JSON error page; fall through to the generic message.
  }
  if (!response.ok) {
    const detail = body && typeof body.detail === "string" ? body.detail : `Request failed (${response.status})`;
    throw new Error(detail);
  }
  return body;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const videoUrl = urlInput.value.trim();
  const question = questionInput.value.trim();
  if (!videoUrl || !question) return;

  errorBox.hidden = true;
  answerCard.hidden = true;
  details.hidden = true;
  submitButton.disabled = true;
  show(statusBox, "Processing video and generating answer… the first request can take up to a minute.");

  try {
    const result = await ask(videoUrl, question);
    document.getElementById("answer").textContent = result.answer;
    document.getElementById("video-title").textContent = result.title;
    document.getElementById("video-channel").textContent = result.channel;
    document.getElementById("video-id").textContent = result.video_id;
    show(answerCard);
    show(details);
  } catch (error) {
    show(errorBox, error.message);
  } finally {
    statusBox.hidden = true;
    submitButton.disabled = false;
  }
});

document.getElementById("examples").addEventListener("click", (event) => {
  if (event.target instanceof HTMLButtonElement) {
    questionInput.value = event.target.textContent;
    questionInput.focus();
  }
});
