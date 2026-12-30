const dropZone = document.getElementById("drop-zone");
const dropText = document.getElementById("drop-text");
const fileInput = document.getElementById("file-input");
const preview = document.getElementById("preview");
const button = document.getElementById("predict-btn");
const errorBox = document.getElementById("error");
const result = document.getElementById("result");
const resultLabel = document.getElementById("result-label");
const resultBar = document.getElementById("result-bar");
const resultConfidence = document.getElementById("result-confidence");

let selectedFile = null;

function selectFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showError("Please choose an image file.");
    return;
  }
  selectedFile = file;
  errorBox.hidden = true;
  result.hidden = true;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  dropText.hidden = true;
  button.disabled = false;
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));

for (const event of ["dragenter", "dragover"]) {
  dropZone.addEventListener(event, (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
}
for (const event of ["dragleave", "drop"]) {
  dropZone.addEventListener(event, (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
  });
}
dropZone.addEventListener("drop", (e) => selectFile(e.dataTransfer.files[0]));

button.addEventListener("click", async () => {
  if (!selectedFile) return;
  button.disabled = true;
  button.textContent = "Analyzing...";
  errorBox.hidden = true;
  try {
    const formData = new FormData();
    formData.append("file", selectedFile);
    const response = await fetch("/predict", { method: "POST", body: formData });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Prediction failed.");
    resultLabel.textContent = data.label === "FAKE" ? "AI-generated (FAKE)" : "REAL image";
    resultBar.className = data.label.toLowerCase();
    resultBar.style.width = `${data.confidence}%`;
    resultConfidence.textContent = `${data.confidence}% confidence`;
    result.hidden = false;
  } catch (err) {
    showError(err.message);
  } finally {
    button.disabled = false;
    button.textContent = "Analyze Image";
  }
});
