const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("image-input");
const previewWrapper = document.getElementById("preview-wrapper");
const previewImg = document.getElementById("preview-img");
const regionToggle = document.getElementById("region-toggle");

function showPreview(file) {
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  previewWrapper.style.display = "block";
}

dropZone.addEventListener("click", e => {
  if (e.target === dropZone || e.target.tagName === "P") fileInput.click();
});

fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) showPreview(fileInput.files[0]);
});

dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("over"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("over"));
dropZone.addEventListener("drop", e => {
  e.preventDefault();
  dropZone.classList.remove("over");
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith("image/")) {
    const dt = new DataTransfer();
    dt.items.add(file);
    fileInput.files = dt.files;
    showPreview(file);
  }
});

function setMethodSectionDisabled(disabled) {
  const section = document.querySelector(".method-section");
  if (!section) return;
  section.classList.toggle("disabled", disabled);
  section.querySelectorAll("input").forEach(el => { el.disabled = disabled; });
}

regionToggle && regionToggle.addEventListener("change", () => {
  const canvas = document.getElementById("region-canvas");
  if (regionToggle.checked) {
    canvas.style.display = "block";
    if (window._regionSelector) window._regionSelector.enable();
    setMethodSectionDisabled(true);
  } else {
    canvas.style.display = "none";
    document.getElementById("region-input").value = "";
    if (window._regionSelector) window._regionSelector.disable();
    setMethodSectionDisabled(false);
  }
});

previewImg && previewImg.addEventListener("load", () => {
  const canvas = document.getElementById("region-canvas");
  canvas.width  = previewImg.offsetWidth;
  canvas.height = previewImg.offsetHeight;
  window._regionSelector = new RegionSelector(
    previewImg, canvas, document.getElementById("region-input")
  );
  if (regionToggle && regionToggle.checked) {
    canvas.style.display = "block";
    window._regionSelector.enable();
  }
});

function onMethodChange(radio) {
  const panel = document.getElementById("fusion-panel");
  panel.style.display = radio.value === "fusion" ? "block" : "none";
}
