// The menu works without this: it only adds closing on Escape, on a press or Tab elsewhere, and on leaving.
const menu = document.querySelector(".menu");
const closeOutside = (event) => {
  if (!menu.contains(event.target)) menu.open = false;
};
addEventListener("pointerdown", closeOutside);
addEventListener("focusin", closeOutside);
addEventListener("pagehide", () => (menu.open = false));
addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || !menu.open) return;
  menu.open = false;
  menu.querySelector("summary").focus();
});
