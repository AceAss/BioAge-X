// Runs before first paint (it is a classic script in <head>) so a saved theme never flashes the wrong colours.
try {
  const t = localStorage.getItem("bioage-theme");
  if (t === "light" || t === "dark") document.documentElement.dataset.theme = t;
} catch (e) { /* storage can be blocked; the system theme applies */ }
