// Optional deep-link parameters after the lesson id, e.g.  #/translation-trace?step=9&view=2d&theme=light
//   step   initial step of the page's 3D scene (1-based, as shown in the scene's counter)
//   view   "2d" opens scenes in the 2D fallback
//   theme  "light" or "dark"
//   focus  "scene" scrolls the page to its 3D scene
export function hashParam(name: string): string | null {
  const query = window.location.hash.split('?')[1];
  return query ? new URLSearchParams(query).get(name) : null;
}

/** Initial scene step from ?step=N (1-based in the URL, 0-based in code). */
export function initialStep(): number {
  const n = Number(hashParam('step'));
  return Number.isInteger(n) && n >= 1 ? n - 1 : 0;
}
