// Header brand: a bolt in a glowing ring, and the name as LED dots (5x7 glyphs).
const GLYPHS = {
  f: ["..##.", ".#...", "####.", ".#...", ".#...", ".#...", ".#..."],
  l: [".##..", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."],
  a: [".....", ".....", ".###.", "....#", ".####", "#...#", ".####"],
  s: [".....", ".....", ".####", "#....", ".###.", "....#", "####."],
  h: ["#....", "#....", "#.##.", "##..#", "#...#", "#...#", "#...#"],
  b: ["#....", "#....", "#.##.", "##..#", "#...#", "#...#", "####."],
  n: [".....", ".....", "#.##.", "##..#", "#...#", "#...#", "#...#"],
  g: [".....", ".####", "#...#", "#...#", ".####", "....#", ".###."],
};

export function brand(el) {
  el.innerHTML = `<svg width="30" height="30" viewBox="0 0 32 32" aria-hidden="true">
    <circle cx="16" cy="16" r="13" fill="none" stroke="#3d8bff" stroke-width="2"/>
    <circle cx="16" cy="16" r="9.5" fill="none" stroke="#5cc8ff" stroke-width="1" stroke-dasharray="2 2.4" opacity="0.7"/>
    <path d="M17.6 6.5 10.5 17.4h4.6l-1.6 8.1 7.4-11.2h-4.7z" fill="#eaf2ff"/></svg>
    <canvas id="wordmark" role="img" aria-label="flashbang"></canvas>`;
  const cv = el.querySelector("#wordmark"), word = "flashbang", P = 2.5, G = 1, cols = word.length * 6 - 1;
  const dpr = window.devicePixelRatio || 1, w = cols * P, h = 7 * P;
  cv.width = (w + 6) * dpr;
  cv.height = (h + 6) * dpr;
  cv.style.width = w + 6 + "px";
  cv.style.height = h + 6 + "px";
  const c = cv.getContext("2d");
  c.scale(dpr, dpr);
  c.fillStyle = "#eaf2ff";
  c.shadowColor = "rgba(120, 170, 255, 0.8)";
  c.shadowBlur = 4;
  [...word].forEach((ch, i) => GLYPHS[ch].forEach((row, y) => [...row].forEach((px, x) => {
    if (px === "#") c.fillRect(3 + (i * 6 + x) * P, 3 + y * P, P - G * 0.6, P - G * 0.6);
  })));
}
