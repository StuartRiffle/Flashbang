const PALETTE = ["000000", "aa0000", "00aa00", "aaaa00", "0000aa", "aa00aa", "00aaaa", "aaaaaa",
  "555555", "ff5555", "55ff55", "ffff55", "5555ff", "ff55ff", "55ffff", "ffffff"];

export class Terminal {
  constructor(cols = 80, rows = 25) {
    this.cols = cols;
    this.rows = rows;
    this.cells = new Uint32Array(cols * rows);
    this.version = 0;
    this.clear();
  }

  clear() {
    this.fg = 7; this.bg = 0;
    this.x = this.y = this.top = 0;
    this.escape = 0; this.params = "";
    this.cells.fill(32 | (this.fg << 8));
    this.version++;
  }

  line() {
    this.x = 0;
    if (++this.y < this.rows) return;
    this.y = this.rows - 1;
    this.top = (this.top + 1) % this.rows;
    const start = ((this.top + this.y) % this.rows) * this.cols;
    this.cells.fill(32 | (this.fg << 8) | (this.bg << 16), start, start + this.cols);
    this.version++;
  }

  put(code) {
    if (this.x === this.cols) this.line();
    const i = ((this.top + this.y) % this.rows) * this.cols + this.x++;
    const cell = code | (this.fg << 8) | (this.bg << 16);
    if (this.cells[i] !== cell) { this.cells[i] = cell; this.version++; }
  }

  erase(start, end) {
    for (let i = start; i < end; i++) {
      const pos = (this.top * this.cols + i) % this.cells.length;
      this.cells[pos] = 32 | (this.fg << 8) | (this.bg << 16);
    }
    this.version++;
  }

  csi(command) {
    if (!/^[\d;]*$/.test(this.params)) return;
    const p = this.params.split(";").map(Number), n = p[0] || 1;
    const x = Math.min(this.x, this.cols - 1), at = this.y * this.cols + x;
    if (command === "m") {
      for (let i = 0; i < p.length; i++) {
        const c = p[i];
        if (c === 0) { this.fg = 7; this.bg = 0; }
        else if (c === 1) this.fg |= 8;
        else if (c === 22) this.fg &= 7;
        else if (c === 39) this.fg = 7;
        else if (c === 49) this.bg = 0;
        else if (c >= 30 && c <= 37) this.fg = c - 30;
        else if (c >= 90 && c <= 97) this.fg = c - 90 + 8;
        else if (c >= 40 && c <= 47) this.bg = c - 40;
        else if (c >= 100 && c <= 107) this.bg = c - 100 + 8;
        else if (c === 38 || c === 48) i += p[i + 1] === 2 ? 4 : p[i + 1] === 5 ? 2 : 0;
      }
    } else if (command === "A") this.y = Math.max(0, this.y - n);
    else if (command === "B") this.y = Math.min(this.rows - 1, this.y + n);
    else if (command === "C") this.x = Math.min(this.cols - 1, x + n);
    else if (command === "D") this.x = Math.max(0, x - n);
    else if (command === "G") this.x = Math.min(this.cols, n) - 1;
    else if (command === "H" || command === "f") {
      this.y = Math.min(this.rows, n) - 1;
      this.x = Math.min(this.cols, p[1] || 1) - 1;
    } else if (command === "J") {
      this.erase(p[0] === 0 ? at : 0, p[0] === 1 ? at + 1 : this.cells.length);
    } else if (command === "K") {
      this.erase(this.y * this.cols + (p[0] === 0 ? x : 0), this.y * this.cols + (p[0] === 1 ? x + 1 : this.cols));
    }
  }

  write(text) {
    for (const ch of text) {
      const c = ch.codePointAt(0);
      if (this.escape === 3 || this.escape === 4) {
        this.escape = c === 7 || (this.escape === 4 && ch === "\\") ? 0 : c === 27 ? 4 : 3;
      } else if (this.escape === 1) {
        this.escape = ch === "[" ? 2 : ch === "]" ? 3 : 0;
        this.params = "";
      } else if (this.escape === 2) {
        if (c >= 64 && c <= 126) { this.csi(ch); this.escape = 0; }
        else if (this.params.length < 64) this.params += ch;
        else this.escape = 0;
      } else if (c === 27) this.escape = 1;
      else if (c === 10) this.line();
      else if (c === 13) this.x = 0;
      else if (c === 8) this.x = Math.max(0, this.x - 1);
      else if (c === 9) { const n = 8 - this.x % 8; for (let i = 0; i < n; i++) this.put(32); }
      else if (c >= 32 && c !== 127) this.put(c <= 126 ? c : 63);
    }
  }
}

// One shared GPU rasterizer; each view keeps a canvas bitmap, with the cursor in a separate DOM overlay.
export class TerminalRenderer {
  constructor() {
    this.canvas = document.createElement("canvas");
    this.canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); this.ready = false; });
    this.canvas.addEventListener("webglcontextrestored", () => this.init());
    this.init();
  }

  init() {
    const gl = this.gl = this.canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false });
    this.ready = false;
    this.width = 0;
    if (!gl) return;
    const shader = (type, source) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, source); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const vertex = shader(gl.VERTEX_SHADER, `#version 300 es
      void main() {
        vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
        gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
      }`);
    const fragment = shader(gl.FRAGMENT_SHADER, `#version 300 es
      precision highp float;
      precision highp int;
      uniform highp usampler2D cells;
      uniform sampler2D font;
      uniform ivec2 size;
      uniform int top;
      uniform vec3 palette[16];
      out vec4 color;
      void main() {
        ivec2 pixel = ivec2(gl_FragCoord.x, float(size.y * 16) - gl_FragCoord.y);
        ivec2 cell = pixel / ivec2(9, 16);
        uint data = texelFetch(cells, ivec2(cell.x, (cell.y + top) % size.y), 0).r;
        int ch = int(data & 255u);
        ivec2 glyph = ivec2(ch % 32, ch / 32) * ivec2(9, 16) + pixel % ivec2(9, 16);
        vec4 ink = texelFetch(font, glyph, 0);
        color = vec4(mix(palette[int((data >> 16u) & 15u)], palette[int((data >> 8u) & 15u)], min(ink.r, ink.a)), 1.0);
      }`);
    const program = gl.createProgram();
    gl.attachShader(program, vertex); gl.attachShader(program, fragment); gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.deleteShader(vertex); gl.deleteShader(fragment);
    gl.useProgram(program);
    const uniform = (name) => gl.getUniformLocation(program, name);
    this.size = uniform("size"); this.top = uniform("top");
    gl.uniform1i(uniform("cells"), 0); gl.uniform1i(uniform("font"), 1);
    gl.uniform3fv(uniform("palette[0]"), PALETTE.flatMap((c) => [0, 2, 4].map((i) => parseInt(c.slice(i, i + 2), 16) / 255)));
    const texture = (unit) => {
      gl.activeTexture(unit);
      const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    };
    texture(gl.TEXTURE0); texture(gl.TEXTURE1);
    const font = new Image();
    font.onload = () => {
      gl.activeTexture(gl.TEXTURE1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, font);
      this.ready = true;
    };
    font.src = new URL("./TerminalFont-9x16.png", import.meta.url).href;
  }

  draw(terminal, views) {
    for (const v of views) {
      v.cursor.style.left = `${100 * Math.min(terminal.x, terminal.cols - 1) / terminal.cols}%`;
      v.cursor.style.top = `${100 * terminal.y / terminal.rows}%`;
      v.cursor.style.background = `#${PALETTE[terminal.fg]}`;
      v.cursor.style.width = `${100 / terminal.cols}%`;
      v.cursor.style.height = `${100 / terminal.rows}%`;
    }
    const dirty = views.filter((v) => v.version !== terminal.version);
    if (!this.ready || !dirty.length) return;
    const gl = this.gl, width = terminal.cols * 9, height = terminal.rows * 16;
    gl.activeTexture(gl.TEXTURE0);
    if (this.width !== width || this.canvas.height !== height) {
      this.width = width;
      this.canvas.width = width; this.canvas.height = height;
      gl.viewport(0, 0, width, height);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32UI, terminal.cols, terminal.rows, 0, gl.RED_INTEGER, gl.UNSIGNED_INT, null);
    }
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, terminal.cols, terminal.rows, gl.RED_INTEGER, gl.UNSIGNED_INT, terminal.cells);
    gl.uniform2i(this.size, terminal.cols, terminal.rows); gl.uniform1i(this.top, terminal.top);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    for (const v of dirty) {
      v.ctx.drawImage(this.canvas, 0, 0, v.canvas.width, v.canvas.height);
      v.version = terminal.version;
    }
  }
}

export function terminalView(width = 360) {
  const host = document.createElement("div"), canvas = document.createElement("canvas"), cursor = document.createElement("i");
  host.className = "terminal"; cursor.className = "terminal-cursor";
  cursor.setAttribute("aria-hidden", "true");
  canvas.width = width; canvas.height = width * 400 / 720;
  host.append(canvas, cursor);
  return { host, canvas, cursor, ctx: canvas.getContext("2d", { alpha: false }), version: -1 };
}
