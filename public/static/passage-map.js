"use strict";

const DEFAULT_CAMERA = {yaw: -0.54, pitch: 0.41, zoom: 1};
const ease = t => 1 - (1 - t) ** 3;
const mixPoint = (a, b, t) => a.map((value, axis) => value + (b[axis] - value) * t);

class PassageMap {
  constructor(canvas, onInspect) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onInspect = onInspect;
    this.camera = {...DEFAULT_CAMERA};
    this.motion = matchMedia("(prefers-reduced-motion: reduce)");
    this.pickingPoints = [];

    canvas.addEventListener("pointerdown", event => this.startDrag(event));
    canvas.addEventListener("pointermove", event => this.drag(event));
    canvas.addEventListener("pointerup", event => this.endDrag(event));
    canvas.addEventListener("lostpointercapture", () => {
      this.pointer = null;
      canvas.classList.remove("dragging");
    });
    canvas.addEventListener("keydown", event => this.key(event));
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  setScene(chunks, question, hits, color) {
    this.previousQuestion = this.chunks === chunks ? this.question : question;
    if (this.chunks !== chunks) {
      this.camera = {...DEFAULT_CAMERA};
      this.extent = chunks.reduce((radius, chunk) => Math.max(radius, Math.hypot(...chunk.point)), 0.65);
      this.extent *= 1.35;
    }
    this.chunks = chunks;
    this.question = question;
    this.hits = new Map(hits.map((hit, i) => [hit.id, i + 1]));
    this.color = color;
    this.started = performance.now();
  }

  select(id) {
    this.selected = id;
    this.draw();
  }

  replay() {
    this.previousQuestion = this.question;
    this.started = performance.now();
    this.draw();
  }

  reset() {
    this.camera = {...DEFAULT_CAMERA};
    this.draw();
  }

  orbit(x, y) {
    this.camera.yaw += x;
    this.camera.pitch = Math.max(-1.45, Math.min(1.45, this.camera.pitch + y));
    this.draw();
  }

  zoom(multiplier) {
    this.camera.zoom = Math.max(0.65, Math.min(2.6, this.camera.zoom * multiplier));
    this.draw();
  }

  key(event) {
    switch (event.key) {
      case "ArrowLeft": this.orbit(-0.16, 0); break;
      case "ArrowRight": this.orbit(0.16, 0); break;
      case "ArrowUp": this.orbit(0, -0.16); break;
      case "ArrowDown": this.orbit(0, 0.16); break;
      case "+": case "=": this.zoom(1.17); break;
      case "-": this.zoom(1 / 1.17); break;
      case "Home": this.reset(); break;
      default: return;
    }
    event.preventDefault();
  }

  startDrag(event) {
    if (!event.isPrimary || event.button !== 0) return;
    const {pointerId, clientX, clientY} = event;
    this.pointer = {id: pointerId, x: clientX, y: clientY, originX: clientX, originY: clientY};
    this.canvas.setPointerCapture(pointerId);
    this.canvas.focus({preventScroll: true});
  }

  drag(event) {
    const point = this.pointer;
    if (point?.id !== event.pointerId) return;
    if (!point.moved && Math.hypot(event.clientX - point.originX, event.clientY - point.originY) < 5) return;
    point.moved = true;
    this.canvas.classList.add("dragging");
    this.orbit((event.clientX - point.x) * 0.008, (event.clientY - point.y) * 0.008);
    point.x = event.clientX;
    point.y = event.clientY;
  }

  endDrag(event) {
    if (this.pointer?.id !== event.pointerId || this.pointer.moved) return;
    const bounds = this.canvas.getBoundingClientRect();
    const x = event.clientX - bounds.left, y = event.clientY - bounds.top;
    const point = this.pickingPoints.find(p => Math.hypot(p.x - x, p.y - y) <= p.radius + 5);
    if (point) this.onInspect(point.id);
  }

  draw() {
    cancelAnimationFrame(this.frame);
    const {canvas, ctx} = this;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!this.chunks || !w || !h) return;

    const ratio = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const {yaw, pitch, zoom} = this.camera;
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const extent = Math.max(this.extent, Math.hypot(...this.question) * 1.1);
    const cameraDistance = extent * 4;
    const scale = Math.min(w, h) * 0.42 * zoom / extent;
    const project = ([x, y, z]) => {
      const across = x * cy + z * sy;
      const along = -x * sy + z * cy;
      const up = y * cp + along * sp;
      const depth = -y * sp + along * cp;
      const perspective = cameraDistance / (cameraDistance + depth);
      return {x: w / 2 + across * perspective * scale, y: h * 0.48 - up * perspective * scale,
        depth, perspective};
    };

    this.drawGrid(project, extent);
    const elapsed = this.motion.matches ? Infinity : performance.now() - this.started;
    const question = mixPoint(this.previousQuestion, this.question, ease(Math.min(1, elapsed / 380)));
    const points = this.chunks.map(chunk => ({
      ...project(chunk.point), id: chunk.id, point: chunk.point, rank: this.hits.get(chunk.id)
    }));
    const marker = {...project(question), isQuestion: true};
    for (const point of points) {
      if (point.rank) this.drawRoute(project, question, point.point, point.rank, elapsed, extent);
    }

    this.pickingPoints = [];
    for (const point of [...points, marker].sort((a, b) => b.depth - a.depth)) {
      if (point.isQuestion) {
        this.circle(point, 9, "#ffab78", true);
        this.circle(point, 3, "#ffab78");
        continue;
      }
      point.radius = (point.rank ? 5 : 4) * point.perspective;
      this.circle(point, point.radius, point.rank ? this.color : "#879d95");
      if (point.id === this.selected) this.circle(point, point.radius + 4, "#edf5de", true);
      this.pickingPoints.push(point);
    }
    this.pickingPoints.reverse();
    this.drawRanks(points, marker, w, h);
    if (elapsed < 820 + Math.min(this.hits.size, 9) * 105) {
      this.frame = requestAnimationFrame(() => this.draw());
    }
  }

  drawGrid(project, extent) {
    const {ctx} = this;
    const floor = -extent * 0.66;
    const edge = extent * 1.23;
    ctx.lineWidth = 1;
    for (let i = -5; i <= 5; i++) {
      const offset = i * edge / 5;
      ctx.strokeStyle = i === 0 ? "#577269" : "#344b43";
      ctx.beginPath();
      for (const [a, b] of [
        [[-edge, floor, offset], [edge, floor, offset]],
        [[offset, floor, -edge], [offset, floor, edge]]
      ]) {
        const from = project(a), to = project(b);
        ctx.moveTo(from.x, from.y);
        ctx.lineTo(to.x, to.y);
      }
      ctx.stroke();
    }
  }

  drawRoute(project, start, end, rank, elapsed, extent) {
    const {ctx, color} = this;
    const spread = Math.hypot(...end.map((value, axis) => value - start[axis]));
    const lift = Math.max(extent * 0.16, spread * 0.24) + Math.min(rank, 10) * extent * 0.021;
    const bend = (rank % 2 ? 1 : -1) * extent * 0.18;
    const first = mixPoint(start, end, 0.28), second = mixPoint(start, end, 0.73);
    first[1] += lift;
    first[2] += bend;
    second[1] += lift;
    second[2] -= bend * 0.35;
    const delay = Math.min(rank - 1, 9) * 105;
    const progress = ease(Math.min(1, Math.max(0, (elapsed - delay) / 820)));
    if (!progress) return;
    const from = project(start);
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    let current;
    for (let i = 1; i <= 24; i++) {
      const t = progress * i / 24;
      const a = mixPoint(start, first, t), b = mixPoint(first, second, t), c = mixPoint(second, end, t);
      current = project(mixPoint(mixPoint(a, b, t), mixPoint(b, c, t), t));
      ctx.lineTo(current.x, current.y);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = rank === 1 ? 1.9 : 1.25;
    ctx.globalAlpha = 0.72;
    ctx.stroke();
    ctx.globalAlpha = 1;
    if (progress < 1) this.circle(current, 3, "#f7ffda");
  }

  drawRanks(points, marker, width, height) {
    const {ctx} = this;
    const occupied = [marker];
    const badges = [];
    ctx.font = "bold 10px Consolas, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const offsets = [[0, 0], [14, -14], [-14, -14], [14, 14], [-14, 14], [0, -25], [0, 25]];
    const ranked = points.filter(point => point.rank).sort((a, b) => a.rank - b.rank);
    for (const point of ranked) {
      const alternatives = offsets.map(([dx, dy]) => ({x: point.x + dx, y: point.y + dy}));
      const label = alternatives.find(({x, y}) =>
        x >= 9 && x <= width - 9 && y >= 9 && y <= height - 9 &&
        occupied.every(other => Math.hypot(x - other.x, y - other.y) >= 18)
      );
      if (!label) continue;
      if (label.x !== point.x || label.y !== point.y) {
        ctx.strokeStyle = this.color;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(point.x, point.y);
        ctx.lineTo(label.x, label.y);
        ctx.stroke();
      }
      this.circle(label, 8, this.color);
      ctx.fillStyle = "#172421";
      ctx.fillText(point.rank, label.x, label.y);
      occupied.push(label);
      badges.push({...label, id: point.id, radius: 8});
    }
    this.pickingPoints.unshift(...badges);
  }

  circle({x, y}, radius, color, outline = false) {
    const {ctx} = this;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    if (outline) {
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = color;
      ctx.stroke();
    } else {
      ctx.fillStyle = color;
      ctx.fill();
    }
  }
}
