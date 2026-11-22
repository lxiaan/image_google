class RegionSelector {
  constructor(imgEl, canvasEl, hiddenInputEl) {
    this.img    = imgEl;
    this.canvas = canvasEl;
    this.input  = hiddenInputEl;
    this.ctx    = canvasEl.getContext("2d");
    this.rect   = null;
    this.drawing = false;
    this._onDown = this._onDown.bind(this);
    this._onMove = this._onMove.bind(this);
    this._onUp   = this._onUp.bind(this);
  }

  enable() {
    this.canvas.addEventListener("mousedown", this._onDown);
    this.canvas.addEventListener("mousemove", this._onMove);
    this.canvas.addEventListener("mouseup",   this._onUp);
  }

  disable() {
    this.canvas.removeEventListener("mousedown", this._onDown);
    this.canvas.removeEventListener("mousemove", this._onMove);
    this.canvas.removeEventListener("mouseup",   this._onUp);
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this.rect = null;
    this.input.value = "";
  }

  _pos(e) {
    const r = this.canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }

  _onDown(e) {
    const p = this._pos(e);
    this.start = p;
    this.drawing = true;
  }

  _onMove(e) {
    if (!this.drawing) return;
    const p = this._pos(e);
    this._draw(this.start, p);
  }

  _onUp(e) {
    if (!this.drawing) return;
    this.drawing = false;
    const p = this._pos(e);
    this.rect = { x1: this.start.x, y1: this.start.y, x2: p.x, y2: p.y };
    this._writeInput();
  }

  _draw(a, b) {
    const w = this.canvas.width, h = this.canvas.height;
    this.ctx.clearRect(0, 0, w, h);
    this.ctx.strokeStyle = "#6366f1";
    this.ctx.lineWidth = 2;
    this.ctx.setLineDash([6, 3]);
    this.ctx.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y);
    this.ctx.fillStyle = "rgba(99,102,241,0.08)";
    this.ctx.fillRect(a.x, a.y, b.x - a.x, b.y - a.y);
  }

  _writeInput() {
    if (!this.rect) return;
    // Scale canvas coords → original image pixel coords
    const scaleX = this.img.naturalWidth  / this.canvas.width;
    const scaleY = this.img.naturalHeight / this.canvas.height;
    const x1 = Math.round(Math.min(this.rect.x1, this.rect.x2) * scaleX);
    const y1 = Math.round(Math.min(this.rect.y1, this.rect.y2) * scaleY);
    const x2 = Math.round(Math.max(this.rect.x1, this.rect.x2) * scaleX);
    const y2 = Math.round(Math.max(this.rect.y1, this.rect.y2) * scaleY);
    this.input.value = JSON.stringify([x1, y1, x2, y2]);
  }

  getRegionPixels() {
    if (!this.rect) return null;
    const scaleX = this.img.naturalWidth  / this.canvas.width;
    const scaleY = this.img.naturalHeight / this.canvas.height;
    return [
      Math.round(Math.min(this.rect.x1, this.rect.x2) * scaleX),
      Math.round(Math.min(this.rect.y1, this.rect.y2) * scaleY),
      Math.round(Math.max(this.rect.x1, this.rect.x2) * scaleX),
      Math.round(Math.max(this.rect.y1, this.rect.y2) * scaleY),
    ];
  }
}
