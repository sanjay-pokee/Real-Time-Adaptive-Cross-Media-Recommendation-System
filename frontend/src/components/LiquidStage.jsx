import { useEffect, useRef, useState } from 'react';
import { readableUrl } from '../utils/images';

/**
 * One full-width photograph at a time. A new one melts in: a noisy front runs
 * across the picture and both photographs bend around it like liquid.
 *
 * The melt is drawn on a canvas that exists only while it runs. Between melts
 * the photograph is an ordinary <img>, so it stays sharp and costs nothing.
 */
const MELT_MS = 1350;

const VERTEX = 'attribute vec2 p; varying vec2 uv; void main(){ uv = p * .5 + .5; gl_Position = vec4(p, 0., 1.); }';
const FRAGMENT = `
precision highp float;
varying vec2 uv;
uniform sampler2D from, to;
uniform vec4 fromFit, toFit;
uniform float progress, aspect;
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p){
  vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1., 0.)), f.x), mix(hash(i + vec2(0., 1.)), hash(i + vec2(1., 1.)), f.x), f.y);
}
float flow(vec2 p){ return noise(p) * .6 + noise(p * 2.1 + 3.7) * .28 + noise(p * 4.3 + 9.1) * .12; }
vec3 photo(sampler2D image, vec4 fit, vec2 at){ return texture2D(image, clamp(at, 0., 1.) * fit.xy + fit.zw).rgb; }
void main(){
  vec2 q = vec2(uv.x * aspect, uv.y) * 1.5;
  float a = flow(q + progress * .35), b = flow(q + 17.3 - progress * .3);
  float shown = smoothstep(-.2, .2, progress * 1.6 - .3 - mix(a, uv.x, .45));
  float edge = shown * (1. - shown) * 4.;
  vec2 push = (vec2(a, b) - .5) * .34 * edge;
  vec3 color = mix(photo(from, fromFit, uv + push), photo(to, toFit, uv - push), shown);
  gl_FragColor = vec4(color + edge * edge * .05, 1.);
}`;

/** The same framing as object-fit: cover, as a scale and offset into the picture. */
function coverFit(image, width, height, focusY) {
  const scale = Math.max(width / image.naturalWidth, height / image.naturalHeight);
  const x = width / (image.naturalWidth * scale);
  const y = height / (image.naturalHeight * scale);
  return [x, y, (1 - x) / 2, (1 - y) * (1 - focusY)];
}

function createMelt(canvas) {
  const gl = canvas.getContext('webgl', { alpha: false, antialias: false, powerPreference: 'low-power' });
  if (!gl) return null;
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const position = gl.getAttribLocation(program, 'p');
  gl.enableVertexAttribArray(position);
  gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
  const uniform = (name) => gl.getUniformLocation(program, name);

  function texture(unit, image) {
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    for (const [key, value] of [
      [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
      [gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
    ]) gl.texParameteri(gl.TEXTURE_2D, key, value);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, image);
  }

  return {
    load(from, to, width, height, focusY) {
      gl.viewport(0, 0, canvas.width, canvas.height);
      texture(0, from);
      texture(1, to);
      gl.uniform1i(uniform('from'), 0);
      gl.uniform1i(uniform('to'), 1);
      gl.uniform4fv(uniform('fromFit'), coverFit(from, width, height, focusY));
      gl.uniform4fv(uniform('toFit'), coverFit(to, width, height, focusY));
      gl.uniform1f(uniform('aspect'), width / height);
    },
    draw(progress) {
      gl.uniform1f(uniform('progress'), progress);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    // Browsers allow only a few live WebGL contexts, so give this one back.
    dispose() { gl.getExtension('WEBGL_lose_context')?.loseContext(); },
  };
}

const ease = (t) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2);

async function loadPhoto(url) {
  const image = new Image();
  image.crossOrigin = 'anonymous';
  image.src = readableUrl(url);
  await image.decode();
  return image;
}

export default function LiquidStage({ src, preview, focusY = 0.25, onShown }) {
  const holder = useRef(null);
  const shown = useRef(null);
  const [photo, setPhoto] = useState(null);
  const notify = useRef(onShown);
  useEffect(() => { notify.current = onShown; }, [onShown]);

  useEffect(() => {
    let current = true;
    let frame = 0;
    let finish = () => {};

    function settle(image) {
      shown.current = image;
      setPhoto(image.src);
      notify.current?.();
    }

    async function change() {
      let image;
      try {
        image = await loadPhoto(src);
      } catch {
        // Keep the photograph already there; the page works without the new one.
        if (current) notify.current?.();
        return;
      }
      if (!current) return;
      const from = shown.current;
      const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      const box = holder.current;
      if (!from || still || document.hidden || !box) {
        settle(image);
        return;
      }
      const canvas = document.createElement('canvas');
      const ratio = Math.min(window.devicePixelRatio || 1, 1.5);
      const width = box.clientWidth;
      const height = box.clientHeight;
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      const melt = createMelt(canvas);
      if (!melt) {
        settle(image);
        return;
      }
      melt.load(from, image, width, height, focusY);
      melt.draw(0);
      box.append(canvas);
      finish = () => {
        cancelAnimationFrame(frame);
        canvas.remove();
        melt.dispose();
        finish = () => {};
      };
      const started = performance.now();
      const step = (now) => {
        const t = Math.min(1, (now - started) / MELT_MS);
        melt.draw(ease(t));
        if (t < 1) {
          frame = requestAnimationFrame(step);
          return;
        }
        settle(image);
        // Leave the last frame up until the sharp photograph has painted under it.
        frame = requestAnimationFrame(() => { frame = requestAnimationFrame(finish); });
      };
      frame = requestAnimationFrame(step);
    }

    if (src) change();
    return () => {
      current = false;
      finish();
    };
  }, [src, focusY]);

  const position = `50% ${focusY * 100}%`;
  return (
    <div ref={holder} className="stage">
      {!photo && preview && <img src={preview} alt="" className="scale-105 blur-xl" style={{ objectPosition: position }} />}
      {photo && <img src={photo} crossOrigin="anonymous" alt="" fetchPriority="high" style={{ objectPosition: position }} />}
    </div>
  );
}
