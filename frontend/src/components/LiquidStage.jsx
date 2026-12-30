import { useEffect, useRef, useState } from 'react';
import { readableUrl } from '../utils/images';

/**
 * One full-width photograph at a time. A new one arrives as a drop of liquid
 * glass: it gathers where its small picture is, then swells over the whole stage
 * with the new photograph inside it, bent and split into colours at its rim,
 * while the old photograph ripples away around it.
 *
 * The drop is drawn on a canvas that exists only while it runs. Between changes
 * the photograph is an ordinary <img>, so it stays sharp and costs nothing.
 */
const DROP_MS = 1400;

const VERTEX = 'attribute vec2 p; varying vec2 uv; void main(){ uv = p * .5 + .5; gl_Position = vec4(p, 0., 1.); }';
const FRAGMENT = `
precision highp float;
varying vec2 uv;
uniform sampler2D from, to;
uniform vec4 fromFit, toFit;
uniform vec2 origin;
uniform float progress, aspect, reach;
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p){
  vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1., 0.)), f.x), mix(hash(i + vec2(0., 1.)), hash(i + vec2(1., 1.)), f.x), f.y);
}
vec3 photo(sampler2D image, vec4 fit, vec2 at){ return texture2D(image, clamp(at, 0., 1.) * fit.xy + fit.zw).rgb; }
float glide(float a, float b, float x){ x = clamp((x - a) / (b - a), 0., 1.); return x * x * x * (x * (x * 6. - 15.) + 10.); }
void main(){
  vec2 away = (uv - origin) * vec2(aspect, 1.);
  float far = length(away);
  vec2 dir = away / max(far, .0001);
  vec2 along = dir / vec2(aspect, 1.);
  float calm = 1. - progress;
  float woken = smoothstep(0., .14, progress);

  // The drop gathers first, then lets go. Its edge wobbles less as it widens.
  float open = clamp((progress - .06) / .94, 0., 1.);
  open = 1. - pow(1. - open, 1.55);
  float radius = .075 * woken + (reach + .34) * open * open * (3. - 2. * open);
  radius += (noise(dir * 1.3 + 7. + progress * 3.4) - .5) * min(radius, .55) * .3 * calm;
  float depth = radius - far;

  // Inside: the new photograph, magnified, bent hard at the rim.
  float lens = clamp(1. - max(depth, 0.) / mix(.05, .24, progress), 0., 1.);
  float bend = lens * lens * .17;
  vec2 at = .5 + (uv - .5) * mix(.84, 1., glide(0., 1., progress));
  vec3 inside = vec3(
    photo(to, toFit, at - along * bend * .84).r,
    photo(to, toFit, at - along * bend).g,
    photo(to, toFit, at - along * bend * 1.18).b);
  float facing = dot(dir, normalize(vec2(-.45, .9)));
  float shine = pow(lens, 7.) * (.16 + .84 * pow(max(facing, 0.), 2.)) + pow(lens, 9.) * .45 * pow(max(-facing, 0.), 3.);
  inside += shine * .62 * smoothstep(0., .06, calm);

  // Outside: the old one sinks back, with rings running out through it.
  float beyond = max(-depth, 0.);
  float ring = sin(beyond * 44. - progress * 30.) * exp(-beyond * 4.6) * .013 * calm * woken;
  vec3 outside = photo(from, fromFit, .5 + (uv - .5) * (1. + .05 * progress) + along * ring);
  outside *= 1. - .5 * exp(-beyond * 8.) * woken - .3 * progress;
  outside += max(ring, 0.) * 5.;

  gl_FragColor = vec4(mix(outside, inside, smoothstep(-.0016, .0016, depth)), 1.);
}`;

/** The same framing as object-fit: cover, as a scale and offset into the picture. */
function coverFit(image, width, height, focusY) {
  const scale = Math.max(width / image.naturalWidth, height / image.naturalHeight);
  const x = width / (image.naturalWidth * scale);
  const y = height / (image.naturalHeight * scale);
  return [x, y, (1 - x) / 2, (1 - y) * (1 - focusY)];
}

function createDrop(canvas) {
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
    load(from, to, width, height, focusY, origin) {
      gl.viewport(0, 0, canvas.width, canvas.height);
      texture(0, from);
      texture(1, to);
      gl.uniform1i(uniform('from'), 0);
      gl.uniform1i(uniform('to'), 1);
      gl.uniform4fv(uniform('fromFit'), coverFit(from, width, height, focusY));
      gl.uniform4fv(uniform('toFit'), coverFit(to, width, height, focusY));
      const aspect = width / height;
      gl.uniform1f(uniform('aspect'), aspect);
      // WebGL counts from the bottom. The drop has to pass the corner farthest from where it starts.
      gl.uniform2f(uniform('origin'), origin.x, 1 - origin.y);
      gl.uniform1f(uniform('reach'), Math.hypot(Math.max(origin.x, 1 - origin.x) * aspect, Math.max(origin.y, 1 - origin.y)));
    },
    draw(progress) {
      gl.uniform1f(uniform('progress'), progress);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    // Browsers allow only a few live WebGL contexts, so give this one back.
    dispose() { gl.getExtension('WEBGL_lose_context')?.loseContext(); },
  };
}

async function loadPhoto(url) {
  const image = new Image();
  image.crossOrigin = 'anonymous';
  image.src = readableUrl(url);
  await image.decode();
  return image;
}

/** `origin` is a ref to where the next drop starts, as { x, y } from 0 to 1. */
export default function LiquidStage({ src, preview, origin, focusY = 0.25 }) {
  const holder = useRef(null);
  const shown = useRef(null);
  const [photo, setPhoto] = useState(null);

  useEffect(() => {
    let current = true;
    let frame = 0;
    let finish = () => {};

    function settle(image) {
      shown.current = image;
      setPhoto(image.src);
    }

    async function change() {
      let image;
      try {
        image = await loadPhoto(src);
      } catch {
        return; // the photograph already there stays; the page works without the new one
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
      const drop = createDrop(canvas);
      if (!drop) {
        settle(image);
        return;
      }
      drop.load(from, image, width, height, focusY, origin.current);
      drop.draw(0);
      box.append(canvas);
      finish = () => {
        cancelAnimationFrame(frame);
        canvas.remove();
        drop.dispose();
        finish = () => {};
      };
      const started = performance.now();
      const step = (now) => {
        const t = Math.min(1, (now - started) / DROP_MS);
        drop.draw(t);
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
  }, [src, focusY, origin]);

  const position = `50% ${focusY * 100}%`;
  return (
    <div ref={holder} className="stage">
      {!photo && preview && <img src={preview} alt="" className="scale-105 blur-xl" style={{ objectPosition: position }} />}
      {photo && <img src={photo} crossOrigin="anonymous" alt="" fetchPriority="high" style={{ objectPosition: position }} />}
    </div>
  );
}
