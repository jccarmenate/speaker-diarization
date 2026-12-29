import { memo, useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import type { Result } from "../api/types";
import { clock, listed, speakerColor, speakerName } from "../lib/format";
import { usePlayer, type Player } from "../lib/player";
import { colorOf, SpeakerTag } from "./SpeakerTag";

const TICKS = [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600];
const MIN_WIDTH = 0.12; // % of the plot: a very short turn must still be visible
const KEY_STEP = 5; // s
const BAR = 3; // px of the waveform: 2 of bar, 1 of gap

const talkingAt = (result: Result, t: number) =>
  result.speakers.filter((s) => result.turns.some((x) => x.speaker === s.label && x.start <= t && t < x.end));
export const whoTalks = (result: Result, t: number) =>
  listed(talkingAt(result, t).map(speakerName)) || "Nadie habla";

/**
 * Waveform coloured by who is speaking and one lane per speaker, so overlapped speech is visible.
 * An invisible range input covers the plot: click, drag and keyboard for free.
 */
export function Timeline({ player, result }: { player: Player; result: Result }) {
  const area = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<{ x: number; width: number } | null>(null);
  const total = result.duration_s;
  const hovered = hover && (hover.x / hover.width) * total;

  const move = (e: PointerEvent) => {
    const { left, width } = area.current!.getBoundingClientRect();
    setHover({ x: Math.min(Math.max(e.clientX - left, 0), width), width });
  };
  return (
    <section className="card timeline">
      <div className="lane-names">
        <span className="wave-name" />
        {result.speakers.map((s) => <SpeakerTag key={s.label} speaker={s} />)}
      </div>
      <div className="area" ref={area} onPointerMove={move} onPointerLeave={() => setHover(null)}>
        <Plot result={result} />
        <Playhead player={player} />
        {hover && hovered !== null && (
          <>
            <i className="cursor" style={{ left: hover.x }} />
            <Tip x={hover.x} width={hover.width}><strong>{clock(hovered)}</strong> {whoTalks(result, hovered)}</Tip>
          </>
        )}
        <Position player={player} result={result} />
      </div>
    </section>
  );
}

/** Tooltip centred on the cursor, kept inside the plot. */
function Tip({ x, width, children }: { x: number; width: number; children: React.ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const half = ref.current!.offsetWidth / 2;
    ref.current!.style.left = `${Math.min(Math.max(x, half), width - half)}px`;
  });
  return <div className="tip" ref={ref}>{children}</div>;
}

function Playhead({ player }: { player: Player }) {
  const left = usePlayer(player, (p) => `${((100 * p.time) / p.total).toFixed(2)}%`);
  return <i className="playhead" style={{ left }} />;
}

function Position({ player, result }: { player: Player; result: Result }) {
  const time = usePlayer(player, (p) => Math.round(p.time * 10) / 10);
  // The native step is 1 % of the recording: 36 s in an hour.
  const onKeyDown = (e: KeyboardEvent) => {
    const step = { ArrowRight: KEY_STEP, ArrowUp: KEY_STEP, ArrowLeft: -KEY_STEP, ArrowDown: -KEY_STEP }[e.key];
    if (!step) return;
    e.preventDefault();
    player.seek(player.time + step);
  };
  return (
    <input
      type="range" min={0} max={player.total} step="any" value={time}
      aria-label="Posición en la grabación"
      aria-valuetext={`${clock(time)} de ${clock(player.total)}. ${whoTalks(result, time)}`}
      onChange={(e) => player.seek(Number(e.target.value))} onKeyDown={onKeyDown}
    />
  );
}

/** Everything that does not move. Memoised: an hour has more than a thousand turns. */
const Plot = memo(function Plot({ result }: { result: Result }) {
  const total = result.duration_s;
  const left = (t: number) => `${(100 * t) / total}%`;
  const most = window.innerWidth < 680 ? 4 : 8;
  const step = TICKS.find((s) => total / s <= most) ?? 7200;
  const ticks = Array.from({ length: Math.floor(total / step) + 1 }, (_, i) => i * step).filter((t) => t <= total * 0.97);
  return (
    <>
      <Waveform result={result} />
      {result.speakers.map((s) => (
        <div key={s.label} className="lane" style={colorOf(s.label)}>
          {result.turns.filter((t) => t.speaker === s.label).map((t) => (
            <i key={t.start} style={{ left: left(t.start), width: `${Math.max(MIN_WIDTH, (100 * (t.end - t.start)) / total)}%` }} />
          ))}
        </div>
      ))}
      <div className="axis" aria-hidden="true">
        {ticks.map((t) => <span key={t} style={{ left: left(t) }}>{clock(t)}</span>)}
      </div>
    </>
  );
});

function Waveform({ result }: { result: Result }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!;
    const css = getComputedStyle(canvas);
    const resolve = (variable: string) => css.getPropertyValue(variable.replace(/^var\((.*)\)$/, "$1"));
    const draw = () => {
      const { clientWidth: width, clientHeight: height } = canvas;
      const scale = window.devicePixelRatio || 1;
      canvas.width = width * scale;
      canvas.height = height * scale;
      const c = canvas.getContext("2d")!;
      c.scale(scale, scale);
      const bars = Math.floor(width / BAR);
      const n = result.waveform.length;
      for (let i = 0; i < bars; i++) {
        const from = Math.floor((i * n) / bars);
        const peak = Math.max(...result.waveform.slice(from, Math.max(from + 1, Math.floor(((i + 1) * n) / bars))));
        const speaker = talkingAt(result, ((i + 0.5) * result.duration_s) / bars)[0];
        const size = Math.max(2, Math.sqrt(peak) * height); // square root: quiet speech must be visible too
        c.fillStyle = resolve(speaker ? speakerColor(speaker.label) : "--line-strong");
        c.fillRect(i * BAR, (height - size) / 2, BAR - 1, size);
      }
    };
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [result]);
  return <canvas ref={ref} aria-hidden="true" />;
}
