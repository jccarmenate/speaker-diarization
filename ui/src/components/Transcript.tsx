import { memo, useDeferredValue, useEffect, useMemo, useRef, useState, type MouseEvent } from "react";
import type { Result, Speaker } from "../api/types";
import { clock, decimal, listed, plural, speakerName } from "../lib/format";
import { usePlayer, type Player } from "../lib/player";
import { fold, isDoubtful, lastStarted, search, toBlocks, type Block } from "../lib/transcript";
import { Icon } from "./Icon";
import { colorOf } from "./SpeakerTag";

type Filter = "all" | "doubtful" | "overlap";
const NO_HITS: ReadonlySet<number> = new Set();

export function Transcript({ player, result, threshold }: { player: Player; result: Result; threshold: number }) {
  const [filter, setFilter] = useState<Filter>("all");
  const [text, setText] = useState("");
  const [follow, setFollow] = useState(true);
  const list = useRef<HTMLDivElement>(null);
  const query = fold(useDeferredValue(text).trim());

  // Depends on the utterances, not on the result: renaming a speaker must not rebuild it.
  const { utterances, overlaps } = result;
  const blocks = useMemo(() => toBlocks({ utterances, overlaps } as Result, threshold), [utterances, overlaps, threshold]);
  const words = useMemo(() => utterances.flatMap((u) => u.words), [utterances]);
  const names = useMemo(() => new Map(result.speakers.map((s: Speaker) => [s.label, speakerName(s)])), [result.speakers]);
  const found = useMemo(() => (query ? blocks.map((b) => search(b.utterance.words, query)) : null), [blocks, query]);

  const current = usePlayer(player, (p) => {
    const i = lastStarted(words, p.time);
    return i >= 0 && p.time < words[i]!.end + 0.15 ? i : -1;
  });
  useEffect(() => {
    if (current < 0 || !follow || !player.playing) return;
    const word = list.current?.querySelector(`[data-i="${current}"]`);
    if (!word) return; // filtered out
    const { top, bottom } = word.getBoundingClientRect();
    if (top < 90 || bottom > window.innerHeight - 60) window.scrollBy({ top: top - window.innerHeight / 3, behavior: "smooth" });
  }, [current, follow, player]);

  const shown = blocks.flatMap((block, i) =>
    (filter === "all" || block[filter]) && (!found || found[i]!.count) ? [{ block, hits: found?.[i]?.hits ?? NO_HITS }] : [],
  );
  const matches = found?.reduce((sum, f) => sum + f.count, 0) ?? 0;
  const filters: [Filter, string][] = [
    ["all", "Todo"],
    ["doubtful", `Palabras dudosas (${words.filter((w) => isDoubtful(w, threshold)).length})`],
    ["overlap", `Solapamientos (${blocks.filter((b) => b.overlap).length})`],
  ];
  const empty = !blocks.length ? "No se reconoció ninguna palabra en esta grabación."
    : query ? "No aparece en la transcripción." : "No hay intervenciones de este tipo.";

  const onClick = (e: MouseEvent) => {
    const i = (e.target as HTMLElement).closest<HTMLElement>(".w")?.dataset.i;
    if (i !== undefined && window.getSelection()?.isCollapsed) player.seek(words[Number(i)]!.start);
  };

  return (
    <section className="card transcript">
      <div className="toolbar">
        <div className="segmented" role="group" aria-label="Mostrar">
          {filters.map(([id, label]) => (
            <button key={id} aria-pressed={filter === id} onClick={() => setFilter(id)}>{label}</button>
          ))}
        </div>
        <label className="search">
          <Icon name="search" /><span className="sr">Buscar en la transcripción</span>
          <input type="search" placeholder="Buscar" value={text} onChange={(e) => setText(e.target.value)} />
        </label>
        <span className="count" role="status">{query && plural(matches, "resultado", "resultados")}</span>
        <label className="check">
          <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /><span>Seguir el audio</span>
        </label>
      </div>
      <div ref={list} onClick={onClick}>
        {shown.map(({ block, hits }) => {
          const i = current - block.first;
          return (
            <UtteranceBlock
              key={block.first} block={block} hits={hits} names={names} threshold={threshold} seek={player.seek}
              current={i >= 0 && i < block.utterance.words.length ? i : -1}
            />
          );
        })}
        {!shown.length && <p className="none">{empty}</p>}
      </div>
    </section>
  );
}

/** Memoised: while playing, only the utterance with the current word renders again. */
const UtteranceBlock = memo(function UtteranceBlock({ block, hits, names, threshold, seek, current }: {
  block: Block;
  hits: ReadonlySet<number>;
  names: Map<string, string>;
  threshold: number;
  seek: (t: number) => void;
  current: number;
}) {
  const { utterance: u, first, overlap } = block;
  return (
    <article className="utterance" style={colorOf(u.speaker)}>
      <header>
        <i className="dot" />
        <strong>{u.speaker === null ? "Sin asignar" : names.get(u.speaker)}</strong>
        <button className="stamp" aria-label={`Ir a ${clock(u.start)}`} onClick={() => seek(u.start)}>{clock(u.start)}</button>
        {overlap && (
          <span className="tag">
            Se solapa con {listed(overlap.others.map((s) => names.get(s) ?? s))}, {decimal(overlap.seconds)} s
          </span>
        )}
      </header>
      <p>
        {u.words.map((w, i) => {
          const doubtful = isDoubtful(w, threshold);
          const state = `${doubtful ? " doubt" : ""}${hits.has(i) ? " hit" : ""}${current === i ? " on" : ""}`;
          return [
            <span key={i} className={`w${state}`} data-i={first + i} title={doubtful ? "Palabra dudosa: encaja mal con el audio" : undefined}>
              {w.word}
            </span>,
            " ",
          ];
        })}
      </p>
    </article>
  );
});
