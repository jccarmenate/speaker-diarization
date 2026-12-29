import type { Overlap, Result, Utterance, Word } from "../api/types";

const MIN_OVERLAP = 0.3; // s; shorter ones are turn changes, not people talking at once

export interface Block {
  utterance: Utterance;
  first: number; // index of its first word in the whole recording
  doubtful: boolean;
  overlap: { others: string[]; seconds: number } | null;
}

export const isDoubtful = (w: Word, threshold: number) => w.conf !== null && w.conf < threshold;

export function toBlocks(result: Result, threshold: number): Block[] {
  let first = 0;
  return result.utterances.map((utterance) => {
    const block = {
      utterance,
      first,
      doubtful: utterance.words.some((w) => isDoubtful(w, threshold)),
      overlap: overlapOf(utterance, result.overlaps),
    };
    first += utterance.words.length;
    return block;
  });
}

/** Who talks over the speaker of an utterance, and for how long. */
export function overlapOf(u: Utterance, overlaps: Overlap[]): Block["overlap"] {
  const others = new Set<string>();
  let seconds = 0;
  for (const o of overlaps) {
    const shared = Math.min(o.end, u.end) - Math.max(o.start, u.start);
    if (shared <= 0 || u.speaker === null || !o.speakers.includes(u.speaker)) continue;
    seconds += shared;
    for (const s of o.speakers) if (s !== u.speaker) others.add(s);
  }
  return seconds >= MIN_OVERLAP ? { others: [...others].sort(), seconds } : null;
}

/** Lower case and without accents, same length: "cancion" finds "Canción". */
export const fold = (text: string) => [...text.toLowerCase()].map((c) => c.normalize("NFD").charAt(0)).join("");

/** Words of an utterance touched by a (folded) query, and how many times it appears. */
export function search(words: Word[], query: string): { count: number; hits: Set<number> } {
  const hits = new Set<number>();
  let count = 0;
  if (!query) return { count, hits };
  const spans: [number, number][] = [];
  let text = "";
  for (const { word } of words) {
    const folded = fold(word);
    spans.push([text.length, text.length + folded.length]);
    text += `${folded} `;
  }
  for (let at = text.indexOf(query); at >= 0; at = text.indexOf(query, at + query.length)) {
    count++;
    spans.forEach(([from, to], i) => {
      if (from < at + query.length && to > at) hits.add(i);
    });
  }
  return { count, hits };
}

/** Index of the last item with start <= t, or -1. `items` go in order of start. */
export function lastStarted(items: { start: number }[], t: number): number {
  let [lo, hi] = [0, items.length];
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (items[mid]!.start <= t) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}
