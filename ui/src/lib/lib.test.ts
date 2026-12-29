import { describe, expect, it } from "vitest";
import type { Speaker, Utterance, Word } from "../api/types";
import { clock, duration, listed, percent, size, speakerColor, speakerName } from "./format";
import { fold, lastStarted, overlapOf, search } from "./transcript";

const words = (text: string): Word[] =>
  text.split(" ").map((word, i) => ({ word, start: i, end: i + 1, conf: 0.9, interpolated: false }));

describe("format", () => {
  it("writes times", () => {
    expect([0, 75.9, 3725].map(clock)).toEqual(["0:00", "1:15", "1:02:05"]);
    expect([0, 0.007, 0.34, 9.97, 44.2, 128].map(duration)).toEqual(["0,0 s", "< 0,1 s", "0,3 s", "10 s", "44 s", "2 min 08 s"]);
  });
  it("writes sizes", () => {
    expect([5000, 1_500_000, 48_000_000, 1e9].map(size)).toEqual(["5 kB", "1,5 MB", "48 MB", "1 GB"]);
  });
  it("writes shares and lists", () => {
    expect([0, 0.002, 0.45].map(percent)).toEqual(["0 %", "< 1 %", "45 %"]);
    expect(listed(["Ana", "Luis", "Eva"])).toBe("Ana, Luis y Eva");
  });
  it("prefers the typed name, then the matched voice, then a number", () => {
    const speaker = { label: "SPEAKER_01", name: null, identity: null } as Speaker;
    expect(speakerName(speaker)).toBe("Hablante 2");
    expect(speakerName({ ...speaker, identity: { subject: null, score: 0.1 } })).toBe("Hablante 2");
    expect(speakerName({ ...speaker, identity: { subject: "Ana", score: 0.9 } })).toBe("Ana");
    expect(speakerName({ ...speaker, identity: { subject: "Ana", score: 0.9 }, name: "Luis" })).toBe("Luis");
  });
  it("does not repeat colours after the eighth speaker", () => {
    expect(speakerColor("SPEAKER_07")).toBe("var(--speaker-8)");
    expect(speakerColor("SPEAKER_08")).toBe("var(--speaker-other)");
    expect(speakerColor(null)).toBe("var(--speaker-other)");
  });
});

describe("transcript", () => {
  it("searches across words, ignoring case and accents", () => {
    const text = words("La canción que cantó. La cancioncilla");
    expect(search(text, fold("CANCION"))).toEqual({ count: 2, hits: new Set([1, 5]) });
    expect(search(text, "cancion que")).toEqual({ count: 1, hits: new Set([1, 2]) });
    expect(search(text, "").count).toBe(0);
  });
  it("finds who talks over an utterance", () => {
    const u: Utterance = { speaker: "A", start: 2, end: 6, words: words("a") };
    const overlaps = [
      { speakers: ["A", "B"], start: 1, end: 3 },
      { speakers: ["A", "C"], start: 5, end: 5.5 },
      { speakers: ["B", "C"], start: 3, end: 4 },
    ];
    expect(overlapOf(u, overlaps)).toEqual({ others: ["B", "C"], seconds: 1.5 });
    expect(overlapOf(u, [{ speakers: ["A", "B"], start: 2, end: 2.1 }])).toBeNull();
    expect(overlapOf({ ...u, speaker: null }, overlaps)).toBeNull();
  });
  it("finds the last item started", () => {
    const items = [{ start: 0 }, { start: 1 }, { start: 1 }, { start: 4 }];
    expect([-1, 0, 1, 3.9, 9].map((t) => lastStarted(items, t))).toEqual([-1, 0, 2, 2, 3]);
  });
});
