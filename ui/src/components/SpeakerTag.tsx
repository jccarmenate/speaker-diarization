import type { CSSProperties } from "react";
import type { Speaker } from "../api/types";
import { speakerColor, speakerName } from "../lib/format";

/** Sets `--c`, the colour of a speaker, for the marks inside an element. */
export const colorOf = (label: string | null) => ({ "--c": speakerColor(label) }) as CSSProperties;

export const SpeakerTag = ({ speaker }: { speaker: Speaker }) => (
  <span className="speaker-tag" style={colorOf(speaker.label)}>
    <i className="dot" />
    <span>{speakerName(speaker)}</span>
  </span>
);
