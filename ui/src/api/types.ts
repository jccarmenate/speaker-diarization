// Short names for the types generated from docs/api/openapi.yaml (`npm run types`).
import type { components } from "./schema";

type Schemas = components["schemas"];
export type System = Schemas["System"];
export type Options = Schemas["Options"];
export type Stage = Schemas["Stage"];
export type StageId = Schemas["StageId"];
export type Recording = Schemas["Recording"];
export type Status = Recording["status"];
export type Result = Schemas["Result"];
export type Speaker = Schemas["Speaker"];
export type Style = Schemas["Style"];
export type Overlap = Schemas["Overlap"];
export type Utterance = Schemas["Utterance"];
export type Word = Schemas["Word"];

export interface Upload extends Options {
  file: File;
}
