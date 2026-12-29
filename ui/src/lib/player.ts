import { useEffect, useState, useSyncExternalStore } from "react";

/**
 * Audio clock outside React. It changes 60 times a second, so each component subscribes only to
 * the value it shows (`usePlayer(player, (p) => …)`) and renders only when that value changes.
 */
export class Player {
  time = 0;
  playing = false;
  failed = false;
  private audio = new Audio();
  private listeners = new Set<() => void>();

  constructor(url: string, readonly total: number) {
    this.audio.src = url;
    this.audio.addEventListener("play", this.sync);
    this.audio.addEventListener("pause", this.sync);
    this.audio.addEventListener("error", this.fail);
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => void this.listeners.delete(listener);
  };

  toggle = () => (this.audio.paused ? void this.audio.play().catch(this.sync) : this.audio.pause());

  seek = (time: number) => {
    this.time = Math.min(Math.max(time, 0), this.total);
    this.audio.currentTime = this.time;
    this.emit();
  };

  setRate = (rate: number) => void (this.audio.playbackRate = rate);

  dispose() {
    this.listeners.clear();
    this.audio.removeEventListener("error", this.fail);
    this.audio.pause();
    this.audio.removeAttribute("src");
  }

  private fail = () => {
    this.failed = true;
    this.emit();
  };

  private sync = () => {
    this.playing = !this.audio.paused;
    this.emit();
    if (this.playing) requestAnimationFrame(this.tick);
  };

  private tick = () => {
    if (this.audio.paused) return;
    this.time = Math.min(this.audio.currentTime, this.total);
    this.emit();
    requestAnimationFrame(this.tick);
  };

  private emit = () => this.listeners.forEach((listener) => listener());
}

export function useNewPlayer(url: string, total: number): Player | null {
  const [player, setPlayer] = useState<Player | null>(null);
  useEffect(() => {
    const created = new Player(url, total);
    setPlayer(created);
    return () => created.dispose();
  }, [url, total]);
  return player;
}

/** `select` must return a primitive. */
export const usePlayer = <T extends string | number | boolean>(player: Player, select: (p: Player) => T): T =>
  useSyncExternalStore(player.subscribe, () => select(player));
