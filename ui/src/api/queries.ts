import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "./client";
import type { Recording, Result } from "./types";

const POLL_MS = 2000;

export const isActive = (r: Recording) => r.status === "queued" || r.status === "running";

export const useSystem = () => useQuery({ queryKey: ["system"], queryFn: api.getSystem, staleTime: Infinity });

export const useRecordings = () =>
  useQuery({
    queryKey: ["recordings"],
    queryFn: api.listRecordings,
    refetchInterval: (query) => (query.state.data?.some(isActive) ? POLL_MS : false),
  });

export const useRecording = (id: string) =>
  useQuery({
    queryKey: ["recording", id],
    queryFn: () => api.getRecording(id),
    refetchInterval: (query) => (query.state.data && isActive(query.state.data) ? POLL_MS : false),
  });

export const useResult = (id: string) =>
  useQuery({ queryKey: ["result", id], queryFn: () => api.getResult(id), staleTime: Infinity });

export function useCreateRecording() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: api.createRecording,
    onSuccess: () => client.invalidateQueries({ queryKey: ["recordings"] }),
  });
}

export function useDeleteRecording() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: api.deleteRecording,
    onSuccess: (_, id) => {
      client.setQueryData<Recording[]>(["recordings"], (all) => all?.filter((r) => r.id !== id));
    },
  });
}

export function useRenameSpeaker(id: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ label, name }: { label: string; name: string | null }) => api.renameSpeaker(id, label, name),
    onSuccess: (speaker) =>
      client.setQueryData<Result>(["result", id], (result) =>
        result && { ...result, speakers: result.speakers.map((s) => (s.label === speaker.label ? speaker : s)) },
      ),
  });
}
