import type { Preset, SessionDetail, SessionSummary, UiConfig } from "../types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = (await res.json()) as { detail?: string };
      if (data?.detail) detail = data.detail;
    } catch {
      // ignore JSON parse failure
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function fetchUiConfig(): Promise<UiConfig> {
  return requestJson<UiConfig>("/api/config");
}

export function listSessions(): Promise<SessionSummary[]> {
  return requestJson<SessionSummary[]>("/api/sessions");
}

export function createSession(payload: {
  repo_path?: string;
  preset?: Preset;
  hitl_enabled?: boolean;
  title?: string;
}): Promise<SessionDetail> {
  return requestJson<SessionDetail>("/api/sessions", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function getSession(sessionId: string): Promise<SessionDetail> {
  return requestJson<SessionDetail>(`/api/sessions/${encodeURIComponent(sessionId)}`);
}

export function updateSession(
  sessionId: string,
  payload: {
    title?: string;
    repo_path?: string;
    preset?: Preset;
    hitl_enabled?: boolean;
  },
): Promise<SessionDetail> {
  return requestJson<SessionDetail>(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function deleteSession(sessionId: string): Promise<{ deleted: boolean }> {
  return requestJson<{ deleted: boolean }>(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
}

export function stopSessionRun(sessionId: string): Promise<{ stopped: boolean }> {
  return requestJson<{ stopped: boolean }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/stop`,
    {
      method: "POST",
    },
  );
}

export function pickFolder(): Promise<{ path?: string; cancelled?: boolean }> {
  return requestJson<{ path?: string; cancelled?: boolean }>("/api/pick-folder", {
    method: "POST",
  });
}
