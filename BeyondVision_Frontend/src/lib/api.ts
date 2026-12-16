async function safeFetch(path: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(path, {
      credentials: "include",
      ...init,
    });
  } catch {
    throw new Error(
      "Unable to reach the Beyond Vision backend server. Please verify the API is running."
    );
  }
}

async function parseResponse<T>(res: Response, fallbackMsg: string): Promise<T> {
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `${fallbackMsg} (${res.status})`);
  }
  return res.json();
}

export async function apiGet<T>(path: string): Promise<T> {
  const res = await safeFetch(path);
  return parseResponse<T>(res, "Request failed");
}

export async function apiPost<T>(path: string, body: unknown): Promise<T> {
  const res = await safeFetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return parseResponse<T>(res, "Request failed");
}

export async function apiDelete<T>(path: string): Promise<T> {
  const res = await safeFetch(path, { method: "DELETE" });
  return parseResponse<T>(res, "Request failed");
}

export async function apiUpload<T>(path: string, formData: FormData): Promise<T> {
  const res = await safeFetch(path, {
    method: "POST",
    body: formData,
  });
  return parseResponse<T>(res, "Upload failed");
}

export function formatBytes(bytes?: number | null): string {
  if (bytes === undefined || bytes === null) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatDuration(seconds?: number | null): string {
  if (seconds === undefined || seconds === null) return "—";
  const s = Math.round(seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}h ${m}m ${rem}s`;
  if (m > 0) return `${m}m ${rem}s`;
  return `${rem}s`;
}

export function fmtTimestamp(sec: number): string {
  const s = Math.floor(sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${pad(h)}:${pad(m)}:${pad(rem)}` : `${pad(m)}:${pad(rem)}`;
}
