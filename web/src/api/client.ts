const BASE_URL = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
const API_KEY = (import.meta.env.VITE_COPILOT_API_KEY || "").trim();

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = {
    ...(init.headers as Record<string, string> | undefined),
  };
  if (API_KEY) headers["X-API-Key"] = API_KEY;
  if (init.body && !(init.body instanceof FormData)) {
    headers["Content-Type"] = "application/json";
  }

  const res = await fetch(`${BASE_URL}${path}`, { ...init, headers });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text || res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<Record<string, unknown>>("/api/health"),
  askNotes: (question: string) =>
    request<{
      matched?: boolean;
      note_id?: string;
      confidence?: number;
      excerpt?: string;
      message?: string;
    }>("/api/copilot/ask", {
      method: "POST",
      body: JSON.stringify({ question }),
    }),
  getClusters: (topic: string) =>
    request<unknown>(`/api/doubts/clusters?topic=${encodeURIComponent(topic)}`),
  suggestQuiz: (topic: string, difficulty: "easy" | "medium" | "hard", limit: number) =>
    request<unknown>(
      `/api/quiz/suggest?topic=${encodeURIComponent(topic)}&difficulty=${difficulty}&limit=${limit}`
    ),
  uploadBatch: (kind: "notes" | "doubts" | "quiz", file: File) => {
    const routes = {
      notes: "/api/notes/upload",
      doubts: "/api/doubts/upload",
      quiz: "/api/quiz/upload",
    };
    const form = new FormData();
    form.append("file", file);
    return request<Record<string, unknown>>(routes[kind], { method: "POST", body: form });
  },
};