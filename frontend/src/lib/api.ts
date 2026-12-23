export interface SourceCitation {
  file: string;
  page: number;
  snippet: string;
}

export interface AskResponse {
  answer: string;
  sources: SourceCitation[];
}

export interface UploadResponse {
  filename: string;
  pages: number;
  chunks: number;
}

export interface TopicItem {
  title: string;
  summary: string;
  pages: string;
}

export interface TopicsResponse {
  filename: string;
  topics: TopicItem[];
  cached: boolean;
}

export interface QuizQuestion {
  id: string;
  question: string;
  options: string[];
}

export interface QuizResponse {
  quiz_id: string;
  topic: string;
  count: number;
  questions: QuizQuestion[];
}

export interface QuizResultItem {
  id: string;
  question: string;
  selected_index: number | null;
  correct_index: number;
  is_correct: boolean;
  explanation: string;
}

export interface QuizSubmitResponse {
  attempt_id: string;
  quiz_id: string;
  topic: string;
  score: number;
  total: number;
  percentage: number;
  results: QuizResultItem[];
}

export interface AttemptHistoryItem {
  attempt_id: string;
  quiz_id: string;
  topic: string;
  score: number;
  total: number;
  percentage: number;
  created_at: string;
}

export interface TopicAverage {
  topic: string;
  average: number;
  attempts: number;
  score: number;
  total: number;
}

export interface ProgressResponse {
  history: AttemptHistoryItem[];
  topic_averages: TopicAverage[];
  weak_topics: TopicAverage[];
}

interface RequestOptions {
  method?: "GET" | "POST";
  token?: string;
  body?: BodyInit;
  headers?: Record<string, string>;
  onSlowServer?: () => void;
  timeoutMs?: number;
}

const API_BASE_URL = (import.meta.env.VITE_API_URL ?? "http://localhost:8000")
  .trim()
  .replace(/\/+$/, "");

const SLOW_SERVER_MS = 4000;
const DEFAULT_TIMEOUT_MS = 90000;

async function apiRequest<T>(
  path: string,
  options: RequestOptions = {}
): Promise<T> {
  const {
    method = "GET",
    token,
    body,
    headers = {},
    onSlowServer,
    timeoutMs = DEFAULT_TIMEOUT_MS,
  } = options;

  const controller = new AbortController();
  const timeoutTimer = window.setTimeout(() => controller.abort(), timeoutMs);
  const slowTimer = window.setTimeout(() => {
    onSlowServer?.();
  }, SLOW_SERVER_MS);

  const mergedHeaders: Record<string, string> = { ...headers };
  if (token) {
    mergedHeaders.Authorization = `Bearer ${token}`;
  }

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      method,
      headers: mergedHeaders,
      body,
      signal: controller.signal,
    });

    if (!response.ok) {
      let detail = `Request failed (${response.status})`;
      try {
        const errorJson = (await response.json()) as { detail?: string };
        if (errorJson.detail) {
          detail = errorJson.detail;
        }
      } catch {
        // Use fallback status text if body is not JSON.
      }
      throw new Error(detail);
    }

    return (await response.json()) as T;
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error(
        "The server took too long to respond. Please try again in a moment."
      );
    }
    if (err instanceof TypeError) {
      throw new Error(
        `Could not reach the API at ${API_BASE_URL}. Make sure the backend is running.`
      );
    }
    throw err;
  } finally {
    window.clearTimeout(timeoutTimer);
    window.clearTimeout(slowTimer);
  }
}

export function fetchDocuments(
  token: string,
  onSlowServer?: () => void
): Promise<{ documents: string[] }> {
  return apiRequest<{ documents: string[] }>("/documents", {
    method: "GET",
    token,
    onSlowServer,
  });
}

export function uploadDocument(
  token: string,
  file: File,
  onSlowServer?: () => void
): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return apiRequest<UploadResponse>("/documents", {
    method: "POST",
    token,
    body: formData,
    onSlowServer,
  });
}

export function askQuestion(
  token: string,
  question: string,
  filename: string | null,
  language: string,
  onSlowServer?: () => void
): Promise<AskResponse> {
  return apiRequest<AskResponse>("/ask", {
    method: "POST",
    token,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, filename, language }),
    onSlowServer,
  });
}

export function fetchTopics(
  token: string,
  filename: string,
  refresh = false,
  onSlowServer?: () => void
): Promise<TopicsResponse> {
  return apiRequest<TopicsResponse>("/topics", {
    method: "POST",
    token,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename, refresh }),
    onSlowServer,
  });
}

export function generateQuiz(
  token: string,
  topic: string,
  count: 5 | 10,
  filename: string | null,
  onSlowServer?: () => void
): Promise<QuizResponse> {
  return apiRequest<QuizResponse>("/quiz", {
    method: "POST",
    token,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ topic, count, filename }),
    onSlowServer,
  });
}

export function submitQuiz(
  token: string,
  quizId: string,
  answers: Record<string, number>,
  onSlowServer?: () => void
): Promise<QuizSubmitResponse> {
  return apiRequest<QuizSubmitResponse>(`/quiz/${quizId}/submit`, {
    method: "POST",
    token,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ answers }),
    onSlowServer,
  });
}

export function fetchProgress(
  token: string,
  onSlowServer?: () => void
): Promise<ProgressResponse> {
  return apiRequest<ProgressResponse>("/progress", {
    method: "GET",
    token,
    onSlowServer,
  });
}
