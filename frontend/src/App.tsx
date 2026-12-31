import { ChangeEvent, FormEvent, useCallback, useEffect, useState } from "react";
import type { Session } from "@supabase/supabase-js";
import { AuthForm } from "./components/AuthForm";
import {
  askQuestion,
  fetchDocuments,
  fetchProgress,
  fetchTopics,
  generateQuiz,
  type ProgressResponse,
  type QuizResponse,
  type QuizSubmitResponse,
  type SourceCitation,
  submitQuiz,
  type TopicItem,
  uploadDocument,
} from "./lib/api";
import {
  appendDemoProgress,
  buildDemoQuiz,
  DEMO_DOCUMENTS,
  DEMO_INITIAL_PROGRESS,
  DEMO_TOPICS,
  getDemoAnswer,
  gradeDemoQuiz,
} from "./lib/demoData";
import { isSupabaseConfigured, supabase } from "./lib/supabase";

const LANGUAGES = [
  "English",
  "Hindi",
  "Spanish",
  "French",
  "German",
  "Tamil",
  "Telugu",
  "Japanese",
] as const;

const MAX_FILE_BYTES = 10 * 1024 * 1024; // 10 MB

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceCitation[];
}

function formatPagesLabel(pages: string): string {
  const trimmed = pages.trim();
  if (!trimmed) return "";
  const isPlural = trimmed.includes("-") || trimmed.includes(",");
  return isPlural ? `pages ${trimmed}` : `page ${trimmed}`;
}

export function App() {
  const [session, setSession] = useState<Session | null>(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [demoMode, setDemoMode] = useState(false);

  const [documents, setDocuments] = useState<string[]>([]);
  const [docsLoading, setDocsLoading] = useState(false);
  const [docsError, setDocsError] = useState<string | null>(null);
  const [selectedDoc, setSelectedDoc] = useState<string | null>(null);

  const [uploading, setUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [language, setLanguage] = useState<string>("English");
  const [activeView, setActiveView] = useState<
    "chat" | "topics" | "quiz" | "progress"
  >("chat");
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [askError, setAskError] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  const [topicsByDoc, setTopicsByDoc] = useState<
    Record<string, { topics: TopicItem[]; cached: boolean }>
  >({});
  const [topicsLoading, setTopicsLoading] = useState(false);
  const [topicsError, setTopicsError] = useState<string | null>(null);

  const [quizTopic, setQuizTopic] = useState("");
  const [quizCount, setQuizCount] = useState<5 | 10>(5);
  const [quiz, setQuiz] = useState<QuizResponse | null>(null);
  const [quizAnswers, setQuizAnswers] = useState<Record<string, number>>({});
  const [quizResult, setQuizResult] = useState<QuizSubmitResponse | null>(null);
  const [quizSubmitting, setQuizSubmitting] = useState(false);
  const [quizLoading, setQuizLoading] = useState(false);
  const [quizError, setQuizError] = useState<string | null>(null);

  const [progress, setProgress] = useState<ProgressResponse | null>(null);
  const [progressLoading, setProgressLoading] = useState(false);
  const [progressError, setProgressError] = useState<string | null>(null);

  const [slowServer, setSlowServer] = useState(false);

  useEffect(() => {
    if (!supabase) {
      setAuthLoading(false);
      return;
    }

    supabase.auth.getSession().then(({ data }) => {
      setSession(data.session);
      setAuthLoading(false);
    });

    const { data: listener } = supabase.auth.onAuthStateChange(
      (_event, nextSession) => {
        setSession(nextSession);
      }
    );

    return () => {
      listener.subscription.unsubscribe();
    };
  }, []);

  const loadDocuments = useCallback(async (token: string) => {
    setDocsLoading(true);
    setDocsError(null);
    setSlowServer(false);
    try {
      const data = await fetchDocuments(token, () => setSlowServer(true));
      setDocuments(data.documents);
      setSelectedDoc((prev) =>
        prev && data.documents.includes(prev)
          ? prev
          : (data.documents[0] ?? null)
      );
    } catch (err) {
      setDocsError(
        err instanceof Error ? err.message : "Failed to load documents."
      );
    } finally {
      setDocsLoading(false);
      setSlowServer(false);
    }
  }, []);

  useEffect(() => {
    if (demoMode) {
      setDocuments(DEMO_DOCUMENTS);
      setSelectedDoc(DEMO_DOCUMENTS[0]);
      setProgress(DEMO_INITIAL_PROGRESS);
      setDocsError(null);
      setUploadError(null);
      setUploadMessage(null);
      setAskError(null);
      setTopicsError(null);
      setQuizError(null);
      setProgressError(null);
      return;
    }

    if (session?.access_token) {
      void loadDocuments(session.access_token);
    } else {
      setDocuments([]);
      setSelectedDoc(null);
      setMessages([]);
      setTopicsByDoc({});
      setQuiz(null);
      setQuizAnswers({});
      setQuizResult(null);
      setProgress(null);
    }
  }, [demoMode, session?.access_token, loadDocuments]);

  const loadProgress = useCallback(async (token: string) => {
    setProgressLoading(true);
    setProgressError(null);
    setSlowServer(false);
    try {
      const data = await fetchProgress(token, () => setSlowServer(true));
      setProgress(data);
    } catch (err) {
      setProgressError(
        err instanceof Error ? err.message : "Failed to load progress."
      );
    } finally {
      setProgressLoading(false);
      setSlowServer(false);
    }
  }, []);

  useEffect(() => {
    if (!demoMode && activeView === "progress" && session?.access_token) {
      void loadProgress(session.access_token);
    }
  }, [demoMode, activeView, session?.access_token, loadProgress]);

  async function handleGenerateQuiz(event: FormEvent) {
    event.preventDefault();
    const trimmed = quizTopic.trim();
    if (!trimmed) return;

    if (demoMode) {
      setQuizError(null);
      setQuizAnswers({});
      setQuizResult(null);
      setQuiz(buildDemoQuiz(trimmed, quizCount));
      return;
    }

    if (!session?.access_token) return;

    setQuizLoading(true);
    setQuizError(null);
    setQuizAnswers({});
    setQuizResult(null);
    setSlowServer(false);
    try {
      const response = await generateQuiz(
        session.access_token,
        trimmed,
        quizCount,
        selectedDoc,
        () => setSlowServer(true)
      );
      setQuiz(response);
    } catch (err) {
      setQuiz(null);
      setQuizError(
        err instanceof Error ? err.message : "Failed to generate quiz."
      );
    } finally {
      setQuizLoading(false);
      setSlowServer(false);
    }
  }

  async function handleSubmitQuiz() {
    if (!quiz || quizResult) return;

    if (demoMode) {
      const graded = gradeDemoQuiz(quiz, quizAnswers);
      setQuizResult(graded);
      setProgress((prev) =>
        appendDemoProgress(prev ?? DEMO_INITIAL_PROGRESS, graded)
      );
      return;
    }

    if (!session?.access_token) return;

    setQuizSubmitting(true);
    setQuizError(null);
    setSlowServer(false);
    try {
      const submitted = await submitQuiz(
        session.access_token,
        quiz.quiz_id,
        quizAnswers,
        () => setSlowServer(true)
      );
      setQuizResult(submitted);
      void loadProgress(session.access_token);
    } catch (err) {
      setQuizError(
        err instanceof Error ? err.message : "Failed to submit quiz."
      );
    } finally {
      setQuizSubmitting(false);
      setSlowServer(false);
    }
  }

  async function handleLoadTopics(refresh = false) {
    if (!selectedDoc) return;

    if (demoMode) {
      setTopicsError(null);
      setTopicsByDoc((prev) => ({
        ...prev,
        [selectedDoc]: { topics: DEMO_TOPICS, cached: !refresh },
      }));
      return;
    }

    if (!session?.access_token) return;
    setTopicsLoading(true);
    setTopicsError(null);
    setSlowServer(false);
    try {
      const response = await fetchTopics(
        session.access_token,
        selectedDoc,
        refresh,
        () => setSlowServer(true)
      );
      setTopicsByDoc((prev) => ({
        ...prev,
        [selectedDoc]: { topics: response.topics, cached: response.cached },
      }));
    } catch (err) {
      setTopicsError(
        err instanceof Error ? err.message : "Failed to extract topics."
      );
    } finally {
      setTopicsLoading(false);
      setSlowServer(false);
    }
  }

  async function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    if (demoMode) {
      setUploadError(null);
      setUploadMessage(
        "Demo mode uses the built-in dbms.pdf sample. Sign in to upload your own PDFs."
      );
      return;
    }

    if (!session?.access_token) return;

    setUploadError(null);
    setUploadMessage(null);

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setUploadError("Only PDF files are supported.");
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      setUploadError("File exceeds the 10 MB limit.");
      return;
    }

    setUploading(true);
    setSlowServer(false);
    try {
      const result = await uploadDocument(session.access_token, file, () =>
        setSlowServer(true)
      );
      setUploadMessage(
        `Uploaded ${result.filename} (${result.pages} pages, ${result.chunks} chunks).`
      );
      await loadDocuments(session.access_token);
      setSelectedDoc(result.filename);
    } catch (err) {
      setUploadError(
        err instanceof Error ? err.message : "Failed to upload PDF."
      );
    } finally {
      setUploading(false);
      setSlowServer(false);
    }
  }

  async function handleAsk(event: FormEvent) {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) return;

    setAskError(null);
    setQuestion("");

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: trimmed,
    };
    setMessages((prev) => [...prev, userMsg]);

    if (demoMode) {
      const demoResp = getDemoAnswer(trimmed, selectedDoc);
      const assistantMsg: ChatMessage = {
        id: `a-${Date.now()}`,
        role: "assistant",
        content: demoResp.answer,
        sources: demoResp.sources,
      };
      setMessages((prev) => [...prev, assistantMsg]);
      return;
    }

    if (!session?.access_token) return;

    setAsking(true);
    setSlowServer(false);

    try {
      const response = await askQuestion(
        session.access_token,
        trimmed,
        selectedDoc,
        language,
        () => setSlowServer(true)
      );
      const assistantMsg: ChatMessage = {
        id: `a-${Date.now()}`,
        role: "assistant",
        content: response.answer,
        sources: response.sources,
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err) {
      setAskError(
        err instanceof Error ? err.message : "Could not get an answer."
      );
    } finally {
      setAsking(false);
      setSlowServer(false);
    }
  }

  async function handleSignOut() {
    if (demoMode) {
      setDemoMode(false);
      setMessages([]);
      setTopicsByDoc({});
      setQuiz(null);
      setQuizAnswers({});
      setQuizResult(null);
      return;
    }
    await supabase?.auth.signOut();
  }

  if (!isSupabaseConfigured && !demoMode) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-50 p-4">
        <div className="max-w-lg rounded-2xl border border-amber-200 bg-white p-6 shadow-sm">
          <h1 className="text-xl font-bold text-slate-900">EduMind AI</h1>
          <p className="mt-2 text-sm text-slate-700">
            Configure the frontend environment variables in{" "}
            <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs">
              frontend/.env
            </code>{" "}
            and restart the dev server:
          </p>
          <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-slate-600">
            <li>
              <code>VITE_API_URL</code>
            </li>
            <li>
              <code>VITE_SUPABASE_URL</code>
            </li>
            <li>
              <code>VITE_SUPABASE_ANON_KEY</code>
            </li>
          </ul>
          <button
            type="button"
            onClick={() => setDemoMode(true)}
            className="mt-5 w-full rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-700"
          >
            Try Demo (Instant Login)
          </button>
        </div>
      </div>
    );
  }

  if (authLoading && !demoMode) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-50">
        <p className="text-sm text-slate-500">Loading session...</p>
      </div>
    );
  }

  if (!session && !demoMode) {
    return <AuthForm onEnterDemo={() => setDemoMode(true)} />;
  }

  return (
    <div className="flex min-h-screen flex-col bg-slate-50">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white px-6 py-3">
        <div className="flex items-center gap-3">
          <h1 className="text-lg font-bold tracking-tight text-slate-900">
            EduMind AI
          </h1>
          <span className="hidden rounded-full bg-indigo-50 px-2.5 py-0.5 text-xs font-medium text-indigo-700 sm:inline">
            {selectedDoc ? `Active: ${selectedDoc}` : "No PDF selected"}
          </span>
        </div>

        <div className="flex items-center gap-3">
          <label className="flex items-center gap-2 text-sm text-slate-600">
            <span className="hidden sm:inline">Language</span>
            <select
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              aria-label="Response language"
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm text-slate-900 outline-none focus:border-indigo-500"
            >
              {LANGUAGES.map((lang) => (
                <option key={lang} value={lang}>
                  {lang}
                </option>
              ))}
            </select>
          </label>

          <span className="hidden text-xs text-slate-500 md:inline">
            {demoMode ? "Demo Mode (sample dbms.pdf)" : session?.user.email}
          </span>

          <button
            type="button"
            onClick={() => void handleSignOut()}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-medium text-slate-700 transition hover:bg-slate-100"
          >
            {demoMode ? "Exit demo" : "Sign out"}
          </button>
        </div>
      </header>

      {demoMode && (
        <div className="border-b border-indigo-200 bg-indigo-50 px-6 py-2 text-center text-xs text-indigo-800 sm:text-sm">
          Demo Mode — exploring built-in sample <code>dbms.pdf</code> data
          locally. Click <strong>Exit demo</strong> anytime to sign in with
          Supabase.
        </div>
      )}

      {slowServer && (
        <div className="border-b border-amber-200 bg-amber-50 px-6 py-2 text-center text-sm text-amber-800">
          Waking up the server… this can take up to a minute on the first
          request.
        </div>
      )}

      <div className="mx-auto grid w-full max-w-6xl flex-1 grid-cols-1 gap-6 p-4 md:grid-cols-[280px_1fr] md:p-6">
        <aside className="flex flex-col gap-4">
          <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <h2 className="text-sm font-semibold text-slate-900">Upload PDF</h2>
            <p className="mt-1 text-xs text-slate-500">PDF only, max 10 MB</p>

            <label className="mt-3 flex cursor-pointer items-center justify-center rounded-lg border border-dashed border-indigo-300 bg-indigo-50/50 px-3 py-3 text-sm font-medium text-indigo-700 transition hover:bg-indigo-50">
              <span>{uploading ? "Uploading & indexing..." : "Choose PDF"}</span>
              <input
                type="file"
                accept=".pdf,application/pdf"
                disabled={uploading}
                onChange={(e) => void handleFileChange(e)}
                className="sr-only"
              />
            </label>

            {uploadMessage && (
              <p className="mt-2 rounded-lg bg-emerald-50 px-2.5 py-2 text-xs text-emerald-700">
                {uploadMessage}
              </p>
            )}
            {uploadError && (
              <p className="mt-2 rounded-lg bg-red-50 px-2.5 py-2 text-xs text-red-700">
                {uploadError}
              </p>
            )}
          </section>

          <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900">
                Your Documents
              </h2>
              <button
                type="button"
                disabled={docsLoading}
                onClick={() => {
                  if (demoMode) {
                    setDocuments(DEMO_DOCUMENTS);
                  } else if (session?.access_token) {
                    void loadDocuments(session.access_token);
                  }
                }}
                className="text-xs font-medium text-indigo-600 hover:underline disabled:opacity-50"
              >
                Refresh
              </button>
            </div>

            {docsLoading && (
              <p className="mt-3 text-xs text-slate-500">Loading documents...</p>
            )}

            {docsError && (
              <p className="mt-3 rounded-lg bg-red-50 px-2.5 py-2 text-xs text-red-700">
                {docsError}
              </p>
            )}

            {!docsLoading && !docsError && documents.length === 0 && (
              <p className="mt-3 text-xs text-slate-500">
                No documents uploaded yet.
              </p>
            )}

            {documents.length > 0 && (
              <ul className="mt-3 space-y-1.5">
                {documents.map((doc) => {
                  const isActive = doc === selectedDoc;
                  return (
                    <li key={doc}>
                      <button
                        type="button"
                        onClick={() => setSelectedDoc(doc)}
                        className={`w-full truncate rounded-lg px-3 py-2 text-left text-sm transition ${
                          isActive
                            ? "bg-indigo-600 font-medium text-white"
                            : "bg-slate-50 text-slate-700 hover:bg-slate-100"
                        }`}
                        title={doc}
                      >
                        {doc}
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </section>
        </aside>

        <main className="flex min-h-[520px] flex-col rounded-xl border border-slate-200 bg-white shadow-sm">
          <div className="flex items-center gap-2 border-b border-slate-200 px-4 py-2.5">
            <button
              type="button"
              onClick={() => setActiveView("chat")}
              className={`rounded-lg px-3 py-1.5 text-sm font-medium transition ${
                activeView === "chat"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-600 hover:bg-slate-100"
              }`}
            >
              Chat
            </button>
            <button
              type="button"
              onClick={() => setActiveView("topics")}
              className={`rounded-lg px-3 py-1.5 text-sm font-medium transition ${
                activeView === "topics"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-600 hover:bg-slate-100"
              }`}
            >
              Topics
            </button>
            <button
              type="button"
              onClick={() => setActiveView("quiz")}
              className={`rounded-lg px-3 py-1.5 text-sm font-medium transition ${
                activeView === "quiz"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-600 hover:bg-slate-100"
              }`}
            >
              Quiz
            </button>
            <button
              type="button"
              onClick={() => setActiveView("progress")}
              className={`rounded-lg px-3 py-1.5 text-sm font-medium transition ${
                activeView === "progress"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-600 hover:bg-slate-100"
              }`}
            >
              Progress
            </button>
          </div>

          {activeView === "chat" ? (
            <>
              <div className="flex-1 space-y-4 overflow-y-auto p-5">
                {messages.length === 0 && (
                  <div className="flex h-full flex-col items-center justify-center py-16 text-center">
                    <p className="text-base font-medium text-slate-700">
                      Ask a question about your PDF
                    </p>
                    <p className="mt-1 max-w-sm text-sm text-slate-500">
                      Upload a PDF on the left, select it, and ask something like
                      &ldquo;What is 2NF?&rdquo; to get a cited answer.
                    </p>
                  </div>
                )}

                {messages.map((msg) => (
                  <div
                    key={msg.id}
                    className={`flex flex-col ${
                      msg.role === "user" ? "items-end" : "items-start"
                    }`}
                  >
                    <div
                      className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed whitespace-pre-wrap ${
                        msg.role === "user"
                          ? "bg-indigo-600 text-white"
                          : "bg-slate-100 text-slate-900"
                      }`}
                    >
                      {msg.content}
                    </div>

                    {msg.sources && msg.sources.length > 0 && (
                      <div className="mt-2 w-full max-w-[85%] space-y-1.5">
                        <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                          Sources
                        </p>
                        {msg.sources.map((src, index) => (
                          <div
                            key={`${msg.id}-src-${index}`}
                            className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-700"
                          >
                            <p className="font-semibold text-slate-900">
                              Source: {src.file}, page {src.page}
                            </p>
                            <p className="mt-0.5 text-slate-500">
                              {src.snippet}
                            </p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                ))}

                {asking && (
                  <div className="flex items-start">
                    <div className="rounded-2xl bg-slate-100 px-4 py-3 text-sm text-slate-600">
                      Thinking...
                    </div>
                  </div>
                )}

                {askError && (
                  <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
                    {askError}
                  </div>
                )}
              </div>

              <form
                onSubmit={(e) => void handleAsk(e)}
                className="flex items-center gap-2 border-t border-slate-200 p-4"
              >
                <input
                  type="text"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  disabled={asking || documents.length === 0}
                  placeholder={
                    documents.length === 0
                      ? "Upload a PDF first to ask questions..."
                      : `Ask about ${selectedDoc ?? "your PDF"}...`
                  }
                  className="flex-1 rounded-lg border border-slate-300 px-3 py-2.5 text-sm text-slate-900 outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 disabled:bg-slate-100"
                />
                <button
                  type="submit"
                  disabled={asking || !question.trim() || documents.length === 0}
                  className="rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
                >
                  Ask
                </button>
              </form>
            </>
          ) : activeView === "topics" ? (
            <div className="flex-1 p-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-base font-semibold text-slate-900">
                    Important Topics
                  </h2>
                  <p className="text-xs text-slate-500">
                    {selectedDoc
                      ? `Up to 10 key topics from ${selectedDoc}`
                      : "Select or upload a PDF to extract topics"}
                  </p>
                </div>

                <div className="flex items-center gap-2">
                  {selectedDoc && topicsByDoc[selectedDoc]?.cached && (
                    <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600">
                      Cached
                    </span>
                  )}
                  <button
                    type="button"
                    disabled={!selectedDoc || topicsLoading}
                    onClick={() => void handleLoadTopics(false)}
                    className="rounded-lg bg-indigo-600 px-3.5 py-2 text-sm font-medium text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
                  >
                    {topicsLoading ? "Extracting..." : "Extract topics"}
                  </button>
                  {selectedDoc && topicsByDoc[selectedDoc] && (
                    <button
                      type="button"
                      disabled={topicsLoading}
                      onClick={() => void handleLoadTopics(true)}
                      className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium text-slate-700 transition hover:bg-slate-100 disabled:opacity-60"
                    >
                      Refresh
                    </button>
                  )}
                </div>
              </div>

              {topicsError && (
                <div className="mt-4 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
                  {topicsError}
                </div>
              )}

              {topicsLoading && (
                <p className="mt-6 text-sm text-slate-500">
                  Analyzing document and extracting key topics...
                </p>
              )}

              {!topicsLoading &&
                selectedDoc &&
                topicsByDoc[selectedDoc] &&
                topicsByDoc[selectedDoc].topics.length === 0 && (
                  <p className="mt-6 text-sm text-slate-500">
                    No topics were found in this document.
                  </p>
                )}

              {!topicsLoading &&
                selectedDoc &&
                topicsByDoc[selectedDoc] &&
                topicsByDoc[selectedDoc].topics.length > 0 && (
                  <ol className="mt-5 space-y-2.5">
                    {topicsByDoc[selectedDoc].topics.map((topic, idx) => {
                      const pagesLabel = formatPagesLabel(topic.pages);
                      return (
                        <li
                          key={`${topic.title}-${idx}`}
                          className="rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 text-sm text-slate-800"
                        >
                          <span className="font-semibold text-slate-900">
                            {topic.title}
                          </span>
                          {topic.summary ? `: ${topic.summary}` : ""}
                          {pagesLabel ? (
                            <span className="ml-1.5 text-slate-500">
                              ({pagesLabel})
                            </span>
                          ) : null}
                        </li>
                      );
                    })}
                  </ol>
                )}

              {!topicsLoading &&
                selectedDoc &&
                !topicsByDoc[selectedDoc] &&
                !topicsError && (
                  <div className="mt-12 text-center text-sm text-slate-500">
                    Click <span className="font-medium">Extract topics</span> to
                    generate a cached study outline for {selectedDoc}.
                  </div>
                )}
            </div>
          ) : activeView === "quiz" ? (
            <div className="flex-1 p-5">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  MCQ Quiz
                </h2>
                <p className="text-xs text-slate-500">
                  {selectedDoc
                    ? `Generate practice questions from ${selectedDoc}`
                    : "Upload or select a PDF first to generate a quiz"}
                </p>
              </div>

              <form
                onSubmit={(e) => void handleGenerateQuiz(e)}
                className="mt-4 flex flex-wrap items-center gap-2"
              >
                <input
                  type="text"
                  value={quizTopic}
                  onChange={(e) => setQuizTopic(e.target.value)}
                  disabled={quizLoading || documents.length === 0}
                  placeholder="Topic (e.g. Normalization)"
                  className="min-w-[200px] flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 disabled:bg-slate-100"
                />
                <select
                  value={quizCount}
                  onChange={(e) =>
                    setQuizCount(Number(e.target.value) === 10 ? 10 : 5)
                  }
                  aria-label="Number of questions"
                  disabled={quizLoading}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 outline-none focus:border-indigo-500"
                >
                  <option value={5}>5 questions</option>
                  <option value={10}>10 questions</option>
                </select>
                <button
                  type="submit"
                  disabled={
                    quizLoading || !quizTopic.trim() || documents.length === 0
                  }
                  className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {quizLoading ? "Generating..." : "Generate quiz"}
                </button>
              </form>

              {quizError && (
                <div className="mt-4 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
                  {quizError}
                </div>
              )}

              {quizLoading && (
                <p className="mt-6 text-sm text-slate-500">
                  Generating {quizCount} multiple-choice questions...
                </p>
              )}

              {!quizLoading && quiz && (
                <div className="mt-5 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
                    <span>
                      Topic:{" "}
                      <span className="font-semibold text-slate-900">
                        {quiz.topic}
                      </span>{" "}
                      ({quiz.count} questions)
                    </span>
                    <span>
                      Answered {Object.keys(quizAnswers).length} / {quiz.count}
                    </span>
                  </div>

                  {quizResult && (
                    <div
                      className={`rounded-xl border px-4 py-3 text-sm font-medium ${
                        quizResult.percentage < 60
                          ? "border-amber-200 bg-amber-50 text-amber-900"
                          : "border-emerald-200 bg-emerald-50 text-emerald-900"
                      }`}
                    >
                      Score: {quizResult.score} of {quizResult.total} (
                      {quizResult.percentage}%)
                    </div>
                  )}

                  {quiz.questions.map((q, qIndex) => {
                    const feedback = quizResult?.results.find(
                      (item) => item.id === q.id
                    );
                    return (
                      <div
                        key={q.id}
                        className="rounded-xl border border-slate-200 bg-slate-50 p-4"
                      >
                        <p className="text-sm font-medium text-slate-900">
                          {qIndex + 1}. {q.question}
                        </p>
                        <div className="mt-3 space-y-2">
                          {q.options.map((option, optIndex) => {
                            const selected = quizAnswers[q.id] === optIndex;
                            const isCorrectOpt =
                              feedback?.correct_index === optIndex;
                            const isWrongSelection =
                              feedback && selected && !feedback.is_correct;
                            const label = String.fromCharCode(65 + optIndex);

                            let optStyle =
                              "border-slate-200 bg-white text-slate-700 hover:bg-slate-100";
                            if (feedback) {
                              if (isCorrectOpt) {
                                optStyle =
                                  "border-emerald-500 bg-emerald-50 text-emerald-900";
                              } else if (isWrongSelection) {
                                optStyle =
                                  "border-red-400 bg-red-50 text-red-900";
                              }
                            } else if (selected) {
                              optStyle =
                                "border-indigo-600 bg-indigo-50 text-indigo-900";
                            }

                            return (
                              <label
                                key={`${q.id}-${optIndex}`}
                                className={`flex items-center gap-2.5 rounded-lg border px-3 py-2 text-sm transition ${
                                  feedback ? "cursor-default" : "cursor-pointer"
                                } ${optStyle}`}
                              >
                                <input
                                  type="radio"
                                  name={q.id}
                                  checked={selected}
                                  disabled={Boolean(feedback) || quizSubmitting}
                                  onChange={() =>
                                    setQuizAnswers((prev) => ({
                                      ...prev,
                                      [q.id]: optIndex,
                                    }))
                                  }
                                  className="accent-indigo-600"
                                />
                                <span className="font-semibold">{label}.</span>
                                <span>{option}</span>
                              </label>
                            );
                          })}
                        </div>
                        {feedback?.explanation && (
                          <p className="mt-2.5 text-xs text-slate-600">
                            <span className="font-semibold">Explanation:</span>{" "}
                            {feedback.explanation}
                          </p>
                        )}
                      </div>
                    );
                  })}

                  {!quizResult && (
                    <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                      <p className="text-xs text-slate-500">
                        Correct answers are stored securely on the server and
                        revealed only after you submit.
                      </p>
                      <button
                        type="button"
                        disabled={
                          quizSubmitting ||
                          Object.keys(quizAnswers).length === 0
                        }
                        onClick={() => void handleSubmitQuiz()}
                        className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-60"
                      >
                        {quizSubmitting ? "Submitting..." : "Submit quiz"}
                      </button>
                    </div>
                  )}
                </div>
              )}

              {!quizLoading && !quiz && !quizError && (
                <div className="mt-12 text-center text-sm text-slate-500">
                  Enter a topic and choose 5 or 10 questions to generate a
                  practice quiz.
                </div>
              )}
            </div>
          ) : (
            <div className="flex-1 p-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-base font-semibold text-slate-900">
                    Progress
                  </h2>
                  <p className="text-xs text-slate-500">
                    Your quiz history, topic averages, and weak topics below 60%
                  </p>
                </div>
                <button
                  type="button"
                  disabled={progressLoading}
                  onClick={() => {
                    if (demoMode) {
                      setProgress((prev) => prev ?? DEMO_INITIAL_PROGRESS);
                    } else if (session?.access_token) {
                      void loadProgress(session.access_token);
                    }
                  }}
                  className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-medium text-slate-700 transition hover:bg-slate-100 disabled:opacity-60"
                >
                  {progressLoading ? "Refreshing..." : "Refresh"}
                </button>
              </div>

              {progressError && (
                <div className="mt-4 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
                  {progressError}
                </div>
              )}

              {progressLoading && !progress && (
                <p className="mt-6 text-sm text-slate-500">
                  Loading progress...
                </p>
              )}

              {progress && (
                <div className="mt-5 space-y-6">
                  <section>
                    <h3 className="text-sm font-semibold text-slate-900">
                      Weak Topics (below 60%)
                    </h3>
                    {progress.weak_topics.length === 0 ? (
                      <p className="mt-2 text-sm text-slate-500">
                        No weak topics yet. Keep it up!
                      </p>
                    ) : (
                      <div className="mt-2 flex flex-wrap gap-2">
                        {progress.weak_topics.map((item) => (
                          <span
                            key={item.topic}
                            className="rounded-full border border-red-200 bg-red-50 px-3 py-1 text-xs font-medium text-red-700"
                          >
                            {item.topic}: {item.average}%
                          </span>
                        ))}
                      </div>
                    )}
                  </section>

                  <section>
                    <h3 className="text-sm font-semibold text-slate-900">
                      Topic Averages
                    </h3>
                    {progress.topic_averages.length === 0 ? (
                      <p className="mt-2 text-sm text-slate-500">
                        Submit a quiz to see topic averages.
                      </p>
                    ) : (
                      <div className="mt-2 space-y-2.5">
                        {progress.topic_averages.map((item) => (
                          <div
                            key={item.topic}
                            className="rounded-lg border border-slate-200 bg-slate-50 px-4 py-3"
                          >
                            <div className="flex items-center justify-between text-sm">
                              <span className="font-medium text-slate-900">
                                {item.topic}
                              </span>
                              <span
                                className={`font-semibold ${
                                  item.average < 60
                                    ? "text-red-600"
                                    : "text-emerald-700"
                                }`}
                              >
                                {item.average}% ({item.attempts}{" "}
                                {item.attempts === 1 ? "attempt" : "attempts"})
                              </span>
                            </div>
                            <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-200">
                              <div
                                className={`h-full rounded-full ${
                                  item.average < 60
                                    ? "bg-red-500"
                                    : "bg-emerald-500"
                                }`}
                                style={{
                                  width: `${Math.min(100, Math.max(0, item.average))}%`,
                                }}
                              />
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </section>

                  <section>
                    <h3 className="text-sm font-semibold text-slate-900">
                      Quiz History
                    </h3>
                    {progress.history.length === 0 ? (
                      <p className="mt-2 text-sm text-slate-500">
                        No quiz attempts recorded yet.
                      </p>
                    ) : (
                      <div className="mt-2 overflow-x-auto rounded-lg border border-slate-200">
                        <table className="w-full text-left text-sm">
                          <thead className="bg-slate-50 text-xs uppercase tracking-wide text-slate-500">
                            <tr>
                              <th className="px-4 py-2.5">Topic</th>
                              <th className="px-4 py-2.5">Score</th>
                              <th className="px-4 py-2.5">Percent</th>
                              <th className="px-4 py-2.5">Date</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-200">
                            {progress.history.map((item) => (
                              <tr key={item.attempt_id}>
                                <td className="px-4 py-2.5 font-medium text-slate-900">
                                  {item.topic}
                                </td>
                                <td className="px-4 py-2.5 text-slate-700">
                                  {item.score} / {item.total}
                                </td>
                                <td
                                  className={`px-4 py-2.5 font-semibold ${
                                    item.percentage < 60
                                      ? "text-red-600"
                                      : "text-emerald-700"
                                  }`}
                                >
                                  {item.percentage}%
                                </td>
                                <td className="px-4 py-2.5 text-xs text-slate-500">
                                  {item.created_at
                                    ? new Date(
                                        item.created_at
                                      ).toLocaleString()
                                    : "—"}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </section>
                </div>
              )}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
