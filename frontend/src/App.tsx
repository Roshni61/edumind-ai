import { ChangeEvent, FormEvent, useCallback, useEffect, useState } from "react";
import type { Session } from "@supabase/supabase-js";
import { AuthForm } from "./components/AuthForm";
import {
  askQuestion,
  fetchDocuments,
  fetchTopics,
  type SourceCitation,
  type TopicItem,
  uploadDocument,
} from "./lib/api";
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

  const [documents, setDocuments] = useState<string[]>([]);
  const [docsLoading, setDocsLoading] = useState(false);
  const [docsError, setDocsError] = useState<string | null>(null);
  const [selectedDoc, setSelectedDoc] = useState<string | null>(null);

  const [uploading, setUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [language, setLanguage] = useState<string>("English");
  const [activeView, setActiveView] = useState<"chat" | "topics">("chat");
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [askError, setAskError] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  const [topicsByDoc, setTopicsByDoc] = useState<
    Record<string, { topics: TopicItem[]; cached: boolean }>
  >({});
  const [topicsLoading, setTopicsLoading] = useState(false);
  const [topicsError, setTopicsError] = useState<string | null>(null);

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
    if (session?.access_token) {
      void loadDocuments(session.access_token);
    } else {
      setDocuments([]);
      setSelectedDoc(null);
      setMessages([]);
      setTopicsByDoc({});
    }
  }, [session?.access_token, loadDocuments]);

  async function handleLoadTopics(refresh = false) {
    if (!selectedDoc || !session?.access_token) return;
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
    if (!file || !session?.access_token) return;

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
    if (!trimmed || !session?.access_token) return;

    setAskError(null);
    setQuestion("");

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: trimmed,
    };
    setMessages((prev) => [...prev, userMsg]);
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
    await supabase?.auth.signOut();
  }

  if (!isSupabaseConfigured) {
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
        </div>
      </div>
    );
  }

  if (authLoading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-50">
        <p className="text-sm text-slate-500">Loading session...</p>
      </div>
    );
  }

  if (!session) {
    return <AuthForm />;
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
            {session.user.email}
          </span>

          <button
            type="button"
            onClick={() => void handleSignOut()}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-medium text-slate-700 transition hover:bg-slate-100"
          >
            Sign out
          </button>
        </div>
      </header>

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
                onClick={() => void loadDocuments(session.access_token)}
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
          ) : (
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
          )}
        </main>
      </div>
    </div>
  );
}
