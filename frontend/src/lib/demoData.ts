import type {
  AskResponse,
  ProgressResponse,
  QuizResponse,
  QuizSubmitResponse,
  TopicItem,
} from "./api";

export const DEMO_DOCUMENTS = ["dbms.pdf"];

export const DEMO_TOPICS: TopicItem[] = [
  { title: "Normalization", summary: "reduces redundancy", pages: "11-14" },
  {
    title: "Second Normal Form (2NF)",
    summary: "removes partial dependencies",
    pages: "12",
  },
  {
    title: "Boyce-Codd Normal Form (BCNF)",
    summary: "every determinant is a superkey",
    pages: "14",
  },
  {
    title: "SQL Joins",
    summary: "combines related rows across tables",
    pages: "6-7",
  },
  {
    title: "ACID Transactions",
    summary: "ensures reliable concurrent operations",
    pages: "18-19",
  },
  {
    title: "B+ Tree Indexing",
    summary: "speeds up range and lookup queries",
    pages: "22-24",
  },
];

const DEMO_QA: Array<{ keywords: string[]; response: AskResponse }> = [
  {
    keywords: ["2nf", "second normal", "partial"],
    response: {
      answer:
        "Second Normal Form (2NF) is a table that is already in 1NF and has no partial dependencies—every non-prime attribute must depend on the entire composite primary key.",
      sources: [
        {
          file: "dbms.pdf",
          page: 12,
          snippet:
            "Second Normal Form (2NF) removes partial dependencies by ensuring non-key attributes depend on the full candidate key.",
        },
      ],
    },
  },
  {
    keywords: ["normalization", "normal form", "redundancy", "1nf", "3nf"],
    response: {
      answer:
        "Database normalization organizes tables to minimize data redundancy and prevent insertion, update, and deletion anomalies by decomposing relations into normal forms (1NF, 2NF, 3NF, BCNF).",
      sources: [
        {
          file: "dbms.pdf",
          page: 11,
          snippet:
            "Normalization reduces redundancy and avoids update anomalies by splitting large relations into smaller well-structured tables.",
        },
      ],
    },
  },
  {
    keywords: ["bcnf", "boyce"],
    response: {
      answer:
        "A relation is in Boyce-Codd Normal Form (BCNF) when, for every non-trivial functional dependency X → Y, X is a superkey of the relation.",
      sources: [
        {
          file: "dbms.pdf",
          page: 14,
          snippet:
            "BCNF is a stricter version of 3NF requiring every determinant to be a superkey.",
        },
      ],
    },
  },
  {
    keywords: ["acid", "transaction", "atomicity", "durability"],
    response: {
      answer:
        "ACID stands for Atomicity (all or nothing), Consistency (valid state transitions), Isolation (concurrent transactions do not interfere), and Durability (committed changes persist).",
      sources: [
        {
          file: "dbms.pdf",
          page: 18,
          snippet:
            "Transactions follow ACID properties: Atomicity, Consistency, Isolation, and Durability.",
        },
      ],
    },
  },
  {
    keywords: ["join", "inner", "left", "sql"],
    response: {
      answer:
        "An INNER JOIN returns only rows with matching keys in both tables, while a LEFT JOIN returns all rows from the left table and matched rows from the right table (or NULL when unmatched).",
      sources: [
        {
          file: "dbms.pdf",
          page: 6,
          snippet:
            "INNER JOIN keeps matching rows; LEFT JOIN preserves every row from the left relation.",
        },
      ],
    },
  },
  {
    keywords: ["index", "b+", "b-tree", "tree"],
    response: {
      answer:
        "A B+ tree index keeps all data pointers in linked leaf nodes, which accelerates both exact key lookups and sequential range queries.",
      sources: [
        {
          file: "dbms.pdf",
          page: 22,
          snippet:
            "B+ tree leaf nodes are linked in sorted order, making range scans efficient.",
        },
      ],
    },
  },
];

export function getDemoAnswer(
  question: string,
  filename: string | null
): AskResponse {
  const lower = question.toLowerCase();
  const match = DEMO_QA.find((entry) =>
    entry.keywords.some((kw) => lower.includes(kw))
  );
  if (!match) {
    return {
      answer: "Information not found",
      sources: [],
    };
  }
  const activeFile = filename ?? "dbms.pdf";
  return {
    answer: match.response.answer,
    sources: match.response.sources.map((src) => ({
      ...src,
      file: activeFile,
    })),
  };
}

interface DemoQuestionInternal {
  id: string;
  question: string;
  options: string[];
  correct_index: number;
  explanation: string;
}

const DEMO_QUIZ_ITEMS: DemoQuestionInternal[] = [
  {
    id: "q1",
    question: "What does Second Normal Form (2NF) eliminate?",
    options: [
      "Partial dependencies",
      "Foreign keys",
      "Primary keys",
      "SQL views",
    ],
    correct_index: 0,
    explanation: "2NF removes partial dependencies on a composite key.",
  },
  {
    id: "q2",
    question: "In BCNF, every determinant must be a:",
    options: ["Foreign key", "Superkey", "Nullable column", "View"],
    correct_index: 1,
    explanation: "For every non-trivial dependency X → Y in BCNF, X must be a superkey.",
  },
  {
    id: "q3",
    question: "Which ACID property ensures committed changes survive a crash?",
    options: ["Atomicity", "Consistency", "Isolation", "Durability"],
    correct_index: 3,
    explanation: "Durability guarantees committed transactions remain persisted.",
  },
  {
    id: "q4",
    question: "Which structure links leaf nodes for fast range queries?",
    options: ["Hash table", "B+ tree", "Heap file", "Stack"],
    correct_index: 1,
    explanation: "B+ trees link leaf nodes in sorted order for efficient range scans.",
  },
  {
    id: "q5",
    question: "Which join returns all rows from the left table even without a match?",
    options: ["INNER JOIN", "CROSS JOIN", "LEFT JOIN", "SELF JOIN"],
    correct_index: 2,
    explanation: "LEFT JOIN preserves unmatched rows from the left table with NULLs.",
  },
];

export function buildDemoQuiz(topic: string, count: 5 | 10): QuizResponse {
  const repeated =
    count === 10
      ? [
          ...DEMO_QUIZ_ITEMS,
          ...DEMO_QUIZ_ITEMS.map((item, idx) => ({
            ...item,
            id: `q${idx + 6}`,
            question: `[Review] ${item.question}`,
          })),
        ]
      : DEMO_QUIZ_ITEMS;
  return {
    quiz_id: `demo-quiz-${Date.now()}`,
    topic: topic.trim() || "Normalization",
    count,
    questions: repeated.map(({ id, question, options }) => ({
      id,
      question,
      options,
    })),
  };
}

export function gradeDemoQuiz(
  quiz: QuizResponse,
  answers: Record<string, number>
): QuizSubmitResponse {
  let score = 0;
  const results = quiz.questions.map((q, index) => {
    const keyItem = DEMO_QUIZ_ITEMS[index % DEMO_QUIZ_ITEMS.length];
    const selected = answers[q.id];
    const selectedIndex = typeof selected === "number" ? selected : null;
    const isCorrect = selectedIndex === keyItem.correct_index;
    if (isCorrect) score += 1;
    return {
      id: q.id,
      question: q.question,
      selected_index: selectedIndex,
      correct_index: keyItem.correct_index,
      is_correct: isCorrect,
      explanation: keyItem.explanation,
    };
  });

  const total = quiz.questions.length;
  const percentage = Math.round((score / total) * 1000) / 10;
  return {
    attempt_id: `demo-attempt-${Date.now()}`,
    quiz_id: quiz.quiz_id,
    topic: quiz.topic,
    score,
    total,
    percentage,
    results,
  };
}

export const DEMO_INITIAL_PROGRESS: ProgressResponse = {
  history: [
    {
      attempt_id: "demo-a1",
      quiz_id: "demo-q1",
      topic: "Normalization",
      score: 3,
      total: 5,
      percentage: 60,
      created_at: "2026-12-30T14:00:00Z",
    },
    {
      attempt_id: "demo-a2",
      quiz_id: "demo-q2",
      topic: "Indexing",
      score: 2,
      total: 5,
      percentage: 40,
      created_at: "2026-12-29T11:30:00Z",
    },
  ],
  topic_averages: [
    { topic: "Indexing", average: 40, attempts: 1, score: 2, total: 5 },
    { topic: "Normalization", average: 60, attempts: 1, score: 3, total: 5 },
  ],
  weak_topics: [
    { topic: "Indexing", average: 40, attempts: 1, score: 2, total: 5 },
  ],
};

export function appendDemoProgress(
  prev: ProgressResponse,
  submitted: QuizSubmitResponse
): ProgressResponse {
  const newEntry = {
    attempt_id: submitted.attempt_id,
    quiz_id: submitted.quiz_id,
    topic: submitted.topic,
    score: submitted.score,
    total: submitted.total,
    percentage: submitted.percentage,
    created_at: new Date().toISOString(),
  };
  const history = [newEntry, ...prev.history];
  const grouped = new Map<
    string,
    { topic: string; percentages: number[]; score: number; total: number }
  >();
  for (const item of history) {
    const key = item.topic.trim().toLowerCase();
    const bucket = grouped.get(key) ?? {
      topic: item.topic,
      percentages: [],
      score: 0,
      total: 0,
    };
    bucket.percentages.push(item.percentage);
    bucket.score += item.score;
    bucket.total += item.total;
    grouped.set(key, bucket);
  }
  const topic_averages = Array.from(grouped.values())
    .map((bucket) => ({
      topic: bucket.topic,
      average:
        Math.round(
          (bucket.percentages.reduce((a, b) => a + b, 0) /
            bucket.percentages.length) *
            10
        ) / 10,
      attempts: bucket.percentages.length,
      score: bucket.score,
      total: bucket.total,
    }))
    .sort((a, b) => a.average - b.average || a.topic.localeCompare(b.topic));

  return {
    history,
    topic_averages,
    weak_topics: topic_averages.filter((entry) => entry.average < 60),
  };
}
