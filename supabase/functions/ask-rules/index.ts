// 회사 규정 챗봇: 로그인한 사용자의 질문을 임베딩해 비슷한 규정을 찾고,
// 그 규정만 근거로 Gemini가 답변을 만든다.
// GEMINI_API_KEY는 Supabase Edge Function Secrets에 저장되어 있어야 한다.
import "jsr:@supabase/functions-js/edge-runtime.d.ts";
import { createClient } from "npm:@supabase/supabase-js@2";

const EMBED_MODEL = "gemini-embedding-001";
const CHAT_MODEL = "gemini-3.5-flash-lite";
const DIM = 768;
const MATCH_COUNT = 4;
const MAX_QUESTION = 500;
const MAX_HISTORY = 6;

const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { ...cors, "Content-Type": "application/json" },
  });

function normalize(v: number[]): number[] {
  const norm = Math.sqrt(v.reduce((s, x) => s + x * x, 0));
  return norm === 0 ? v : v.map((x) => x / norm);
}

async function gemini(path: string, body: unknown, apiKey: string) {
  const res = await fetch(`https://generativelanguage.googleapis.com/v1beta/${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`Gemini API ${res.status}: ${await res.text()}`);
  return res.json();
}

type Turn = { role: "user" | "model"; text: string };

Deno.serve(async (req) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: cors });
  if (req.method !== "POST") return json({ error: "POST only" }, 405);

  try {
    const apiKey = Deno.env.get("GEMINI_API_KEY");
    if (!apiKey) return json({ error: "GEMINI_API_KEY secret is not set" }, 500);

    const admin = createClient(
      Deno.env.get("SUPABASE_URL")!,
      Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!,
    );

    // 공개 키만으로는 호출할 수 없고, 실제로 로그인한 사용자여야 한다.
    const token = (req.headers.get("Authorization") ?? "").replace(/^Bearer\s+/i, "");
    const { data: userData, error: userErr } = await admin.auth.getUser(token);
    if (userErr || !userData?.user) return json({ error: "로그인이 필요합니다." }, 401);

    const body = await req.json().catch(() => ({}));
    const question = typeof body.question === "string" ? body.question.trim() : "";
    if (!question) return json({ error: "질문을 입력하세요." }, 400);
    if (question.length > MAX_QUESTION) {
      return json({ error: `질문은 ${MAX_QUESTION}자 이내로 입력하세요.` }, 400);
    }
    const history: Turn[] = Array.isArray(body.history)
      ? body.history
        .filter((t: Turn) =>
          (t?.role === "user" || t?.role === "model") && typeof t.text === "string"
        )
        .slice(-MAX_HISTORY)
        .map((t: Turn) => ({ role: t.role, text: t.text.slice(0, 2000) }))
      : [];

    // 1) 질문 임베딩
    const emb = await gemini(`models/${EMBED_MODEL}:embedContent`, {
      model: `models/${EMBED_MODEL}`,
      content: { parts: [{ text: question }] },
      taskType: "RETRIEVAL_QUERY",
      outputDimensionality: DIM,
    }, apiKey);
    const queryVec = normalize(emb.embedding.values);

    // 2) 비슷한 규정 찾기
    const { data: matches, error: matchErr } = await admin.rpc("match_data", {
      query_embedding: JSON.stringify(queryVec),
      match_count: MATCH_COUNT,
    });
    if (matchErr) throw matchErr;

    const context = (matches ?? [])
      .map((m: { category: string; title: string; content: string }, i: number) =>
        `[${i + 1}] (${m.category}) ${m.title}: ${m.content}`
      )
      .join("\n");

    // 3) 찾은 규정만 근거로 답변 생성
    const systemInstruction =
      "당신은 회사 규정 안내 챗봇입니다. 아래 '참고 규정'에 적힌 내용만 근거로 한국어로 간결하게 답하세요.\n" +
      "- 참고 규정에 답이 없으면 추측하지 말고 '등록된 규정에서 관련 내용을 찾지 못했습니다'라고 답하고, used는 빈 배열로 두세요.\n" +
      "- answer에는 '근거:' 같은 출처 표기를 넣지 마세요. 실제로 근거로 쓴 참고 규정의 번호만 used에 넣으세요.\n" +
      "- 회사 규정과 무관한 요청에는 규정 관련 질문만 답할 수 있다고 안내하세요.\n\n" +
      "참고 규정:\n" + (context || "(없음)");

    const gen = await gemini(`models/${CHAT_MODEL}:generateContent`, {
      systemInstruction: { parts: [{ text: systemInstruction }] },
      contents: [
        ...history.map((t) => ({ role: t.role, parts: [{ text: t.text }] })),
        { role: "user", parts: [{ text: question }] },
      ],
      generationConfig: {
        temperature: 0.2,
        responseMimeType: "application/json",
        responseSchema: {
          type: "OBJECT",
          properties: {
            answer: { type: "STRING" },
            used: { type: "ARRAY", items: { type: "INTEGER" } },
          },
          required: ["answer", "used"],
        },
      },
    }, apiKey);

    const raw = (gen.candidates?.[0]?.content?.parts ?? [])
      .map((p: { text?: string }) => p.text ?? "")
      .join("");
    let parsed: { answer?: string; used?: number[] } = {};
    try {
      parsed = JSON.parse(raw);
    } catch {
      parsed = { answer: raw, used: [] };
    }
    const answer = parsed.answer?.trim() || "답변을 만들지 못했습니다. 다시 시도해 주세요.";
    const used = new Set((parsed.used ?? []).filter((n) => Number.isInteger(n)));

    const sources = (matches ?? [])
      .map((m: { id: number; category: string; title: string }, i: number) => ({
        n: i + 1,
        id: m.id,
        category: m.category,
        title: m.title,
      }))
      .filter((m: { n: number }) => used.has(m.n))
      .map(({ id, category, title }: { id: number; category: string; title: string }) => ({
        id,
        category,
        title,
      }));

    return json({ answer, sources });
  } catch (e) {
    console.error(e);
    return json({ error: e instanceof Error ? e.message : JSON.stringify(e) }, 500);
  }
});
