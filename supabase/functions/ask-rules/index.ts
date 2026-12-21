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
const MAX_CATEGORY_RULES = 30;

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

class BusyError extends Error {}

// Gemini가 일시적으로 붐빌 때(429/503)는 잠깐 기다렸다가 다시 시도한다.
async function gemini(path: string, body: unknown, apiKey: string) {
  for (let attempt = 0; ; attempt++) {
    const res = await fetch(`https://generativelanguage.googleapis.com/v1beta/${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
      body: JSON.stringify(body),
    });
    if (res.ok) return res.json();
    const text = await res.text();
    if (res.status === 429 || res.status === 503) {
      if (attempt < 2) {
        await new Promise((r) => setTimeout(r, 800 * (attempt + 1)));
        continue;
      }
      console.error(`Gemini API ${res.status}: ${text}`);
      throw new BusyError("지금 AI 서버가 붐빕니다. 잠시 후 다시 질문해 주세요.");
    }
    throw new Error(`Gemini API ${res.status}: ${text}`);
  }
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

    // 2-1) 질문에 분류 이름(예: "보안규정", "인사")이 있으면 그 분류의 규정을 모두 포함한다.
    //      비슷한 규정 몇 개만으로는 "보안·인사·행정규정 설명해줘" 같은 질문을 다 답할 수 없기 때문.
    const { data: categories, error: catErr } = await admin.from("category").select("id, title");
    if (catErr) throw catErr;
    const compact = question.replace(/\s+/g, "");
    // "규정 전체/종류별로 다 알려줘"처럼 분류 이름 없이 전체를 묻는 경우는 모든 분류로 본다.
    const asksAll = /규정/.test(compact) && /(전체|전부|모든|모두|종류|분류별|다알려|다설명)/.test(compact);
    const askedCategoryIds = (categories ?? [])
      .filter((c: { title: string }) => {
        if (asksAll) return true;
        const short = c.title.replace(/규정$/, "");
        return compact.includes(c.title) || (short.length >= 2 && compact.includes(short));
      })
      .map((c: { id: number }) => c.id);

    type Rule = { id: number; category: string; title: string; content: string };
    const rules: Rule[] = [...(matches ?? [])];
    if (askedCategoryIds.length) {
      const { data: catRules, error: catRulesErr } = await admin
        .from("data")
        .select("id, title, content, category:category_id(title)")
        .in("category_id", askedCategoryIds)
        .order("id")
        .limit(MAX_CATEGORY_RULES);
      if (catRulesErr) throw catRulesErr;
      const seen = new Set(rules.map((r) => r.id));
      for (const r of catRules ?? []) {
        if (seen.has(r.id)) continue;
        seen.add(r.id);
        // deno-lint-ignore no-explicit-any
        rules.push({ id: r.id, title: r.title, content: r.content, category: (r as any).category?.title ?? "" });
      }
    }

    const context = rules
      .map((m: { category: string; title: string; content: string }, i: number) =>
        `[${i + 1}] (${m.category}) ${m.title}: ${m.content}`
      )
      .join("\n");

    // 3) 찾은 규정만 근거로 답변 생성
    const systemInstruction =
      "당신은 회사 규정 안내 챗봇입니다. 아래 '참고 규정'에 적힌 내용만 근거로 한국어로 간결하게 답하세요.\n" +
      "- 질문의 일부만 참고 규정으로 답할 수 있으면, 답할 수 있는 부분은 답하고 찾지 못한 부분만 찾지 못했다고 밝히세요.\n" +
      "- 참고 규정에 관련 내용이 전혀 없을 때만 '등록된 규정에서 관련 내용을 찾지 못했습니다'라고 답하고, used는 빈 배열로 두세요.\n" +
      "- 규정 분류(예: 보안규정)를 설명해 달라고 하면, 그 분류에 속한 규정을 하나씩 제목과 핵심 내용까지 정리해 주세요.\n" +
      "- answer에는 '근거:' 같은 출처 표기를 넣지 마세요. 실제로 근거로 쓴 참고 규정의 번호만 used에 넣으세요.\n" +
      "- 회사 규정과 무관한 요청에는 규정 관련 질문만 답할 수 있다고 안내하세요.\n\n" +
      (askedCategoryIds.length
        ? "질문에서 언급된 분류: " +
          (categories ?? [])
            .filter((c: { id: number }) => askedCategoryIds.includes(c.id))
            .map((c: { title: string }) => c.title)
            .join(", ") +
          ". 참고 규정에 이 분류들의 규정이 모두 들어 있으니, 분류별로 나눠 각 규정의 핵심 내용을 설명하세요.\n\n"
        : "") +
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

    const sources = rules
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
    if (e instanceof BusyError) return json({ error: e.message }, 503);
    console.error(e);
    return json({ error: e instanceof Error ? e.message : JSON.stringify(e) }, 500);
  }
});
