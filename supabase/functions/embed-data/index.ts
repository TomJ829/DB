// data 테이블에서 embedding이 비어 있는 규정의 content를
// Gemini 임베딩(gemini-embedding-001, 768차원)으로 바꿔 저장한다.
// GEMINI_API_KEY는 Supabase Edge Function Secrets에 저장되어 있어야 한다.
import "jsr:@supabase/functions-js/edge-runtime.d.ts";
import { createClient } from "npm:@supabase/supabase-js@2";

const MODEL = "gemini-embedding-001";
const DIM = 768;

// 3072차원이 아닌 출력은 Gemini가 정규화하지 않으므로 직접 정규화한다.
function normalize(v: number[]): number[] {
  const norm = Math.sqrt(v.reduce((s, x) => s + x * x, 0));
  return norm === 0 ? v : v.map((x) => x / norm);
}

async function embed(texts: string[], apiKey: string): Promise<number[][]> {
  const res = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/${MODEL}:batchEmbedContents`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
      body: JSON.stringify({
        requests: texts.map((text) => ({
          model: `models/${MODEL}`,
          content: { parts: [{ text }] },
          taskType: "RETRIEVAL_DOCUMENT",
          outputDimensionality: DIM,
        })),
      }),
    },
  );
  if (!res.ok) {
    throw new Error(`Gemini API ${res.status}: ${await res.text()}`);
  }
  const json = await res.json();
  return json.embeddings.map((e: { values: number[] }) => normalize(e.values));
}

Deno.serve(async () => {
  const json = (body: unknown, status = 200) =>
    new Response(JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json" },
    });

  try {
    const apiKey = Deno.env.get("GEMINI_API_KEY");
    if (!apiKey) return json({ error: "GEMINI_API_KEY secret is not set" }, 500);

    const supabase = createClient(
      Deno.env.get("SUPABASE_URL")!,
      Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!,
    );

    const { data: rows, error } = await supabase
      .from("data")
      .select("id, content")
      .is("embedding", null)
      .not("content", "is", null)
      .order("id")
      .limit(100);
    if (error) throw error;
    if (!rows.length) return json({ embedded: 0, ids: [] });

    const vectors = await embed(rows.map((r) => r.content as string), apiKey);

    for (let i = 0; i < rows.length; i++) {
      const { error: upErr } = await supabase
        .from("data")
        .update({ embedding: JSON.stringify(vectors[i]) })
        .eq("id", rows[i].id);
      if (upErr) throw upErr;
    }

    return json({ embedded: rows.length, ids: rows.map((r) => r.id), dim: DIM });
  } catch (e) {
    return json({ error: e instanceof Error ? e.message : JSON.stringify(e) }, 500);
  }
});
