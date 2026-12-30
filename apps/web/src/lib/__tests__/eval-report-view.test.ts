import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import { server } from "@/test/msw/server";

import { createPublicApi } from "../api";

describe("getEvalReport (DOD7-eval-lighthouse)", () => {
  it("asks for the summary view, which prints the same numbers in about a third of the bytes", async () => {
    const seen: string[] = [];
    server.use(
      http.get("*/v1/eval/report", ({ request }) => {
        seen.push(new URL(request.url).search);
        return HttpResponse.json({ schema_version: 1, generated_at: "2026-12-30T12:00:00Z", command: "make eval", view: "summary" });
      }),
    );
    const report = await createPublicApi("http://api.test").getEvalReport();
    expect(seen).toEqual(["?view=summary"]);
    expect(report.command).toBe("make eval");
  });
});
