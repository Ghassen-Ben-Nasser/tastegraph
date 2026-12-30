import type { Metadata } from "next";

import { EvalView } from "@/components/eval/eval-view";

export const metadata: Metadata = { title: "Evaluation, Tastegraph" };

/** Read at runtime from `GET /v1/eval/report`, so a fresh `make eval` shows without a rebuild. */
export default function EvaluationPage() {
  return <EvalView />;
}
