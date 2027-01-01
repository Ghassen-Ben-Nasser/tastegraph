"use client";

import { Loader2 } from "lucide-react";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { ApiError, createPublicApi, type PublicApi } from "@/lib/api";
import { markExample, saveSession } from "@/lib/session-store";
import { cn } from "@/lib/utils";

type State = "idle" | "opening" | "failed" | "rate-limited" | "unavailable";

const ERRORS: Record<Exclude<State, "idle" | "opening">, string> = {
  failed: "Couldn't open the example. The server didn't respond. Try again.",
  "rate-limited": "Too many requests in a short time. Wait a few seconds, then try again.",
  unavailable: "The example isn't available right now. Start your own instead; it takes a minute.",
};

/**
 * "See an example result": the server clones a fresh, pre-filled session for this visitor
 * (`POST /v1/sessions/example`), so nobody shares or changes another visitor's copy. It opens on
 * the profile, which shows the looks, the map and the recommendations at once.
 */
export function ExampleLink({ className, api }: { className?: string; api?: PublicApi }) {
  const router = useRouter();
  const [state, setState] = useState<State>("idle");
  const busy = state === "opening";

  const open = async () => {
    setState("opening");
    try {
      const created = await (api ?? createPublicApi()).createExampleSession("landing");
      // Marked first, so saving it can never evict the visitor's own session (session-store trim).
      markExample(created.session.id);
      saveSession(created.session.id, created.resume_token);
      router.push(`/s/${created.session.id}/profile`);
    } catch (error) {
      const status = error instanceof ApiError ? error.status : null;
      setState(status === 429 ? "rate-limited" : status === 503 ? "unavailable" : "failed");
    }
  };

  return (
    <span className="inline-flex flex-col gap-1">
      <button
        type="button"
        onClick={() => void open()}
        disabled={busy}
        aria-busy={busy}
        className={cn(
          "inline-flex items-center gap-2 rounded-control text-label font-medium whitespace-nowrap text-ink-2 underline-offset-4 hover:text-ink hover:underline disabled:opacity-70",
          className,
        )}
        data-testid="example-link"
      >
        {busy && <Loader2 aria-hidden="true" className="size-4 animate-spin motion-reduce:animate-none" strokeWidth={1.5} />}
        {busy ? "Opening the example…" : (
          <>
            See an example result <span aria-hidden="true">→</span>
          </>
        )}
      </button>
      {state !== "idle" && state !== "opening" && (
        <span role="alert" className="max-w-[40ch] text-label text-error" data-testid="example-error">
          {ERRORS[state]}
        </span>
      )}
    </span>
  );
}
