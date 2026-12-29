"use client";

import { Loader2 } from "lucide-react";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { ApiError, createPublicApi, type PublicApi } from "@/lib/api";
import { saveSession } from "@/lib/session-store";
import { cn } from "@/lib/utils";

import { Button } from "../ui/button";

const SLOW_MS = 2000;

/**
 * "Start discovering": creates an anonymous session (no sign-up), stores the resume token and
 * opens Stage 1. Inline spinner, a caption after 2s, and an inline error (DESIGN.md 12).
 */
export function StartButton({
  className,
  label = "Start discovering",
  api,
}: {
  className?: string;
  label?: string;
  api?: PublicApi;
}) {
  const router = useRouter();
  const [state, setState] = useState<"idle" | "starting" | "slow" | "failed" | "rate-limited">("idle");

  useEffect(() => {
    if (state !== "starting") return;
    const t = setTimeout(() => setState((s) => (s === "starting" ? "slow" : s)), SLOW_MS);
    return () => clearTimeout(t);
  }, [state]);

  const start = async () => {
    setState("starting");
    try {
      const created = await (api ?? createPublicApi()).createSession();
      saveSession(created.session.id, created.resume_token);
      router.push(`/s/${created.session.id}/browse`);
    } catch (error) {
      setState(error instanceof ApiError && error.kind === "rate-limited" ? "rate-limited" : "failed");
    }
  };

  const busy = state === "starting" || state === "slow";

  return (
    <div className={cn("flex flex-col gap-2", className)}>
      <Button size="lg" onClick={() => void start()} disabled={busy} aria-busy={busy} className="w-full sm:w-auto">
        {busy && <Loader2 aria-hidden="true" className="animate-spin motion-reduce:animate-none" strokeWidth={1.5} />}
        {busy ? "Starting…" : label}
      </Button>
      <p role="status" className="min-h-[1.125rem] text-caption text-ink-3">
        {state === "slow" && "Setting up your session"}
      </p>
      {(state === "failed" || state === "rate-limited") && (
        <p role="alert" className="max-w-[44ch] text-label text-error">
          {state === "failed"
            ? "Couldn't start a session. The server didn't respond. Try again."
            : "Too many requests in a short time. Wait a few seconds, then try again."}
        </p>
      )}
    </div>
  );
}
