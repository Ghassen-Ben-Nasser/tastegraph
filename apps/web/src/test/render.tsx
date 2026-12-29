import { render, type RenderOptions } from "@testing-library/react";
import type { ReactElement } from "react";

import { MotionPrefs } from "@/components/motion-prefs";
import { Toaster } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { createSessionApi } from "@/lib/api";

import type { FakeBackend } from "./fake-backend";

/** Render inside the app's providers (motion prefs, tooltips, toasts). */
export function renderWithProviders(ui: ReactElement, { reduced = false, ...options }: RenderOptions & { reduced?: boolean } = {}) {
  return render(
    <MotionPrefs reduced={reduced}>
      <TooltipProvider>
        {ui}
        <Toaster />
      </TooltipProvider>
    </MotionPrefs>,
    options,
  );
}

/** Create a session on the fake backend and return a client for it. */
export function sessionFor(backend: FakeBackend) {
  const created = backend.createSession();
  if (created.status !== 201 || !("session" in created.body)) throw new Error("fake session failed");
  const { session, resume_token } = created.body;
  return { id: session.id, token: resume_token, api: createSessionApi(session.id, resume_token) };
}
